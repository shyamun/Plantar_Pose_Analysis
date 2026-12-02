"""
core/eyes_open_cut.py  -  v38.10 "Delete 1st 5 seconds" (Settings -> Data Processing)

The first 5 s of the EYES-OPEN video of a Postural test are removed:

    <patient>/Postural_Analysis/<session>/video_EyesOpen_*.mp4
    <patient>/Spot_Marching_Analysis/<session>/Postural/video_EyesOpen_*.mp4      (the Postural test of a Spot
                                                                                    Marching session)

Only that video changes. The raw recording (continuous_*.csv), recording_meta.json, the eyes-closed video, the Spot
Marching recording itself and the session details are never touched (Process draws its frames from the raw CSV and
never writes a video that is already there, so processing later does not bring the 5 s back into the video).

Which sessions
    * only sessions WITHOUT processed data (Data Processing -> Delete processed data first) - a session with
      processed data is skipped
    * only the first time: every cut video gets a mark next to it,
          video_EyesOpen_first_5s_removed.csv     what was cut: seconds, frames before / after, fps, sizes, when
      and a folder with a mark is skipped from then on - a video is never cut twice. The note of the stand-alone
      script cut_eyes_open_video.py (video_EyesOpen_first_5s_removed.json) and of the earlier trim script
      (trim_first_5s.json with a "video" part) count as a mark too.

How (the same cut as cut_eyes_open_video.py)
    ffmpeg (imageio-ffmpeg) writes the video without its first round(5 s x fps) frames into _cutting_tmp.mp4 next to
    it: H.264 at CRF 19 (about the old size minus the 5 s, looks the same), a lossless video stays lossless. The new
    file is checked - frame count, frame rate and every frame against the old one from the cut on - before it
    replaces the video. The mark is written first and removed again when the video can't be replaced, so a crash can
    never leave a cut video without its mark. When anything fails or is cancelled the video stays as it was.

survey(base) -> [Plan] what would happen to every Postural / Spot Marching session (cheap, run on a worker);
cut_many(plans, progress, cancel, claim, release) cuts the eligible ones one after the other (blocking);
summary_lines(summary) / plan_counts(plans) give the short stats the app shows.
"""

import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction

from core import parallel
from core import processing as PR
from core import sessions as S

CUT_SECONDS = 5.0
QUALITY_CRF = 19            # H.264 quality: 19 = the old size minus the 5 s and looks the same; lower = bigger
MARK = "video_EyesOpen_first_5s_removed.csv"
SCRIPT_NOTE = "video_EyesOpen_first_5s_removed.json"      # cut_eyes_open_video.py
TRIM_NOTE = "trim_first_5s.json"                          # the earlier trim script (its "video" part)
MARKS = (MARK, SCRIPT_NOTE, TRIM_NOTE)
TEMP = "_cutting_tmp.mp4"                                 # no "open" in the name: never taken for the video itself
KINDS = ("postural", "spot_marching")
KIND_TEXT = {"postural": "Postural", "spot_marching": "Spot Marching · Postural test"}
MARK_COLUMNS = ("Video", "Removed_Seconds", "Removed_Frames", "Frames_Before", "Frames_After", "FPS",
                "Seconds_Before", "Seconds_After", "Size_Before_Bytes", "Size_After_Bytes", "Quality", "Cut_On",
                "Cut_By")
CUT_BY = "Plantar Analysis v38.10 (Settings > Data Processing > Delete 1st 5 seconds)"
LOSSLESS_PIXELS = ("gbrp", "bgr24", "rgb24", "bgr0", "rgb0")
MAX_MEAN_DIFF = 3.0         # of 255: the check after a lossy cut (the cut at CRF 19 differs by less than 1)
CHECK_SHARE = 0.35          # share of one video's progress for the check after the encoding
FFMPEG_MISSING = ("ffmpeg is missing. Install it once with:  python -m pip install imageio-ffmpeg  "
                  "(or run create_desktop_shortcut.py again, which installs requirements.txt).")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

Cancelled = parallel.Cancelled

# Plan.state
TODO, ALREADY, PROCESSED, NO_VIDEO, PROBLEM = "todo", "already", "processed", "no_video", "problem"
STATE_TEXT = {TODO: "to be cut", ALREADY: "already cut", PROCESSED: "with processed data",
              NO_VIDEO: "without an eyes-open video", PROBLEM: "can't be cut"}


# ============================================================
# FILES
# ============================================================

def ffmpeg_exe():
    """Path of ffmpeg (imageio-ffmpeg's, else one on PATH) or None."""
    try:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and os.path.isfile(path):
            return path
    except Exception:
        pass
    return shutil.which("ffmpeg")


def postural_folder(path, kind):
    """The folder of a session's Postural test: the session itself, or <Spot Marching session>/Postural (None if
    that Spot Marching session has no Postural test)."""
    if kind == "postural":
        return path
    if kind == "spot_marching":
        return S.spot_postural_path(path)
    return None


def eyes_open_videos(folder):
    """Names of the eyes-open video(s) in `folder`: video_EyesOpen*.mp4, else an .mp4 with "open" (not "closed") in
    its name - the rule the app uses to find it (core.sessions.find_postural_videos)."""
    try:
        names = sorted(n for n in os.listdir(folder)
                       if n.lower().endswith(".mp4") and n != TEMP and os.path.isfile(os.path.join(folder, n)))
    except OSError:
        return []
    strict = [n for n in names if n.lower().startswith("video_eyesopen")]
    return strict or [n for n in names if "open" in n.lower() and "closed" not in n.lower()]


def _json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_mark(folder):
    """The mark of an earlier cut in `folder` as a dict (+ "mark": its file name), or None.

    This app's CSV, the note of cut_eyes_open_video.py, or trim_first_5s.json when it has a "video" part. A mark
    that can't be read still counts (better skipped than cut twice)."""
    if not folder:
        return None
    path = os.path.join(folder, MARK)
    if os.path.isfile(path):
        rows = []
        try:
            with open(path, "r", newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
        except (OSError, ValueError, csv.Error):
            pass
        return dict(rows[-1] if rows else {}, mark=MARK)
    path = os.path.join(folder, SCRIPT_NOTE)
    if os.path.isfile(path):
        data = _json(path)
        return dict(data if isinstance(data, dict) else {}, mark=SCRIPT_NOTE)
    data = _json(os.path.join(folder, TRIM_NOTE))
    if isinstance(data, dict) and isinstance(data.get("video"), dict):
        return dict(data["video"], mark=TRIM_NOTE)
    return None


def write_mark(folder, values):
    """video_EyesOpen_first_5s_removed.csv in `folder`: a header and one row (MARK_COLUMNS). Atomic."""
    path = os.path.join(folder, MARK)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(MARK_COLUMNS)
        w.writerow([values.get(c, "") for c in MARK_COLUMNS])
    _replace(tmp, path)
    return path


def _replace(src, dst, tries=20):
    """os.replace, retried for a few seconds on Windows when the file is held open for a moment (virus scanner)."""
    for attempt in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.25)


def _remove(path, tries=12):
    for attempt in range(tries):
        try:
            if os.path.exists(path):
                os.remove(path)
            return
        except PermissionError:          # Windows: ffmpeg was just killed and still holds it
            time.sleep(0.25)
        except OSError:
            return


def video_info(path):
    """(frames, frames per second) of a video ((0, 0.0) if it can't be read)."""
    import cv2
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return 0, 0.0
        return int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)), float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()


def video_format(path, ffmpeg):
    """(codec, pixel format) as ffmpeg reports them, e.g. ("mpeg4", "yuv420p"), ("h264", "gbrp")."""
    import re
    try:
        text = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", path], stdin=subprocess.DEVNULL,
                              capture_output=True, creationflags=NO_WINDOW, timeout=60).stderr.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return "", ""
    m = re.search(r"Video: (\w+)[^,]*, (\w+)", text)
    return (m.group(1), m.group(2)) if m else ("", "")


def cut_frames(fps, seconds=CUT_SECONDS):
    """Frames of the first `seconds` (nearest whole frame)."""
    return int(seconds * fps + 0.5)


# ============================================================
# WHAT WOULD HAPPEN
# ============================================================

def session_label(ref):
    return f"{ref.patient} · {KIND_TEXT.get(ref.kind, ref.kind)} · {ref.label}"


@dataclass
class Plan:
    """What "Delete 1st 5 seconds" does with one session."""
    ref: object
    folder: str = None          # the Postural test's folder
    video: str = None           # its eyes-open video
    state: str = TODO           # todo | already | processed | no_video | problem
    text: str = ""              # what happens / why not
    frames: int = 0
    fps: float = 0.0
    bytes: int = 0

    @property
    def eligible(self):
        return self.state == TODO

    @property
    def label(self):
        return session_label(self.ref)

    @property
    def seconds(self):
        return self.frames / self.fps if self.fps else 0.0


def plan_session(ref):
    """Plan of one Postural / Spot Marching session (a few file checks and opening its video)."""
    folder = postural_folder(ref.path, ref.kind)
    plan = Plan(ref, folder)
    if folder is None:
        plan.state, plan.text = NO_VIDEO, "No Postural test in this Spot Marching session"
        return plan
    mark = read_mark(folder)
    if mark is not None:
        when = str(mark.get("Cut_On") or mark.get("when") or "").strip()
        plan.state = ALREADY
        plan.text = f"Already cut{' on ' + when if when else ''} (mark: {mark['mark']}) – skipped"
        return plan
    names = eyes_open_videos(folder)
    if not names:
        plan.state, plan.text = NO_VIDEO, "No eyes-open video (video_EyesOpen_*.mp4)"
        return plan
    if len(names) > 1:
        plan.state, plan.text = PROBLEM, "More than one eyes-open video: " + ", ".join(names)
        return plan
    plan.video = os.path.join(folder, names[0])
    if PR.processed_entries(ref.path, ref.kind):
        plan.state = PROCESSED
        plan.text = "Has processed data – delete it first (Delete processed data), then cut"
        return plan
    frames, fps = video_info(plan.video)
    if frames < 2 or fps <= 0:
        plan.state, plan.text = PROBLEM, "The video can't be read"
        return plan
    plan.frames, plan.fps = frames, fps
    cut = cut_frames(fps)
    if cut >= frames:
        plan.state, plan.text = PROBLEM, f"The video is only {frames / fps:.1f} s long"
        return plan
    try:
        plan.bytes = os.path.getsize(plan.video)
    except OSError:
        plan.bytes = 0
    plan.text = f"{frames / fps:.1f} s → {(frames - cut) / fps:.1f} s"
    return plan


def survey(base_directory, progress=None, cancel=None):
    """[Plan] of every Postural and Spot Marching session of the data folder. Walks the folder - run it on a worker."""
    refs = [r for r in PR.iter_sessions(base_directory) if r.kind in KINDS]
    out = []
    for i, ref in enumerate(refs, 1):
        if cancel is not None and cancel.is_set():
            break
        try:
            plan = plan_session(ref)
        except Exception as exc:                  # one odd folder doesn't stop the others
            plan = Plan(ref, state=PROBLEM, text=str(exc) or type(exc).__name__)
        out.append(plan)
        if progress is not None:
            try:
                progress(i, len(refs))
            except Exception:
                pass
    return out


def plan_counts(plans):
    """{state: sessions} + "postural" / "spot_marching": eligible sessions of each kind, "seconds": their length."""
    out = {s: 0 for s in STATE_TEXT}
    out.update(postural=0, spot_marching=0, seconds=0.0, bytes=0)
    for p in plans:
        out[p.state] = out.get(p.state, 0) + 1
        if p.eligible:
            out[p.ref.kind] = out.get(p.ref.kind, 0) + 1
            out["seconds"] += p.seconds
            out["bytes"] += p.bytes
    return out


def skipped_text(counts):
    """"3 already cut · 2 with processed data · …" ("" when nothing is skipped)."""
    return " · ".join(f"{counts[s]} {STATE_TEXT[s]}" for s in (ALREADY, PROCESSED, NO_VIDEO, PROBLEM) if counts.get(s))


def plan_details(plans):
    """Every session and what happens to it (for "Show Details…"), grouped: to be cut first."""
    lines = []
    for state in (TODO, ALREADY, PROCESSED, PROBLEM, NO_VIDEO):
        mine = [p for p in plans if p.state == state]
        if not mine:
            continue
        if lines:
            lines.append("")
        lines.append(f"{STATE_TEXT[state].capitalize()} ({len(mine)}):")
        lines += [f"  {p.label}: {p.text}" for p in mine]
    return "\n".join(lines)


# ============================================================
# CUT
# ============================================================

def _encode(video, tmp, ffmpeg, skip, frames, fps, lossless, part, cancel):
    """`video` without its first `skip` frames -> `tmp`. part(0..1) follows ffmpeg's frame count."""
    rate = Fraction(fps).limit_denominator(100000)
    r = f"{rate.numerator}/{rate.denominator}"
    quality = (["-c:v", "libx264rgb", "-qp", "0", "-preset", "medium", "-pix_fmt", "bgr24"] if lossless else
               ["-c:v", "libx264", "-crf", str(QUALITY_CRF), "-preset", "slow", "-pix_fmt", "yuv420p"])
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", video, "-map", "0:v:0", "-an",
               "-vf", f"select=gte(n\\,{skip}),setpts=N/({r})/TB", "-r", r, *quality,
               "-g", str(int(min(60, max(10, round(2 * fps))))), "-progress", "pipe:1", "-nostats", tmp]
    want = max(1, frames - skip)
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err,
                                creationflags=NO_WINDOW)
        try:
            for raw in proc.stdout:               # "frame=123" about twice a second
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                line = raw.strip()
                if line.startswith(b"frame="):
                    try:
                        part(int(line[6:]) / want)
                    except ValueError:
                        pass
            code = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        finally:
            proc.stdout.close()
        if code != 0 or not os.path.isfile(tmp):
            err.seek(0)
            lines = err.read().decode("utf-8", "replace").strip().splitlines()
            raise RuntimeError("ffmpeg: " + (lines[-1] if lines else f"exit code {code}"))


def _check(video, tmp, skip, frames, fps, lossless, part, cancel):
    """The new video has frames - skip frames at the same rate, and they are the old frames from `skip` on (exactly,
    for a lossless video). Returns its frame count."""
    import cv2
    import numpy as np
    new_frames, new_fps = video_info(tmp)
    if new_frames != frames - skip or abs(new_fps - fps) > 1e-3 * fps:
        raise RuntimeError(f"check failed: {new_frames} frames at {new_fps:.3f}/s, "
                           f"expected {frames - skip} at {fps:.3f}/s – the video was not changed")
    old, new = cv2.VideoCapture(video), cv2.VideoCapture(tmp)
    worst = 0.0
    try:
        for _ in range(skip):
            old.grab()
        for i in range(new_frames):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            ok_a, a = old.read()
            ok_b, b = new.read()
            if not (ok_a and ok_b) or a.shape != b.shape:
                raise RuntimeError(f"check failed: frame {i + 1} can't be compared – the video was not changed")
            worst = max(worst, float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)))))
            if i % 8 == 0:
                part(i / new_frames)
    finally:
        old.release()
        new.release()
    if worst > (0.0 if lossless else MAX_MEAN_DIFF):
        raise RuntimeError(f"check failed: the new frames differ from the old ones ({worst:.2f} of 255) – "
                           f"the video was not changed")
    part(1.0)
    return new_frames


def cut_video(video, ffmpeg=None, progress=None, cancel=None, seconds=CUT_SECONDS):
    """Remove the first `seconds` of `video` in place and write the mark next to it. Returns the mark's values.

    progress(0..1) follows the encoding and the check; cancel (threading.Event) stops it (Cancelled) and leaves the
    video unchanged. Refused (RuntimeError) when the folder already has a mark."""
    ffmpeg = ffmpeg or ffmpeg_exe()
    if not ffmpeg:
        raise RuntimeError(FFMPEG_MISSING)
    video = os.path.abspath(video)
    folder = os.path.dirname(video)
    mark = read_mark(folder)
    if mark is not None:
        raise RuntimeError(f"already cut (mark: {mark['mark']}) – a video is never cut twice")
    frames, fps = video_info(video)
    if frames < 2 or fps <= 0:
        raise RuntimeError("the video can't be read")
    cut = cut_frames(fps, seconds)
    if cut >= frames:
        raise RuntimeError(f"the video is only {frames / fps:.1f} s long")
    size = os.path.getsize(video)
    lossless = video_format(video, ffmpeg)[1] in LOSSLESS_PIXELS
    tmp = os.path.join(folder, TEMP)

    def part(x):
        if progress is not None:
            try:
                progress(min(1.0, max(0.0, float(x))))
            except Exception:
                pass

    try:
        _encode(video, tmp, ffmpeg, cut, frames, fps, lossless, lambda x: part(x * (1.0 - CHECK_SHARE)), cancel)
        new_frames = _check(video, tmp, cut, frames, fps, lossless,
                            lambda x: part(1.0 - CHECK_SHARE + x * CHECK_SHARE), cancel)
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        values = {"Video": os.path.basename(video), "Removed_Seconds": round(cut / fps, 3), "Removed_Frames": cut,
                  "Frames_Before": frames, "Frames_After": new_frames, "FPS": round(fps, 6),
                  "Seconds_Before": round(frames / fps, 3), "Seconds_After": round(new_frames / fps, 3),
                  "Size_Before_Bytes": size, "Size_After_Bytes": os.path.getsize(tmp),
                  "Quality": "lossless" if lossless else f"H.264 crf {QUALITY_CRF}",
                  "Cut_On": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Cut_By": CUT_BY}
        # the mark first: a crash right after it leaves an uncut video that is skipped - never a cut one without mark
        write_mark(folder, values)
        try:
            _replace(tmp, video)
        except OSError as exc:
            _remove(os.path.join(folder, MARK))
            if isinstance(exc, PermissionError):
                raise RuntimeError("the video is open in another program (a video player?) – close it and run "
                                   "Delete 1st 5 seconds again") from exc
            raise
    finally:
        _remove(tmp)
    part(1.0)
    return values


def cut_many(plans, progress=None, cancel=None, claim=None, release=None, ffmpeg=None):
    """Cut the eyes-open video of every eligible plan, one after the other. Blocking - run it on a worker.

    progress(handled, total, part, label)   handled = videos finished of `total`, part = 0..1 of the one being cut
    cancel          threading.Event - the video being cut is left unchanged, the rest are not started
    claim(plan)     -> "" or why that session can't be cut right now (the app: being processed / recorded);
                    release(plan) is called after every claimed one
    Every session is looked at again right before its cut (a mark or processed data may have appeared since the
    survey). Returns the summary: {"total", "cut": [(label, mark values)], "skipped": [(label, why)],
    "failed": [(label, why)], "cancelled", "found" (plan_counts of the survey), "seconds_removed", "bytes_before",
    "bytes_after", "elapsed"}."""
    ffmpeg = ffmpeg or ffmpeg_exe()
    todo = [p for p in plans if p.eligible]
    summary = {"total": len(todo), "cut": [], "skipped": [], "failed": [], "cancelled": 0,
               "found": plan_counts(plans), "seconds_removed": 0.0, "bytes_before": 0, "bytes_after": 0,
               "elapsed": 0.0}
    t0 = time.monotonic()

    def report(handled, part, label):
        if progress is not None:
            try:
                progress(handled, len(todo), part, label)
            except Exception:
                pass

    for i, plan in enumerate(todo):
        label = plan.label
        if cancel is not None and cancel.is_set():
            summary["cancelled"] = len(todo) - i
            break
        report(i, 0.0, label)
        why = claim(plan) if claim is not None else ""
        if why:
            summary["skipped"].append((label, why))
            continue
        try:
            fresh = plan_session(plan.ref)
            if not fresh.eligible:
                summary["skipped"].append((label, fresh.text))
                continue
            if not ffmpeg:
                raise RuntimeError(FFMPEG_MISSING)
            values = cut_video(fresh.video, ffmpeg, progress=lambda x, i=i, label=label: report(i, x, label),
                               cancel=cancel)
            summary["cut"].append((label, values))
            summary["seconds_removed"] += float(values["Removed_Seconds"])
            summary["bytes_before"] += int(values["Size_Before_Bytes"])
            summary["bytes_after"] += int(values["Size_After_Bytes"])
        except Cancelled:
            summary["cancelled"] = len(todo) - i
            break
        except Exception as exc:
            summary["failed"].append((label, str(exc) or type(exc).__name__))
        finally:
            if release is not None:
                try:
                    release(plan)
                except Exception:
                    pass
    report(len(todo) - summary["cancelled"], 0.0, "")
    summary["elapsed"] = time.monotonic() - t0
    return summary


# ============================================================
# STATS
# ============================================================

def clock(seconds):
    seconds = int(max(0, round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


def progress_line(handled, total):
    """"Cutting the first 5 s – video 3 of 12"."""
    if total <= 0:
        return "No video to cut."
    if handled >= total:
        return f"Cutting the first 5 s – {total} of {total} videos done"
    return f"Cutting the first 5 s – video {handled + 1} of {total}"


def summary_lines(summary):
    """(headline, [detail lines]) of a finished run - the short stats Settings and the toast show."""
    cut = summary.get("cut") or []
    n = len(cut)
    if n:
        head = (f"{n} video{'s' if n != 1 else ''} cut · {summary['seconds_removed']:.0f} s removed · "
                f"{PR.human_size(summary['bytes_before'])} → {PR.human_size(summary['bytes_after'])} · "
                f"took {clock(summary.get('elapsed', 0))}")
    else:
        head = "No video was cut"
    lines = []
    skipped = skipped_text(summary.get("found") or {})
    if skipped:
        lines.append(f"Not cut (left as they are): {skipped}")
    for key, title in (("skipped", "skipped while running"), ("failed", "failed – left unchanged")):
        items = summary.get(key) or []
        if items:
            text = "; ".join(f"{label}: {why}" for label, why in items[:3])
            more = f"; +{len(items) - 3} more" if len(items) > 3 else ""
            lines.append(f"{len(items)} {title}: {text}{more}")
    if summary.get("cancelled"):
        lines.append(f"{summary['cancelled']} cancelled (not cut – press the button again to cut them)")
    return head, lines
