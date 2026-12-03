"""
pose/clips.py - the camera clips of a session, their pose analysis and where its results are kept.

    <session>/Camera/                         written by core/camera.py when a test is saved
        camera_meta.json
        front_EyesOpen.mp4                    the front camera   (1.2: one camera feeding both views is saved
        side_EyesOpen.mp4                     the side camera     as both files - identical copies)
        front_EyesOpen_frames.csv / side_EyesOpen_frames.csv
        front_Static.jpg / side_Static.jpg
        front_skeleton_EyesOpen.mp4           picture with skeleton | skeleton with the values (Export skeleton
        side_skeleton_EyesOpen.mp4            video, or by itself after the analysis - Settings -> Cameras & Pose)
        pose/                                 written here, can always be made again from the clip
            front_EyesOpen_keypoints.npz      25 joints x (x, y, confidence) for every frame
            front_EyesOpen_angles.csv         every parameter of every frame, raw and smoothed (pose/analysis.py)
            front_EyesOpen_summary.csv        every summary value of the clip (sway, steps, gait, quality, ...)
            front_EyesOpen_gait.xlsx          the same + quality and keypoint sheets
            front_EyesOpen_pose.json          how it was analysed, how long it took, the headline figures
            pose_summary.csv                  all clips of the folder + the eyes closed / eyes open sway ratio

    Sessions recorded before 1.2 with one camera keep their front_side_<name>.mp4 (view "both": every
    parameter); its skeleton video is front_side_skeleton_<name>.mp4.
    A Spot Marching session keeps the clips of its Postural part in <session>/Postural/Camera/.

A video or picture from anywhere else (Pose Analysis > Open file) gets a "Pose" folder next to it.

Twins
    front_X and side_X of one camera are the same pictures: OpenPose runs once (on the first one analysed), the
    other reuses its keypoints and only works out its own view's parameters.

Takes
    One recorded phase of a test (Marching, EyesOpen, Static ...) = its front and side clip: Take.

Speed
    SPEEDS sets how the clip is analysed. All three follow the person with a box (pose/tracker.py); they
    differ in how large the person is for the network and how many frames per second are analysed. Frames in
    between are filled by interpolation of the joint positions (pose/analysis.py, gaps up to 0.25 s).
"""
#adding dummy line
"""
adding more dummy values












adding """




import csv
import json
import os
import threading
import time

import numpy as np

from . import analysis, media
from .engine import MODELS
from .tracker import PoseTracker
"""
adding



"""
POSE_FOLDER = "pose"
CACHE_VERSION = 4          # the keypoints: an analysis with this version is valid (1.2 did not change them)
EXPORT_VERSION = 2         # the tables: older ones are written again from the saved keypoints when opened
VIEW_PREFIX = {"front": "front", "side": "side", "both": "front_side"}

SPEEDS = {
    #            box height / whole-picture height the network gets, frames analysed per second (0 = all)
    "fast":     {"label": "Fast", "box_height": 224, "full_height": 256, "rate": 10.0},
    "balanced": {"label": "Balanced", "box_height": 288, "full_height": 368, "rate": 15.0},
    "accurate": {"label": "Most accurate", "box_height": 368, "full_height": 368, "rate": 0.0},
}
DEFAULT_SPEED = "balanced"
STALE_S = 0.25            # a video frame whose camera picture is older / newer than this has no picture of its own

VIEW_TEXT = {"front": "Front camera", "side": "Side camera", "both": "Front + side camera"}
TRUST = {
    "front": "Front view: sideways values (ankle turn, tilts, sideways lean and sway) are measured here.",
    "side": "Side view: forward / backward values (ankle up / down, thigh, forward lean, head, plumb line, "
            "walking) are measured here.",
    "both": "One camera stands in for both views: sideways values are right when it looks from the front, "
            "forward / backward ones when it looks from the side.",
}
KIND_TITLES = {"static": "Static", "postural": "Postural", "spot_marching": "Spot Marching", "dynamic": "Dynamic"}


def speed_options(name):
    return SPEEDS.get(str(name or "").lower(), SPEEDS[DEFAULT_SPEED])


def step_for(fps, rate):
    """Analyse every step-th frame so that about `rate` frames per second go through the network."""
    if not rate or rate <= 0 or not fps or fps <= rate:
        return 1
    return max(1, int(round(float(fps) / float(rate))))


# =====================================================================================================
# Clips
# =====================================================================================================
class Clip:
    """One camera recording (a video clip or a still picture) that can be analysed."""

    def __init__(self, path, kind, name="", label="", views=("front", "side"), session=None, part="",
                 fps=None, frames=None, frames_file=None, source="", test="", same_as=""):
        self.path = os.path.abspath(path)
        self.kind = kind                        # "video" | "image"
        self.name = name or os.path.splitext(os.path.basename(path))[0]
        self.label = label or self.name
        self.views = tuple(views) if views else ()
        self.session = os.path.abspath(session) if session else None     # the session folder it belongs to
        self.part = part                        # "" or "Postural" (the Postural part of a Spot Marching session)
        self.fps = fps
        self.frames = frames
        self.frames_file = frames_file
        self.source = source
        self.test = test
        self.same_as = same_as or ""            # 1.2: file name of the other view's copy of the same camera
        self.rot = 0
        self._height = None

    @property
    def key(self):
        return os.path.normcase(os.path.normpath(self.path))

    @property
    def view(self):
        v = set(self.views)
        if v == {"front"}:
            return "front"
        if v == {"side"}:
            return "side"
        return "both"

    @property
    def view_text(self):
        return VIEW_TEXT[self.view] if self.session else "Camera"

    @property
    def title(self):
        part = (self.part + " - ") if self.part else ""
        return "%s%s  -  %s" % (part, self.label, self.view_text) if self.session else os.path.basename(self.path)

    @property
    def stem(self):
        return os.path.splitext(os.path.basename(self.path))[0]

    @property
    def out_dir(self):
        folder = os.path.dirname(self.path)
        return os.path.join(folder, POSE_FOLDER if self.session else "Pose")

    @property
    def exists(self):
        return os.path.isfile(self.path)

    @property
    def height_cm(self):
        """The patient's height from the session details (None when unknown or not a session clip)."""
        if self._height is None:
            self._height = False
            if self.session:
                try:
                    from core import sessions as S
                    value = (S.read_session_info(self.session) or {}).get("height_cm")
                    self._height = float(value) if value else False
                except Exception:
                    self._height = False
        return self._height or None

    @property
    def skeleton_name(self):
        if self.session and self.kind == "video":
            return "%s_skeleton_%s.mp4" % (VIEW_PREFIX[self.view], self.name)
        return self.stem + "_skeleton.mp4"

    def files(self):
        base = os.path.join(self.out_dir, self.stem)
        skeleton = os.path.join(os.path.dirname(self.path) if self.session else self.out_dir, self.skeleton_name)
        return {"keypoints": base + "_keypoints.npz", "angles": base + "_angles.csv", "xlsx": base + "_gait.xlsx",
                "summary": base + "_summary.csv", "json": base + "_pose.json", "skeleton": skeleton,
                "skeleton_avi": os.path.splitext(skeleton)[0] + ".avi",
                "legacy_skeleton": base + "_skeleton.mp4", "legacy_skeleton_avi": base + "_skeleton.avi"}

    def skeleton_file(self):
        """The skeleton video that exists (.mp4, or the .avi fallback, or the 1.1 name), else None."""
        f = self.files()
        for key in ("skeleton", "skeleton_avi", "legacy_skeleton", "legacy_skeleton_avi"):
            if os.path.isfile(f[key]):
                return f[key]
        return None


def _clips_in(folder, session, part, test):
    """Clips listed in <folder>/camera_meta.json (folder = a Camera folder)."""
    path = os.path.join(folder, "camera_meta.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return []
    out = []
    test = meta.get("test") or test
    for fact in meta.get("clips", []):
        p = os.path.join(folder, fact.get("file") or "")
        if os.path.isfile(p):
            frames_file = os.path.join(folder, fact["frames_file"]) if fact.get("frames_file") else None
            out.append(Clip(p, "video", fact.get("name", ""), fact.get("label", ""), fact.get("views") or (),
                            session, part, fact.get("fps"), fact.get("frames"), frames_file,
                            fact.get("source", ""), test, fact.get("same_as", "")))
    for fact in meta.get("stills", []):
        p = os.path.join(folder, fact.get("file") or "")
        if os.path.isfile(p):
            out.append(Clip(p, "image", fact.get("name", ""), fact.get("label", ""), fact.get("views") or (),
                            session, part, None, 1, None, fact.get("source", ""), test, fact.get("same_as", "")))
    return out


def folder_clips(clip):
    """Every clip of the Camera folder `clip` is in (same session part)."""
    if not clip.session:
        return [clip]
    return _clips_in(os.path.dirname(clip.path), clip.session, clip.part, clip.test)


def twin_of(clip):
    """The other view's copy of the same camera recording (front_X <-> side_X), or None."""
    if not clip.same_as or not clip.session:
        return None
    for other in folder_clips(clip):
        if os.path.basename(other.path) == clip.same_as and other.key != clip.key:
            return other
    return None


class Take:
    """One recorded phase of a test (Marching, EyesOpen, Static ...): its front and side clip.
    A clip of view "both" (one camera, before 1.2) or a file opened from elsewhere is a take on its own."""

    def __init__(self, clips):
        order = {"front": 0, "both": 1, "side": 2}
        self.clips = sorted(clips, key=lambda c: order.get(c.view, 1))
        self.front = next((c for c in self.clips if c.view in ("front", "both")), None)
        self.side = next((c for c in self.clips if c.view in ("side", "both")), None)

    @property
    def first(self):
        return self.clips[0]

    @property
    def key(self):
        return self.first.key

    @property
    def keys(self):
        return [c.key for c in self.clips]

    @property
    def kind(self):
        return self.first.kind

    @property
    def session(self):
        return self.first.session

    @property
    def name(self):
        return self.first.name

    @property
    def label(self):
        return self.first.label

    @property
    def part(self):
        return self.first.part

    @property
    def test(self):
        return self.first.test

    @property
    def view_text(self):
        views = {c.view for c in self.clips}
        if views == {"front", "side"}:
            return "Front + side camera"
        return self.first.view_text

    def panels(self):
        """[(view, clip)] to show side by side: ("front", f), ("side", s) - or one ("both"|view, clip)."""
        return [(c.view, c) for c in self.clips]

    def has(self, key):
        return key in self.keys

    @property
    def exists(self):
        return all(c.exists for c in self.clips)


def takes(clips):
    """Group clips into takes: same session part, same phase name, same kind (video / still)."""
    groups, order = {}, []
    for clip in clips:
        if clip.session:
            key = (os.path.normcase(clip.session), clip.part, clip.name, clip.kind)
        else:
            key = ("", clip.key)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(clip)
    return [Take(groups[k]) for k in order]


def session_clips(session_dir, test=""):
    """Every camera clip and still of a session, its Postural part (Spot Marching) included."""
    clips = _clips_in(os.path.join(session_dir, "Camera"), session_dir, "", test)
    nested = os.path.join(session_dir, "Postural", "Camera")
    if os.path.isdir(nested):
        clips += _clips_in(nested, session_dir, "Postural", test)
    return clips


def has_clips(session_dir):
    return (os.path.isfile(os.path.join(session_dir, "Camera", "camera_meta.json"))
            or os.path.isfile(os.path.join(session_dir, "Postural", "Camera", "camera_meta.json")))


def outside_clip(path):
    """A video or picture that is not part of a session (Pose Analysis > Open file). None when it is neither."""
    kind = media.media_kind(path)
    if kind is None:
        return None
    return Clip(path, kind, views=("front", "side"))


def frame_map(clip):
    """Camera-picture number of every video frame (from <clip>_frames.csv), -1 where the picture is not of
    that frame's time; None when the clip has no such file."""
    if not clip.frames_file or not os.path.isfile(clip.frames_file):
        return None
    numbers = []
    try:
        with open(clip.frames_file, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                number = int(float(row["Camera_Picture"]))
                gap = abs(float(row["Picture_Time_Sec"]) - float(row["Time_Sec"]))
                numbers.append(number if gap <= STALE_S else -1)
    except (OSError, ValueError, KeyError):
        return None
    return np.asarray(numbers, dtype=np.int64) if numbers else None


# =====================================================================================================
# Results
# =====================================================================================================
def _stamp(clip, model):
    return {"size": int(os.path.getsize(clip.path)), "rot": int(clip.rot), "model": model, "v": CACHE_VERSION}


def status(clip, model="BODY_25"):
    """'done' when a saved analysis of exactly this file exists, else 'none'."""
    files = clip.files()
    if not (os.path.isfile(files["keypoints"]) and os.path.isfile(files["json"])):
        return "none"
    try:
        with open(files["json"], "r", encoding="utf-8") as f:
            info = json.load(f)
        want = _stamp(clip, model)
        return "done" if all(info.get("stamp", {}).get(k) == v for k, v in want.items()) else "none"
    except (OSError, ValueError):
        return "none"


def read_info(clip):
    """The <clip>_pose.json of an analysed clip (how it was analysed, headline figures), or None."""
    try:
        with open(clip.files()["json"], "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _build(clip, kps, spec, fps, step, info=None):
    series = analysis.compute_series(kps, fps, spec, step=step, view=clip.view, height_cm=clip.height_cm)
    return {"clip": clip, "kps": kps, "series": series, "spec": spec, "fps": float(fps), "step": int(step),
            "quality": analysis.quality(kps, series, spec), "summary": analysis.summarise(series),
            "info": info or {}}


def _read_kps(clip, spec_n):
    try:
        with np.load(clip.files()["keypoints"], allow_pickle=False) as z:
            kps = z["kps"]
    except Exception:
        return None
    if kps.ndim != 3 or kps.shape[1] != spec_n:
        return None
    return kps


def load_result(clip, model="BODY_25", upgrade=True):
    """The saved analysis of a clip, ready to show: {'kps', 'series', 'quality', 'summary', 'info', ...} or None.
    upgrade: tables written by an older version are written again from the saved keypoints (result["upgraded"])."""
    if status(clip, model) != "done":
        return None
    info = read_info(clip) or {}
    spec = MODELS[info.get("model", model)]
    kps = _read_kps(clip, spec["n"])
    if kps is None:
        return None
    result = _build(clip, kps, spec, float(info.get("fps") or clip.fps or 30.0), int(info.get("step") or 1), info)
    result["upgraded"] = False
    if upgrade and int(info.get("export_version") or 1) < EXPORT_VERSION:
        try:
            _headline_info(result)
            save(result, export=True, keypoints=False)
            result["upgraded"] = True
        except OSError:
            pass
    return result


def headline(result):
    """One line: was a person found, how sure, how steady."""
    q, view = result["quality"], result["clip"].view
    text = "Person found in %.0f %% of the analysed frames, mean confidence %.2f" % (q["detection_pct"], q["mean_confidence"])
    noise = q["noise"]
    parts = []
    if view in ("side", "both"):
        knee = [noise[k] for k in ("right_knee", "left_knee") if noise.get(k, "") != ""]
        if knee:
            parts.append("knee jitter %.1f deg" % max(knee))
    if view in ("front", "both") and noise.get("trunk_lean_signed", "") != "":
        parts.append("trunk jitter %.1f deg" % noise["trunk_lean_signed"])
    return text + (", " + ", ".join(parts) if parts else "") + "."


def output_paths(clip):
    """Every file an analysis or export of this clip writes (for the Drive upload: not while being written)."""
    f = clip.files()
    return [f[k] for k in ("keypoints", "angles", "xlsx", "summary", "json", "skeleton", "skeleton_avi")] + \
        [os.path.join(clip.out_dir, analysis.FOLDER_SUMMARY)]


def delete_result(clip):
    """Remove the saved analysis of a clip (the clip itself is never touched). Returns the files removed."""
    removed = 0
    for path in clip.files().values():
        try:
            os.remove(path)
            removed += 1
        except OSError:
            pass
    update_folder_summary(clip)
    try:
        os.rmdir(clip.out_dir)                 # only when it is empty now
    except OSError:
        pass
    return removed


def update_folder_summary(clip):
    """Write <Camera>/pose/pose_summary.csv again: every analysed clip of the folder + eyes closed / open ratio."""
    try:
        items = []
        for c in folder_clips(clip):
            path = c.files()["summary"]
            if os.path.isfile(path) and status(c) == "done":
                items.append((c.name, c.view, os.path.basename(c.path), path))
        return analysis.write_folder_summary(clip.out_dir, items)
    except OSError:
        return None


def romberg_of(clip):
    """{(parameter): (closed, open, ratio)} for this clip's view when its folder has an analysed EyesOpen and
    EyesClosed clip of that view (Postural), else {}."""
    by = {}
    for c in folder_clips(clip):
        if c.name in ("EyesOpen", "EyesClosed") and c.view == clip.view:
            rows = analysis.read_summary(c.files()["summary"])
            if rows:
                by[(c.name, c.view)] = rows
    out = analysis.romberg(by).get(clip.view, [])
    return {param: (closed, opened, ratio) for param, closed, opened, ratio in out}


# =====================================================================================================
# Analysis
# =====================================================================================================
class Cancelled(Exception):
    pass


def _headline_info(result):
    """Headline figures of a result into its info (shown in the list, written to _pose.json)."""
    info, q = result["info"], result["quality"]
    info["analysed_frames"] = int(q["frames_analysed"])
    info["detection_pct"] = q["detection_pct"]
    info["mean_confidence"] = q["mean_confidence"]
    info["headline"] = headline(result)
    info["view"] = result["clip"].view
    stats = {}
    for row in result["summary"]:
        stats[row[0]] = {"min": row[1], "max": row[2], "range": row[3], "mean": row[4], "frames": row[5]}
    info["angles"] = stats
    info["stats"] = {section: {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                               for k, v in values.items()}
                     for section, values in (result["series"].get("stats") or {}).items()}
    ctx = result["series"].get("context") or {}
    info["height_cm"] = None if not np.isfinite(ctx.get("height_cm", np.nan)) else ctx["height_cm"]
    info["px_per_cm"] = None if not np.isfinite(ctx.get("px_per_cm", np.nan)) else round(ctx["px_per_cm"], 4)
    info["export_version"] = EXPORT_VERSION


def _reusable_twin(clip, model, speed):
    """The twin whose saved keypoints this clip can take (same camera, same file size, same model and speed)."""
    twin = twin_of(clip)
    if twin is None or twin.kind != clip.kind or status(twin, model) != "done":
        return None
    try:
        if os.path.getsize(twin.path) != os.path.getsize(clip.path):
            return None
    except OSError:
        return None
    info = read_info(twin) or {}
    if info.get("model", model) != model or str(info.get("speed", "")) != str(speed):
        return None
    return twin


def analyse(clip, engine, speed=DEFAULT_SPEED, cancel=None, pause=None, on_frame=None, export=True, reuse=True):
    """Run OpenPose over a clip (or one still picture), save the result next to it and return it.

    The other view's copy of the same camera (twin) that is analysed already with this speed gives its keypoints
    instead (reuse=True): only this view's parameters are worked out.
    on_frame(done_frames, total_frames, frame, keypoints, people)   after every analysed frame
    Raises Cancelled when cancel (a threading.Event) is set, IOError when the file cannot be read.
    """
    cancel = cancel or threading.Event()
    opts = speed_options(speed)
    spec = engine.spec
    twin = _reusable_twin(clip, engine.model, speed) if reuse else None
    if twin is not None:
        tinfo = read_info(twin) or {}
        kps = _read_kps(twin, spec["n"])
        if kps is not None:
            if cancel.is_set():
                raise Cancelled()
            info = dict(tinfo)
            info.update({"file": os.path.basename(clip.path), "stamp": _stamp(clip, engine.model),
                         "analysed": time.strftime("%Y-%m-%d %H:%M:%S"), "view": clip.view,
                         "keypoints_from": os.path.basename(twin.path)})
            result = _build(clip, kps, spec, float(tinfo.get("fps") or clip.fps or 30.0),
                            int(tinfo.get("step") or 1), info)
            _headline_info(result)
            if on_frame is not None:
                on_frame(len(kps), len(kps), None, None, int(tinfo.get("people_seen") or 0))
            save(result, export=export)
            return result
    t_start = time.perf_counter()
    tracker = PoseTracker(engine, use_box=True, box_height=opts["box_height"], full_height=opts["full_height"])
    people = 0
    if clip.kind == "image":
        frame = media.rotate(media.imread(clip.path), clip.rot)
        kp, people, _mode = tracker.infer(frame)
        kps = kp[None].astype(np.float32)
        fps, step, total = 1.0, 1, 1
        if on_frame is not None:
            on_frame(1, 1, frame, kp, people)
    else:
        fps, fps_ok, total = media.video_info(clip.path)
        if clip.fps:
            fps = float(clip.fps)
        step = step_for(fps, opts["rate"])
        tracker.refresh_frames = max(20, int(round(4.0 * fps / step)))      # whole picture every ~4 s of video
        seen = {"people": 0}

        def each(i, n, frame, kp, count):
            seen["people"] = max(seen["people"], int(count or 0))
            if on_frame is not None:
                on_frame(i + 1, n, frame, kp, count)

        kps = media.analyse_video(clip.path, engine, step=step, rot=clip.rot, cancel=cancel, on_frame=each,
                                  tracker=tracker, frame_map=frame_map(clip), pause=pause)
        if kps is None:
            raise Cancelled()
        people = seen["people"]
    seconds = time.perf_counter() - t_start
    track = tracker.summary()
    passes = max(track["passes"], 1)
    info = {
        "file": os.path.basename(clip.path), "stamp": _stamp(clip, engine.model), "model": engine.model,
        "backend": engine.backend, "speed": str(speed), "speed_label": opts["label"],
        "box_height": opts["box_height"], "full_height": opts["full_height"],
        "fps": float(fps), "step": int(step), "frames": int(len(kps)), "analysed_frames": int(track["box"] + 0),
        "network_passes": int(track["passes"]), "whole_picture_passes": int(track["full"]),
        "box_passes": int(track["box"]), "seconds": round(seconds, 2),
        "ms_per_pass": round(1000.0 * track["seconds"] / passes, 1),
        "megapixels": track["megapixels"], "people_seen": int(people),
        "video_seconds": round(len(kps) / float(fps), 2) if clip.kind == "video" else 0.0,
        "analysed": time.strftime("%Y-%m-%d %H:%M:%S"), "view": clip.view,
    }
    result = _build(clip, kps, spec, fps, step, info)
    _headline_info(result)
    save(result, export=export)
    return result


def save(result, export=True, keypoints=True):
    clip, info = result["clip"], result["info"]
    os.makedirs(clip.out_dir, exist_ok=True)
    files = clip.files()
    if keypoints:
        np.savez_compressed(files["keypoints"], kps=result["kps"])
    if export:
        meta = {"file": os.path.basename(clip.path), "model": result["spec"]["name"], "test": clip.test,
                "phase": clip.name}
        analysis.export_data(clip.out_dir, clip.stem, result["kps"], result["series"], result["spec"],
                             VIEW_TEXT[clip.view], clip.path, info=meta)
    tmp = files["json"] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    os.replace(tmp, files["json"])                 # written last: its presence says "this analysis is complete"
    if export:
        update_folder_summary(clip)


def shown_groups(settings_get=None):
    """The parameter groups Settings -> Cameras & Pose shows in Pose Analysis (and in skeleton videos)."""
    try:
        import app_settings
        get = settings_get or app_settings.get
    except Exception:
        get = settings_get or (lambda _k, d=None: d)
    return [key for key, _title, _views, default in analysis.GROUPS if bool(get("pose_show_" + key, default))]


def export_skeleton_video(result, cancel=None, on_progress=None, groups=None):
    """Write the skeleton video (picture with skeleton | skeleton alone with the values of the shown parameters):
    front_skeleton_<name>.mp4 / side_skeleton_<name>.mp4 next to the clip. Returns its path."""
    clip = result["clip"]
    if clip.kind != "video":
        raise IOError("A still picture has no video to export.")
    files = clip.files()
    out = files["skeleton"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    groups = shown_groups() if groups is None else groups
    series = result["series"]
    lines = lambda i: analysis.frame_lines(series, i, groups)
    # written in a temporary folder outside the session and moved in when complete: the session (and its Drive
    # copy) never holds half a video
    import shutil
    import tempfile
    work = tempfile.mkdtemp(prefix="ppa_skeleton_")
    try:
        written = media.export_video(clip.path, os.path.join(work, os.path.basename(out)), result["kps"], series,
                                     result["spec"], rot=clip.rot, fps=result["fps"], cancel=cancel,
                                     on_progress=on_progress, lines=lines)
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        final = out if written.endswith(".mp4") else files["skeleton_avi"]
        for old in (files["skeleton"], files["skeleton_avi"], files["legacy_skeleton"], files["legacy_skeleton_avi"]):
            if old != final:
                try:
                    os.remove(old)
                except OSError:
                    pass
        shutil.move(written, final)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return final


def frame_value(result, key, index):
    """Smoothed value of one parameter at one frame (NaN when missing)."""
    return analysis.frame_value(result["series"], key, index)
