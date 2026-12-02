"""Reading images and videos, drawing the skeleton, analysing and exporting videos."""
import json
import os

import cv2
import numpy as np


SHOWN_ANGLES = ("right_knee", "left_knee", "right_ankle_raw", "left_ankle_raw", "trunk_lean")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
VID_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".h264", ".264", ".mjpeg", ".wmv", ".webm")

def _palette(n):
    """n rainbow colours (BGR), like OpenPose's own drawing."""
    hsv = np.zeros((1, n, 3), np.uint8)
    hsv[0, :, 0] = (np.arange(n) * 170.0 / max(n - 1, 1)).astype(np.uint8)
    hsv[0, :, 1:] = 255
    return [tuple(int(v) for v in c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]]


_PALETTES = {}


def media_kind(path):
    ext = os.path.splitext(path)[1].lower()
    return "image" if ext in IMG_EXT else "video" if ext in VID_EXT else None


def rotate(frame, deg):
    if deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def imread(path):
    """cv2.imread that also works with non-English characters in Windows paths."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("Could not read image: " + path)
    return img


def imwrite(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if not ok:
        raise IOError("Could not write image: " + path)
    buf.tofile(path)


def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError("Could not open video: " + path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    fps_ok = bool(fps and np.isfinite(fps) and 1.0 <= fps <= 480.0)
    return (float(fps) if fps_ok else 30.0), fps_ok, max(count, 0)


# ------------------------------------------------------------------ drawing
def draw_skeleton(img, kp, spec, conf_th=0.1):
    """Draw the coloured stick figure on img (in place) from an (n_joints, 3) keypoint array."""
    if kp is None:
        return img
    n_parts = spec["n"]
    if n_parts not in _PALETTES:
        _PALETTES[n_parts] = _palette(n_parts)
    colors = _PALETTES[n_parts]
    h, w = img.shape[:2]
    t = max(2, int(round(min(h, w) / 140.0)))
    ok = np.isfinite(kp[:, 0]) & np.isfinite(kp[:, 1]) & ~(kp[:, 2] < conf_th)
    for k, (a, b) in enumerate(spec["pairs"]):
        if k in spec["helper_pairs"]:
            continue
        if ok[a] and ok[b]:
            pa = (int(round(kp[a, 0])), int(round(kp[a, 1])))
            pb = (int(round(kp[b, 0])), int(round(kp[b, 1])))
            cv2.line(img, pa, pb, colors[b], t, cv2.LINE_AA)
    for p in range(n_parts):
        if ok[p]:
            c = (int(round(kp[p, 0])), int(round(kp[p, 1])))
            cv2.circle(img, c, t + 1, colors[p], -1, cv2.LINE_AA)
    return img


_ASCII = {"·": "-", "°": " deg", "−": "-", "×": "x", "–": "-", "—": "-"}


def _ascii(text):
    """OpenCV's Hershey font has ASCII only: '·' would come out as '??'."""
    for a, b in _ASCII.items():
        text = text.replace(a, b)
    return text.encode("ascii", "replace").decode("ascii")


def _put_lines(img, lines, avoid=None):
    """Text lines at the top of img, on a dark backing; avoid = (x0, x1) of the skeleton: the text goes to the
    side of the picture where it covers less of it."""
    h, w = img.shape[:2]
    scale = max(0.45, h / 900.0)
    thick = 1 if scale < 0.9 else 2
    step = int(30 * scale + 4)
    lines = [_ascii(t) for t in lines]
    if not lines:
        return
    widths = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] for t in lines]
    block_w = max(widths) + 16
    block_h = int(28 * scale + 8) + step * (len(lines) - 1) + int(10 * scale) + 6
    x = 12
    if avoid is not None and block_w + 24 < w:
        x0, x1 = avoid
        left_cover = max(0.0, min(x1, block_w + 12) - max(x0, 0))
        right_start = w - block_w - 12
        right_cover = max(0.0, min(x1, w) - max(x0, right_start))
        if right_cover < left_cover:
            x = right_start + 4
    x_b0, x_b1 = max(0, x - 8), min(w, x - 8 + block_w)
    roi = img[0:min(h, block_h), x_b0:x_b1]
    if roi.size:
        roi[:] = (roi * 0.35).astype(img.dtype)                 # dark backing: readable over the skeleton
    y = int(28 * scale + 8)
    for text in lines:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
        y += step


def angle_lines(angles):
    def fmt(v):
        return "--" if v is None or not np.isfinite(v) else "%.1f" % v
    lines = ["Right knee: " + fmt(angles.get("right_knee")),
             "Left knee: " + fmt(angles.get("left_knee"))]
    for key, label in (("right_ankle_raw", "Right ankle: "), ("left_ankle_raw", "Left ankle: ")):
        v = angles.get(key)
        if v is not None and np.isfinite(v):
            lines.append(label + fmt(v))
    lines.append("Trunk lean: " + fmt(angles.get("trunk_lean")))
    return lines


def compose(frame, kp, spec, angles=None, target_h=None, split=True, conf_th=0.1, lines=None):
    """Picture shown in the app and written to the exported video:
    left = frame with skeleton, right = skeleton alone on black with the angle values (or the given text lines)."""
    h, w = frame.shape[:2]
    scale = 1.0
    if target_h and target_h != h:
        scale = target_h / float(h)
        nw, nh = max(2, int(round(w * scale))), max(2, int(target_h))
        frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    else:
        frame = frame.copy()
    kps = None
    if kp is not None:
        kps = np.array(kp, dtype=np.float32)
        kps[:, :2] *= scale
    left = draw_skeleton(frame, kps, spec, conf_th)
    text = lines if lines is not None else (angle_lines(angles) if angles else None)
    if not split:
        if text:
            _put_lines(left, text)
        return left
    right = np.zeros_like(left)
    draw_skeleton(right, kps, spec, conf_th)
    if text:
        avoid = None
        if kps is not None:
            xs = kps[:, 0][np.isfinite(kps[:, 0]) & ~(kps[:, 2] < conf_th)]
            if xs.size:
                avoid = (float(xs.min()) - 10.0, float(xs.max()) + 10.0)
        _put_lines(right, text, avoid)
    return np.hstack([left, right])


# ------------------------------------------------------------- video analysis
def analyse_video(path, engine, step=1, rot=0, conf_th=0.1, cancel=None, on_frame=None, tracker=None,
                  frame_map=None, pause=None):
    """Run OpenPose over the video. Returns (N, n_joints, 3) keypoints (NaN rows for skipped frames), or None
    when cancelled. on_frame(index, total, frame, keypoints, people) is called after each analysed frame.

    tracker    pose.tracker.PoseTracker: finds the person once, then gives the network only a box around them
               (several times faster, same result). None: every analysed frame goes through whole, at
               engine.in_height (the Gait Pose Studio behaviour).
    frame_map  source-frame number of every video frame (core/camera.py writes one row per frame: the
               recording has a steady frame rate, so a frame the camera delivered late is stored twice).
               A repeated picture is not analysed again - it gets the keypoints of its first copy.
               A negative number marks a frame with no camera picture of its own time (the camera stalled):
               it gets no keypoints at all rather than those of an old picture.
    pause      pause() -> True while the analysis has to wait (a test is being recorded); checked per frame.
    """
    import time as _time
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError("Could not open video: " + path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(step))
    kps, i, prev = [], 0, None
    blank = np.full((engine.spec["n"], 3), np.nan, dtype=np.float32)
    done_source = {}                                         # source frame -> its keypoints
    try:
        while True:
            if cancel is not None and cancel.is_set():
                return None
            while pause is not None and pause():
                if cancel is not None and cancel.is_set():
                    return None
                _time.sleep(0.2)
            source = None
            if frame_map is not None and i < len(frame_map):
                source = int(frame_map[i])
            if i % step or (source is not None and source < 0):
                if not cap.grab():                           # not analysed, or no camera picture belongs here
                    break
                kps.append(blank)
            elif source is not None and source in done_source:
                if not cap.grab():
                    break
                kps.append(done_source[source])              # the same picture again: no second pass
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = rotate(frame, rot)
                if tracker is not None:
                    kp, people, _mode = tracker.infer(frame)
                else:
                    kp, people = engine.infer(frame, conf_th=conf_th, prev_center=prev)
                    good = np.isfinite(kp[:, 0])
                    if good.any():
                        prev = (float(kp[good, 0].mean()), float(kp[good, 1].mean()))
                kps.append(kp)
                if source is not None:
                    done_source = {source: kp}               # only the latest one can come again
                if on_frame is not None:
                    on_frame(i, max(total, i + 1), frame, kp, people)
            i += 1
    finally:
        cap.release()
    if not kps:
        raise IOError("The video has no readable frames: " + path)
    return np.stack(kps).astype(np.float32)


def cache_path(out_dir, stem):
    return os.path.join(out_dir, stem + "_keypoints.npz")


def file_stamp(path):
    st = os.stat(path)
    return {"size": int(st.st_size), "mtime": int(st.st_mtime)}


def save_cache(out_dir, stem, kps, meta):
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(cache_path(out_dir, stem), kps=kps, meta=json.dumps(meta))


def load_cache(out_dir, stem, want):
    """Return (kps, meta) if a saved analysis matches this file, rotation and model, else None."""
    p = cache_path(out_dir, stem)
    if not os.path.isfile(p):
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            kps, meta = z["kps"], json.loads(str(z["meta"]))
    except Exception:
        return None
    if any(meta.get(k) != want.get(k) for k in ("size", "mtime", "rot", "model")):
        return None
    return kps, meta


def export_video(path, out_path, kps, series, spec, rot=0, fps=30.0, conf_th=0.1,
                 max_h=720, cancel=None, on_progress=None, lines=None):
    """Write the side-by-side skeleton video. Returns the path actually written.
    lines(i) -> the text lines of frame i (default: the knee / ankle / trunk angles of 1.1)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError("Could not open video: " + path)
    writer, n = None, len(kps)
    xy = series["xy"]
    try:
        for i in range(n):
            if cancel is not None and cancel.is_set():
                break
            ok, frame = cap.read()
            if not ok:
                break
            frame = rotate(frame, rot)
            h = frame.shape[0]
            th = min(h, max_h) // 2 * 2
            kp = np.concatenate([xy[i], np.ones((spec["n"], 1))], axis=1)
            if lines is not None:
                img = compose(frame, kp, spec, None, target_h=th, conf_th=conf_th, lines=lines(i))
            else:
                angles = {k: series[k + "_smooth"][i] for k in SHOWN_ANGLES if k + "_smooth" in series}
                img = compose(frame, kp, spec, angles, target_h=th, conf_th=conf_th)
            if img.shape[1] % 2:
                img = img[:, :-1]
            if writer is None:
                size = (img.shape[1], img.shape[0])
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened():                   # fall back to a codec that is always there
                    out_path = os.path.splitext(out_path)[0] + ".avi"
                    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
                if not writer.isOpened():
                    raise IOError("Could not create the output video.")
            writer.write(img)
            if on_progress is not None and i % 5 == 0:
                on_progress(i, n)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return out_path
