"""OpenPose inference through OpenCV's DNN module, for BODY_25 (default) and COCO-18.

From Gait Pose Studio, unchanged in what it computes. Added for Plantar Pose Analysis: infer() can be given
a box (only that part of the picture goes through the network - pose/tracker.py) and a network height per
call, and the network runs on the CPU unless Settings name another backend (no minute-long test at the
first start).

The network gives, for every frame:
  one confidence map (heatmap) per joint, then one background map,
  then part affinity fields (PAFs): an x map and a y map for each limb.
This file turns those maps into one skeleton: an (n_joints, 3) array of x, y, confidence.
"""
import os
import time

import cv2
import numpy as np


def _spec(name, names, pairs, paf, helper_pairs, files, joints):
    off = len(names) + 1                                     # PAFs start after joints + background
    return {
        "name": name, "names": names, "n": len(names),
        "pairs": [[pairs[i], pairs[i + 1]] for i in range(0, len(pairs), 2)],
        "map_idx": [[off + paf[i], off + paf[i + 1]] for i in range(0, len(paf), 2)],
        "helper_pairs": set(helper_pairs),                   # shoulder-ear links: used for grouping, not drawn
        "channels": off + len(paf),
        "proto": files[0], "weights": files[1], "joints": joints,
    }


MODELS = {
    # 25 joints: the 18 of COCO plus MidHip and big toe, small toe, heel on each foot.
    "BODY_25": _spec(
        "BODY_25",
        ["Nose", "Neck", "RShoulder", "RElbow", "RWrist", "LShoulder", "LElbow", "LWrist",
         "MidHip", "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle", "REye", "LEye",
         "REar", "LEar", "LBigToe", "LSmallToe", "LHeel", "RBigToe", "RSmallToe", "RHeel"],
        [1, 8, 1, 2, 1, 5, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 10, 11, 8, 12, 12, 13, 13, 14,
         1, 0, 0, 15, 15, 17, 0, 16, 16, 18, 2, 17, 5, 18, 14, 19, 19, 20, 14, 21, 11, 22, 22, 23, 11, 24],
        [0, 1, 14, 15, 22, 23, 16, 17, 18, 19, 24, 25, 26, 27, 6, 7, 2, 3, 4, 5, 8, 9, 10, 11,
         12, 13, 30, 31, 32, 33, 36, 37, 34, 35, 38, 39, 20, 21, 28, 29, 40, 41, 42, 43, 44, 45,
         46, 47, 48, 49, 50, 51],
        [18, 19],
        ("pose_deploy.prototxt", "pose_iter_584000.caffemodel"),
        dict(neck=1, rsh=2, lsh=5, midhip=8, rhip=9, rknee=10, rank=11, lhip=12, lknee=13, lank=14,
             ltoe=19, lheel=21, rtoe=22, rheel=24,
             nose=0, reye=15, leye=16, rear=17, lear=18, lsmall=20, rsmall=23),
    ),
    # 18 joints, the model used in the report.
    "COCO": _spec(
        "COCO",
        ["Nose", "Neck", "RShoulder", "RElbow", "RWrist", "LShoulder", "LElbow", "LWrist",
         "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle", "REye", "LEye", "REar", "LEar"],
        [1, 2, 1, 5, 2, 3, 3, 4, 5, 6, 6, 7, 1, 8, 8, 9, 9, 10, 1, 11, 11, 12, 12, 13,
         1, 0, 0, 14, 14, 16, 0, 15, 15, 17, 2, 17, 5, 16],
        [12, 13, 20, 21, 14, 15, 16, 17, 22, 23, 24, 25, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
         28, 29, 30, 31, 34, 35, 32, 33, 36, 37, 18, 19, 26, 27],
        [17, 18],
        ("pose_deploy_linevec.prototxt", "pose_iter_440000.caffemodel"),
        dict(neck=1, rsh=2, lsh=5, midhip=None, rhip=8, rknee=9, rank=10, lhip=11, lknee=12, lank=13,
             ltoe=None, lheel=None, rtoe=None, rheel=None,
             nose=0, reye=14, leye=15, rear=16, lear=17, lsmall=None, rsmall=None),
    ),
}
DEFAULT_MODEL = "BODY_25"


def model_folder(models_root, model):
    return os.path.join(models_root, model.lower())


def opencl_device_name():
    try:
        return str(cv2.ocl.Device.getDefault().name()).strip()
    except Exception:
        return ""


def available_backends(allow_gpu=True):
    """Backends this OpenCV build can try, fastest hope first."""
    if not allow_gpu:
        return ["CPU"]
    names = []
    try:
        if cv2.cuda.getCudaEnabledDeviceCount() > 0:
            names.append("CUDA")
    except Exception:
        pass
    try:
        if cv2.ocl.haveOpenCL():
            names.append("OpenCL")
    except Exception:
        pass
    names.append("CPU")
    return names


class PoseEngine:
    """The OpenPose network, loaded once.

    backend   "CPU" (default), "OpenCL", "OpenCL_FP16", "CUDA", "CUDA_FP16", or "auto" (time them all now -
              slow, the old Gait Pose Studio behaviour). A backend that cannot be set up falls back to the CPU.
    """

    def __init__(self, models_root, model=DEFAULT_MODEL, in_height=368, backend="CPU",
                 log=None, net=None, allow_gpu=True):
        self.spec = MODELS[model]
        self.model = model
        self.allow_gpu = allow_gpu
        self.in_height = int(in_height)
        self.log = log or (lambda msg: None)
        self.timings = {}
        self.last_input = None        # (in_w, in_h) of the last forward pass
        self.forward_s = 0.0          # seconds the network itself took in the last infer()
        if net is not None:           # injected (used by the self-test)
            self.net, self.backend = net, "test"
            return
        folder = model_folder(models_root, model)
        self.proto = os.path.join(folder, self.spec["proto"])
        self.weights = os.path.join(folder, self.spec["weights"])
        if not (os.path.isfile(self.proto) and os.path.isfile(self.weights)):
            raise FileNotFoundError("OpenPose model files are missing in " + folder)
        if backend in (None, "auto"):
            backend = self._pick_backend()
        try:
            self.net = self._make_net(backend)
            if backend != "CPU":
                self._check(self.net)                      # a GPU backend can fail at the first run only
        except Exception as exc:
            if backend == "CPU":
                raise
            self.log("%s is not usable here (%s) - using the CPU." % (backend, str(exc).splitlines()[0][:80]))
            backend = "CPU"
            self.net = self._make_net(backend)
        self.backend = backend

    # ---------------------------------------------------------------- backends
    def _make_net(self, name):
        try:
            net = cv2.dnn.readNetFromCaffe(self.proto, self.weights)
        except Exception:
            # OpenCV cannot open paths with non-English characters on Windows: pass the bytes instead.
            proto = np.fromfile(self.proto, np.uint8)
            weights = np.fromfile(self.weights, np.uint8)
            net = cv2.dnn.readNetFromCaffe(proto, weights)
        if name in ("CUDA", "CUDA_FP16"):
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16 if name.endswith("FP16") else cv2.dnn.DNN_TARGET_CUDA)
        elif name in ("OpenCL", "OpenCL_FP16"):
            cv2.ocl.setUseOpenCL(True)
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL_FP16 if name.endswith("FP16")
                                    else cv2.dnn.DNN_TARGET_OPENCL)
        else:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return net

    def _check(self, net):
        blob = cv2.dnn.blobFromImage(np.zeros((64, 64, 3), np.uint8), 1.0 / 255, (64, 64), (0, 0, 0),
                                     swapRB=False, crop=False)
        net.setInput(blob)
        out = net.forward()
        if out.shape[1] != self.spec["channels"] or not np.isfinite(out).all():
            raise RuntimeError("unexpected network output")

    def _pick_backend(self):
        """Time every backend on a test picture, keep the fastest one whose
        output agrees with the CPU result."""
        rng = np.random.default_rng(0)
        img = cv2.GaussianBlur(rng.integers(0, 255, (368, 368, 3), dtype=np.uint8), (9, 9), 0)
        blob = cv2.dnn.blobFromImage(img, 1.0 / 255, (368, 368), (0, 0, 0), swapRB=False, crop=False)
        results = {}
        for name in reversed(available_backends(self.allow_gpu)):   # CPU first: it is the reference
            try:
                self.log("Testing %s ..." % name)
                net = self._make_net(name)
                net.setInput(blob)
                net.forward()                              # warm-up (GPU kernels compile here)
                t0 = time.perf_counter()
                net.setInput(blob)
                out = net.forward()
                dt = time.perf_counter() - t0
                results[name] = (dt, out)
            except Exception as exc:                       # backend not usable on this machine
                self.log("%s not usable (%s)" % (name, str(exc).splitlines()[0][:80]))
        if "CPU" not in results:
            raise RuntimeError("OpenCV could not run the OpenPose model on this machine.")
        ref = results["CPU"][1]
        if ref.shape[1] != self.spec["channels"]:
            raise RuntimeError("The model file gives %d maps but %s needs %d. Wrong file in the models folder?"
                               % (ref.shape[1], self.model, self.spec["channels"]))
        best, best_dt = "CPU", results["CPU"][0]
        for name, (dt, out) in results.items():
            self.timings[name] = dt
            ok = out.shape == ref.shape and np.isfinite(out).all() and float(np.abs(out - ref).max()) < 0.05
            if not ok:
                self.log("%s gave different numbers than the CPU, so it is not used" % name)
                continue
            if dt < best_dt * 0.9:                         # only switch for a real gain
                best, best_dt = name, dt
        self.log("Using %s (%.2f s per frame at standard detail)" % (best, best_dt))
        return best

    # --------------------------------------------------------------- inference
    @staticmethod
    def input_size(w, h, in_height):
        """(in_w, in_h) the network gets for a w x h picture: the height asked for, the width from the picture's
        shape, both multiples of 8 (the network works on 8 x 8 blocks)."""
        in_h = max(64, int(round(float(in_height) / 8.0)) * 8)
        in_w = int(round(in_h * w / float(h) / 8.0)) * 8
        return int(min(max(in_w, 64), in_h * 3)), in_h

    def infer(self, frame, conf_th=0.1, prev_center=None, box=None, in_height=None):
        """Return (keypoints (n,3) with NaN where a joint was not found, people_count).

        box        (x0, y0, x1, y1) in frame pixels: only this part of the picture is given to the network
                   (pose/tracker.py - a person takes up a small part of a wide picture, and the time the network
                   needs grows with the number of pixels). Keypoints come back in FRAME coordinates either way.
        in_height  height of the network input for this call (default: self.in_height).
        """
        fh, fw = frame.shape[:2]
        x0 = y0 = 0
        part = frame
        if box is not None:
            x0, y0 = int(max(0, min(fw - 2, round(box[0])))), int(max(0, min(fh - 2, round(box[1]))))
            x1, y1 = int(max(x0 + 2, min(fw, round(box[2])))), int(max(y0 + 2, min(fh, round(box[3]))))
            part = frame[y0:y1, x0:x1]
            if prev_center is not None:
                prev_center = (prev_center[0] - x0, prev_center[1] - y0)
        h, w = part.shape[:2]
        in_w, in_h = self.input_size(w, h, in_height or self.in_height)
        blob = cv2.dnn.blobFromImage(part, 1.0 / 255, (in_w, in_h), (0, 0, 0), swapRB=False, crop=False)
        t0 = time.perf_counter()
        self.net.setInput(blob)
        out = self.net.forward()
        self.forward_s = time.perf_counter() - t0
        self.last_input = (in_w, in_h)
        out = np.asarray(out, dtype=np.float32)[0]
        kp, people = parse_output(out, w, h, self.spec, conf_th=conf_th, prev_center=prev_center)
        if x0 or y0:
            kp[:, 0] += x0
            kp[:, 1] += y0
        return kp, people


# ------------------------------------------------------------------ parsing
_KERNEL = np.ones((7, 7), np.uint8)


def _find_peaks(hm, conf_th, max_peaks=8):
    """Local maxima of one upsampled heatmap as (x, y, score), strongest first."""
    sm = cv2.GaussianBlur(hm, (3, 3), 0)
    mask = (sm >= cv2.dilate(sm, _KERNEL)) & (sm > conf_th)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    order = np.argsort(-sm[ys, xs])[: max_peaks * 3]
    h, w = hm.shape
    peaks = []
    for k in order:
        x, y = int(xs[k]), int(ys[k])
        if any(abs(x - p[0]) < 6 and abs(y - p[1]) < 6 for p in peaks):
            continue
        x0, x1, y0, y1 = max(x - 2, 0), min(x + 3, w), max(y - 2, 0), min(y + 3, h)
        win = np.clip(sm[y0:y1, x0:x1], 0, None)
        tot = float(win.sum())
        if tot > 0:                                        # sub-pixel centre of the peak
            gy, gx = np.mgrid[y0:y1, x0:x1]
            fx, fy = float((win * gx).sum() / tot), float((win * gy).sum() / tot)
        else:
            fx, fy = float(x), float(y)
        peaks.append((fx, fy, float(sm[y, x])))
        if len(peaks) >= max_peaks:
            break
    return peaks


def parse_output(out, frame_w, frame_h, spec, conf_th=0.1, paf_th=0.1, ratio_th=0.7,
                 n_samples=10, prev_center=None):
    """Heatmaps + PAFs -> skeleton of the main person, in frame pixel coordinates."""
    n_parts, pairs, map_idx, helpers = spec["n"], spec["pairs"], spec["map_idx"], spec["helper_pairs"]
    if out.shape[0] != spec["channels"]:
        raise RuntimeError("The network gave %d maps but %s needs %d." % (out.shape[0], spec["name"], spec["channels"]))
    oh, ow = out.shape[1:]
    uw, uh = ow * 8, oh * 8                                # work at network input size
    sx, sy = frame_w / float(uw), frame_h / float(uh)

    # 1) joint candidates: peaks of each heatmap
    cands, flat = [], []                                   # flat: (x, y, score, part)
    for p in range(n_parts):
        hm = cv2.resize(out[p], (uw, uh), interpolation=cv2.INTER_CUBIC)
        ids = []
        for (x, y, s) in _find_peaks(hm, conf_th):
            ids.append(len(flat))
            flat.append((x, y, s, p))
        cands.append(ids)

    paf_cache = {}

    def paf(ch):
        if ch not in paf_cache:
            paf_cache[ch] = cv2.resize(out[ch], (uw, uh), interpolation=cv2.INTER_LINEAR)
        return paf_cache[ch]

    # 2) limb candidates: score every joint pair by how well the PAF points along it
    limb_pairs = []
    for k, (a, b) in enumerate(pairs):
        scored = []
        if cands[a] and cands[b]:
            px, py = paf(map_idx[k][0]), paf(map_idx[k][1])
            for i in cands[a]:
                ax, ay = flat[i][0], flat[i][1]
                for j in cands[b]:
                    bx, by = flat[j][0], flat[j][1]
                    dx, dy = bx - ax, by - ay
                    norm = float(np.hypot(dx, dy))
                    if norm < 1e-6:
                        continue
                    xs = np.clip(np.rint(np.linspace(ax, bx, n_samples)), 0, uw - 1).astype(int)
                    ys = np.clip(np.rint(np.linspace(ay, by, n_samples)), 0, uh - 1).astype(int)
                    dots = px[ys, xs] * (dx / norm) + py[ys, xs] * (dy / norm)
                    if float(np.mean(dots > paf_th)) > ratio_th:
                        scored.append((float(dots.mean()), i, j))
        scored.sort(reverse=True)
        used_a, used_b, chosen = set(), set(), []
        for s, i, j in scored:                             # best match first, each joint used once
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            chosen.append((i, j, s))
        limb_pairs.append(chosen)

    # 3) chain limbs that share a joint into people
    people = []                                            # each: list of candidate ids or -1
    for k, (a, b) in enumerate(pairs):
        for i, j, _s in limb_pairs[k]:
            own_a = next((p for p in people if p[a] == i), None)
            own_b = next((p for p in people if p[b] == j), None)
            if own_a is not None and own_b is not None:
                if own_a is not own_b and all(x < 0 or y < 0 for x, y in zip(own_a, own_b)):
                    for q in range(n_parts):               # two halves of one body: join them
                        if own_b[q] >= 0:
                            own_a[q] = own_b[q]
                    people.remove(own_b)
            elif own_a is not None:
                if own_a[b] == -1:
                    own_a[b] = j
            elif own_b is not None:
                if own_b[a] == -1:
                    own_b[a] = i
            elif k not in helpers:
                row = [-1] * n_parts
                row[a], row[b] = i, j
                people.append(row)

    def describe(row):
        pts = np.array([flat[c][:2] for c in row if c >= 0], dtype=np.float32)
        height = float(pts[:, 1].max() - pts[:, 1].min())
        return (height + 1.0) * np.sqrt(len(pts)), pts

    kp = np.full((n_parts, 3), np.nan, dtype=np.float32)
    if people:
        infos = [(row,) + describe(row) for row in people]   # (row, size, points)
        top = max(i[1] for i in infos)
        if prev_center is not None:                        # stay on the person tracked so far
            near = [i for i in infos if i[1] >= 0.5 * top]
            target = np.array(prev_center, dtype=np.float32) / [sx, sy]
            best = min(near, key=lambda i: float(np.hypot(*(i[2].mean(axis=0) - target))))[0]
        else:
            best = max(infos, key=lambda i: i[1])[0]
        # A hidden neck or hip leaves loose pieces (an arm, a leg, the head). Take back the
        # pieces that lie close to the chosen body and do not clash with joints it already has.
        rest = sorted((i for i in infos if i[0] is not best), key=lambda i: -i[1])
        grew = True
        while grew and rest:
            grew = False
            _size, pts = describe(best)
            reach = 0.8 * max(float(np.ptp(pts[:, 1])), float(np.ptp(pts[:, 0])), 16.0)
            for item in rest:
                row, rpts = item[0], item[2]
                gap = float(np.min(np.hypot(rpts[:, None, 0] - pts[None, :, 0], rpts[:, None, 1] - pts[None, :, 1])))
                if gap <= reach and all(x < 0 or y < 0 for x, y in zip(best, row)):
                    for q in range(n_parts):
                        if row[q] >= 0:
                            best[q] = row[q]
                    rest.remove(item)
                    grew = True
                    break
        n_people = 1 + sum(1 for i in rest if i[1] >= 0.5 * top)
        for p, c in enumerate(best):
            if c >= 0:
                kp[p] = (flat[c][0] * sx, flat[c][1] * sy, flat[c][2])
    else:
        # No limb could be linked (very partial view): fall back to the strongest peak per joint.
        for p in range(n_parts):
            if cands[p]:
                x, y, s, _ = flat[cands[p][0]]
                kp[p] = (x * sx, y * sy, s)
        n_people = 1 if np.isfinite(kp[:, 0]).any() else 0
    return kp, n_people
