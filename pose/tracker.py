"""
pose/tracker.py - follow one person through a video, quickly and steadily.

The time the OpenPose network needs grows with the number of pixels it is given. In a camera picture the
person is a narrow strip, so most of those pixels are wall. PoseTracker therefore

    1. looks at the WHOLE picture once to find the person                       ("full" pass)
    2. from then on gives the network only a box around the person              ("box" pass, several times
       faster) - every skeleton it returns comes from a box pass, so all frames are measured the same way
    3. looks at the whole picture again every few seconds to check that the box still holds the right
       person, and at once when a box pass finds much less than the last whole-picture pass

The box stays where it is
    A box that followed every little movement would give the network a slightly different cut-out in every
    frame, and the skeleton would shake by a degree or two for that reason alone. So the box is kept as long
    as the person stays clear of its edges and it is not much larger than needed: a standing or marching
    person is measured through ONE fixed box for the whole clip. When it has to move it moves in whole
    network blocks (8 x 8 network pixels) at an unchanged scale, so the picture the network gets is sampled
    on the same grid as before.

If no head (or no foot) was found the box keeps the whole height above (below): the rest of the body may
simply not have been detected in that frame. Keypoints are always returned in frame pixels, so nothing
downstream knows about the box. Inside the box the person is at least as large for the network as in a
whole-picture pass at the same height setting (tests/test_pose.py compares both).
"""
import math
import time

import numpy as np

MARGIN_X = 0.18          # of the person's size, each side
MARGIN_TOP = 0.16        # above the highest joint (the top of the head is above the eyes / ears)
MARGIN_BOTTOM = 0.10     # below the lowest joint
SAFE = 0.5               # the box is kept while the person stays this share of the margins away from its edges
MIN_ASPECT = 0.40        # box width / height: a very narrow box leaves the network no surroundings
LEAD = 1.5               # extra room toward the side the person moves to = this x the movement per analysed frame
LEAD_NEW = 5.0           # ... and this x when a new box is placed, so that it lasts a few frames
WASTE = 1.7              # a box this many times larger than needed (WASTE_FRAMES in a row) is made smaller
WASTE_FRAMES = 8
MIN_JOINTS = 6
KEEP_SHARE = 0.6         # a box pass must find this share of the joints of the last full pass
REFRESH_FRAMES = 60      # analysed frames between two checks of the whole picture
BOX_REST = 30            # analysed frames without the box after it failed twice in a row
MIN_BLOCKS = 8           # network blocks per side at least (8 blocks = 64 network pixels)
MIN_BOX_HEIGHT = 160     # a very small person is enlarged up to this network height, never more
SCALE_BAND = (0.75, 1.3)  # the scale is kept while the box needs between these shares of the height asked for


def _joint_groups(spec):
    names = spec["names"]
    head = [i for i, n in enumerate(names) if n in ("Nose", "REye", "LEye", "REar", "LEar")]
    feet = [i for i, n in enumerate(names) if n in ("RAnkle", "LAnkle", "LBigToe", "LSmallToe", "LHeel",
                                                    "RBigToe", "RSmallToe", "RHeel")]
    return head, feet


class PoseTracker:
    def __init__(self, engine, use_box=True, box_height=288, full_height=368, refresh_frames=REFRESH_FRAMES,
                 conf_th=0.1):
        self.engine = engine
        self.use_box = bool(use_box)
        self.box_height = int(box_height)
        self.full_height = int(full_height)
        self.refresh_frames = int(refresh_frames)
        self.conf_th = conf_th
        self.head, self.feet = _joint_groups(engine.spec)
        self.reset()

    def reset(self):
        self.region = None           # the box given to the network: (x0, y0, x1, y1), whole frame pixels
        self.cell = None             # picture pixels per network block of that box
        self.center = None           # middle of the last skeleton (the person to stay on)
        self.shift = (0.0, 0.0)      # how far that middle moved between the last two analysed frames
        self.n_ref = 0               # joints found by the last full pass
        self.since_full = 0
        self.waste = 0
        self.box_fail = 0
        self.rest = 0                # analysed frames left without the box
        self.people = 0
        self.empty_run = 0
        self.last_mode = ""
        self.last_box = None
        self.stats = {"full": 0, "box": 0, "retry": 0, "skipped": 0, "placed": 0, "seconds": 0.0,
                      "forward_s": 0.0, "pixels": 0}

    # ------------------------------------------------------------------ one frame
    def infer(self, frame):
        """(keypoints (n, 3) in frame pixels, people in view, "box" | "full" | "skip")."""
        t0 = time.perf_counter()
        try:
            kp, mode, box = self._infer(frame)
        finally:
            self.stats["seconds"] += time.perf_counter() - t0
        self.last_mode, self.last_box = mode, box
        return kp, self.people, mode

    def _infer(self, frame):
        shape = frame.shape
        if not self.use_box or self.rest > 0:
            self.rest = max(0, self.rest - 1)
            kp = self._full(frame)
            self._follow(kp)
            if self.use_box and self.rest == 0:
                self._place(kp, shape, fresh=True)           # try the box again from the next frame on
            return kp, "full", None

        if self.region is None:
            if self.empty_run >= 5 and self.empty_run % 3:
                # nobody has been in the picture for a while: look only at every third analysed frame
                self.empty_run += 1
                self.stats["skipped"] += 1
                return np.full((self.engine.spec["n"], 3), np.nan, dtype=np.float32), "skip", None
            return self._find(frame, shape)

        if self.since_full >= self.refresh_frames:           # is the right person still in the box?
            kp_full = self._full(frame)
            if not self._same_person(kp_full):
                self.region = None
                return self._find(frame, shape, kp_full)

        kp = self._box(frame)
        if self._acceptable(kp):
            self.box_fail = 0
            self._follow(kp)
            self._adjust(kp, shape)
            return kp, "box", self.last_box
        # much poorer than the last whole picture (the person left the box?): look at the whole picture
        self.stats["retry"] += 1
        self.region = None
        return self._find(frame, shape)

    def _find(self, frame, shape, kp_full=None):
        """Whole-picture pass, then the first box pass around the person it found."""
        if kp_full is None:
            kp_full = self._full(frame)
        if not self._place(kp_full, shape, fresh=True):
            self.empty_run += 1
            self._follow(kp_full)
            return kp_full, "full", None
        kp = self._box(frame)
        if self._acceptable(kp):
            self.box_fail = 0
            self._follow(kp)
            self._adjust(kp, shape)
            return kp, "box", self.last_box
        self.box_fail += 1                                   # the box shows less than the whole picture did
        if self.box_fail >= 2:
            self.box_fail, self.rest = 0, BOX_REST
            self.region = None
        self._follow(kp_full)
        return kp_full, "full", None

    # ------------------------------------------------------------------ passes
    def _count(self):
        self.stats["forward_s"] += float(getattr(self.engine, "forward_s", 0.0) or 0.0)
        size = getattr(self.engine, "last_input", None)
        if size:
            self.stats["pixels"] += int(size[0]) * int(size[1])

    def _full(self, frame):
        kp, self.people = self.engine.infer(frame, conf_th=self.conf_th, prev_center=self.center,
                                            in_height=self.full_height)
        self._count()
        self.stats["full"] += 1
        self.n_ref = int(np.isfinite(kp[:, 0]).sum())
        self.since_full = 0
        return kp

    def _box(self, frame):
        y0, y1 = self.region[1], self.region[3]
        in_h = max(64, int(round((y1 - y0) / float(self.cell))) * 8)
        kp, _people = self.engine.infer(frame, conf_th=self.conf_th, prev_center=self.center, box=self.region,
                                        in_height=in_h)
        self._count()
        self.stats["box"] += 1
        self.since_full += 1
        self.last_box = self.region
        return kp

    def _acceptable(self, kp):
        found = int(np.isfinite(kp[:, 0]).sum())
        return found >= max(MIN_JOINTS, int(math.ceil(KEEP_SHARE * self.n_ref)))

    # ------------------------------------------------------------------ the person
    def _extent(self, kp):
        """(tight box, middle, head found, feet found) of a skeleton, or None when too little was found."""
        good = np.isfinite(kp[:, 0]) & np.isfinite(kp[:, 1])
        if int(good.sum()) < MIN_JOINTS:
            return None
        pts = kp[good, :2].astype(np.float64)
        tight = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
        center = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
        has_head = bool(good[self.head].any()) if self.head else False
        has_feet = bool(good[self.feet].any()) if self.feet else False
        return tight, center, has_head, has_feet

    def _follow(self, kp):
        ext = self._extent(kp)
        if ext is None:
            self.center, self.shift = None, (0.0, 0.0)
            return
        self.empty_run = 0
        tight, center = ext[0], ext[1]
        self.shift = (center[0] - self.center[0], center[1] - self.center[1]) if self.center is not None else (0.0, 0.0)
        reach = 0.5 * max(tight[2] - tight[0], tight[3] - tight[1], 40.0)
        if abs(self.shift[0]) > reach or abs(self.shift[1]) > reach:
            self.shift = (0.0, 0.0)                        # a jump (another person was picked up), not movement
        self.center = center

    def _same_person(self, kp_full):
        """True when the person a whole-picture pass picked is the one in the box (their middle lies in it)."""
        ext = self._extent(kp_full)
        if ext is None:
            return True                                    # the whole picture shows nobody: keep the box result
        cx, cy = ext[1]
        x0, y0, x1, y1 = self.region
        return x0 <= cx <= x1 and y0 <= cy <= y1

    # ------------------------------------------------------------------ the box
    def _needed(self, ext, shape, margin=1.0, lead=LEAD):
        """Float box (x0, y0, x1, y1) around a skeleton: its extent + `margin` x the margins + room to move."""
        fh, fw = float(shape[0]), float(shape[1])
        (x0, y0, x1, y1), _c, has_head, has_feet = ext
        bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        size = max(bh if (has_head and has_feet) else max(bh, bw), 40.0)
        sx, sy = lead * self.shift[0], lead * self.shift[1]
        rx0 = x0 - margin * MARGIN_X * size + min(sx, 0.0)
        rx1 = x1 + margin * MARGIN_X * size + max(sx, 0.0)
        ry0 = (y0 - margin * MARGIN_TOP * size + min(sy, 0.0)) if has_head else 0.0
        ry1 = (y1 + margin * MARGIN_BOTTOM * size + max(sy, 0.0)) if has_feet else fh
        return max(0.0, rx0), max(0.0, ry0), min(fw, rx1), min(fh, ry1)

    @staticmethod
    def _snap(need, shape, cell):
        """Whole-pixel box that holds `need`, with its corner and size on the grid of `cell` picture pixels
        (= one network block). At the far picture edge it ends at the edge instead."""
        fh, fw = int(shape[0]), int(shape[1])
        x0, y0, x1, y1 = need
        if x1 - x0 < MIN_ASPECT * (y1 - y0):
            grow = (MIN_ASPECT * (y1 - y0) - (x1 - x0)) / 2.0
            x0, x1 = x0 - grow, x1 + grow

        def axis(a, b, limit):
            a, b = max(a, 0.0), min(b, float(limit))
            start = int(math.floor(a / cell)) * cell
            n = max(MIN_BLOCKS, int(math.ceil((b - start) / float(cell))))
            if n * cell >= limit:
                return 0, limit                              # the whole width / height
            if start + n * cell > limit:                     # slide back onto the picture, staying on the grid
                start = ((limit - n * cell) // cell) * cell
                return start, limit if start + n * cell < b else start + n * cell
            return start, start + n * cell

        ax0, ax1 = axis(x0, x1, fw)
        ay0, ay1 = axis(y0, y1, fh)
        return ax0, ay0, ax1, ay1

    def _place(self, kp, shape, fresh=False):
        """Put a (new) box around the skeleton. False when there is nobody to put it around."""
        ext = self._extent(kp)
        if ext is None:
            self.region, self.cell = None, None
            return False
        need = self._needed(ext, shape, lead=LEAD_NEW)
        height = max(need[3] - need[1], 16.0)
        keep = (not fresh and self.cell is not None
                and SCALE_BAND[0] <= height * 8.0 / self.cell / self.box_height <= SCALE_BAND[1])
        if not keep:
            if height >= self.box_height:                    # the usual case: the box is made smaller
                self.cell = int(round(8.0 * height / self.box_height))
            elif height >= MIN_BOX_HEIGHT:                   # already smaller than asked for: used as it is
                self.cell = 8
            else:                                            # a very small person: enlarged a little
                self.cell = max(4, int(8.0 * height / MIN_BOX_HEIGHT))
        self.region = self._snap(need, shape, self.cell)
        self.waste = 0
        self.stats["placed"] += 1
        return True

    def _adjust(self, kp, shape):
        """Keep the box, or place it again when the person comes near an edge / it is far larger than needed."""
        ext = self._extent(kp)
        if ext is None:
            self.region, self.cell = None, None
            return
        fh, fw = float(shape[0]), float(shape[1])
        x0, y0, x1, y1 = self.region
        sx0, sy0, sx1, sy1 = self._needed(ext, shape, margin=SAFE)
        clear = ((sx0 >= x0 or x0 <= 0) and (sy0 >= y0 or y0 <= 0)
                 and (sx1 <= x1 or x1 >= fw) and (sy1 <= y1 or y1 >= fh))
        nx0, ny0, nx1, ny1 = self._needed(ext, shape, lead=LEAD_NEW)
        need_area = max((nx1 - nx0) * (ny1 - ny0), 1.0)
        self.waste = self.waste + 1 if (x1 - x0) * (y1 - y0) > WASTE * need_area else 0
        if not clear or self.waste >= WASTE_FRAMES:
            self._place(kp, shape)

    # ------------------------------------------------------------------ report
    def summary(self):
        s = dict(self.stats)
        runs = s["full"] + s["box"]
        s["passes"] = runs
        s["mean_pass_s"] = round(s["seconds"] / runs, 4) if runs else 0.0
        s["megapixels"] = round(s["pixels"] / 1e6, 2)
        for key in ("seconds", "forward_s"):
            s[key] = round(s[key], 3)
        return s
