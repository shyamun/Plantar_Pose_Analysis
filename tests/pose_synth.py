"""Synthetic BODY_25 skeletons with a known posture, in picture pixels (y down) - for tests/test_pose_v12.py.

front(...)  the camera faces the person (facing=False: the person faces away)
side(...)   the camera looks from the side; march=True: knees up in turn, swing=deg + walk_speed: walking
"""
import math
import numpy as np

def front(n=60, fps=30.0, toe_out=(10.0, 10.0), knee_out=(0.0, 0.0), pelvis=0.0, shoulder=0.0, head=0.0,
          lean=0.0, sway=None, facing=True, cx=640.0, scale=4.0):
    """Facing the camera (facing=True: the person's right on the picture LEFT). toe_out: degrees the toe points
    outward from the shin line (picture), knee_out: + bow-leg. scale: px per cm (person 170 cm)."""
    kp = np.full((n, 25, 3), np.nan)
    kp[:, :, 2] = 0.9
    s = scale
    lat = -1.0 if facing else 1.0          # x direction of the person's right side
    for i in range(n):
        dx = 0.0 if sway is None else sway[i] * s * lat
        mid = np.array([cx + dx, 300.0])
        up = np.array([math.sin(math.radians(lean)) * lat, -math.cos(math.radians(lean))])
        neck = mid + up * 50 * s
        P = {}
        P[8], P[1] = mid, neck
        # hips: right one on the `lat` side, tilted: + = right higher (smaller y)
        t = math.tan(math.radians(pelvis))
        P[9] = mid + np.array([lat * 12 * s, -t * 12 * s])
        P[12] = mid + np.array([-lat * 12 * s, t * 12 * s])
        ts = math.tan(math.radians(shoulder))
        P[2] = neck + np.array([lat * 18 * s, -ts * 18 * s])
        P[5] = neck + np.array([-lat * 18 * s, ts * 18 * s])
        P[3], P[6] = P[2] + [lat * 2 * s, 28 * s], P[5] + [-lat * 2 * s, 28 * s]
        P[4], P[7] = P[3] + [0, 26 * s], P[6] + [0, 26 * s]
        P[0] = neck + up * 22 * s
        th = math.tan(math.radians(head))
        P[15], P[16] = P[0] + [lat * 3 * s, -3 * s - th * 3 * s], P[0] + [-lat * 3 * s, -3 * s + th * 3 * s]
        P[17], P[18] = P[0] + [lat * 7 * s, -1 * s - th * 7 * s], P[0] + [-lat * 7 * s, -1 * s + th * 7 * s]
        for side, (hip, knee, ank, big, small, heel), out_toe, out_knee in (
                ("r", (9, 10, 11, 22, 23, 24), toe_out[0], knee_out[0]), ("l", (12, 13, 14, 19, 20, 21), toe_out[1], knee_out[1])):
            o = lat if side == "r" else -lat          # outward x direction of this leg
            H = P[hip]
            A = H + np.array([0.0, 85 * s])            # straight leg: ankle under the hip
            # knee displaced outward from the hip-ankle line by angle knee_out (deviation of the leg)
            half = 42.5 * s
            off = math.tan(math.radians(out_knee / 2.0)) * half
            K = H + np.array([o * off, half])
            # toe line: from the ankle, downward (front view: foot foreshortened), turned outward by toe_out
            shin = (A - K) / np.linalg.norm(A - K)
            ang = math.radians(out_toe) * (1 if o > 0 else -1)
            # rotate shin direction toward +x by ang when o>0: positive angle in picture = counter-clockwise? use explicit
            c, sn = math.cos(ang), math.sin(ang)
            # rotation that moves (0,1) toward (+1,0): x' = x*c + y*sn, y' = -x*sn + y*c
            d = np.array([shin[0] * c + shin[1] * sn, -shin[0] * sn + shin[1] * c])
            tip = A + d * 10 * s
            P[knee], P[ank], P[heel] = K, A, A + [0, 2 * s]
            P[big], P[small] = tip - [o * 1.5 * s, 0], tip + [o * 1.5 * s, 0]
        for j, v in P.items():
            kp[i, j, :2] = v
    return kp

def side(n=60, fps=30.0, face=1.0, dorsi=(0.0, 0.0), thigh=(0.0, 0.0), lean=0.0, head_fwd=0.0, cx=640.0, scale=4.0,
         march=False, walk_speed=0.0, swing=0.0):
    """Side view, the person faces the picture's right (face=+1) or left (-1). dorsi: ankle up (+) / down (-);
    thigh: hip flexion of each leg (deg); lean: forward trunk lean; head_fwd: neck->ear angle forward."""
    kp = np.full((n, 25, 3), np.nan)
    kp[:, :, 2] = 0.9
    s = scale
    for i in range(n):
        t = i / fps
        x0 = cx + face * walk_speed * t * s
        mid = np.array([x0, 300.0])
        up = np.array([face * math.sin(math.radians(lean)), -math.cos(math.radians(lean))])
        neck = mid + up * 50 * s
        P = {8: mid, 1: neck, 9: mid + [0.5, 0], 12: mid - [0.5, 0]}
        P[2], P[5] = neck + [0.5, 0], neck - [0.5, 0]
        P[3], P[6] = P[2] + [0, 28 * s], P[5] + [0, 28 * s]
        P[4], P[7] = P[3] + [0, 26 * s], P[6] + [0, 26 * s]
        hu = np.array([face * math.sin(math.radians(head_fwd)), -math.cos(math.radians(head_fwd))])
        ear = neck + hu * 20 * s
        P[17], P[18] = ear, ear + [0.3, 0]
        P[0] = ear + [face * 8 * s, 2 * s]
        P[15], P[16] = ear + [face * 6 * s, -1 * s], ear + [face * 6 * s, -1 * s]
        for k, (hip, knee, ank, big, small, heel) in enumerate(((9, 10, 11, 22, 23, 24), (12, 13, 14, 19, 20, 21))):
            th = thigh[k]
            if march:
                phase = 2 * math.pi * 1.0 * t + (0 if k == 0 else math.pi)
                th = max(0.0, 60.0 * math.sin(phase))
            if swing:
                th = swing * math.sin(2 * math.pi * 1.0 * t + (0 if k == 0 else math.pi))
            H = P[hip]
            K = H + 42.5 * s * np.array([face * math.sin(math.radians(th)), math.cos(math.radians(th))])
            A = K + np.array([0.0, 42.5 * s])
            # foot: heel behind the ankle, toes ahead; rotate the foot by dorsi (toes up = +)
            a = math.radians(dorsi[k])
            fdir = np.array([face * math.cos(a), -math.sin(a)])
            heel_pt = A + [-face * 5 * s, 6 * s]
            tip = heel_pt + fdir * 24 * s
            P[knee], P[ank], P[heel] = K, A, heel_pt
            P[big], P[small] = tip + [0, 0.3], tip - [0, 0.3]
        for j, v in P.items():
            kp[i, j, :2] = v
    return kp
