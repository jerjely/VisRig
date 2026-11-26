"""Pupil detection without a neural network.

Under IR light the pupil is the darkest round blob in the eye image. Per frame:

1. crop to the region of interest (ROI) and blur a little;
2. threshold: everything darker than T is "pupil" - T is set by hand or automatically
   (darkest 0.2 % of the ROI + an offset);
3. an opening removes specks and cuts thin bridges to the dark iris edge or lashes (the corneal
   reflection, a bright spot inside or on the edge of the pupil, is bridged by the convex hull);
4. among the dark blobs that pass the confidence limit pick the one that is round, solid, of plausible
   size and close to the last pupil position; fit an ellipse to its convex hull (the hull ignores the notch an eyelid or the
   reflection leaves on the edge).

Output per frame: centre (x, y), diameter (geometric mean of the ellipse axes, px), axes, angle,
area and a confidence 0..1 (roundness x solidity x ellipse fit; a clear pupil gives ~0.9). Blinks, a
half-closed lid or lost tracking (confidence below min_confidence) give valid = False.

Tuned on a real recording of this rig (640 x 480, 30 fps): the darkest pixels of the whole frame
are the black background, not the pupil, so set an ROI around the eye.

:class:`Kinematics` turns the stream into velocities over a short sliding window and says whether
the eye is moving (and which way) and whether the pupil is dilating or constricting.
"""
from __future__ import annotations

import collections
import math

import cv2
import numpy as np


DEFAULTS = {
    "roi": None,               # (x, y, w, h) in full-frame pixels, None = whole frame
    "threshold_mode": "auto",  # auto | manual
    "threshold": 40,           # manual threshold (0-255)
    "auto_offset": 20,         # auto: darkest-0.2% level + this
    "blur": 5,                 # Gaussian blur kernel (odd, 0 = off)
    "open": 5,                 # opening kernel: breaks thin bridges to the dark iris edge / lashes (px)
    "close": 0,                # closing kernel (px); 0 = off - the convex hull already bridges the reflection
    "min_confidence": 0.6,     # below this the frame counts as lost (blink, half-closed lid, fur)
    "min_diam": 6,             # px
    "max_diam_frac": 0.8,      # of the ROI's smaller side
    "min_circularity": 0.5,
}


class PupilDetector:
    def __init__(self, **params):
        self.p = dict(DEFAULTS)
        self.p.update(params)
        self.prev = None          # last good (cx, cy, d)
        self.last_threshold = None

    def set(self, **params):
        self.p.update(params)
        if "roi" in params:
            self.prev = None

    def _roi(self, shape):
        h, w = shape[:2]
        r = self.p.get("roi")
        if not r:
            return 0, 0, w, h
        x, y, rw, rh = [int(round(v)) for v in r]
        x, y = max(0, min(x, w - 2)), max(0, min(y, h - 2))
        rw, rh = max(2, min(rw, w - x)), max(2, min(rh, h - y))
        return x, y, rw, rh

    def process(self, gray, want_mask=False):
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        x0, y0, rw, rh = self._roi(gray.shape)
        roi = gray[y0:y0 + rh, x0:x0 + rw]
        k = int(self.p["blur"])
        if k >= 3:
            k += (k + 1) % 2
            roi = cv2.GaussianBlur(roi, (k, k), 0)
        if self.p["threshold_mode"] == "auto":
            lo = float(np.percentile(roi, 0.2))
            thr = min(254.0, lo + float(self.p["auto_offset"]))
        else:
            thr = float(self.p["threshold"])
        self.last_threshold = thr
        mask = (roi < thr).astype(np.uint8) * 255
        c = int(self.p["close"])
        if c >= 3:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c, c)))
        o = int(self.p["open"])
        if o >= 3:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o, o)))
        res = self._pick(mask, x0, y0, min(rw, rh))
        res["threshold"] = thr
        res["roi"] = (x0, y0, rw, rh)
        if want_mask:
            res["mask"] = mask
        return res

    def _pick(self, mask, x0, y0, roi_min):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best, best_score = None, 0.0
        best_rejected = 0.0          # highest confidence of a blob that failed min_confidence (reported for lost frames)
        min_conf = float(self.p["min_confidence"])
        dmin = float(self.p["min_diam"])
        dmax = float(self.p["max_diam_frac"]) * roi_min
        for cnt in cnts:
            if len(cnt) < 5:
                continue
            area = cv2.contourArea(cnt)
            if area < math.pi * (dmin / 2) ** 2 or area > math.pi * (dmax / 2) ** 2:
                continue
            hull = cv2.convexHull(cnt)
            if len(hull) < 5:
                continue
            harea = cv2.contourArea(hull)
            per = cv2.arcLength(hull, True)
            if harea <= 0 or per <= 0:
                continue
            circ = 4 * math.pi * harea / (per * per)
            solidity = area / harea
            if circ < float(self.p["min_circularity"]):
                continue
            (cx, cy), (a1, a2), ang = cv2.fitEllipse(hull)
            if not (math.isfinite(cx) and math.isfinite(cy)) or min(a1, a2) <= 0:
                continue
            ell_area = math.pi * a1 * a2 / 4
            fill = min(area / ell_area, ell_area / area) if ell_area > 0 else 0
            conf = circ * solidity * fill
            if conf < min_conf:      # only confident blobs compete: a weak blob near a wrong old position
                best_rejected = max(best_rejected, conf)    # must not win and keep self.prev stuck there
                continue
            score = conf * math.sqrt(area)
            if self.prev is not None:
                px, py, pd = self.prev
                dist = math.hypot(cx + x0 - px, cy + y0 - py)
                score /= 1.0 + dist / max(pd, 1.0)
            if score > best_score:
                best_score = score
                best = (cx + x0, cy + y0, a1, a2, ang, area, conf)
        if best is None:
            return {"valid": False, "cx": math.nan, "cy": math.nan, "diameter": math.nan, "major": math.nan,
                    "minor": math.nan, "angle": math.nan, "area": math.nan, "confidence": float(best_rejected),
                    "ax1": math.nan, "ax2": math.nan}
        cx, cy, a1, a2, ang, area, conf = best
        if conf < min_conf:          # safety net (cannot happen any more: weak blobs are skipped above)
            return {"valid": False, "cx": math.nan, "cy": math.nan, "diameter": math.nan, "major": math.nan, "minor": math.nan,
                    "angle": math.nan, "area": math.nan, "confidence": float(conf), "ax1": math.nan,
                    "ax2": math.nan}
        d = math.sqrt(a1 * a2)
        self.prev = (cx, cy, d)
        return {"valid": True, "cx": cx, "cy": cy, "diameter": d, "major": max(a1, a2), "minor": min(a1, a2),
                "angle": ang, "area": area, "confidence": float(max(0.0, min(1.0, conf))), "ax1": a1, "ax2": a2}


class Kinematics:
    """Velocity of the pupil centre (least-squares slope over the last `window` s) and the rate of
    diameter change (slope over the last `size_window` s - longer, because the diameter jitters by
    ~0.5 px frame to frame), plus state words for the live display.

    Defaults from a real recording of this rig (30 fps, pupil 20-55 px): at rest the centre speed is
    ~2 px/s (99th percentile ~40 px/s), so 20 px/s marks real movements; diameter changes over 1 s
    are mostly within +-5 %/s."""

    NAMES = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]

    def __init__(self, window=0.2, size_window=1.0, move_thresh=20.0, size_thresh=8.0, min_conf=0.3,
                 drift_window=2.0, drift_thresh=1.0, axes="x"):
        self.window = window
        self.size_window = size_window
        self.move_thresh = move_thresh      # px/s
        self.size_thresh = size_thresh      # % of diameter per second
        self.min_conf = min_conf
        # slow drift (e.g. the slow phase of the optokinetic response to drifting gratings): slope over the
        # last drift_window s since the last fast movement; at rest it is ~0.2 px/s (90th percentile ~0.9)
        self.drift_window = drift_window
        self.drift_thresh = drift_thresh    # px/s
        self.t_fast = -1e9
        self.axes = axes                    # "x" (left / right only), "y" (up / down only) or "xy"
        self.buf = collections.deque()

    def _axes(self, vx, vy):
        """the velocity components that count for the chosen axes"""
        return (vx if self.axes != "y" else 0.0), (vy if self.axes != "x" else 0.0)

    @classmethod
    def direction(cls, vx, vy):
        ang = math.degrees(math.atan2(-vy, vx))                  # image y grows downwards
        return cls.NAMES[int(((ang + 22.5) % 360) // 45)]

    @staticmethod
    def _slope(a, col):
        tt = a[:, 0] - a[:, 0].mean()
        den = float((tt * tt).sum())
        return float((tt * (a[:, col] - a[:, col].mean())).sum() / den) if den > 0 else math.nan

    def update(self, t, res):
        out = {"vx": math.nan, "vy": math.nan, "speed": math.nan, "dd": math.nan, "dd_pct": math.nan,
               "drift_vx": math.nan, "drift_vy": math.nan, "moving": "", "size": ""}
        if res.get("valid") and res.get("confidence", 0) >= self.min_conf:
            self.buf.append((t, res["cx"], res["cy"], res["diameter"]))
        keep = max(self.window, self.size_window, self.drift_window)
        while self.buf and t - self.buf[0][0] > keep:
            self.buf.popleft()
        if not res.get("valid"):
            out["moving"] = "lost"
            out["size"] = "lost"
            return out
        a = np.array(self.buf) if self.buf else np.zeros((0, 4))
        recent = a[a[:, 0] >= t - self.window] if len(a) else a
        if len(recent) >= 3:
            vx, vy = self._slope(recent, 1), self._slope(recent, 2)
            ex, ey = self._axes(vx, vy)
            sp = math.hypot(ex, ey)
            out.update(vx=vx, vy=vy, speed=sp)
            if sp > self.move_thresh:
                out["moving"] = self.direction(ex, ey)
                self.t_fast = t
            else:
                out["moving"] = "still"
                # slow drift since the last fast movement (a saccade would dominate the slope)
                dw = a[a[:, 0] >= max(t - self.drift_window, self.t_fast + 0.1)]
                if len(dw) >= 10 and dw[-1, 0] - dw[0, 0] >= 0.6 * self.drift_window:
                    dvx, dvy = self._axes(self._slope(dw, 1), self._slope(dw, 2))
                    out.update(drift_vx=dvx, drift_vy=dvy)
                    if math.hypot(dvx, dvy) > self.drift_thresh:
                        out["moving"] = "drift-" + self.direction(dvx, dvy)
        sw = a[a[:, 0] >= t - self.size_window] if len(a) else a
        if len(sw) >= 5 and sw[-1, 0] - sw[0, 0] > 0.5 * self.size_window:
            dd = self._slope(sw, 3)
            dmean = float(sw[:, 3].mean())
            pct = 100.0 * dd / dmean if dmean > 0 else math.nan
            out.update(dd=dd, dd_pct=pct)
            if pct > self.size_thresh:
                out["size"] = "dilating"
            elif pct < -self.size_thresh:
                out["size"] = "constricting"
            else:
                out["size"] = "stable"
        return out


# ---------------------------------------------------------------------- synthetic eye (tests, demo)
class SyntheticEye:
    """A fake IR eye image: grey iris, dark pupil that wanders and breathes, a corneal reflection,
    noise and the occasional blink. Ground truth in .truth after every frame()."""

    def __init__(self, w=640, h=480, seed=0):
        self.w, self.h = w, h
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.truth = {}
        yy, xx = np.mgrid[0:h, 0:w]
        self.xx, self.yy = xx.astype(np.float32), yy.astype(np.float32)

    def frame(self, dt=1 / 60):
        self.t += dt
        t = self.t
        cx = self.w / 2 + 60 * math.sin(2 * math.pi * 0.13 * t) + (25 if (t % 6) > 3 else -25)
        cy = self.h / 2 + 30 * math.sin(2 * math.pi * 0.07 * t + 1)
        d = 90 + 35 * math.sin(2 * math.pi * 0.1 * t)
        img = np.full((self.h, self.w), 70, np.float32)
        r_iris = ((self.xx - self.w / 2) ** 2 + (self.yy - self.h / 2) ** 2) < (min(self.w, self.h) * 0.42) ** 2
        img[r_iris] = 120
        pup = ((self.xx - cx) / (d / 2)) ** 2 + ((self.yy - cy) / (d / 2 * 0.92)) ** 2 < 1
        img[pup] = 18
        cr = (self.xx - (cx + d * 0.18)) ** 2 + (self.yy - (cy - d * 0.15)) ** 2 < 7 ** 2
        img[cr] = 250
        blink = (t % 9) < 0.15
        if blink:
            img[:] = 95
        img += self.rng.normal(0, 4, img.shape).astype(np.float32)
        self.truth = {"cx": cx, "cy": cy, "diameter": d * math.sqrt(0.92), "blink": blink}
        return np.clip(img, 0, 255).astype(np.uint8)
