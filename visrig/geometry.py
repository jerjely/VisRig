"""Screen geometry: how stimulus degrees become pixels.

Two modes:

* ``linear`` - exactly PsychoPy's ``deg`` units: one degree is ``distance * pi/180`` cm on the
  screen everywhere (PsychoPy's deg2pix). Sizes and positions in the old PsychoPy experiments mean
  the same thing here, so recordings stay comparable with the earlier data. Default.
* ``spherical`` - per-pixel perspective correction (Marshel et al. 2011): every pixel gets the
  azimuth / elevation it has seen from the eye, and stimuli are drawn in those angles. Spots and
  looms are true circles of visual angle, bars and gratings follow the curvature a flat screen needs.

The eye sits ``distance_cm`` in front of the screen, at ``eye_x_cm`` / ``eye_y_cm`` from the screen
centre (0, 0 = straight in front of the centre, as PsychoPy assumes). With the output doubled to two
monitors in a V, each monitor shows the same image, so one monitor is described.
"""
from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import asdict, dataclass, fields


@dataclass
class Geometry:
    width_px: int = 1600
    height_px: int = 900
    width_cm: float = 44.5          # width of the lit picture area (not the bezel)
    distance_cm: float = 15.0       # eye to screen
    eye_x_cm: float = 0.0           # eye position relative to screen centre (spherical mode)
    eye_y_cm: float = 0.0
    mode: str = "linear"            # linear (PsychoPy deg) | spherical
    # photodiode patch - same place as in the PsychoPy experiments: (-78, -42) deg, 5 deg circle
    pd_x_deg: float = -78.0
    pd_y_deg: float = -42.0
    pd_size_deg: float = 5.0

    # ---------------------------------------------------------------- conversions
    @property
    def px_per_cm(self) -> float:
        return self.width_px / max(self.width_cm, 1e-6)

    @property
    def ppd(self) -> float:
        """Pixels per degree, PsychoPy style (deg2pix): deg * dist * pi/180 cm."""
        return self.distance_cm * math.pi / 180.0 * self.px_per_cm

    @property
    def height_cm(self) -> float:
        return self.height_px / self.px_per_cm

    def screen_deg_linear(self):
        """Screen width and height in (linear, PsychoPy) degrees."""
        return self.width_px / self.ppd, self.height_px / self.ppd

    def screen_deg_true(self):
        """True visual angle covered by the screen from the eye (for information)."""
        w2, h2 = self.width_cm / 2, self.height_cm / 2
        ex, ey, d = self.eye_x_cm, self.eye_y_cm, self.distance_cm
        az = math.degrees(math.atan((w2 - ex) / d) + math.atan((w2 + ex) / d))
        el = math.degrees(math.atan((h2 - ey) / d) + math.atan((h2 + ey) / d))
        return az, el

    def eye_px(self):
        k = self.px_per_cm
        return self.eye_x_cm * k, self.eye_y_cm * k, self.distance_cm * k

    def pd_px(self):
        """Photodiode patch centre and diameter in pixels from the screen centre (always linear)."""
        return self.pd_x_deg * self.ppd, self.pd_y_deg * self.ppd, self.pd_size_deg * self.ppd

    def describe(self) -> str:
        wl, hl = self.screen_deg_linear()
        wt, ht = self.screen_deg_true()
        return ("%d x %d px, %.1f x %.1f cm, %.2f px/deg (PsychoPy deg) - screen = %.0f x %.0f deg linear, "
                "%.0f x %.0f deg true visual angle" % (self.width_px, self.height_px, self.width_cm,
                                                        self.height_cm, self.ppd, wl, hl, wt, ht))

    # ---------------------------------------------------------------- storage
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        g = cls(**{k: v for k, v in (d or {}).items() if k in names})
        if g.mode not in ("linear", "spherical"):
            g.mode = "linear"
        return g


# ---------------------------------------------------------------------- PsychoPy import
def psychopy_monitor_dirs():
    out = []
    for base in (os.environ.get("APPDATA", ""), os.path.expanduser("~/.psychopy3"),
                 os.path.expanduser("~/Library/Application Support/psychopy3")):
        if not base:
            continue
        for d in (os.path.join(base, "psychopy3", "monitors"), os.path.join(base, "monitors")):
            if os.path.isdir(d) and d not in out:
                out.append(d)
    return out


def find_psychopy_monitors():
    """{name: path} of PsychoPy Monitor Center files (.json) on this computer."""
    found = {}
    for d in psychopy_monitor_dirs():
        for p in glob.glob(os.path.join(d, "*.json")):
            found[os.path.splitext(os.path.basename(p))[0]] = p
    return found


def read_psychopy_monitor(path):
    """Width (cm), distance (cm) and size (px) of the most recent calibration in a Monitor Center
    file. Returns a dict with the keys that were found."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cals = []

    def walk(o):
        if isinstance(o, dict):
            if "width" in o or "distance" in o:
                cals.append(o)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(data)
    if not cals:
        raise ValueError("no monitor calibration in %s" % path)

    def key(c):
        return str(c.get("calibDate", ""))
    c = sorted(cals, key=key)[-1]
    out = {}
    if c.get("width"):
        out["width_cm"] = float(c["width"])
    if c.get("distance"):
        out["distance_cm"] = float(c["distance"])
    sp = c.get("sizePix")
    if isinstance(sp, (list, tuple)) and len(sp) == 2:
        out["width_px"], out["height_px"] = int(sp[0]), int(sp[1])
    return out
