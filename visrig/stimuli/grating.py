"""Drifting sine gratings (grating.psyexp).

Each condition: 2 s still grating (photodiode black, TTL low), then 10 s drifting grating
(photodiode white, TTL high). The conditions list half-periods ("degrees" in grating.xlsx):
spatial frequency = 1 / (2 x half-period) cycles/deg and temporal frequency = speed x SF, so every
grating drifts at the same speed (6 deg/s in the old conditions: 0.3 deg -> 1.67 c/deg, 10 Hz ...).

As in PsychoPy, the still grating is shown at phase = temporal frequency (in cycles) and the drift
starts from phase 0; the grating moves towards +x (PsychoPy's texture-phase convention) for
direction +1. Size 300 x 200 deg (covers the screen), contrast 1.
"""
from __future__ import annotations

import random

from .base import END, Frame, Param, Prim, Stimulus, hold

P = Param


class Grating(Stimulus):
    name = "grating"
    label = "Drifting gratings"
    description = "Sine gratings at several spatial frequencies, same speed - as grating.psyexp."
    params = [
        P("half_periods", "Bar widths = half-periods (deg)", "floats",
          [0.3, 0.6, 0.9, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
          "'degrees' column of grating.xlsx; SF = 1 / (2 x value)", group="Conditions"),
        P("speed", "Speed (deg/s)", "float", 6.0, "temporal frequency = speed x SF", minimum=0, group="Conditions"),
        P("ori", "Orientation (deg)", "float", 0.0, "0 = vertical bars drifting horizontally", group="Conditions"),
        P("direction", "Drift direction", "choice", "+1", "+1 = towards +x (PsychoPy phase increasing), -1 = opposite",
          choices=("+1", "-1"), group="Conditions"),
        P("contrast", "Contrast", "float", 1.0, minimum=0, maximum=1, group="Conditions"),
        P("still_dur", "Still grating (s)", "float", 2.0, minimum=0, group="Timing"),
        P("drift_dur", "Drifting grating (s)", "float", 10.0, minimum=0.05, group="Timing"),
        P("n_reps", "Repeats", "int", 10, minimum=1, maximum=1000, group="Timing"),
        P("order", "Order", "choice", "sequential", "PsychoPy loop type", choices=("sequential", "random"),
          group="Timing"),
        P("size_w", "Size width (deg)", "float", 300.0, minimum=1, group="Size"),
        P("size_h", "Size height (deg)", "float", 200.0, minimum=1, group="Size"),
    ]

    def conditions(self, p, rep, rng):
        conds = []
        for w in p["half_periods"]:
            if w <= 0:
                continue
            sf = 1.0 / (2.0 * w)
            conds.append({"half_period": w, "sf": sf, "tf": p["speed"] * sf})
        if p["order"] == "random":
            rng.shuffle(conds)
        return conds

    def frames(self, p, ctx):
        rng = random.Random(ctx.seed)
        sign = -1.0 if str(p["direction"]).strip().startswith("-") else 1.0
        n_still, n_drift = ctx.n(p["still_dur"]), ctx.n(p["drift_dur"])
        k = 0
        for rep in range(p["n_reps"]):
            for c in self.conditions(p, rep, rng):
                still = Prim("grating", 0, 0, p["size_w"], p["size_h"], p["ori"], (1.0, 1.0, 1.0),
                             sf=c["sf"], phase=c["tf"], contrast=p["contrast"])
                lab = "grating %.2f deg, %.2f Hz" % (c["half_period"], c["tf"])
                yield from hold(n_still, (still,), False, False, END if k else None, lab + " (still)")
                for i in range(n_drift):
                    g = Prim("grating", 0, 0, p["size_w"], p["size_h"], p["ori"], (1.0, 1.0, 1.0),
                             sf=c["sf"], phase=sign * c["tf"] * i * ctx.dt, contrast=p["contrast"])
                    ev = None
                    if i == 0:
                        ev = {"stimType": "GRATING", "degrees": c["half_period"], "spatialFreq": round(c["sf"], 6),
                              "temporalFreq": round(c["tf"], 6), "speed": p["speed"], "ori": p["ori"],
                              "direction": int(sign), "repeat": rep, "trial": k}
                    yield Frame((g,), True, True, ev, lab)
                k += 1
        yield Frame((), False, False, END, "end")
