"""Baden battery (baden_full_v4.psyexp): full-field steps, frequency chirp, contrast chirp,
moving bars in 4 directions, colour steps; repeated N times.

Frame counts, chirp formulas, bar geometry, photodiode and TTL levels are the same as in the
PsychoPy file. Two differences, both fixes:

* The TTL edge is sent right after the flip that shows the first frame of a stimulus (the old code
  sent it one frame before the change).
* The 4 s grey between outer repeats comes after every repeat except the last. In the old file the
  repeat counter went up in every colour block (twice per repeat), so the grey was skipped after
  repeat 3 onward.
"""
from __future__ import annotations

import math

import numpy as np

from .base import END, Frame, Param, Prim, Stimulus, fill, hold

P = Param


class Baden(Stimulus):
    name = "baden"
    label = "Baden battery"
    description = ("Full-field ON/OFF steps, frequency and contrast chirps, moving bars (4 directions) and "
                   "blue/green colour steps - as baden_full_v4.psyexp.")
    params = [
        P("n_repeats", "Outer repeats", "int", 5, "repeats of the whole battery", minimum=1, maximum=100, group="Repeats"),
        P("inner_reps", "Inner repeats", "int", 2, "repeats of steps, bars and colours inside each battery",
          minimum=1, maximum=20, group="Repeats"),
        P("inter_repeat", "Grey between repeats (s)", "float", 4.0, minimum=0, maximum=600, group="Repeats"),
        P("step_pre", "Steps: grey before (s)", "float", 0.5, minimum=0, group="Steps"),
        P("step_dur", "Steps: ON / OFF duration (s)", "float", 1.0, minimum=0.01, group="Steps"),
        P("step_gap", "Steps: grey gap (s)", "float", 0.5, minimum=0, group="Steps"),
        P("freq_dur", "Freq. chirp duration (s)", "float", 8.0, minimum=0.1, group="Chirps"),
        P("freq_start", "Freq. chirp start (Hz)", "float", 0.5, minimum=0, group="Chirps"),
        P("freq_end", "Freq. chirp end (Hz)", "float", 8.0, minimum=0, group="Chirps"),
        P("freq_contrast", "Freq. chirp contrast", "float", 1.0, minimum=0, maximum=1, group="Chirps"),
        P("contr_dur", "Contrast chirp duration (s)", "float", 8.0, minimum=0.1, group="Chirps"),
        P("contr_tf", "Contrast chirp frequency (Hz)", "float", 2.0, minimum=0, group="Chirps"),
        P("contr_start", "Contrast chirp start", "float", 0.0, minimum=0, maximum=1, group="Chirps"),
        P("contr_end", "Contrast chirp end", "float", 1.0, minimum=0, maximum=1, group="Chirps"),
        P("chirp_pre", "Chirps: grey before (s)", "float", 0.5, minimum=0, group="Chirps"),
        P("chirp_post", "Chirps: grey after (s)", "float", 0.5, minimum=0, group="Chirps"),
        P("bar_dirs", "Bar directions (deg)", "floats", [0.0, 90.0, 180.0, 270.0],
          "0 = rightward, 90 = upward", group="Moving bar"),
        P("bar_width", "Bar width (deg)", "float", 5.0, minimum=0.1, group="Moving bar"),
        P("bar_half_len", "Bar half-length (deg)", "float", 77.0, minimum=1, group="Moving bar"),
        P("bar_speed", "Bar speed (deg/s)", "float", 40.0, minimum=0.1, group="Moving bar"),
        P("screen_diag", "Travel: screen diagonal (deg)", "float", 134.0,
          "the bar travels this + 20 deg, centred on the screen", minimum=1, group="Moving bar"),
        P("bar_gap", "Bar: grey after each direction (s)", "float", 0.5, minimum=0, group="Moving bar"),
        P("color_pre", "Colours: grey before (s)", "float", 0.5, minimum=0, group="Colours"),
        P("color_dur", "Colours: duration each (s)", "float", 1.0, minimum=0.01, group="Colours"),
        P("color_gap", "Colours: grey gap (s)", "float", 0.5, minimum=0, group="Colours"),
        P("colors", "Colours (r,g,b; ...)", "str", "-1,-1,1; -1,1,-1",
          "PsychoPy rgb (-1..1), separated by ;  default blue then green", group="Colours"),
    ]

    @staticmethod
    def parse_colors(s):
        out = []
        for part in str(s).split(";"):
            v = [float(x) for x in part.replace("[", "").replace("]", "").split(",") if x.strip()]
            if len(v) == 3:
                out.append(tuple(v))
        return out or [(-1.0, -1.0, 1.0), (-1.0, 1.0, -1.0)]

    def frames(self, p, ctx):
        n = ctx.n
        fps = ctx.fps
        # chirps precomputed per frame, exactly as in the PsychoPy file
        nf = int(round(p["freq_dur"] * fps))
        t = np.linspace(0, p["freq_dur"], nf, endpoint=False)
        k = (p["freq_end"] - p["freq_start"]) / (2.0 * p["freq_dur"])
        freq_lum = (p["freq_contrast"] * np.sin(2 * np.pi * (p["freq_start"] * t + k * t ** 2))).astype(np.float32)
        nc = int(round(p["contr_dur"] * fps))
        t = np.linspace(0, p["contr_dur"], nc, endpoint=False)
        env = p["contr_start"] + (p["contr_end"] - p["contr_start"]) * (t / p["contr_dur"])
        contr_lum = (env * np.sin(2 * np.pi * p["contr_tf"] * t)).astype(np.float32)
        travel = p["screen_diag"] + 20.0
        n_bar = int(round(travel / p["bar_speed"] * fps))
        colors = self.parse_colors(p["colors"])
        dirs = list(p["bar_dirs"]) or [0.0]
        bar_len = 2 * p["bar_half_len"]

        for rep in range(p["n_repeats"]):
            # ---------------- full-field steps
            for inner in range(p["inner_reps"]):
                ev = {"stimType": "STEP", "repeat": rep, "inner": inner}
                yield from hold(n(p["step_pre"]), label="steps")
                yield from hold(n(p["step_dur"]), fill(1.0), True, True, dict(ev, polarity="ON"), "step ON")
                yield from hold(n(p["step_gap"]), event=END, label="steps")
                yield from hold(n(p["step_dur"]), fill(-1.0), True, True, dict(ev, polarity="OFF"), "step OFF")
                yield from hold(n(p["step_gap"]), event=END, label="steps")
            # ---------------- frequency chirp
            yield from hold(n(p["chirp_pre"]), label="freq chirp")
            for i in range(nf):
                yield Frame(fill(float(freq_lum[i])), True, True,
                             {"stimType": "FREQ_CHIRP", "repeat": rep} if i == 0 else None, "freq chirp")
            yield from hold(n(p["chirp_post"]), event=END, label="freq chirp")
            # ---------------- contrast chirp
            yield from hold(n(p["chirp_pre"]), label="contrast chirp")
            for i in range(nc):
                yield Frame(fill(float(contr_lum[i])), True, True,
                             {"stimType": "CONTRAST_CHIRP", "repeat": rep} if i == 0 else None, "contrast chirp")
            yield from hold(n(p["chirp_post"]), event=END, label="contrast chirp")
            # ---------------- moving bars
            half = travel / 2.0
            for inner in range(p["inner_reps"]):
                for d in dirs:
                    rad = math.radians(d)
                    c, s = math.cos(rad), math.sin(rad)
                    lab = "bar %g deg" % d
                    for i in range(n_bar):
                        dist = -half + (i / fps) * p["bar_speed"]
                        bar = Prim("rect", c * dist, s * dist, p["bar_width"], bar_len, -d, (1.0, 1.0, 1.0))
                        yield Frame((bar,), True, True,
                                     {"stimType": "BAR", "direction": d, "repeat": rep, "inner": inner,
                                      "speed": p["bar_speed"], "width": p["bar_width"]} if i == 0 else None, lab)
                    yield from hold(n(p["bar_gap"]), event=END, label=lab)
            # ---------------- colour steps
            for inner in range(p["inner_reps"]):
                yield from hold(n(p["color_pre"]), label="colours")
                for ci, col in enumerate(colors):
                    yield from hold(n(p["color_dur"]), fill(col), True, True,
                                    {"stimType": "COLOR", "color": "%g,%g,%g" % col, "color_index": ci,
                                     "repeat": rep, "inner": inner}, "colour %d" % (ci + 1))
                    yield from hold(n(p["color_gap"]), event=END, label="colours")
            # ---------------- grey between repeats
            if rep < p["n_repeats"] - 1:
                yield from hold(n(p["inter_repeat"]), label="grey between repeats")
