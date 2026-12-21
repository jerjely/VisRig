"""Motion-defined object ("camouflage breaking").

The screen is filled with random light and dark dots for the whole run. In a trial a round patch of the
same kind of dots slides across this field, its dots moving together. In any single frame the patch cannot
be found: its dots have the same size, density and contrast as the background, every dot is drawn whole,
and the two sets together are statistically one field. Only the motion shows it.

Conditions (each can be switched off), every one at each direction and speed:
  OBJECT      the patch moves, the background stands still
  OPPOSITE    the patch moves, the background moves the other way at the same speed
  JITTER      the patch moves smoothly, the whole background jitters: it jumps to and fro along the
              motion axis in random steps (as the image does under small eye movements). The steps come
              in brief pulses instead of a steady drift, so the patch and the background move at
              different moments.
  FIELD       control: the whole field moves together - the same local motion, but no object
  LUMINANCE   control: a plain dark (or light) disc of the same size moves over the still dots

Direction 0 = towards +azimuth, 90 = up, as for LiveRF's moving spots. The path is centred on
(azi, ele) and `travel` degrees long, so the patch crosses the centre in the middle of the trial.

Between trials the dots stay on (no grey screen, so nothing flashes at trial onset). The patch of the
next OBJECT / OPPOSITE trial is put at its start position at the beginning of the pause before it and waits
there, invisible, so that nothing but motion begins when the trial starts. The background keeps the
position it was left in by FIELD and OPPOSITE trials.

TTL high and photodiode white exactly while something moves. One event per trial (stimType
MOTION_OBJECT, condition, direction, speed, start and end position, the seeds of the dot fields).
"""
from __future__ import annotations

import math
import random

from .base import END, Frame, Param, Stimulus, circle, dots, parse_floats

P = Param
CONDITIONS = (("cond_object", "OBJECT"), ("cond_opposite", "OPPOSITE"), ("cond_jitter", "JITTER"),
              ("cond_field", "FIELD"), ("cond_lum", "LUMINANCE"))
WITH_PATCH = ("OBJECT", "OPPOSITE", "JITTER")


class MotionObject(Stimulus):
    name = "motion_object"
    label = "Motion-defined object (moving dot patch)"
    description = ("A patch of random dots moves over the same random dots: invisible in a still frame, visible "
                   "only by its motion. With whole-field and dark-patch controls.")
    params = [
        P("azi", "Path centre: azimuth (deg)", "float", 20.0, "the patch crosses this point in the middle of a "
          "trial - put it on the receptive fields", group="Location"),
        P("ele", "Path centre: elevation (deg)", "float", -5.0, group="Location"),
        P("travel", "Path length (deg)", "float", 60.0, "the patch starts half of this before the centre",
          minimum=1, maximum=400, group="Location"),
        P("diameter", "Patch diameter (deg)", "float", 20.0, minimum=1, maximum=200, group="Patch and dots"),
        P("dot_size", "Dot diameter (deg)", "float", 2.0, minimum=0.2, maximum=30, group="Patch and dots"),
        P("density", "Dot density", "float", 0.9, "mean number of dots per square of one dot width; 0.9 covers "
          "about half of the screen", minimum=0.05, maximum=2.0, group="Patch and dots"),
        P("contrast", "Dot contrast", "float", 1.0, "1 = black and white dots on grey", minimum=0, maximum=1,
          group="Patch and dots"),
        P("directions", "Directions (deg)", "floats", [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
          "0 = towards +azimuth, 90 = up", group="Motion"),
        P("speeds", "Speeds (deg/s)", "floats", [30.0], group="Motion"),
        P("cond_object", "Patch moves, background still", "bool", True, group="Conditions"),
        P("cond_opposite", "Patch and background move opposite ways", "bool", True, group="Conditions"),
        P("cond_jitter", "Patch moves, background jitters", "bool", True, "the background jumps to and fro along "
          "the motion axis in random steps", group="Conditions"),
        P("jitter_rate", "Background jitter: steps per second", "float", 15.0, minimum=1, maximum=120,
          group="Conditions"),
        P("jitter_step", "Background jitter: step (deg, 0 = speed / rate)", "float", 0.0, "0 gives the "
          "jittering background the same mean speed as the drifting one", minimum=0, maximum=30,
          group="Conditions"),
        P("cond_field", "Control: whole field moves", "bool", True, group="Conditions"),
        P("cond_lum", "Control: plain disc (brightness) moves", "bool", True, group="Conditions"),
        P("lum_level", "Plain disc luminance (-1..1)", "float", -1.0, "-1 black, +1 white", minimum=-1, maximum=1,
          group="Conditions"),
        P("n_reps", "Repeats", "int", 10, minimum=1, maximum=1000, group="Timing"),
        P("iti", "Pause between trials (s)", "float", 1.0, "still dots", minimum=0.1, group="Timing"),
        P("lead", "Still dots before the first trial (s)", "float", 5.0, minimum=0, group="Timing"),
        P("order", "Order", "choice", "random", "random = shuffled within each repeat",
          choices=("random", "sequential"), group="Timing"),
    ]

    def check(self, p, ctx):
        out = []
        if not any(p[k] for k, _ in CONDITIONS):
            out.append("switch on at least one condition")
        if not parse_floats(p["directions"]):
            out.append("give at least one direction")
        sp = parse_floats(p["speeds"])
        if not sp or min(sp) <= 0:
            out.append("speeds must be above 0")
        return out

    def trials(self, p, seed):
        """All trials in the order they are shown: dicts with condition, direction, speed, repeat, seed."""
        rng = random.Random(seed)
        conds = [name for key, name in CONDITIONS if p[key]]
        out = []
        for rep in range(p["n_reps"]):
            block = [{"condition": c, "direction": float(d), "speed": float(s), "repeat": rep}
                     for c in conds for s in parse_floats(p["speeds"]) for d in parse_floats(p["directions"])
                     if float(s) > 0]
            if p["order"] == "random":
                rng.shuffle(block)
            for t in block:
                t["patch_seed"] = rng.randrange(1, 2 ** 31 - 1)
            out.extend(block)
        return out

    def count_frames(self, p, ctx):
        n = ctx.n(p["lead"]) + 1
        for t in self.trials(p, ctx.seed):
            n += ctx.n(p["iti"]) + max(1, ctx.n(p["travel"] / t["speed"]))
        return n + ctx.n(p["iti"])

    def frames(self, p, ctx):
        dt = ctx.dt
        d, dens, con = p["dot_size"], p["density"], p["contrast"]
        r = p["diameter"] / 2.0
        cx, cy, travel = p["azi"], p["ele"], p["travel"]
        bg_seed = random.Random(ctx.seed ^ 0x5F3759DF).randrange(1, 2 ** 31 - 1)
        lum = (float(p["lum_level"]),) * 3
        n_iti = ctx.n(p["iti"])
        bg = [0.0, 0.0]                              # where FIELD and OPPOSITE trials have left the background

        def field(mask=None, show="all"):
            return dots(d, dens, con, bg_seed, (bg[0], bg[1]), mask, show)

        def with_patch(pos, seed):
            m = (pos[0], pos[1], r)
            return (field(m, "outside"), dots(d, dens, con, seed, pos, m, "inside"))

        def waiting(t):
            """What is on the screen in the pause before trial t."""
            if t is not None and t["condition"] in WITH_PATCH:
                return with_patch(t["start"], t["patch_seed"])
            return (field(),)

        trials = self.trials(p, ctx.seed)
        for t in trials:
            a = math.radians(t["direction"])
            t["ux"], t["uy"] = math.cos(a), math.sin(a)
            t["start"] = (cx - travel / 2.0 * t["ux"], cy - travel / 2.0 * t["uy"])
        first = trials[0] if trials else None
        for i in range(ctx.n(p["lead"])):
            yield Frame(waiting(first) if i >= ctx.n(p["lead"]) - n_iti else (field(),), False, False, None,
                        "still dots")
        for k, t in enumerate(trials):
            pause = waiting(t)
            for i in range(n_iti):
                yield Frame(pause, False, False, END if (i == 0 and k) else None, "still dots")
            cond, v, ux, uy = t["condition"], t["speed"], t["ux"], t["uy"]
            nf = max(1, ctx.n(travel / v))
            b0 = (bg[0], bg[1])
            # JITTER: the background's displacement along the motion axis in every frame of the trial -
            # a random walk that takes one step of +-jit_step every jit_hold frames (seeded per trial)
            jit, jit_step, jit_hold = None, 0.0, 1
            if cond == "JITTER":
                jit_hold = max(1, int(round(1.0 / (float(p["jitter_rate"]) * dt))))
                jit_step = float(p["jitter_step"]) or v * jit_hold * dt
                jr = random.Random(t["patch_seed"] ^ 0x2545F491)
                jit, off = [], 0.0
                for i in range(nf):
                    if i and i % jit_hold == 0:
                        off += jit_step if jr.random() < 0.5 else -jit_step
                    jit.append(off)
            lab = "%s %g deg, %g deg/s" % (cond.lower(), t["direction"], v)
            ev = {"stimType": "MOTION_OBJECT", "condition": cond, "direction": t["direction"], "speed": v,
                  "azi": cx, "ele": cy, "travel": travel, "diameter": p["diameter"], "dot_size": d,
                  "density": dens, "contrast": con, "start_azi": t["start"][0], "start_ele": t["start"][1],
                  "end_azi": t["start"][0] + v * (nf - 1) * dt * ux, "end_ele": t["start"][1] + v * (nf - 1) * dt * uy,
                  "background_speed": {"OPPOSITE": -v, "FIELD": v}.get(cond, 0.0),
                  "background": {"OPPOSITE": "drift", "FIELD": "drift", "JITTER": "jitter"}.get(cond, "still"),
                  "jitter_step": jit_step if cond == "JITTER" else None,
                  "jitter_rate": 1.0 / (jit_hold * dt) if cond == "JITTER" else None,
                  "jitter_seed": (t["patch_seed"] ^ 0x2545F491) if cond == "JITTER" else None,
                  "background_seed": bg_seed, "patch_seed": t["patch_seed"] if cond in WITH_PATCH else None,
                  "lum_level": p["lum_level"] if cond == "LUMINANCE" else None,
                  "duration": nf * dt, "repeat": t["repeat"], "trial": k}
            for i in range(nf):
                s = v * i * dt
                pos = (t["start"][0] + s * ux, t["start"][1] + s * uy)
                if cond == "FIELD":
                    bg[0], bg[1] = b0[0] + s * ux, b0[1] + s * uy
                    prims = (field(),)
                elif cond == "LUMINANCE":
                    prims = (field(), circle(pos[0], pos[1], p["diameter"], lum))
                else:
                    if cond == "OPPOSITE":
                        bg[0], bg[1] = b0[0] - s * ux, b0[1] - s * uy
                    elif cond == "JITTER":
                        bg[0], bg[1] = b0[0] + jit[i] * ux, b0[1] + jit[i] * uy
                    prims = with_patch(pos, t["patch_seed"])
                yield Frame(prims, True, True, ev if i == 0 else None, lab)
        for i in range(n_iti):
            yield Frame((field(),), False, False, END if (i == 0 and trials) else None, "still dots")
        yield Frame((), False, False, None, "end")
