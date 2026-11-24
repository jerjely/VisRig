"""Receptive field mapping (RFM.psyexp), spontaneous activity (grey) and a photodiode sync test."""
from __future__ import annotations

import os

import numpy as np

from .base import END, Frame, Param, Prim, Stimulus, hold

P = Param


class RFM(Stimulus):
    """Sparse-noise frames from a .npy stack (N x H x W, values -1..1), each held for 6 refreshes,
    stretched over the whole screen (1600 x 900 px). The TTL toggles with every stimulus frame
    (even frames high, odd frames low), as in RFM.psyexp. Row 0 of each frame is at the top.

    The old file had no photodiode patch; here the patch follows the TTL by default so the
    photodiode can correct frame timing like in the other stimuli (set "Photodiode patch" to off for
    the old behaviour - then the stimulus image fills the corner)."""
    name = "rfm"
    label = "Receptive field mapping (sparse noise)"
    description = "Sparse-noise frames from sparse_object_frames.npy - as RFM.psyexp."
    params = [
        P("frames_path", "Frames file (.npy)", "file", "", "sparse_object_frames.npy: N x H x W, values -1..1",
          group="Frames"),
        P("hold_frames", "Refreshes per stimulus frame", "int", 6, "6 at 60 Hz = 100 ms", minimum=1, maximum=600,
          group="Frames"),
        P("n_repeats", "Repeats", "int", 3, minimum=1, maximum=100, group="Frames"),
        P("interp", "Pixel interpolation", "choice", "linear (as PsychoPy)",
          "how the frames are stretched to the screen; nearest keeps sharp square edges",
          choices=("linear (as PsychoPy)", "nearest"), group="Display"),
        P("pd_mode", "Photodiode patch", "choice", "follows TTL", choices=("follows TTL", "off (as old file)"),
          group="Display"),
        P("size_w", "Image width (px)", "int", 0, "0 = full screen width", minimum=0, maximum=10000, group="Display"),
        P("size_h", "Image height (px)", "int", 0, "0 = full screen height", minimum=0, maximum=10000,
          group="Display"),
    ]

    def check(self, p, ctx):
        path = p["frames_path"]
        if not path:
            return ["choose the frames file (sparse_object_frames.npy)"]
        if not os.path.exists(path):
            return ["frames file not found: %s" % path]
        try:
            a = np.load(path, mmap_mode="r")
        except Exception as e:
            return ["cannot read %s: %s" % (path, e)]
        if a.ndim != 3:
            return ["frames file must be N x H x W, this one is %s" % (a.shape,)]
        return []

    def info(self, p):
        a = np.load(p["frames_path"], mmap_mode="r")
        return {"n_frames": int(a.shape[0]), "frame_h": int(a.shape[1]), "frame_w": int(a.shape[2]),
                "min": float(np.min(a[: min(50, len(a))])), "max": float(np.max(a[: min(50, len(a))]))}

    def count_frames(self, p, ctx):
        a = np.load(p["frames_path"], mmap_mode="r")
        return int(a.shape[0]) * p["hold_frames"] * p["n_repeats"] + 1

    def frames(self, p, ctx):
        stack = np.load(p["frames_path"], mmap_mode="r")
        n_fr = stack.shape[0]
        w = p["size_w"] or ctx.width_px
        h = p["size_h"] or ctx.height_px
        smooth = not str(p["interp"]).startswith("nearest")
        use_pd = str(p["pd_mode"]).startswith("follows")
        for rep in range(p["n_repeats"]):
            for i in range(n_fr):
                img = np.asarray(stack[i], dtype=np.float32)
                ttl = (i % 2) == 0
                prim = Prim("image", 0, 0, w, h, 0, (1.0, 1.0, 1.0), space="pix", tex="rfm",
                            tex_index=rep * n_fr + i, image=img, smooth=smooth)
                ev = {"stimType": "RFM_FRAME", "frame_index": i, "repeat": rep}
                for k in range(p["hold_frames"]):
                    yield Frame((prim,), ttl, (ttl if use_pd else None), ev if k == 0 else None, "RFM frame %d/%d" % (
                        i + 1, n_fr))
        yield Frame((), False, False if use_pd else None, END, "end")


class Spontaneous(Stimulus):
    name = "spontaneous"
    label = "Spontaneous (grey)"
    description = "Mean-grey screen for spontaneous activity. TTL high (and photodiode white) for the whole period."
    params = [
        P("minutes", "Duration (min)", "float", 10.0, minimum=0.05, maximum=600, step=1.0, group="Timing"),
        P("pd_mode", "Photodiode patch", "choice", "follows TTL",
          "white during the period like other stimuli, or black throughout (only the TTL marks it)",
          choices=("follows TTL", "black"), group="Timing"),
    ]

    def count_frames(self, p, ctx):
        return ctx.n(p["minutes"] * 60.0) + 1

    def frames(self, p, ctx):
        pd = str(p["pd_mode"]).startswith("follows")
        yield from hold(ctx.n(p["minutes"] * 60.0), (), True, pd,
                        {"stimType": "SPONTANEOUS", "minutes": p["minutes"]}, "spontaneous (grey)")
        yield Frame((), False, False, END, "end")


class SyncTest(Stimulus):
    name = "sync_test"
    label = "Sync test (photodiode flashes)"
    description = ("Photodiode patch and TTL go high together every second. Record it in Open Ephys to "
                   "measure the TTL -> light delay of this rig.")
    params = [
        P("n_flashes", "Flashes", "int", 60, minimum=1, maximum=10000, group="Test"),
        P("on_s", "On (s)", "float", 0.25, minimum=0.01, group="Test"),
        P("off_s", "Off (s)", "float", 0.75, minimum=0.01, group="Test"),
        P("full_field", "Flash the whole screen too", "bool", False, group="Test"),
    ]

    def frames(self, p, ctx):
        prims = (Prim("fill", color=(1.0, 1.0, 1.0)),) if p["full_field"] else ()
        for i in range(p["n_flashes"]):
            yield from hold(ctx.n(p["on_s"]), prims, True, True, {"stimType": "SYNC_FLASH", "flash": i}, "flash %d" % (i + 1))
            yield from hold(ctx.n(p["off_s"]), (), False, False, END, "sync test")
