"""Stimulus search ("probe"): plays a block of trials that LiveRF chose for the selected cells.

LiveRF decides what to show; VisRig only plays it. The block arrives over the LiveRF link (probe_block)
and is passed to this stimulus as its only parameter. Everything about the stimuli is defined in
visrig/liverf_probe.py (the same file as liverf/probe_protocol.py in LiveRF).

Sequence (frames counted at the real refresh rate of the stimulus screen):

    grey (red = green = blue = bg, a neutral grey) for iti_s
    for every trial:  TTL toggles on its first frame (trial 1 high, trial 2 low, ...), photodiode patch
                      white, every target's spot drawn at its own RF for dur_s; then grey for iti_s
    after the last trial the TTL goes low (an extra edge when it is high) -> ttl_edge_count(n) edges

Times inside a trial (flicker, moving spot, noise updates) come from the frame number since trial onset,
so they match what LiveRF computes from the fps in run_start. Spots are discs; the noise is a rectangle
(size x size_y degrees) of n columns x n_y rows of sharp black/white checkers (dense binary noise as in
MEARig, up to 64 x 64; often one "FIELD" target covering all the cells) drawn as one nearest-pixel
texture, row 0 at the top, column 0 on the left, a new pattern from liverf_probe.noise_frames every `hold`
frames.

"blobs" (spatial tuning) is drawn the same way: a size x size_y patch of px_deg-degree pixels showing
liverf_probe.blob_image (random black/white pixels blurred with a Gaussian of sigma_deg), a new image every
`hold` frames, all three guns. All images of a block are made before its first frame.

A block with "record": true (LiveRF's recorded battery, with per-trial "labels") plays the same way as
the "pref" stimulus, so the run gets its own code (..._PREF<n>); labels go into the trial events. This stimulus is not in the stimulus list:
it only runs when LiveRF sends a block.
"""
from __future__ import annotations

import math

from .. import liverf_probe as lp
from .base import END, Frame, Prim, Stimulus

NOISE_N = 8              # defaults if LiveRF leaves them out: 8 x 8 checkers over 2x the RF diameter,
NOISE_HOLD = 4           # a new pattern every 4 frames (as MEARig's dense noise)
BLOB_HOLD = 8            # blobs: liverf_probe.blob_patch's default (LiveRF normally sends hold itself)


def gun_color(red, green, blue):
    """(red, green, blue) gun levels 0..1 -> PsychoPy rgb (-1..1)."""
    return (2.0 * red - 1.0, 2.0 * green - 1.0, 2.0 * blue - 1.0)


class Probe(Stimulus):
    name = "probe"
    label = "Stimulus search (LiveRF)"
    description = "A block of trials chosen by LiveRF for the selected cells (one spot per cell at its RF)."
    params = []

    def defaults(self):
        return {"block": {}}

    def clean(self, values):
        b = (values or {}).get("block") or {}
        return {"block": b if isinstance(b, dict) else {}}

    def check(self, p, ctx):
        try:
            lp.validate_block(p["block"])
        except (KeyError, TypeError, ValueError) as e:
            return ["stimulus search block not valid: %s" % e]
        return []

    # ------------------------------------------------------------------ timing
    @staticmethod
    def _n(seconds, fps):
        return max(0, int(round(float(seconds) * fps)))

    def count_frames(self, p, ctx):
        b = p["block"]
        n_iti = self._n(b.get("iti_s", 0), ctx.fps)
        return n_iti + sum(self._n(tr["dur_s"], ctx.fps) + n_iti for tr in b["trials"])

    def trial_onsets(self, p, ctx):
        """Frame number of every trial's first frame (for the log and the self-test)."""
        b = p["block"]
        n_iti = self._n(b.get("iti_s", 0), ctx.fps)
        out, f = [], n_iti
        for tr in b["trials"]:
            out.append(f)
            f += self._n(tr["dur_s"], ctx.fps) + n_iti
        return out

    # ------------------------------------------------------------------ frames
    def frames(self, p, ctx):
        b = p["block"]
        fps = float(ctx.fps)
        bg = float(b.get("bg", 0.5))
        grey = (Prim("fill", color=gun_color(bg, bg, bg)),)
        targets = {str(t["id"]): t for t in b["targets"]}
        n_iti = self._n(b.get("iti_s", 0), fps)
        name = str(b.get("name", ""))
        bid = str(b.get("block_id", ""))
        n_tr = len(b["trials"])
        # every trial's plan (noise patterns included) is made before the first frame: a 64 x 64 field
        # for 60 s takes ~0.15 s to compute, which must not land on a trial onset
        plans = []
        for j, tr in enumerate(b["trials"]):
            n = self._n(tr["dur_s"], fps)
            plan = []                                       # (target, stim, precomputed noise or None)
            for tid, st in (tr.get("cells") or {}).items():
                if st.get("kind", "blank") == "blank":
                    continue
                t = targets[str(tid)]
                seq = None
                if st["kind"] == "noise":
                    seq = self.noise_images(st, t, n, bg, self.tex_name(tid, st, t), j)
                elif st["kind"] == "blobs":
                    seq = self.blob_images(st, n, bg, self.tex_name(tid, st, t), j)
                plan.append((t, st, seq))
            plans.append((n, plan))
        ttl = False
        warm = self.warm_prims(b, targets)
        for i in range(n_iti):
            # first grey frames: create the checker textures off screen, so no trial frame pays for that
            yield Frame(grey + (warm if i < 2 else ()), ttl, False, None, "search %s: grey" % name)
        for j, tr in enumerate(b["trials"]):
            ttl = not ttl                                   # toggles on the first frame of every trial
            n, plan = plans[j]
            label = "search %s: trial %d/%d" % (name, j + 1, n_tr)
            ev = {"stimType": "search_" + name, "trial": j, "block_id": bid, "dur_s": float(tr["dur_s"]),
                  "cells": ";".join("%s:%s" % (tid, st.get("kind")) for tid, st in (tr.get("cells") or {}).items())}
            if tr.get("labels"):
                ev["labels"] = ";".join("%s:%s" % kv for kv in sorted(tr["labels"].items()))
            for f in range(n):
                tt = f / fps
                prims = list(grey)
                for t, st, seq in plan:
                    prim = self.spot(t, st, f, tt, bg, fps, seq)
                    if prim is not None:
                        prims.append(prim)
                yield Frame(tuple(prims), ttl, True, ev if f == 0 else None, label)
            if j == n_tr - 1:
                ttl = False                                 # after the last trial: back to low
            for i in range(n_iti):
                yield Frame(grey, ttl, False, END if i == 0 else None, "search %s: grey" % name)

    @staticmethod
    def noise_params(st, target):
        """(width deg, height deg, columns, rows, hold frames) of a noise patch; missing values get the
        defaults (size = 2 x the target diameter, size_y = size, n = 8, n_y = n, hold = 4)."""
        size = float(st.get("size") or 2.0 * float(target["diam"]))
        size_y = float(st.get("size_y") or size)
        n = max(int(st.get("n", NOISE_N)), 1)
        n_y = max(int(st.get("n_y") or n), 1)
        return size, size_y, n, n_y, max(int(st.get("hold", NOISE_HOLD)), 1)

    @staticmethod
    def blob_params(st):
        """(width deg, height deg, columns, rows, hold frames) of a blobs patch - grid from liverf_probe.blob_grid,
        hold default as in liverf_probe.blob_patch."""
        size = float(st["size"])
        size_y = float(st.get("size_y") or size)
        nx, ny = lp.blob_grid(st)
        return size, size_y, nx, ny, max(int(st.get("hold", BLOB_HOLD)), 1)

    def patch_params(self, st, target):
        return self.blob_params(st) if st.get("kind") == "blobs" else self.noise_params(st, target)

    def tex_name(self, tid, st, target):
        """One texture pair per target, kind and grid, reused by every trial of the block."""
        q = self.patch_params(st, target)
        return "probe_%s_%s_%dx%d" % (tid, st.get("kind"), q[2], q[3])

    def warm_prims(self, b, targets):
        """Invisible (off-screen) image prims that create every texture the block's noise trials will use."""
        import numpy as np
        out, seen = [], set()
        for tr in b["trials"]:
            for tid, st in (tr.get("cells") or {}).items():
                if st.get("kind") not in ("noise", "blobs"):
                    continue
                name = self.tex_name(tid, st, targets[str(tid)])
                if name in seen:
                    continue
                seen.add(name)
                q = self.patch_params(st, targets[str(tid)])
                out.append(Prim("image", -1000.0, -1000.0, 1.0, 1.0, 0.0, (1.0, 1.0, 1.0), tex=name,
                                tex_index=-1 - len(out), image=np.zeros((q[3], q[2]), np.float32), smooth=False))
        return tuple(out)

    def noise_images(self, st, target, n_frames, bg, tex, trial=0):
        """All checker patterns of one noise trial as PsychoPy values (-1..1, float32, row 0 = top)."""
        import numpy as np
        size, size_y, n, n_y, hold = self.noise_params(st, target)
        k_max = (max(n_frames, 1) - 1) // hold + 1
        f = lp.noise_frames(int(st["seed"]), k_max, n, n_y)          # (k, rows, columns)
        lv = np.clip(bg * (1.0 + float(st["contrast"]) * f), 0.0, 1.0)
        return {"img": (2.0 * lv - 1.0).astype(np.float32), "size": size, "size_y": size_y, "hold": hold,
                "tex": tex, "index0": trial * 1000000}

    def blob_images(self, st, n_frames, bg, tex, trial=0):
        """All images of one blobs trial as PsychoPy values (-1..1, float32, row 0 = top)."""
        import numpy as np
        size, size_y, nx, ny, hold = self.blob_params(st)
        k_max = (max(n_frames, 1) - 1) // hold + 1
        sig_px = float(st["sigma_deg"]) / max(float(st.get("px_deg", 0.5)), 0.05)
        c = float(st["contrast"])
        img = np.empty((k_max, ny, nx), np.float32)
        for k in range(k_max):
            lv = np.clip(bg * (1.0 + c * lp.blob_image(int(st["seed"]), k, nx, ny, sig_px)), 0.0, 1.0)
            img[k] = 2.0 * lv - 1.0
        return {"img": img, "size": size, "size_y": size_y, "hold": hold, "tex": tex, "index0": trial * 1000000}

    @staticmethod
    def spot(target, st, frame, t, bg, fps, seq=None):
        """What a target shows on this frame of its trial: a disc, a checker patch, or None (nothing)."""
        kind = st["kind"]
        x, y = float(target["azi"]), float(target["ele"])
        if kind in ("noise", "blobs"):
            k = frame // seq["hold"]                        # update number from the frame count, not t * fps
            # one texture pair per target (reused); the index is unique per trial and update, so a new pattern
            # is uploaded exactly when it changes (8 x 8 floats: no measurable cost)
            return Prim("image", x, y, seq["size"], seq["size_y"], 0.0, (1.0, 1.0, 1.0), tex=seq["tex"],
                        tex_index=seq["index0"] + k, image=seq["img"][k], smooth=False)
        diam = float(st.get("diam", target["diam"]))
        if kind == "move":
            if t >= lp.trial_stim_duration(st) - 1e-9:
                return None
            x, y = lp.move_position(st, (x, y), t)
        levels = lp.gun_levels(st, t, bg, fps)
        if not all(math.isfinite(v) for v in (x, y, diam)):
            return None
        return Prim("ellipse", x, y, diam, diam, 0.0, gun_color(*levels))


class RecordedBattery(Probe):
    """LiveRF's recorded battery (a block with "record": true): played exactly like a search block, but as
    its own stimulus so the run is named ..._PREF<n> in the lab scheme."""
    name = "pref"
    label = "Recorded battery (LiveRF)"
    description = "LiveRF's recorded battery for the selected cells (pref/opp steps, flicker, colour, moving)."
