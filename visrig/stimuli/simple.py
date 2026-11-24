"""Receptive field mapping (RFM.psyexp), spontaneous activity (grey) and a photodiode sync test."""
from __future__ import annotations

import os

import math
import queue
import threading
import time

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
        hold = p["hold_frames"]
        n_total = p["n_repeats"] * n_fr
        del stack
        # images are read from disk and converted to 8 bit in a background thread, ~2 s ahead, so a slow
        # disk read never holds up a refresh (a 1000-frame stack is ~6 GB, too big for the file cache)
        depth = max(4, min(n_total, int(math.ceil(2.0 * ctx.fps / max(hold, 1))) + 2))
        rd = FrameReader(p["frames_path"], [k % n_fr for k in range(n_total)], depth)
        rd.start()
        try:
            rd.wait_filled(30.0)
            cur = rd.get()
            for k_all in range(n_total):
                rep, i = divmod(k_all, n_fr)
                ttl = (i % 2) == 0
                ev = {"stimType": "RFM_FRAME", "frame_index": i, "repeat": rep}
                lab = "RFM frame %d/%d" % (i + 1, n_fr)
                base = Prim("image", 0, 0, w, h, 0, (1.0, 1.0, 1.0), space="pix", tex="rfm", tex_index=k_all,
                            image=cur, smooth=smooth)
                nxt = None
                for k in range(hold):
                    prim = base
                    # second refresh of the hold: upload the next image while this one is on screen
                    if k == min(1, hold - 1) and k_all + 1 < n_total and hold > 1:
                        nxt = rd.get()
                        prim = Prim("image", 0, 0, w, h, 0, (1.0, 1.0, 1.0), space="pix", tex="rfm",
                                    tex_index=k_all, image=cur, smooth=smooth, next_image=nxt,
                                    next_index=k_all + 1)
                    yield Frame((prim,), ttl, (ttl if use_pd else None), ev if k == 0 else None, lab)
                cur = nxt if nxt is not None else (rd.get() if k_all + 1 < n_total else cur)
            yield Frame((), False, False if use_pd else None, END, "end")
        finally:
            rd.stop()


def to_u8(a):
    """-1..1 image -> uint8 (v + 1) * 127.5, rounded: exactly the 8-bit level the screen shows."""
    t = np.clip(np.asarray(a, dtype=np.float32), -1.0, 1.0)
    t += 1.0
    t *= 127.5
    np.rint(t, out=t)
    return t.astype(np.uint8)


class FrameReader(threading.Thread):
    """Reads frames of a (n, h, w) .npy in the given order with plain file reads (no GIL held while
    waiting for the disk), converts them to uint8 and keeps up to `depth` of them ready."""

    def __init__(self, path, order, depth):
        super().__init__(daemon=True, name="rfm-reader")
        self.path, self.order, self.depth = path, list(order), int(depth)
        self.q = queue.Queue(maxsize=self.depth)
        self.err = None
        self._stop = threading.Event()
        self.late = 0                       # times the stimulus had to wait for the disk

    def run(self):
        try:
            with open(self.path, "rb") as f:
                ver = np.lib.format.read_magic(f)
                rh = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
                shape, fortran, dtype = rh(f)
                offset = f.tell()
                if fortran or len(shape) != 3 or dtype.hasobject:
                    mm = np.load(self.path, mmap_mode="r")
                    src = lambda j: np.asarray(mm[j])                       # noqa: E731
                else:
                    h, w = int(shape[1]), int(shape[2])
                    fb = h * w * dtype.itemsize
                    buf = np.empty((h, w), dtype)

                    def src(j):
                        f.seek(offset + j * fb)
                        if f.readinto(memoryview(buf).cast("B")) != fb:
                            raise IOError("frame %d: file ended early" % j)
                        return buf
                for j in self.order:
                    img = to_u8(src(j))
                    while not self._stop.is_set():
                        try:
                            self.q.put(img, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    if self._stop.is_set():
                        return
        except Exception as e:                       # reported by get()
            self.err = e
            try:
                self.q.put_nowait(None)
            except queue.Full:
                pass

    def wait_filled(self, timeout):
        t0 = time.monotonic()
        want = min(self.depth, len(self.order))
        while self.q.qsize() < want and self.err is None and self.is_alive() and time.monotonic() - t0 < timeout:
            time.sleep(0.01)

    def get(self):
        try:
            img = self.q.get_nowait()
        except queue.Empty:
            self.late += 1
            img = self.q.get(timeout=30.0)
        if img is None:
            raise RuntimeError("reading the RFM frames failed: %s" % self.err)
        return img

    def stop(self):
        self._stop.set()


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
