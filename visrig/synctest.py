"""Analysis for the sync tester (a second Arduino standing in for the OneBox).

The tester timestamps TTL edges and photodiode threshold crossings with micros(). From these:
  * TTL -> light delay: every TTL edge paired with the next photodiode change (the patch is white
    whenever the TTL is high);
  * against a VisRig run (_ttl.csv): the tester clock is fitted to the PC clock with the TTL edges
    (offset + drift), which gives the timing jitter of the TTL sends, missing / extra edges, and the
    flip -> light delay of the monitor (photodiode time vs. the logged flip time).
"""
from __future__ import annotations

import csv
import math

import numpy as np


class Unwrapper:
    """micros() wraps every 2^32 us (71.6 min)."""

    def __init__(self):
        self.last = None
        self.off = 0

    def __call__(self, us):
        if self.last is not None and us < self.last - 2 ** 31:
            self.off += 2 ** 32
        self.last = us
        return (us + self.off) * 1e-6


def parse_line(line, unwrap):
    """'T,123,1' -> ('T', seconds, 1); None for anything else."""
    parts = line.strip().split(",")
    if len(parts) != 3 or parts[0] not in ("T", "P", "A"):
        return None
    try:
        return parts[0], unwrap(int(parts[1])), int(parts[2])
    except ValueError:
        return None


def pair_edges(ttl, pd, max_delay=0.2):
    """ttl, pd: arrays of (t, level). Each TTL edge -> first PD change after it (within max_delay) that
    has not been used. Returns list of (t_ttl, ttl_level, t_pd, pd_level, delay)."""
    out = []
    pd = sorted(pd)
    j = 0
    for t, lev in sorted(ttl):
        while j < len(pd) and pd[j][0] < t - 0.002:      # allow 2 ms of photodiode-before-TTL (clock / sampling)
            j += 1
        if j < len(pd) and pd[j][0] - t <= max_delay:
            out.append((t, lev, pd[j][0], pd[j][1], pd[j][0] - t))
            j += 1
    return out


def delay_stats(pairs):
    if not pairs:
        return {"n": 0}
    d = np.array([p[4] for p in pairs]) * 1000
    on = np.array([p[4] for p in pairs if p[1] == 1]) * 1000
    off = np.array([p[4] for p in pairs if p[1] == 0]) * 1000

    def st(a):
        return {"n": int(a.size), "mean_ms": float(a.mean()), "sd_ms": float(a.std()), "min_ms": float(a.min()),
                "max_ms": float(a.max())} if a.size else {"n": 0}
    return {"all": st(d), "on": st(on), "off": st(off), "n": int(d.size)}


def read_run_ttl(path):
    """_ttl.csv of a VisRig run -> list of (t_sent, t_flip, level)."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                out.append((float(r["t_sent"]), float(r["t_flip"]), int(r["level"])))
            except (KeyError, ValueError):
                pass
    return out


def compare_run(run, ttl, pd):
    """Fit the tester clock to the PC clock with the TTL edges and report jitter, missing edges and
    flip -> light delays. run: [(t_sent, t_flip, level)]; ttl, pd: [(t, level)] on the tester clock."""
    if len(run) < 3 or len(ttl) < 3:
        return {"error": "need at least 3 TTL edges in both"}
    pc = np.array([r[0] for r in run])
    ar = np.array([t for t, _ in sorted(ttl)])
    lv_pc = np.array([r[2] for r in run])
    lv_ar = np.array([lv for _, lv in sorted(ttl)])
    # coarse offset: try aligning every tester edge to the first PC edge of the same level, keep the best
    best = None
    for k in range(min(len(ar), 50)):
        off = pc[0] - ar[k]
        m = _match(pc, ar + off, 0.01)
        n_ok = int(np.sum(m >= 0))
        if best is None or n_ok > best[0]:
            best = (n_ok, off)
    off = best[1]
    m = _match(pc, ar + off, 0.01)
    ok = m >= 0
    if ok.sum() < 3:
        return {"error": "could not match the TTL edges to the run (is this the right run?)"}
    x, y = ar[m[ok]], pc[ok]
    A = np.vstack([x, np.ones_like(x)]).T
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = (y - (a * x + b)) * 1000
    level_ok = float(np.mean(lv_pc[ok] == lv_ar[m[ok]]))
    out = {"matched": int(ok.sum()), "pc_edges": int(len(pc)), "tester_edges": int(len(ar)),
           "missing": int(len(pc) - ok.sum()), "extra": int(len(ar) - ok.sum()),
           "drift_ppm": float((a - 1) * 1e6), "send_jitter_sd_ms": float(resid.std()),
           "send_jitter_max_ms": float(np.abs(resid).max()), "levels_agree": level_ok}
    # flip -> light: photodiode changes mapped to the PC clock, paired with flips of TTL edges
    if pd:
        pdt = np.array([t for t, _ in sorted(pd)]) * a + b
        flips = np.array([r[1] for r in run])
        d = []
        for f in flips:
            k = np.searchsorted(pdt, f - 0.002)
            if k < len(pdt) and pdt[k] - f < 0.2:
                d.append((pdt[k] - f) * 1000)
        if d:
            d = np.array(d)
            out.update(flip_to_light_mean_ms=float(d.mean()), flip_to_light_sd_ms=float(d.std()),
                       flip_to_light_min_ms=float(d.min()), flip_to_light_max_ms=float(d.max()),
                       flip_to_light_n=int(d.size))
    return out


def _match(a, b, tol):
    """For each a[i], index of the nearest b within tol (each b used once), else -1."""
    out = np.full(len(a), -1, int)
    used = np.zeros(len(b), bool)
    if len(b) == 0:
        return out
    for i, t in enumerate(a):
        k = int(np.searchsorted(b, t))
        best, bd = -1, tol
        for j in (k - 1, k):
            if 0 <= j < len(b) and not used[j] and abs(b[j] - t) <= bd:
                best, bd = j, abs(b[j] - t)
        if best >= 0:
            out[i] = best
            used[best] = True
    return out


def suggest_thresholds(values):
    """Low / high thresholds at 35 % / 65 % between the dark and bright photodiode levels."""
    v = np.asarray(values, float)
    if v.size < 10:
        return None
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    if hi - lo < 20:
        return None
    return int(lo + 0.35 * (hi - lo)), int(lo + 0.65 * (hi - lo))


def fmt(s, key="all"):
    d = s.get(key, s)
    if not d or not d.get("n"):
        return "–"
    return "%.2f ± %.2f ms (min %.2f, max %.2f, n=%d)" % (d["mean_ms"], d["sd_ms"], d["min_ms"], d["max_ms"], d["n"])


def isfinite(x):
    return x is not None and math.isfinite(x)
