"""Camera delay from the IR sync blinks.

Camera frames are time-stamped when they reach the PC, which is later than the moment they were
exposed (exposure, USB transfer, driver buffering - often 30-100 ms for USB cameras). At the start and
end of a run VisRig switches the IR LED off for ~100 ms; the eye image dims. The first dim frame and the
first bright frame again, compared with the send times of the off / on commands, give the delay:

    delay = t(frame arrives) - t(command sent)   (includes up to one frame of exposure / quantisation)

The pupil CSV gets a column t_exposure = t - delay, which lines the eye up with the TTLs.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np


def read_pupil(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    t = np.array([float(x["t"]) for x in rows])
    lum = np.array([float(x.get("lum") or "nan") for x in rows])
    return rows, t, lum


def blink_delays(t, lum, blinks):
    """[(t_off, t_on)] -> list of dicts with the measured delays of each transition."""
    out = []
    for t_off, t_on in blinks:
        pre = (t > t_off - 0.4) & (t < t_off - 0.02)
        win = (t >= t_off - 0.02) & (t < t_on + 0.6)
        if pre.sum() < 3 or win.sum() < 3:
            out.append({"t_off": t_off, "t_on": t_on, "error": "no camera frames around this blink"})
            continue
        base = float(np.median(lum[pre]))
        low = float(np.min(lum[win]))
        if base - low < max(3.0, 0.15 * base):
            out.append({"t_off": t_off, "t_on": t_on, "error": "no dip in image brightness (IR LED off had no "
                        "visible effect - is the IR LED the camera's light?)"})
            continue
        thr = (base + low) / 2
        idx = np.where(win)[0]
        dark = [i for i in idx if lum[i] < thr]
        first_dark = dark[0]
        after = [i for i in idx if i > first_dark and t[i] > t_on - 0.02 and lum[i] >= thr]
        d = {"t_off": t_off, "t_on": t_on, "baseline": base, "dip": low,
             "off_delay_ms": (t[first_dark] - t_off) * 1000}
        if after:
            d["on_delay_ms"] = (t[after[0]] - t_on) * 1000
        out.append(d)
    return out


def analyze(pupil_csv, blinks, write=True):
    rows, t, lum = read_pupil(pupil_csv)
    res = blink_delays(t, lum, blinks)
    ds = [v for r in res for k, v in r.items() if k in ("off_delay_ms", "on_delay_ms")]
    iv = np.diff(t)
    frame_ms = float(np.median(iv) * 1000) if iv.size else float("nan")
    out = {"blinks": res, "frame_interval_ms": frame_ms}
    if ds:
        delay = float(np.median(ds))
        out.update(delay_ms=delay, delay_spread_ms=float(np.ptp(ds)), n_transitions=len(ds),
                   note="t_exposure = t - delay. The delay includes up to one frame interval of exposure and "
                        "frame-time quantisation, so it is known to about +- half a frame.")
        if write:
            _add_column(pupil_csv, rows, delay / 1000.0)
    if write:
        base = pupil_csv[:-len("_pupil.csv")] if pupil_csv.endswith("_pupil.csv") else os.path.splitext(pupil_csv)[0]
        with open(base + "_camera_sync.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return out


def _add_column(path, rows, delay_s):
    if not rows:
        return
    keys = [k for k in rows[0].keys() if k != "t_exposure"]
    keys.insert(keys.index("t") + 1, "t_exposure")
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = dict(r)
            r["t_exposure"] = "%.6f" % (float(r["t"]) - delay_s)
            w.writerow(r)
    os.replace(tmp, path)
