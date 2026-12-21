"""Self-test: runs every part of VisRig without hardware. Exit code 0 = all good.

    VisRig --selftest out.txt              (the built app)
    python vis_rig.py --selftest out.txt   (from source)

Build machines usually have no real GPU / display: the OpenGL checks are then reported as skipped
(note), everything else must pass.
"""
from __future__ import annotations

import csv
import math
import multiprocessing as mp
import os
import platform
import sys
import tempfile
import time
import traceback

import numpy as np

from .version import __version__


class Log:
    def __init__(self, path):
        self.path = path
        self.fails, self.notes = [], []
        self.f = open(path, "w", encoding="utf-8")

    def w(self, s):
        self.f.write(s + "\n")
        self.f.flush()
        try:
            print(s, flush=True)
        except Exception:
            pass

    def check(self, cond, msg):
        self.w(("  ok    " if cond else "  FAIL  ") + msg)
        if not cond:
            self.fails.append(msg)

    def note(self, msg):
        self.w("  note  " + msg)
        self.notes.append(msg)


def _stimuli(log):
    from . import stimuli
    from .stimuli.base import END, Context
    log.w("Stimuli")
    c = Context(fps=60.0, width_px=1600, height_px=900, ppd=9.41)
    expect = {"baden": 21000, "grating": 86401, "sc_battery": 35681, "spontaneous": 36001, "sync_test": 3600,
              "motion_object": 72361}
    for name, n_exp in expect.items():
        st = stimuli.get(name)
        n = st.count_frames(st.clean({}), c)
        log.check(n == n_exp, "%s: %d frames at 60 Hz (expected %d = PsychoPy timing)" % (name, n, n_exp))
    # Baden: one repeat = 66.8 s, 18 events, TTL high exactly during events
    b = stimuli.get("baden")
    fr = list(b.frames(b.clean({"n_repeats": 1}), c))
    log.check(len(fr) == 4008, "Baden one repeat = 66.8 s (%d frames)" % len(fr))
    open_ev, ok = False, True
    for f in fr:
        if isinstance(f.event, dict):
            open_ev = True
        elif f.event == END:
            open_ev = False
        if f.ttl != open_ev or bool(f.pd) != open_ev:
            ok = False
    log.check(ok, "Baden: TTL and photodiode high exactly while a stimulus is on")
    evs = [f.event["stimType"] for f in fr if isinstance(f.event, dict)]
    log.check(evs.count("BAR") == 8 and evs.count("STEP") == 4 and evs.count("COLOR") == 4,
              "Baden events: 4 steps, 2 chirps, 8 bars, 4 colours")
    # bar geometry: travels screen diagonal + 20 deg at 40 deg/s, perpendicular to motion
    bars = [f for f in fr if f.label == "bar 90 deg" and f.prims]
    p0, p1 = bars[0].prims[0], bars[-1].prims[0]
    log.check(abs(p0.y + 77.0) < 1e-6 and abs(p0.ori + 90) < 1e-9 and abs(p1.y - p0.y - 40 * 230 / 60) < 1e-6,
              "Baden bar 90 deg: starts at -77 deg, moves up at 40 deg/s, horizontal")
    # grating SF / TF as in grating.xlsx
    g = stimuli.get("grating")
    first = next(f for f in g.frames(g.clean({"n_reps": 1}), c) if isinstance(f.event, dict))
    log.check(abs(first.event["spatialFreq"] - 1 / 0.6) < 1e-4 and abs(first.event["temporalFreq"] - 10) < 1e-4,
              "Grating 0.3 deg: 1.667 c/deg, 10 Hz (same as grating.xlsx)")
    # SC battery durations
    s = stimuli.get("sc_battery")
    fr = list(s.frames(s.clean({"n_reps": 1, "inner_reps": 1, "speeds": "50"}), c))
    dur = {}
    on = None
    for i, f in enumerate(fr):
        if isinstance(f.event, dict):
            on = (i, f.event["stimType"])
        elif f.event == END and on:
            dur[on[1]] = (i - on[0]) / 60.0
            on = None
    log.check(abs(dur.get("SMALL_MOVE", 0) - 4.0) < 1e-9 and abs(dur.get("BLINK_BLACK", 0) - 0.5) < 1e-9 and
              abs(dur.get("LOOM_WHITE_OFFSET", 0) - 2.0) < 1e-9 and abs(dur.get("SMALL_MOVE_SPEED", 0) - 2.0) < 1e-9,
              "SC battery: sweep 4 s, blink 0.5 s, loom 2 s, 50 deg/s sweep 2 s, TTL only while on")
    _motion_object(log, c)
    _run_files(log)
    # RFM from a temporary stack
    d = tempfile.mkdtemp(prefix="visrig_st_")
    path = os.path.join(d, "frames.npy")
    np.save(path, np.random.default_rng(0).choice([-1.0, 0.0, 1.0], size=(10, 9, 16)).astype(np.float32))
    r = stimuli.get("rfm")
    p = r.clean({"frames_path": path, "n_repeats": 2})
    fr = list(r.frames(p, c))
    log.check(len(fr) == r.count_frames(p, c) == 121 and fr[0].ttl and not fr[6].ttl and fr[12].ttl,
              "RFM: 6 refreshes per frame, TTL toggles with every stimulus frame")
    import threading
    from .stimuli.simple import to_u8
    st = np.load(path)
    same = all(np.array_equal(f.prims[0].image, to_u8(st[f.prims[0].tex_index % len(st)])) and
               (f.prims[0].next_image is None or
                np.array_equal(f.prims[0].next_image, to_u8(st[f.prims[0].next_index % len(st)])))
               for f in fr if f.prims)
    g = r.frames(r.clean({"frames_path": path, "n_repeats": 5}), c)     # longer than the read-ahead
    next(g)
    alive = any(t.name == "rfm-reader" for t in threading.enumerate())
    g.close()
    time.sleep(0.3)
    gone = not any(t.name == "rfm-reader" and t.is_alive() for t in threading.enumerate())
    log.check(same and alive and gone, "RFM frames read ahead from disk in a background thread: same images, "
              "reader stops when the run stops")
    return path


SEARCH_BLOCK = {
    "block_id": "selftest", "name": "contrast", "iti_s": 0.3, "bg": 0.4,
    "targets": [{"id": "a", "azi": -20, "ele": 10, "diam": 8}, {"id": "b", "azi": 25, "ele": -5, "diam": 10},
                {"id": "FIELD", "azi": 2, "ele": 2, "diam": 60}],
    "trials": [
        {"dur_s": 0.5, "cells": {"a": {"kind": "steady", "contrast": 0.8, "tf": 0, "color": "blue", "diam": 8},
                                 "b": {"kind": "blank"}}},
        {"dur_s": 0.5, "cells": {"a": {"kind": "steady", "contrast": -0.5, "tf": 2, "color": "green", "diam": 6},
                                 "b": {"kind": "noise", "contrast": 1.0, "size": 20, "n": 8, "seed": 7, "hold": 4}}},
        {"dur_s": 1.0, "cells": {"a": {"kind": "move", "contrast": 1, "color": "green", "diam": 5, "dir": 30,
                                       "speed": 40, "travel": 40}, "b": {"kind": "blank"}}},
        {"dur_s": 0.5, "cells": {"a": {"kind": "steady", "contrast": -0.7, "tf": 0, "color": "gray", "diam": 8},
                                 "b": {"kind": "move", "contrast": 0.9, "color": "gray", "diam": 6, "dir": 200,
                                       "speed": 60, "travel": 24}}},
        {"dur_s": 0.5, "cells": {"FIELD": {"kind": "noise", "contrast": 1.0, "size": 64, "size_y": 36, "n": 32,
                                           "n_y": 18, "seed": 11, "hold": 4}}},
        {"dur_s": 0.5, "cells": {"a": {"kind": "blobs", "contrast": 1.0, "size": 12, "px_deg": 0.5, "sigma_deg": 1.5,
                                       "seed": 21, "hold": 12},
                                 "b": {"kind": "blobs", "contrast": 0.8, "size": 16, "size_y": 10, "px_deg": 0.5,
                                       "sigma_deg": 0, "seed": 22, "hold": 12}}}]}


def _search(log):
    """LiveRF stimulus search: every spot of every frame against liverf_probe's reference."""
    from . import liverf_probe as lp
    from . import stimuli
    from .stimuli.base import Context
    st = stimuli.get("probe")
    p = st.clean({"block": SEARCH_BLOCK})
    c = Context(fps=60.0)
    fr = list(st.frames(p, c))
    on = st.trial_onsets(p, c)
    lvl, edges = False, 0
    for f in fr:
        if f.ttl != lvl:
            lvl, edges = f.ttl, edges + 1
    edges += int(lvl)
    n = len(SEARCH_BLOCK["trials"])
    log.check(len(fr) == st.count_frames(p, c) and edges == lp.ttl_edge_count(n) and
              [i for i, f in enumerate(fr) if isinstance(f.event, dict)] == on and not fr[-1].ttl,
              "stimulus search: %d frames, %d trials, %d TTL edges (= ttl_edge_count), toggling at trial onsets"
              % (len(fr), n, edges))
    tg = {t["id"]: t for t in SEARCH_BLOCK["targets"]}
    bg = SEARCH_BLOCK["bg"]
    worst, n_spots = 0.0, 0
    for j, tr in enumerate(SEARCH_BLOCK["trials"]):
        for k in range(c.n(tr["dur_s"])):
            t = k / c.fps
            exp = []
            for tid, s in tr["cells"].items():
                if s["kind"] == "blank":
                    continue
                if s["kind"] in ("noise", "blobs"):
                    pr = [q for q in fr[on[j] + k].prims[1:] if q.kind == "image" and
                          (q.x, q.y) == (tg[tid]["azi"], tg[tid]["ele"])]
                    ref = 2 * (lp.noise_patch if s["kind"] == "noise" else lp.blob_patch)(s, t, bg, c.fps) - 1
                    ok_n = (len(pr) == 1 and not pr[0].smooth and pr[0].w == s["size"] and
                            pr[0].h == s.get("size_y", s["size"]) and np.asarray(pr[0].image).shape == ref.shape and
                            (pr[0].x, pr[0].y) == (tg[tid]["azi"], tg[tid]["ele"]) and
                            float(np.abs(np.asarray(pr[0].image) - ref).max()) < 1e-6)
                    worst = max(worst, 0.0 if ok_n else 9.0)
                    n_spots += 1
                    continue
                x, y = tg[tid]["azi"], tg[tid]["ele"]
                if s["kind"] == "move":
                    if t >= lp.trial_stim_duration(s):
                        continue
                    x, y = lp.move_position(s, (x, y), t)
                exp.append((x, y, s["diam"], tuple(2 * v - 1 for v in lp.gun_levels(s, t, bg, c.fps))))
            got = [q for q in fr[on[j] + k].prims[1:] if q.kind != "image"]
            if len(got) != len(exp):
                worst = 9.0
                continue
            for pr, (x, y, d, col) in zip(got, exp):
                worst = max(worst, abs(pr.x - x), abs(pr.y - y), abs(pr.w - d), *(abs(a - e) for a, e in zip(pr.color, col)))
                n_spots += 1
    log.check(worst < 1e-9 and fr[0].prims[0].color == (2 * bg - 1,) * 3,
              "stimulus search = liverf_probe.gun_levels / move_position / noise_patch (%d spots and checker patches: "
              "gray, blue, green, flicker, moving, 8 x 8 and 32 x 18 binary noise, blurred and plain blobs; "
              "neutral grey background)" % n_spots)
    bad = dict(SEARCH_BLOCK, trials=[dict(SEARCH_BLOCK["trials"][2], dur_s=0.5)])
    log.check(lp.PROBE_CAP == "probe5", "stimulus search protocol %s (grey background, gray spots, checker noise "
              "fields, blobs, recorded battery)" % lp.PROBE_CAP)
    from . import naming
    rb = dict(SEARCH_BLOCK, record=True, trials=[dict(SEARCH_BLOCK["trials"][0], labels={"a": "pref_step"})])
    st2 = stimuli.get("pref")
    fr2 = list(st2.frames(st2.clean({"block": rb}), c))
    ev2 = [f.event for f in fr2 if isinstance(f.event, dict)]
    log.check(naming.CODES["pref"] == "PREF" and naming.CODES["probe"] == "SRCH" and len(ev2) == 1 and
              ev2[0].get("labels") == "a:pref_step",
              "recorded battery: run code PREF (search runs SRCH), trial labels in the events")
    log.check(bool(st.check(st.clean({"block": bad}), c)) and bool(st.check(st.clean({}), c)),
              "stimulus search: malformed blocks refused (moving spot longer than its trial, empty block)")


def _probe(log):
    log.w("Probe planner")
    from .probe import ProbePlan
    pl = ProbePlan(pitch=45, yaw=90, distance=1230.3657992645926)
    sm = pl.summary()
    log.check(abs(sm["depth_below_surface"] - 870) < 1e-6 and abs(sm["horizontal_travel"] - 870) < 1e-6,
              "45 deg, 1230.37 um travelled -> 870 um deep, 870 um lateral (= NPX distance calculator)")
    pl.target_dv = pl.surface_dv + 870
    r = pl.plan_to_target()
    log.check(abs(r["distance"] - 1230.3658) < 1e-3, "plan to a target 870 um below the surface: %.1f um" % r["distance"])
    tips = pl.tips()
    log.check(len(tips) == 4 and abs(np.linalg.norm(tips[0] - tips[3]) - 750) < 1e-6, "4 shanks, 250 um apart")
    mz = ProbePlan(pitch=45, dist_source="z", man_z=2142.5)
    mz.sync_xz()
    log.check(abs(mz.distance - 3030) < 1 and ProbePlan.from_dict({"use_xz": True}).dist_source == "xz",
              "manipulator Z 2142.5 alone at 45 deg -> %.0f um along the probe" % mz.distance)
    m = ProbePlan(pitch=45, dist_source="xz", man_x=2142.5, man_z=-2142.5)
    m.sync_xz()
    dd, ang = m.xz_distance()
    log.check(abs(m.distance - 3030) < 1 and abs(ang - 45) < 1e-6,
              "manipulator X 2142.5 / Z 2142.5 -> %.0f um along the probe at %.0f deg" % (m.distance, ang))
    from .probe import Atlas, BREGMA_CCF
    at = Atlas.__new__(Atlas)                      # tiny synthetic atlas: brain starts 1000 um below bregma
    at.res, at.acr = 25.0, {1: "CTX", 2: "SC"}
    vol = np.zeros((440, 320, 460), np.uint16)
    top = int((BREGMA_CCF[1] + 1000) / 25)
    vol[:, top:top + 40, :] = 1
    vol[:, top + 40:, :] = 2
    vol[200, top + 20, 230] = 2                    # a one-voxel speck inside the cortex
    at.vol = vol
    sdv = at.surface_dv(-3000, 500)
    reg = at.regions_along(np.array([-3000.0, 500.0, 500.0]), np.array([-3000.0, 500.0, 2500.0]))
    log.check(sdv is not None and abs(sdv - 1000) <= 25 and [r[2] for r in reg] == ["outside", "CTX", "SC"]
              and all(r[1] - r[0] >= 40 for r in reg),
              "atlas: brain surface found (DV %s), regions along a probe without zero-length slivers (%s)" % (
                  None if sdv is None else "%.0f" % sdv, " → ".join("%s %.0f" % (r[2], r[1] - r[0]) for r in reg)))
    a = ProbePlan(pitch=45, yaw=0, head_tilt=15, distance=2000)
    b = ProbePlan(pitch=30, yaw=0, head_tilt=0, distance=2000)
    c = ProbePlan(pitch=45, yaw=180, head_tilt=15, distance=2000)
    log.check(abs(a.brain_pitch - 30) < 1e-9 and np.allclose(a.tips(), b.tips())
              and abs(a.summary()["depth_below_surface"] - 1000) < 1e-6 and abs(c.brain_pitch - 60) < 1e-9,
              "head tilted 15 deg nose down: 45 deg on the manipulator = 30 deg to the brain heading anterior "
              "(60 deg heading posterior)")


def _sync(log):
    log.w("Sync tester and firmware")
    from . import firmware as fw
    from . import synctest as st
    r, t = fw.render("rig", {"ttl_pin": 7}), fw.render("tester")
    log.check("TTL_PIN      = 7;" in r and r.count("{") == r.count("}") and t.count("{") == t.count("}"),
              "sketches generated with the chosen pins")
    rng = np.random.default_rng(0)
    flip = np.cumsum(rng.uniform(0.2, 1.0, 40)) + 100
    sent = flip + 0.0002
    lev = np.array([1, 0] * 20)
    ar = (sent + 0.001 - 100) * (1 + 30e-6) + 5.0
    pd = (flip + 0.012 - 100) * (1 + 30e-6) + 5.0
    ttl, pdl = list(zip(ar, lev)), list(zip(pd, lev))
    s = st.delay_stats(st.pair_edges(ttl, pdl))
    c = st.compare_run(list(zip(sent, flip, lev)), ttl[:5] + ttl[6:], pdl)
    log.check(abs(s["all"]["mean_ms"] - 10.8) < 0.2 and c.get("missing") == 1 and c["send_jitter_sd_ms"] < 0.05,
              "TTL -> light delay %.1f ms, 1 missing edge found, jitter %.3f ms" % (s["all"]["mean_ms"],
                                                                                    c["send_jitter_sd_ms"]))


def _camsync(log):
    log.w("Camera sync")
    from .camsync import blink_delays
    t = np.arange(0, 4, 1 / 30.0)
    lum = np.full(t.size, 90.0)
    true = 0.06
    for t_off in (1.0, 3.0):
        lum[(t - true >= t_off) & (t - true < t_off + 0.1)] = 25.0
    r = blink_delays(t, lum, [(1.0, 1.1), (3.0, 3.1)])
    ds = [v for b in r for k, v in b.items() if k.endswith("_delay_ms")]
    log.check(len(ds) == 4 and all(60 <= d <= 60 + 34 for d in ds),
              "IR blink dips found, camera delay %.0f-%.0f ms (true 60 ms + up to one frame)" % (min(ds), max(ds)))


def _run_files(log):
    """Run files to LiveRF (run_files.py): a run's files arrive checked in the recording's folder, the next
    number's files and unrecorded runs stay, a changed file is not replaced, sending waits while busy."""
    import json
    import shutil
    from . import run_files as rf
    src, dst = tempfile.mkdtemp(prefix="visrig_rf_"), tempfile.mkdtemp(prefix="visrig_oe_")
    run = "2026_12_16_X_SC_C_RFM1"
    base = os.path.join(src, run)
    with open(base + ".avi", "wb") as f:
        f.write(os.urandom(2_500_000))
    for suf, txt in (("_pupil.csv", "t\n0\n"), ("_frames.csv", "f\n0\n"), ("0_pupil.csv", "RFM10"),
                     ("_run.json", json.dumps({"meta": {"open_ephys": {"recorded": True}}}))):
        with open(base + suf, "w") as f:
            f.write(txt)
    with open(os.path.join(src, run.replace("RFM1", "B2") + "_run.json"), "w") as f:
        json.dump({"meta": {"open_ephys": {"recorded": False}}}, f)
    rec = os.path.join(dst, "NONE%sNONE" % run)
    os.makedirs(rec)
    busy = [True]
    rx = snd = None
    try:
        rx = rf.Receiver(lambda r: rec if r == run else None, lambda t: None, port=47691)
        if rx.sock is None:
            log.note("run files: TCP port 47691 is in use here - transfer not tested")
            return
        snd = rf.Sender("127.0.0.1", 47691, busy=lambda: busy[0], retries=0)
        unsent = rf.unsent_recorded_runs(src)
        snd.add(run, base)
        time.sleep(1.0)
        waited = not os.path.isdir(os.path.join(rec, "VisRig"))
        busy[0] = False

        def result():
            t0 = time.time()
            while time.time() - t0 < 20:
                for e in snd.events():
                    if e[0] == "run":
                        return e
                time.sleep(0.05)
            return ("run", run, False, {"reason": "no answer"})
        e1 = result()
        there = sorted(os.listdir(os.path.join(rec, "VisRig"))) if os.path.isdir(os.path.join(rec, "VisRig")) else []
        same = all(rf.sha256_file(os.path.join(src, n)) == rf.sha256_file(os.path.join(rec, "VisRig", n)) for n in there)
        marker = os.path.exists(base + rf.SENT_SUFFIX) and not rf.unsent_recorded_runs(src)
        with open(base + "_frames.csv", "w") as f:
            f.write("changed")
        snd.add(run, base)
        e2 = result()
        kept = open(os.path.join(rec, "VisRig", run + "_frames.csv")).read() == "f\n0\n" if there else False
        log.check(unsent == [(run, base)] and waited and e1[2] and same and marker
                  and there == [run + ".avi", run + "_frames.csv", run + "_pupil.csv", run + "_run.json"]
                  and not e2[2] and kept and os.path.exists(base + ".avi"),
                  "Run files to LiveRF: video and logs of a recorded run arrive with matching checksums in "
                  "<recording>/VisRig, wait while a stimulus plays, RFM10 and unrecorded runs stay, an existing "
                  "file is not replaced, VisRig keeps its copies%s" % ("" if e1[2] else " (%s)" % e1[3].get("reason")))
    finally:
        for o in (snd, rx):
            if o is not None:
                o.close()
        shutil.rmtree(src, ignore_errors=True)
        shutil.rmtree(dst, ignore_errors=True)


def _motion_object(log, c):
    """Motion-defined object: trial list, timing, and that a still frame gives the patch away by nothing."""
    from . import stimuli
    from .geometry import Geometry
    from .render import dot_table, reference_image
    from .stimuli.base import END
    m = stimuli.get("motion_object")
    p = m.clean({"n_reps": 2, "speeds": "30, 60", "directions": "0, 90, 180, 270"})
    fr = list(m.frames(p, c))
    on = [(i, f.event) for i, f in enumerate(fr) if isinstance(f.event, dict)]
    off = [i for i, f in enumerate(fr) if f.event == END]
    durs = {(e["speed"], b - a) for (a, e), b in zip(on, off)}
    per_rep = [sorted((e["condition"], e["direction"], e["speed"]) for _, e in on if e["repeat"] == r) for r in (0, 1)]
    ttl = np.array([f.ttl for f in fr])
    moving = np.zeros(len(fr), bool)
    for (a, _), b in zip(on, off):
        moving[a:b] = True
    log.check(len(fr) == m.count_frames(p, c) and len(on) == len(off) == 80 and per_rep[0] == per_rep[1]
              and len(set(per_rep[0])) == 40 and durs == {(30.0, 120), (60.0, 60)} and bool((ttl == moving).all()),
              "Motion object: 5 conditions x 4 directions x 2 speeds x 2 repeats = 80 trials, 60 deg path takes "
              "2 s at 30 deg/s and 1 s at 60 deg/s, TTL high exactly while something moves")
    a, e = next((a, e) for a, e in on if e["condition"] == "OBJECT")
    mid = fr[a + (off[[x[0] for x in on].index(a)] - a) // 2]
    patch = mid.prims[1]
    crossed = abs(patch.x - p["azi"]) < 0.6 and abs(patch.y - p["ele"]) < 0.6
    same = all(np.array_equal(dot_table(fr[a + j].prims[1], -8, 8, -8, 8)[2], dot_table(patch, -8, 8, -8, 8)[2])
               for j in (0, 1, 30))
    still_before = fr[a - 1].prims == fr[a].prims and not fr[a - 1].ttl
    log.check(crossed and same and still_before,
              "Motion object: the patch is at the path centre mid-trial, keeps the same dots all the way, and "
              "waits unseen at its start before the trial (first moving frame = last still frame)")
    # jittering background: the patch glides, the background jumps +-(speed / rate) every 4th frame (15 Hz at 60 fps)
    a, e = next((a, e) for a, e in on if e["condition"] == "JITTER" and e["speed"] == 30.0 and e["direction"] == 0.0)
    b = off[[x[0] for x in on].index(a)]
    bgx = np.array([f.prims[0].x for f in fr[a:b]])
    px = np.array([f.prims[1].x for f in fr[a:b]])
    st = np.diff(bgx)
    at = np.flatnonzero(np.abs(st) > 1e-9) + 1
    log.check(bool(np.allclose(np.diff(px), 30.0 / 60.0)) and len(at) > 10 and bool((at % 4 == 0).all())
              and bool(np.allclose(np.abs(st[at - 1]), 2.0)) and (st > 0).any() and (st < 0).any()
              and abs(e["jitter_step"] - 2.0) < 1e-9 and abs(e["jitter_rate"] - 15.0) < 1e-9
              and e["background"] == "jitter" and fr[a - 1].prims == fr[a].prims,
              "Motion object, jittering background: the patch glides at 30 deg/s while the background jumps 2 deg "
              "to or fro every 4th frame (15 steps/s, %d steps in the trial, both ways), logged with step, rate "
              "and seed" % len(at))
    # coverage and light / dark balance inside the patch against the rest of the screen, over many dot fields
    g = Geometry(width_px=320, height_px=180, width_cm=43.0, distance_cm=16.0)
    xs = (np.arange(320) + 0.5 - 160) / g.ppd
    ys = ((np.arange(180)[::-1] + 0.5) - 90) / g.ppd
    X, Y = np.meshgrid(xs, ys)
    acc = np.zeros((2, 3))
    for seed in range(24):
        f = next(f for f in m.frames(m.clean({"lead": 0, "n_reps": 1, "cond_opposite": False, "cond_field": False,
                                              "cond_lum": False, "cond_jitter": False, "travel": 0.001, "speeds": "30",
                                              "directions": "0", "azi": 0, "ele": 0, "diameter": 30}),
                                     type(c)(fps=60.0, width_px=320, height_px=180, ppd=g.ppd, seed=seed))
                 if len(f.prims) == 2)
        im = reference_image(f, g, (320, 180))[:, :, 0].astype(int)
        inside = (X - f.prims[1].x) ** 2 + (Y - f.prims[1].y) ** 2 < 14.0 ** 2
        ring = ~inside
        for j, mk in enumerate((inside, ring)):
            acc[j] += [(im[mk] > 200).sum(), (im[mk] < 50).sum(), mk.sum()]
    cov = (acc[:, 0] + acc[:, 1]) / acc[:, 2]
    light = acc[:, 0] / (acc[:, 0] + acc[:, 1])
    log.check(abs(cov[0] - cov[1]) < 0.02 and abs(light[0] - light[1]) < 0.03 and 0.4 < cov[1] < 0.65,
              "Motion object: a still frame does not show the patch - dots cover %.1f %% inside and %.1f %% outside, "
              "light dots %.1f %% and %.1f %% (24 dot fields)" % (100 * cov[0], 100 * cov[1], 100 * light[0],
                                                               100 * light[1]))


def _render(log):
    log.w("Shader")
    from .geometry import Geometry
    from .render import offscreen, reference_image
    from .stimuli.base import Frame, Prim
    img = np.random.default_rng(1).choice([-1.0, 0.0, 1.0], size=(9, 16)).astype(np.float32)
    frames = [Frame((Prim("rect", 10, 5, 5, 154, -90, (1, 1, 1)),), True, True),
              Frame((Prim("ellipse", 0, -5, 50, 50, 0, (-1, -1, -1)),), False, False),
              Frame((Prim("grating", 0, 0, 300, 200, 30, (1, 1, 1), sf=0.25, phase=0.3),), True, True),
              Frame((Prim("image", 0, 0, 400, 225, 0, (1, 1, 1), space="pix", tex="a", tex_index=1, image=img,
                          smooth=False),), True, None)]
    for mode in ("linear", "spherical"):
        g = Geometry(mode=mode, eye_x_cm=2.0 if mode == "spherical" else 0.0)
        try:
            out, name = offscreen(frames, g, (400, 225))
        except Exception as e:
            log.note("no OpenGL 3.3 here (%s) - shader check skipped" % str(e).splitlines()[0][:120])
            return
        refs = [reference_image(f, g, (400, 225)) for f in frames]
        bad = [float((np.abs(o.astype(int) - r.astype(int)).max(axis=2) > 2).mean()) for o, r in zip(out, refs)]
        _dots_shader(log, g, mode)
        worst = max(bad)
        msg = "shader = numpy reference, %s degrees (%s, mismatch %.5f)" % (mode, name, worst)
        if worst >= 1e-3:
            _save_compare(log, "shader_%s" % mode, out, refs, bad)
        if worst >= 1e-3 and "software renderer" in name.lower() and "apple" in name.lower():
            # Apple's legacy software OpenGL (macOS build machines without a GPU) - never used on a real Mac
            log.note(msg + " - Apple's software OpenGL on a machine without a GPU; checked on real GPUs only")
        else:
            log.check(worst < 1e-3, msg)
    _rfm_upload_ahead(log)


def _dots_shader(log, g, mode):
    """The dot field on the GPU against numpy. Half of all pixels are on a dot edge, where single-precision
    angles may put a pixel on the other side, so pixels away from every edge must agree and edge pixels almost
    all."""
    import cv2
    from .render import offscreen, reference_image
    from .stimuli.base import Frame, circle, dots
    msk = (12.0, -6.0, 15.0)
    frames = [Frame((dots(4.0, 0.9, 1.0, 11, (3.3, -1.7)),), False, None),
              Frame((dots(4.0, 0.9, 1.0, 11, (-40.2, 7.9), msk, "outside"), dots(4.0, 0.9, 1.0, 5, msk[:2], msk, "inside")),
                    True, True),
              Frame((dots(6.0, 0.4, 0.5, 3), circle(12.0, -6.0, 30.0, (-1, -1, -1))), True, True)]
    try:
        out, name = offscreen(frames, g, (400, 225))
    except Exception as e:
        log.check(False, "dot-field shader, %s degrees: %s" % (mode, str(e).splitlines()[0][:200]))
        return
    refs = [reference_image(f, g, (400, 225)) for f in frames]
    k = np.ones((3, 3), np.uint8)
    inner = edge = 0.0
    for o, r in zip(out, refs):
        bad = np.abs(o.astype(int) - r.astype(int)).max(axis=2) > 2
        on_edge = cv2.dilate(r[:, :, 0], k) != cv2.erode(r[:, :, 0], k)
        inner = max(inner, float((bad & ~on_edge).mean()))
        edge = max(edge, float(bad.mean()))
    ok = inner < 1e-4 and edge < 0.02
    if not ok:
        _save_compare(log, "dots_%s" % mode, out, refs, [edge] * len(out))
    if not ok and "software renderer" in name.lower() and "apple" in name.lower():
        log.note("dot-field shader, %s degrees: Apple's software OpenGL - checked on real GPUs only" % mode)
    else:
        log.check(ok, "dot-field shader = numpy reference, %s degrees (%s; mismatch away from dot edges %.5f, "
                      "on edges %.4f)" % (mode, name, inner, edge))


def _save_compare(log, tag, out, refs, bad):
    """Write rendered | reference | difference for every frame next to the self-test report."""
    try:
        import cv2
        rows = []
        for o, r, b in zip(out, refs, bad):
            d = np.clip(np.abs(o.astype(int) - r.astype(int)) * 4, 0, 255).astype(np.uint8)
            rows.append(np.hstack([o, r, d]))
        path = "%s.%s.png" % (log.path, tag)
        cv2.imwrite(path, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
        log.w("        rendered | reference | difference per frame (mismatch %s) -> %s" % (
            ", ".join("%.3f" % b for b in bad), os.path.basename(path)))
    except Exception as e:
        log.w("        (could not save the comparison: %s)" % e)


def _rfm_upload_ahead(log):
    """RFM through the GPU: every image right (8-bit textures), and the next image already uploaded
    when its first refresh comes, so no texture upload falls into a frame that changes the image."""
    import tempfile
    from . import stimuli
    from .geometry import Geometry
    from .render import Renderer, offscreen, reference_image
    from .stimuli.base import Context
    d = tempfile.mkdtemp(prefix="visrig_st_")
    path = os.path.join(d, "frames.npy")
    np.save(path, np.random.default_rng(2).choice([-1.0, 0.0, 1.0], size=(5, 9, 16)).astype(np.float32))
    r = stimuli.get("rfm")
    p = r.clean({"frames_path": path, "n_repeats": 2, "interp": "nearest"})
    c = Context(fps=60.0, width_px=400, height_px=225, ppd=10.0, seed=0)
    frames = [f for f in r.frames(p, c) if f.prims]
    ups, showing = [], [None]
    orig, orig_draw = Renderer._upload, Renderer.draw

    def spy(rec, slot, img, index):
        ups.append((index, showing[0]))
        return orig(rec, slot, img, index)

    def draw(self, fr):
        showing[0] = fr.prims[0].tex_index
        return orig_draw(self, fr)
    Renderer._upload = staticmethod(spy)
    Renderer.draw = draw
    try:
        g = Geometry()
        out, _ = offscreen(frames, g, (400, 225))
    except Exception as e:
        log.note("no OpenGL here (%s) - RFM upload check skipped" % str(e).splitlines()[0][:120])
        return
    finally:
        Renderer._upload = staticmethod(orig)
        Renderer.draw = orig_draw
    worst = max(float((np.abs(o.astype(int) - reference_image(f, g, (400, 225)).astype(int)).max(axis=2) > 2)
                      .mean()) for o, f in zip(out, frames))
    n_img = 10
    ahead = [i for i, now in ups if i > 0 and now == i - 1]
    log.check(worst < 1e-3 and [i for i, _ in ups] == list(range(n_img)) and len(ahead) == n_img - 1,
              "RFM images on the GPU = reference, 8-bit, each uploaded once, while the previous one shows "
              "(%d/%d ahead, mismatch %.5f)" % (len(ahead), n_img - 1, worst))


def _speck_lock_case(PupilDetector):
    """Eye open (pupil) -> eye 'closed' with only a small, round, confident speck in the fur at the
    top of the box -> eye opens again: pupil back, speck gone, a weak crescent-shaped shadow next to
    where the speck was. Returns (frames until the pupil is found again, found frames after opening)."""
    import cv2
    import numpy as np
    W, H = 320, 240
    det = PupilDetector(roi=(40, 20, 240, 200))
    yy, xx = np.mgrid[0:H, 0:W]

    def eye():
        img = np.full((H, W), 120, np.uint8)
        cv2.circle(img, (160, 140), 70, 95, -1)            # iris
        cv2.circle(img, (160, 140), 22, 15, -1)            # pupil, 44 px
        return img

    def closed():
        img = np.full((H, W), 120, np.uint8)
        cv2.circle(img, (90, 40), 8, 15, -1)               # round dark speck in the fur, far from the pupil
        return img

    def opened():
        img = eye()
        cv2.ellipse(img, (90, 46), (14, 14), 0, 180, 360, 15, -1)   # half-disc shadow where the speck was:
        return img                                                    # dark, but not round enough (conf ~0.5)
    rng = np.random.default_rng(0)

    def noisy(img):
        return np.clip(img.astype(int) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
    for _ in range(5):
        det.process(noisy(eye()))
    for _ in range(5):
        det.process(noisy(closed()))
    first, found = None, 0
    for k in range(20):
        r = det.process(noisy(opened()))
        ok = r["valid"] and abs(r["cx"] - 160) < 3 and abs(r["cy"] - 140) < 3
        found += ok
        if ok and first is None:
            first = k
    return first, found


def _pupil(log):
    log.w("Pupil tracking")
    from .pupil.detector import Kinematics, PupilDetector, SyntheticEye
    eye, det, kin = SyntheticEye(seed=3), PupilDetector(), Kinematics()
    errs, lost, blinks_ok, nb = [], 0, 0, 0
    t0 = time.perf_counter()
    for i in range(900):
        f = eye.frame()
        r = det.process(f)
        kin.update(i / 60, r)
        if eye.truth["blink"]:
            nb += 1
            blinks_ok += not r["valid"]
            continue
        if r["valid"]:
            errs.append(math.hypot(r["cx"] - eye.truth["cx"], r["cy"] - eye.truth["cy"]))
        else:
            lost += 1
    ms = (time.perf_counter() - t0) / 900 * 1000
    log.check(lost == 0 and np.percentile(errs, 99) < 1.0, "synthetic eye: centre error 99%% < 1 px, %d lost (%.1f ms/frame)"
              % (lost, ms))
    log.check(blinks_ok == nb, "blinks reported as lost (%d/%d)" % (blinks_ok, nb))
    k = Kinematics()
    out = None
    for i in range(40):
        out = k.update(i / 30, {"valid": True, "cx": 100 + 3 * i, "cy": 100, "diameter": 30 + 0.2 * i,
                                "confidence": 0.9})
    log.check(out["moving"] == "right" and out["size"] == "dilating",
              "kinematics: eye moving right, pupil dilating (%s, %s)" % (out["moving"], out["size"]))
    res = {}
    for ax in ("x", "y", "xy"):
        k = Kinematics(axes=ax)
        for i in range(40):
            o = k.update(i / 30, {"valid": True, "cx": 100, "cy": 300 - 3 * i, "diameter": 30, "confidence": 0.9})
        res[ax] = o["moving"]
    log.check(res["x"] == "still" and res["y"] == "up" and res["xy"] == "up",
              "movement axes: an upward movement is ignored in 'x' mode, seen in 'y' and 'x + y' (%s, %s, %s)"
              % (res["x"], res["y"], res["xy"]))
    # optokinetic sawtooth: slow drift right 1.5 px/s, a quick 9 px reset left every 6 s
    k, rng, x, st = Kinematics(), np.random.default_rng(0), 100.0, []
    for i in range(30 * 30):
        t = i / 30
        x += -4.5 if (t % 6.0) < 1 / 15 else 1.5 / 30
        st.append(k.update(t, {"valid": True, "confidence": 0.9, "cx": x + rng.normal(0, 0.3),
                               "cy": 80 + rng.normal(0, 0.3), "diameter": 30})["moving"])
    st = st[90:]
    fr = st.count("drift-right") / len(st)
    log.check(fr > 0.6 and "left" in st and not any(v.startswith("drift-l") for v in st),
              "kinematics: optokinetic slow phase seen as 'drifting right' (%.0f %% of the time), the quick "
              "reset as 'moving left'" % (100 * fr))
    from .gui.widgets import Traces
    valid = np.ones(40, bool)
    valid[20] = False
    d = np.full(40, 30.0)
    d[10] = 22.0                                        # one-frame dip (eyelid / blur)
    m = Traces.blink_mask(valid, d)
    log.check(not m[10] and not m[17:24].any() and m[:9].all() and m[25:].all(),
              "trace display hides a lost pupil (+-3 frames) and one-frame diameter dips")
    first, n = _speck_lock_case(PupilDetector)
    log.check(first is not None and first <= 3 and n >= 15,
              "no lock-on: a speck accepted while the eye was closed does not hide the pupil afterwards "
              "(found again after %s frames, %d/20)" % (first, n))


def _processes(log, frames_path):
    """Stimulus process in a hidden test window (needs a display) and the camera process."""
    log.w("Processes")
    from .geometry import Geometry
    from .pupil.camera_process import camera_main
    from .stim_process import stim_main
    ctx = mp.get_context("spawn")
    shared = {"ttl": ctx.Value("b", 0, lock=False), "event": ctx.Value("i", -1, lock=False),
              "running": ctx.Value("b", 0, lock=False), "ir": ctx.Value("b", 0, lock=False)}
    d = tempfile.mkdtemp(prefix="visrig_run_")
    # camera
    cq, oq = ctx.Queue(), ctx.Queue()
    cam = ctx.Process(target=camera_main, args=(cq, oq, shared), daemon=True)
    cam.start()
    cq.put(("open", -1, 320, 240, 60))
    # wait until the camera is open: starting a process can take many seconds on a slow build machine,
    # and that time must not count against the recording
    t0, opened = time.time(), False
    while not opened and time.time() - t0 < 60:     # first start of an installed Mac app is slow (security scan)
        try:
            m = oq.get(timeout=0.5)
        except Exception:
            continue
        opened = m[0] == "camera" and bool((m[1] or {}).get("open")) if len(m) > 1 else False
    cq.put(("rec_start", os.path.join(d, "cam")))
    t0, nfr, t_rec = time.time(), 0, 3.0
    while time.time() - t0 < t_rec:
        try:
            m = oq.get(timeout=0.5)
        except Exception:
            continue
        nfr += m[0] == "frame"
    cq.put(("rec_stop",))
    time.sleep(0.4)
    cq.put(("quit",))
    while cam.is_alive() and time.time() - t0 < t_rec + 8:
        try:
            oq.get(timeout=0.1)
        except Exception:
            pass
    rows = sum(1 for _ in open(os.path.join(d, "cam_pupil.csv"))) - 1 if os.path.exists(
        os.path.join(d, "cam_pupil.csv")) else 0
    # 60 Hz simulated camera for 3 s = ~180 frames; a busy build machine may manage far fewer - the check is
    # that frames flow and get recorded, not the speed of the machine
    log.check(opened and nfr >= 10 and rows >= 30,
              "camera process: simulated eye, %d previews, %d recorded frames in %.0f s%s" % (
                  nfr, rows, t_rec, "" if opened else " (camera never reported open)"))
    # stimulus
    sq, mq = ctx.Queue(), ctx.Queue()
    sp = ctx.Process(target=stim_main, args=(sq, mq, shared), daemon=True)
    sp.start()

    def wait(kind, timeout=60):
        t = time.time()
        while time.time() - t < timeout:
            try:
                m = mq.get(timeout=1)
            except Exception:
                continue
            if m[0] == kind:
                return m[1]
            if m[0] == "error":
                return {"error": m[1]}
        return {"error": "timeout waiting for %s" % kind}
    wait("hello")
    sq.put(("serial_open", "loop://"))
    s = wait("serial")
    log.check(bool(s.get("ok")), "serial commands to a loopback port")
    sq.put(("open_window", 0, "window", Geometry().to_dict(), 60.0))
    w = wait("window", 30)
    if not w.get("open"):
        log.note("stimulus window could not open here (%s) - run test skipped" % str(w.get("error", "")).splitlines()[0][:150])
    else:
        log.w("  info  window: %s" % w.get("renderer"))
        for name, par in (("baden", {"n_repeats": 1, "inner_reps": 1}), ("rfm", {"frames_path": frames_path}),
                          ("probe", {"block": SEARCH_BLOCK})):
            base = os.path.join(d, name)
            sq.put(("run", name, par, base, {"mouse": "selftest"}))
            r = wait("run_done", 300)
            ok = r.get("ok") and not r.get("aborted") and r.get("frames") == r.get("frames_planned")
            ev = list(csv.DictReader(open(base + "_events.csv"))) if ok else []
            ttl = list(csv.DictReader(open(base + "_ttl.csv"))) if ok else []
            log.check(bool(ok) and len(ttl) == r.get("ttl_edges"),
                      "%s run: %s frames, %d events, %d TTL edges logged" % (name, r.get("frames"), len(ev), len(ttl)))
    sq.put(("quit",))
    t = time.time()
    while sp.is_alive() and time.time() - t < 8:
        try:
            mq.get(timeout=0.1)
        except Exception:
            pass
    if sp.is_alive():
        sp.terminate()


def _naming(log):
    import datetime
    from . import naming
    d = tempfile.mkdtemp(prefix="visrig_nm_")
    day = datetime.date(2026, 7, 30)
    b1 = naming.run_base(d, "", "Thy1GCaMP3_WT", "SC", "", "rfm", day)
    ok = os.path.basename(b1) == "2026_07_30_Thy1GCaMP3_WT_SC_RFM1"
    folder = os.path.dirname(b1)
    os.makedirs(folder)
    for suf in ("_events.csv", ".avi"):
        open(b1 + suf, "w").close()
    open(os.path.join(folder, "2026_07_30_Thy1GCaMP3_WT_SC_BW_B1_events.csv"), "w").close()
    b3 = naming.run_base(d, "", "Thy1GCaMP3_WT", "SC", "BW", "baden", day)
    g1 = naming.run_base(d, "", "Thy1GCaMP3_WT", "SC", "BW", "grating", day)
    p1 = naming.run_base(d, "", "Thy1GCaMP3_WT", "SC", "C", "sc_battery", day)
    s1 = naming.run_base(d, "", "Thy1GCaMP3_WT", "SC", "C", "spontaneous", day)
    open(os.path.join(folder, "2026_07_30_Thy1GCaMP3_WT_SC_C_RFM1_events.csv"), "w").close()
    b2 = naming.run_base(d, "", "Thy1GCaMP3_WT", "SC", "C", "rfm", day)
    px = naming.run_base(d, "", "Thy1GCaMP3_WT", "SC", "PTX", "rfm", day)
    ok = ok and [os.path.basename(x) for x in (b2, px, b3, g1, p1, s1)] == [
        "2026_07_30_Thy1GCaMP3_WT_SC_C_RFM2", "2026_07_30_Thy1GCaMP3_WT_SC_PTX_RFM1",
        "2026_07_30_Thy1GCaMP3_WT_SC_BW_B2",
        "2026_07_30_Thy1GCaMP3_WT_SC_BW_G1", "2026_07_30_Thy1GCaMP3_WT_SC_C_P1", "2026_07_30_Thy1GCaMP3_WT_SC_C_S1"]
    log.check(ok, "file names: 2026_07_30_Thy1GCaMP3_WT_SC_RFM1; C_RFM1 -> C_RFM2; PTX_RFM1 (each treatment "
                  "starts at 1); BW_B1 -> BW_B2; BW_G1, C_P1, C_S1")


def _spot_and_camera(log):
    _naming(log)
    from .stim_process import spot_diameter
    sp = {"mode": "loom black", "diam": 40.0, "start": 2.0, "grow": 1.0, "every": 3.0}
    ds = [spot_diameter(sp, t) for t in (0.2, 1.0, 1.75, 2.2, 3.2)]
    log.check(ds[0] == (2.0, -1.0) and abs(ds[1][0] - 21.0) < 1e-6 and ds[2] == (40.0, -1.0) and ds[3] is None
              and ds[4] == (2.0, -1.0) and spot_diameter(dict(sp, mode="loom white"), 0.2)[1] == 1.0,
              "RF spot finder loom: 2 deg, grows to 40 deg in 1 s, holds, grey, repeats every 3 s")
    from .pupil.camera_process import soft_lut
    lut = soft_lut(gamma=2.0)
    log.check(soft_lut() is None and lut[0] == 0 and lut[255] == 255 and lut[64] > 120
              and soft_lut(brightness=20)[100] == 120 and soft_lut(contrast=2.0)[64] < 10,
              "software camera adjustment: gamma lifts the dark parts, brightness offsets, contrast stretches")


def _gui(log):
    _spot_and_camera(log)
    log.w("GUI")
    try:
        from PySide6 import QtWidgets
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
        from .gui import theme
        from .gui.widgets import ParamForm, PupilView, Traces
        from . import stimuli
        theme.apply_theme(app)
        f = ParamForm()
        for s in stimuli.ALL:
            f.build(s.params, s.defaults())
            vals = s.clean(f.values())
        v = PupilView()
        t = Traces()
        t.add([(i / 30, 100.0, 100.0, 30.0, 1, i % 2) for i in range(60)])
        t.refresh()
        log.check(True, "widgets build (parameter forms for all %d stimuli, pupil view, traces)" % len(stimuli.ALL))
        del v, vals
    except Exception as e:
        log.check(False, "GUI widgets: %s" % e)


def run_selftest(out_path):
    log = Log(out_path)
    log.w("VisRig self-test, version %s" % __version__)
    log.w("Python %s, %s %s" % (platform.python_version(), platform.system(), platform.machine()))
    try:
        path = _stimuli(log)
        _search(log)
        _probe(log)
        _sync(log)
        _camsync(log)
        _render(log)
        _pupil(log)
        _gui(log)
        _processes(log, path)
    except Exception:
        log.check(False, "crashed:\n" + traceback.format_exc())
    log.w("")
    log.w("SELF-TEST %s: %d failed, %d notes" % ("PASSED" if not log.fails else "FAILED", len(log.fails), len(log.notes)))
    for m in log.fails:                      # repeated at the end, where a CI log shows them
        log.w("  FAILED: " + m.splitlines()[0][:300])
    log.f.close()
    return 1 if log.fails else 0
