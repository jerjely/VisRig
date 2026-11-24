"""SC battery (project_stimulus.psyexp): small and large sweeps, sweep speeds, white/black blinks,
black/white looms (centred and offset), for every row of a location table (stim_sequence.xlsx).

Order per row, as in the PsychoPy flow:
  blank | 2 x small sweep | blank | sweep at each speed | blank | 2 x large sweep | blank |
  2 x white blink | blank | 2 x black blink | blank | 2 x black loom | 2 x black loom offset |
  blank | 2 x white loom | 2 x white loom offset
with a short blank after every presentation. The whole table is repeated (8 x by default).

TTL high and photodiode white exactly while the stimulus is on screen. Fixed compared with the old
file: the black blink's TTL and photodiode stayed on for 2 s after a 0.5 s blink (the patch used the
sweep duration), and the offset looms never sent their TTL (the code checked the other routine's
circle) - here every presentation is marked the same way.
"""
from __future__ import annotations

import csv
import os

from .base import END, Frame, Param, Stimulus, circle, hold, parse_color, parse_floats

P = Param

COLUMNS = ["stimID", "azi", "ele", "stimColor", "moveSpeedDegPerSec", "moveTravelWidthDeg", "smallMoveDiameterDeg",
           "largeMoveDiameterDeg", "blinkDiameterDeg", "blinkDurSec", "growStartDiameterDeg", "growEndDiameterDeg",
           "growDurSec", "repeatsPerStim", "shortISIsec", "longISIsec", "notes"]
DEFAULT_ROW = {"stimID": "loc01", "azi": 20, "ele": -5, "stimColor": "black", "moveSpeedDegPerSec": 25,
               "moveTravelWidthDeg": 100, "smallMoveDiameterDeg": 5, "largeMoveDiameterDeg": 50,
               "blinkDiameterDeg": 50, "blinkDurSec": 0.5, "growStartDiameterDeg": 2, "growEndDiameterDeg": 50,
               "growDurSec": 1, "repeatsPerStim": 2, "shortISIsec": 1, "longISIsec": 5, "notes": "example row"}


def save_table(path, rows):
    """Write rows as .xlsx (same layout as stim_sequence.xlsx) or .csv."""
    cols = list(COLUMNS)
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    if os.path.splitext(path)[1].lower() == ".csv":
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        return
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(cols)
    for r in rows:
        ws.append([r.get(c, None) for c in cols])
    wb.save(path)


def load_table(path):
    """Rows of a stim_sequence table (.xlsx or .csv) as dicts. Empty path -> the built-in example row."""
    if not path:
        return [dict(DEFAULT_ROW)]
    ext = os.path.splitext(path)[1].lower()
    rows = []
    if ext in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.worksheets[0]
        it = ws.iter_rows(values_only=True)
        head = [str(h).strip() if h is not None else "" for h in next(it)]
        for r in it:
            if r is None or all(v is None or str(v).strip() == "" for v in r):
                continue
            rows.append({h: v for h, v in zip(head, r) if h})
        wb.close()
    else:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if any(str(v).strip() for v in r.values()):
                    rows.append(r)
    if not rows:
        raise ValueError("no rows in %s" % path)
    return rows


def _num(v):
    try:
        return v is not None and str(v).strip() != "" and float(v) == float(v)
    except (TypeError, ValueError):
        return False


def _f(row, key, default):
    v = row.get(key, None)
    try:
        return default if v is None or str(v).strip() == "" else float(v)
    except ValueError:
        return default


class SCBattery(Stimulus):
    name = "sc_battery"
    label = "SC battery (sweeps, blinks, looms)"
    description = "Sweeps, sweep speeds, blinks and looms at each location of a table - as project_stimulus.psyexp."
    params = [
        P("locations", "Locations", "table", [dict(DEFAULT_ROW)],
          "one row per location (stim_sequence.xlsx layout); load / save .xlsx, or set azi / ele with the RF spot "
          "finder below", group="Locations"),
        P("table_timing", "Use repeatsPerStim / shortISIsec / longISIsec from the table", "bool", False,
          "off = the timing of the old PsychoPy file (2 presentations, 0.5 s and 1 s blanks), which ignored "
          "these columns", group="Timing"),
        P("n_reps", "Repeats of the table", "int", 8, minimum=1, maximum=1000, group="Locations"),
        P("inner_reps", "Presentations of each stimulus", "int", 2, minimum=1, maximum=50, group="Locations"),
        P("speeds", "Sweep speeds (deg/s)", "floats", [10.0, 20.0, 30.0, 40.0, 50.0], group="Sweeps"),
        P("blank", "Blank between blocks (s)", "float", 1.0, minimum=0, group="Timing"),
        P("blank_short", "Blank after each presentation (s)", "float", 0.5, minimum=0, group="Timing"),
        P("loom_hold", "Loom: hold at start and end (s)", "float", 0.5, minimum=0, group="Looms"),
        P("loom_offset", "Offset looms: azimuth shift (deg)", "float", -20.0, "old file: azi - 20",
          group="Looms"),
        P("blocks", "Blocks to run", "str", "small,speeds,large,blink_white,blink_black,loom_black,loom_white",
          "remove names to skip blocks", group="Locations"),
    ]

    def clean(self, values):
        out = super().clean(values)
        rows = []
        for r in out.get("locations") or []:
            if isinstance(r, dict) and any(str(v).strip() for v in r.values() if v is not None):
                rows.append(dict(r))
        out["locations"] = rows
        return out

    def check(self, p, ctx):
        rows = p.get("locations") or []
        if not rows:
            return ["the location table is empty"]
        bad = [str(r.get("stimID", i + 1)) for i, r in enumerate(rows)
               if not _num(r.get("azi")) or not _num(r.get("ele"))]
        if bad:
            return ["location table: azi / ele missing or not a number in row(s) %s" % ", ".join(bad)]
        return []

    def frames(self, p, ctx):
        rows = p["locations"] or [dict(DEFAULT_ROW)]
        blocks = {b.strip() for b in str(p["blocks"]).split(",") if b.strip()}
        dt = ctx.dt
        state = {"k": 0, "short": ctx.n(p["blank_short"])}

        def blank(n):
            ev = END if state["k"] else None
            return hold(n, (), False, False, ev, "blank")

        def present(frames_fn, ev, lab):
            first = True
            for prims in frames_fn():
                yield Frame(prims, True, True, ev if first else None, lab)
                first = False
            state["k"] += 1
            yield from blank(state["short"])

        for rep in range(p["n_reps"]):
            for ri, row in enumerate(rows):
                sid = str(row.get("stimID", "row%d" % (ri + 1)))
                azi, ele = _f(row, "azi", 0.0), _f(row, "ele", 0.0)
                col = parse_color(row.get("stimColor", "black"))
                speed = _f(row, "moveSpeedDegPerSec", 25.0)
                travel = _f(row, "moveTravelWidthDeg", 100.0)
                d_small, d_large = _f(row, "smallMoveDiameterDeg", 5.0), _f(row, "largeMoveDiameterDeg", 50.0)
                d_blink, blink_dur = _f(row, "blinkDiameterDeg", 50.0), _f(row, "blinkDurSec", 0.5)
                g0, g1, gdur = _f(row, "growStartDiameterDeg", 2.0), _f(row, "growEndDiameterDeg", 50.0), \
                    _f(row, "growDurSec", 1.0)
                base = {"stimID": sid, "row": ri, "repeat": rep}
                reps = p["inner_reps"]
                n_blank = ctx.n(p["blank"])
                state["short"] = ctx.n(p["blank_short"])
                if p["table_timing"]:
                    reps = int(round(_f(row, "repeatsPerStim", reps)))
                    n_blank = ctx.n(_f(row, "longISIsec", p["blank"]))
                    state["short"] = ctx.n(_f(row, "shortISIsec", p["blank_short"]))

                def sweep(diam, spd):
                    x0, x1 = azi - travel / 2.0, azi + travel / 2.0
                    nf = ctx.n(travel / spd) if spd > 0 else 0

                    def gen():
                        for i in range(nf):
                            yield (circle(min(x0 + spd * i * dt, x1), ele, diam, col),)
                    return gen, nf

                def blink(color):
                    nf = ctx.n(blink_dur)

                    def gen():
                        for _ in range(nf):
                            yield (circle(azi, ele, d_blink, color),)
                    return gen

                def loom(color, x):
                    h = p["loom_hold"]
                    nf = ctx.n(h + gdur + h)

                    def gen():
                        for i in range(nf):
                            t = i * dt
                            if t < h:
                                s = g0
                            elif t < h + gdur:
                                s = g0 + (g1 - g0) * ((t - h) / gdur)
                            else:
                                s = g1
                            yield (circle(x, ele, s, color),)
                    return gen

                yield from blank(n_blank)
                if "small" in blocks:
                    for i in range(reps):
                        g, nf = sweep(d_small, speed)
                        yield from present(g, dict(base, stimType="SMALL_MOVE", azi=azi, ele=ele, speed=speed,
                                                   diameter=d_small, color=row.get("stimColor", "black"),
                                                   duration=nf * dt, inner=i), "small sweep %s" % sid)
                    yield from blank(n_blank)
                if "speeds" in blocks:
                    for s in parse_floats(p["speeds"]):
                        g, nf = sweep(d_small, s)
                        yield from present(g, dict(base, stimType="SMALL_MOVE_SPEED", azi=azi, ele=ele, speed=s,
                                                   diameter=d_small, color=row.get("stimColor", "black"),
                                                   duration=nf * dt), "sweep %g deg/s" % s)
                    yield from blank(n_blank)
                if "large" in blocks:
                    for i in range(reps):
                        g, nf = sweep(d_large, speed)
                        yield from present(g, dict(base, stimType="LARGE_MOVE", azi=azi, ele=ele, speed=speed,
                                                   diameter=d_large, color=row.get("stimColor", "black"),
                                                   duration=nf * dt, inner=i), "large sweep %s" % sid)
                    yield from blank(n_blank)
                if "blink_white" in blocks:
                    for i in range(reps):
                        yield from present(blink((1.0, 1.0, 1.0)), dict(
                            base, stimType="BLINK_WHITE", azi=azi, ele=ele, diameter=d_blink, duration=blink_dur,
                            inner=i), "white blink")
                    yield from blank(n_blank)
                if "blink_black" in blocks:
                    for i in range(reps):
                        yield from present(blink((-1.0, -1.0, -1.0)), dict(
                            base, stimType="BLINK_BLACK", azi=azi, ele=ele, diameter=d_blink, duration=blink_dur,
                            inner=i), "black blink")
                    yield from blank(n_blank)
                loom_info = dict(start_diameter=g0, end_diameter=g1, grow_duration=gdur,
                                 duration=2 * p["loom_hold"] + gdur)
                for name, colr, last in (("loom_black", (-1.0, -1.0, -1.0), False),
                                         ("loom_white", (1.0, 1.0, 1.0), True)):
                    if name not in blocks:
                        continue
                    tag = "LOOM_BLACK" if colr[0] < 0 else "LOOM_WHITE"
                    for i in range(reps):
                        yield from present(loom(colr, azi), dict(base, stimType=tag, azi=azi, ele=ele, inner=i,
                                                                 **loom_info), tag.lower().replace("_", " "))
                    xo = azi + p["loom_offset"]
                    for i in range(reps):
                        yield from present(loom(colr, xo), dict(base, stimType=tag + "_OFFSET", azi=xo, ele=ele,
                                                                inner=i, **loom_info),
                                           tag.lower().replace("_", " ") + " offset")
                    if not last and "loom_white" in blocks:
                        yield from blank(n_blank)
        yield Frame((), False, False, END, "end")
