"""Run names in the lab's convention:

    <date>_<genotype>_<area>_<treatment>_<stimulus code><n>     e.g. 2026_07_30_Thy1GCaMP3_WT_SC_C_RFM1

date YYYY_MM_DD; treatment C (control), BW (backwash) or a drug name, left out when empty;
stimulus codes B (Baden), G (grating), RFM, S (spontaneous), P (SC battery / project_stimulus), MO (motion-defined object),
SRCH (LiveRF stimulus search, one run per block), PREF (LiveRF recorded battery);
n counts the runs of that stimulus for this animal and treatment: C_B1, C_B2, then PTX_B1 ...
Each animal's runs go into <data folder>/<date>_<genotype>[_<mouse ID>]/ and n is counted there.
"""
from __future__ import annotations

import datetime
import os
import re

CODES = {"baden": "B", "grating": "G", "rfm": "RFM", "spontaneous": "S", "sc_battery": "P", "motion_object": "MO",
         "sync_test": "SYNC", "pupil_only": "PUP",
         "probe": "SRCH", "pref": "PREF"}


def clean(s):
    """Keep letters, digits, '-', '_' and '.'; spaces become '_'."""
    s = "_".join(str(s or "").split())
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s).strip("_")


def day_string(day=None):
    return (day or datetime.date.today()).strftime("%Y_%m_%d")


def animal_folder(data_dir, genotype, mouse="", day=None):
    parts = [day_string(day), clean(genotype) or "genotype"]
    if clean(mouse):
        parts.append(clean(mouse))
    return os.path.join(data_dir, "_".join(parts))


def next_number(folder, prefix):
    """1 + the highest n among files named <prefix><n>... in the folder (prefix = the run name without the
    number, e.g. 2026_07_30_Thy1GCaMP3_WT_SC_PTX_B), so every treatment starts again at 1."""
    pat = re.compile(r"^%s(\d+)(?=[_.])" % re.escape(prefix), re.IGNORECASE)
    best = 0
    try:
        names = os.listdir(folder)
    except OSError:
        return 1
    for f in names:
        m = pat.match(f)
        if m:
            best = max(best, int(m.group(1)))
    return best + 1


def run_name(genotype, area, treatment, code, n, day=None):
    parts = [day_string(day), clean(genotype) or "genotype", clean(area) or "area"]
    if clean(treatment):
        parts.append(clean(treatment))
    parts.append("%s%d" % (code, n))
    return "_".join(parts)


def run_base(data_dir, mouse, genotype, area, treatment, stim_name, day=None):
    """Full path without suffix for the next run of this stimulus: <folder>/<run name>."""
    folder = animal_folder(data_dir, genotype, mouse, day)
    code = CODES.get(stim_name, clean(stim_name).upper()[:6] or "X")
    prefix = run_name(genotype, area, treatment, code, 0, day)[:-1]
    n = next_number(folder, prefix)
    return os.path.join(folder, run_name(genotype, area, treatment, code, n, day))
