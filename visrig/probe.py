"""Angled Neuropixels insertion: geometry (like NPX_angled_distance_calculator.xlsx) and an
optional Allen CCF atlas lookup (a simpler Pinpoint).

Coordinates are stereotaxic, relative to bregma, in micrometres:
    AP  + anterior      ML  + right      DV  + down (below bregma level)

The probe enters the brain at (entry AP, entry ML, surface DV) and travels `distance` along
its axis. Its direction is given by
    pitch - angle from horizontal (90 = straight down, 0 = horizontal), as in the spreadsheet;
    yaw   - which way the tip travels seen from above: 0 = anterior, 90 = right, 180 = posterior,
            270 = left.
The 4 shanks of an NP2.0 probe lie side by side in the probe plane: horizontal, perpendicular to
the travel direction (roll 0), shank 0 on the left when looking along the travel direction.

The mouse's head is often not level: head_tilt is the skull's pitch on the rig, nose down positive
(rotation about the ML axis). pitch / yaw are what you set on the manipulator, i.e. relative to the
rig; everything else (coordinates, depth, the atlas) is in the brain's own frame. With the tip
travelling anterior, a 45 deg manipulator angle and the nose 15 deg down make 30 deg to the brain.

Spreadsheet equivalents (yaw along the X axis), with the angle to the brain: lateral X = d cos(pitch), depth Z = d sin(pitch);
for a target at lateral X: Z = X tan(pitch), d = X / cos(pitch).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import urllib.request
from dataclasses import asdict, dataclass, fields

import numpy as np


@dataclass
class ProbePlan:
    entry_ap: float = -3800.0       # um from bregma
    entry_ml: float = 500.0
    surface_dv: float = 800.0        # brain surface at the entry point, um below bregma
    pitch: float = 45.0              # deg from horizontal, as set on the manipulator (rig frame)
    yaw: float = 90.0                # deg, 0 anterior, 90 right (rig frame)
    head_tilt: float = 0.0           # deg, the skull pitched nose down (+) / nose up (-) on the rig
    roll: float = 0.0                # deg, rotation of the shank plane about the probe axis
    distance: float = 1230.0         # um travelled along the probe (manipulator readout)
    dist_source: str = "distance"    # "distance" travelled, manipulator "z" only, or manipulator "xz"
    use_xz: bool = False             # (old settings: True = "xz")
    man_x: float = 0.0               # um, manipulator X readout, zeroed at the brain surface
    man_z: float = 0.0               # um, manipulator Z readout, zeroed at the brain surface
    n_shanks: int = 4
    shank_pitch: float = 250.0       # um between shanks
    tip_length: float = 175.0        # um from the tip to the lowest site (check the probe datasheet)
    span_start: float = 0.0          # recorded sites: from this many um above the lowest site ...
    span_length: float = 720.0       # ... over this length (96 channels per shank x 15 um rows / 2 columns)
    target_ap: float = -3800.0
    target_ml: float = 1000.0
    target_dv: float = 1600.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        d = dict(d or {})
        if d.get("use_xz") and "dist_source" not in d:
            d["dist_source"] = "xz"
        return cls(**{k: v for k, v in d.items() if k in names})

    # ------------------------------------------------------------------ vectors
    def direction(self):
        """Unit vector along the probe, tip-wards, in the brain's frame (AP, ML, DV)."""
        p, y = math.radians(self.pitch), math.radians(self.yaw)
        ap, ml, dv = math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)
        t = math.radians(self.head_tilt)          # rig -> skull: undo the nose-down rotation about ML
        return np.array([ap * math.cos(t) + dv * math.sin(t), ml, -ap * math.sin(t) + dv * math.cos(t)])

    def brain_angles(self):
        """(pitch, yaw) of the probe relative to the brain (skull horizontal), degrees."""
        d = self.direction()
        return (math.degrees(math.asin(max(-1.0, min(1.0, d[2])))),
                math.degrees(math.atan2(d[1], d[0])) % 360.0)

    @property
    def brain_pitch(self):
        return self.brain_angles()[0]

    def width_axis(self):
        """Unit vector across the shanks (towards higher shank numbers)."""
        d = self.direction()
        y = math.radians(self.brain_angles()[1])
        w = np.array([-math.sin(y), math.cos(y), 0.0])           # horizontal, perpendicular to travel (right)
        if abs(d[2]) > 0.9999:                                     # straight down: keep the horizontal axis
            pass
        r = math.radians(self.roll)
        return w * math.cos(r) + np.cross(d, w) * math.sin(r)

    def entry(self):
        return np.array([self.entry_ap, self.entry_ml, self.surface_dv])

    def shank_offsets(self):
        n = max(1, int(self.n_shanks))
        return [(i - (n - 1) / 2.0) * self.shank_pitch for i in range(n)]

    def tips(self):
        """Tip position of every shank (the reference shank-centre line ends at entry + distance*dir)."""
        c = self.entry() + self.distance * self.direction()
        w = self.width_axis()
        return [c + o * w for o in self.shank_offsets()]

    def span(self, shank):
        """(bottom, top) of the recorded sites of one shank."""
        tip = self.tips()[shank]
        d = self.direction()
        b = tip - (self.tip_length + self.span_start) * d
        t = b - self.span_length * d
        return b, t

    def xz_distance(self):
        """Distance travelled from the manipulator's X (horizontal) and Z (vertical) readouts, zeroed at the
        brain surface, and the angle they imply (should match the manipulator angle)."""
        x, z = abs(self.man_x), abs(self.man_z)
        return math.hypot(x, z), (math.degrees(math.atan2(z, x)) if x or z else math.nan)

    def z_distance(self):
        """Distance travelled from the manipulator's Z (vertical) readout alone, zeroed at the brain surface:
        the manipulator moves along its own axis at `pitch`, so d = Z / sin(pitch) and X = Z / tan(pitch)."""
        p = math.radians(self.pitch)
        if math.sin(p) <= 1e-6:
            return math.nan, math.nan
        z = abs(self.man_z)
        return z / math.sin(p), z / math.tan(p)

    def sync_xz(self):
        if self.dist_source == "xz":
            self.distance = self.xz_distance()[0]
        elif self.dist_source == "z":
            d = self.z_distance()[0]
            if math.isfinite(d):
                self.distance = d

    # ------------------------------------------------------------------ readouts
    def summary(self):
        """Numbers as in the spreadsheet: depth below the surface, horizontal travel."""
        d = self.distance
        p = math.radians(self.brain_pitch)
        tip = self.entry() + d * self.direction()
        return {"depth_below_surface": d * math.sin(p), "horizontal_travel": d * math.cos(p),
                "tip_ap": tip[0], "tip_ml": tip[1], "tip_dv": tip[2],
                "lowest_site_depth": (d - self.tip_length) * math.sin(p)}

    def plan_to_target(self):
        """Distance and entry point that bring the shank-centre tip line to the target, keeping the angles
        and the surface depth. Returns dict or raises ValueError."""
        p = math.radians(self.brain_pitch)
        if math.sin(p) <= 1e-6:
            raise ValueError("the probe must point downwards in the brain to reach a depth")
        dz = self.target_dv - self.surface_dv
        if dz <= 0:
            raise ValueError("target is above the brain surface")
        L = dz / math.sin(p)
        e = np.array([self.target_ap, self.target_ml, self.target_dv]) - L * self.direction()
        return {"distance": L, "entry_ap": e[0], "entry_ml": e[1], "horizontal_travel": L * math.cos(p)}

    @staticmethod
    def table_mode1(pitch, xs):
        """Spreadsheet mode 1: X target -> (Z, distance)."""
        p = math.radians(pitch)
        return [(x, x * math.tan(p), x / math.cos(p)) for x in xs]

    @staticmethod
    def table_mode2(pitch, ds):
        """Spreadsheet mode 2: distance -> (X, Z)."""
        p = math.radians(pitch)
        return [(d, d * math.cos(p), d * math.sin(p)) for d in ds]


# ====================================================================== Allen CCF atlas
ATLAS_URL = ("http://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/"
             "ccf_2017/annotation_25.nrrd")
TREE_URL = "http://api.brain-map.org/api/v2/structure_graph_download/1.json"
# bregma in CCF micrometres (AP from the front, DV from the top, ML from the left) - as used by IBL
BREGMA_CCF = (5400.0, 332.0, 5739.0)


def read_nrrd(path):
    """Minimal NRRD reader (raw or gzip, little endian), enough for the Allen annotation volumes."""
    with open(path, "rb") as f:
        header = {}
        line = f.readline()
        if not line.startswith(b"NRRD"):
            raise ValueError("not an NRRD file")
        while True:
            line = f.readline()
            if line in (b"\n", b"\r\n", b""):
                break
            s = line.decode("ascii", "replace").strip()
            if s.startswith("#") or ":" not in s:
                continue
            k, v = s.split(":", 1)
            header[k.strip().lower()] = v.strip().lstrip("=").strip()
        data = f.read()
    sizes = [int(x) for x in header["sizes"].split()]
    types = {"uint32": "<u4", "unsigned int": "<u4", "uint16": "<u2", "unsigned short": "<u2", "uint8": "u1",
             "uchar": "u1", "unsigned char": "u1", "int32": "<i4", "int": "<i4", "int16": "<i2", "short": "<i2"}
    dt = np.dtype(types[header["type"].lower()])
    if header.get("encoding", "raw").lower() in ("gzip", "gz"):
        data = gzip.decompress(data)
    arr = np.frombuffer(data, dtype=dt, count=int(np.prod(sizes)))
    return arr.reshape(sizes[::-1]).transpose(), header           # NRRD is fastest-axis first


class Atlas:
    """Allen CCF annotation (25 um) with structure names. Volume axes: AP, DV, ML (CCF)."""

    def __init__(self, folder):
        self.folder = folder
        vol, hdr = read_nrrd(os.path.join(folder, "annotation_25.nrrd"))
        self.vol = vol
        self.res = 25.0
        with open(os.path.join(folder, "structure_graph.json"), encoding="utf-8") as f:
            tree = json.load(f)
        self.names, self.acr, self.color, self.parent = {}, {}, {}, {}

        def walk(n, parent=None):
            i = int(n["id"])
            self.names[i], self.acr[i] = n.get("name", ""), n.get("acronym", "")
            self.color[i] = "#" + str(n.get("color_hex_triplet", "999999"))
            self.parent[i] = parent
            for c in n.get("children", []) or []:
                walk(c, i)
        roots = tree.get("msg", tree) if isinstance(tree, dict) else tree
        for r in roots if isinstance(roots, list) else [roots]:
            walk(r)

    @staticmethod
    def available(folder):
        return all(os.path.exists(os.path.join(folder, f)) for f in ("annotation_25.nrrd", "structure_graph.json"))

    @staticmethod
    def download(folder, progress=None):
        os.makedirs(folder, exist_ok=True)
        for url, name in ((TREE_URL, "structure_graph.json"), (ATLAS_URL, "annotation_25.nrrd")):
            dst = os.path.join(folder, name)
            tmp = dst + ".part"

            def hook(blocks, bs, total, name=name):
                if progress and total > 0:
                    progress(name, min(1.0, blocks * bs / total))
            urllib.request.urlretrieve(url, tmp, hook)
            os.replace(tmp, dst)

    # ------------------------------------------------------------------ lookups
    def to_index(self, ap, ml, dv):
        """Stereotaxic (um from bregma) -> voxel index (AP, DV, ML)."""
        bap, bdv, bml = BREGMA_CCF
        return (int(round((bap - ap) / self.res)), int(round((bdv + dv) / self.res)),
                int(round((bml + ml) / self.res)))

    def region_at(self, ap, ml, dv):
        i, j, k = self.to_index(ap, ml, dv)
        s = self.vol.shape
        if not (0 <= i < s[0] and 0 <= j < s[1] and 0 <= k < s[2]):
            return 0
        return int(self.vol[i, j, k])

    def label(self, rid):
        return self.acr.get(rid, "outside") if rid else "outside"

    def regions_along(self, a, b, step=20.0, min_len=40.0):
        """[(from_um, to_um, acronym)] along the segment a -> b (distances from a). Each sample stands for
        `step` um; runs shorter than `min_len` (a probe grazing a border) are merged into their neighbours."""
        L = float(np.linalg.norm(b - a))
        n = max(2, int(math.ceil(L / step)) + 1)
        edges = np.linspace(0.0, L, n)
        mids = (edges[:-1] + edges[1:]) / 2
        runs = []
        for lo, hi, m in zip(edges[:-1], edges[1:], mids):
            lab = self.label(self.region_at(*(a + (b - a) * (m / L if L > 0 else 0))))
            if runs and runs[-1][2] == lab:
                runs[-1][1] = hi
            else:
                runs.append([lo, hi, lab])
        changed = True
        while changed and len(runs) > 1:            # absorb slivers into the longer neighbour, then re-merge
            changed = False
            i = min(range(len(runs)), key=lambda k: runs[k][1] - runs[k][0])
            if runs[i][1] - runs[i][0] < min_len:
                j = i - 1 if i == len(runs) - 1 or (i > 0 and runs[i - 1][1] - runs[i - 1][0]
                                                    >= runs[i + 1][1] - runs[i + 1][0]) else i + 1
                lo, hi = min(runs[i][0], runs[j][0]), max(runs[i][1], runs[j][1])
                runs[j][0], runs[j][1] = lo, hi
                del runs[i]
                k = 0
                while k < len(runs) - 1:
                    if runs[k][2] == runs[k + 1][2]:
                        runs[k][1] = runs[k + 1][1]
                        del runs[k + 1]
                    else:
                        k += 1
                changed = True
        return [tuple(x) for x in runs]

    def surface_dv(self, ap, ml):
        """DV (um below bregma level) of the top of the brain at this AP / ML, or None outside the atlas."""
        i, j, k = self.to_index(ap, ml, 0.0)
        s = self.vol.shape
        if not (0 <= i < s[0] and 0 <= k < s[2]):
            return None
        col = np.flatnonzero(self.vol[i, :, k])
        if not len(col):
            return None
        return float(col[0] * self.res - BREGMA_CCF[1])

    def coronal(self, ap):
        """Annotation slice at this AP: (2-D array DV x ML, extent in stereotaxic um (ml0, ml1, dv0, dv1))."""
        i = int(round((BREGMA_CCF[0] - ap) / self.res))
        i = max(0, min(self.vol.shape[0] - 1, i))
        sl = self.vol[i]
        bap, bdv, bml = BREGMA_CCF
        return sl, (-bml, self.vol.shape[2] * self.res - bml, -bdv, self.vol.shape[1] * self.res - bdv)

    def sagittal(self, ml):
        k = int(round((BREGMA_CCF[2] + ml) / self.res))
        k = max(0, min(self.vol.shape[2] - 1, k))
        sl = self.vol[:, :, k].T                                    # DV x AP (AP from the front)
        bap, bdv, bml = BREGMA_CCF
        return sl, (bap, bap - self.vol.shape[0] * self.res, -bdv, self.vol.shape[1] * self.res - bdv)

    def rgb_slice(self, sl):
        """Colour an annotation slice with the Allen colours (H x W x 3 uint8)."""
        ids = np.unique(sl)
        lut = {}
        for i in ids:
            c = self.color.get(int(i), "#000000") if i else "#000000"
            lut[int(i)] = [int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]
        out = np.zeros(sl.shape + (3,), np.uint8)
        for i, c in lut.items():
            out[sl == i] = c
        edge = np.zeros(sl.shape, bool)
        edge[:-1] |= sl[:-1] != sl[1:]
        edge[:, :-1] |= sl[:, :-1] != sl[:, 1:]
        out[edge & (sl > 0)] = (out[edge & (sl > 0)] * 0.55).astype(np.uint8)
        return out


def atlas_dir():
    from .settings import config_dir
    return os.path.join(config_dir(), "atlas")
