"""Probe tab: angled insertion planner (distance calculator + a simpler Pinpoint)."""
from __future__ import annotations

import math
import threading

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..probe import Atlas, ProbePlan, atlas_dir
from . import theme
from .theme import button

SHANK_COLORS = ["#1f9fd6", "#2e9e6a", "#d08a12", "#c8463f", "#7b5cd6", "#16a3a3", "#b0487a", "#5d6b80"]


class SliceView(QtWidgets.QWidget):
    """Coronal, sagittal or top view in stereotaxic um, with the atlas slice when loaded."""

    def __init__(self, mode, parent=None):
        super().__init__(parent)
        self.mode = mode
        self.plan = None
        self.atlas = None
        self.img = None
        self.img_ext = None
        self._slice_key = None
        self.setMinimumSize(260, 220)

    def set_data(self, plan, atlas):
        self.plan, self.atlas = plan, atlas
        if atlas is not None and self.mode != "top":
            tip = np.mean(plan.tips(), axis=0)
            key = (self.mode, int(round(tip[0] / 25)) if self.mode == "coronal" else int(round(tip[1] / 25)))
            if key != self._slice_key:
                self._slice_key = key
                sl, ext = atlas.coronal(tip[0]) if self.mode == "coronal" else atlas.sagittal(tip[1])
                rgb = np.ascontiguousarray(atlas.rgb_slice(sl))
                h, w = rgb.shape[:2]
                self.img = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
                self.img_ext = ext
        else:
            self.img = None
            self._slice_key = None
        self.update()

    # axes: returns (horizontal value, vertical value) of a 3-D point (AP, ML, DV)
    def _hv(self, p):
        if self.mode == "coronal":
            return p[1], p[2]                    # ML right, DV down
        if self.mode == "sagittal":
            return -p[0], p[2]                   # anterior to the left
        return p[1], -p[0]                       # top view: ML right, anterior up

    def _img_rect(self):
        e = self.img_ext
        if self.mode == "coronal":
            return e[0], e[1], e[2], e[3]
        return -e[0], -e[1], e[2], e[3]

    def _range(self):
        pts = [self._hv(self.plan.entry())] + [self._hv(t) for t in self.plan.tips()]
        pts.append(self._hv(np.array([self.plan.target_ap, self.plan.target_ml, self.plan.target_dv])))
        pts.append((0.0, 0.0))
        hs, vs = [q[0] for q in pts], [q[1] for q in pts]
        pad = 1000
        h0, h1, v0, v1 = min(hs) - pad, max(hs) + pad, min(vs) - pad, max(vs) + pad
        if h1 - h0 < 4000:
            c = (h0 + h1) / 2
            h0, h1 = c - 2000, c + 2000
        if v1 - v0 < 3000:
            c = (v0 + v1) / 2
            v0, v1 = c - 1500, c + 1500
        return h0, h1, v0, v1

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor("#0b1224"))
        title = {"coronal": "Coronal (at the tips' AP)", "sagittal": "Sagittal (at the tips' ML)",
                 "top": "Top view"}[self.mode]
        if self.plan is None:
            return
        h0, h1, v0, v1 = self._range()
        m = 24
        s = min((self.width() - 2 * m) / max(h1 - h0, 1), (self.height() - 2 * m) / max(v1 - v0, 1))
        ox = (self.width() - (h1 - h0) * s) / 2 - h0 * s
        oy = (self.height() - (v1 - v0) * s) / 2 - v0 * s

        def P(h, v):
            return QtCore.QPointF(ox + h * s, oy + v * s)
        if self.img is not None:                  # sagittal image columns run anterior (left) -> posterior
            a0, a1, b0, b1 = self._img_rect()
            p.save()
            p.setClipRect(self.rect())
            p.drawImage(QtCore.QRectF(P(a0, b0), P(a1, b1)), self.img)
            p.restore()
        # grid every mm
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 35), 1))
        f = p.font()
        f.setPointSize(8)
        p.setFont(f)
        for k in range(int(math.floor(h0 / 1000)), int(math.ceil(h1 / 1000)) + 1):
            p.drawLine(P(k * 1000, v0), P(k * 1000, v1))
        for k in range(int(math.floor(v0 / 1000)), int(math.ceil(v1 / 1000)) + 1):
            p.drawLine(P(h0, k * 1000), P(h1, k * 1000))
        # bregma level and bregma
        p.setPen(QtGui.QPen(QtGui.QColor(theme.GOLD), 1, QtCore.Qt.DashLine))
        if self.mode != "top":
            p.drawLine(P(h0, 0), P(h1, 0))
        p.setBrush(QtGui.QColor(theme.GOLD))
        p.setPen(QtCore.Qt.NoPen)
        p.drawEllipse(P(0, 0), 4, 4)
        pl = self.plan
        # target
        t = self._hv(np.array([pl.target_ap, pl.target_ml, pl.target_dv]))
        p.setPen(QtGui.QPen(QtGui.QColor("#ff5577"), 2))
        p.setBrush(QtCore.Qt.NoBrush)
        q = P(*t)
        p.drawLine(q + QtCore.QPointF(-7, -7), q + QtCore.QPointF(7, 7))
        p.drawLine(q + QtCore.QPointF(-7, 7), q + QtCore.QPointF(7, -7))
        # shanks
        d = pl.direction()
        w = pl.width_axis()
        for i, (off, tip) in enumerate(zip(pl.shank_offsets(), pl.tips())):
            ent = pl.entry() + off * w
            top = ent - 600 * d
            col = QtGui.QColor(SHANK_COLORS[i % len(SHANK_COLORS)])
            p.setPen(QtGui.QPen(QtGui.QColor(220, 225, 235), 1.2))
            p.drawLine(P(*self._hv(top)), P(*self._hv(tip)))
            b, tt = pl.span(i)
            p.setPen(QtGui.QPen(col, 4, QtCore.Qt.SolidLine, QtCore.Qt.FlatCap))
            p.drawLine(P(*self._hv(b)), P(*self._hv(tt)))
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(col)
            p.drawEllipse(P(*self._hv(tip)), 3, 3)
        # entry point
        p.setPen(QtGui.QPen(QtGui.QColor("white"), 1.5))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawEllipse(P(*self._hv(pl.entry())), 5, 5)
        lab = {"coronal": "ML (right +) / DV", "sagittal": "AP (anterior ←) / DV", "top": "ML / AP (anterior ↑)"}
        foot = lab[self.mode] + "  ·  grid 1 mm  ·  ● bregma"
        fm = p.fontMetrics()
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(11, 18, 36, 210))
        p.drawRoundedRect(QtCore.QRectF(2, 2, fm.horizontalAdvance(title) + 10, 18), 4, 4)
        fw = fm.horizontalAdvance(foot) + 10
        p.drawRoundedRect(QtCore.QRectF(self.width() - fw - 2, self.height() - 20, fw, 18), 4, 4)
        p.setPen(QtGui.QColor("#dfe6f0"))
        p.drawText(QtCore.QRectF(7, 3, self.width() - 12, 16), QtCore.Qt.AlignLeft, title)
        p.drawText(QtCore.QRectF(6, self.height() - 19, self.width() - 12, 16), QtCore.Qt.AlignRight, foot)


class ProbeTab(QtWidgets.QWidget):
    changed = QtCore.Signal()
    atlas_progress = QtCore.Signal(str, float)
    atlas_done = QtCore.Signal(object, str)

    def __init__(self, plan: ProbePlan, parent=None):
        super().__init__(parent)
        self.plan = plan
        self.atlas = None
        self._building = True
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QWidget()
        left.setMaximumWidth(470)
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 6, 0)
        self.sp = {}

        def spin(key, lo, hi, dec=0, suf=" µm", step=50.0, tip=""):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setSuffix(suf)
            s.setSingleStep(step)
            s.setValue(float(getattr(plan, key)))
            if tip:
                s.setToolTip(tip)
            s.valueChanged.connect(self._changed)
            self.sp[key] = s
            return s
        g = QtWidgets.QGroupBox("Insertion")
        f = QtWidgets.QFormLayout(g)
        f.addRow("Entry AP (from bregma)", spin("entry_ap", -9000, 6000, tip="+ anterior"))
        f.addRow("Entry ML", spin("entry_ml", -6000, 6000, tip="+ right"))
        f.addRow("Brain surface DV at entry", spin("surface_dv", -2000, 8000, tip="below bregma level, + down"))
        f.addRow("Angle from horizontal", spin("pitch", 0, 90, 1, "°", 1.0, "90 = straight down, as in the spreadsheet"))
        f.addRow("Direction (top view)", spin("yaw", -360, 360, 1, "°", 5.0,
                                              "which way the tip travels: 0 anterior, 90 right, 180 posterior, 270 left"))
        f.addRow("Shank plane roll", spin("roll", -180, 180, 1, "°", 5.0, "0 = shanks side by side, horizontal"))
        f.addRow("<b>Distance travelled</b>", spin("distance", 0, 12000, 0, " µm", 10.0,
                                                   "manipulator readout from the brain surface"))
        ll.addWidget(g)
        self.lbl_out = QtWidgets.QLabel()
        self.lbl_out.setTextFormat(QtCore.Qt.RichText)
        self.lbl_out.setWordWrap(True)
        self.lbl_out.setStyleSheet("background:white; border:1px solid %s; border-radius:6px; padding:6px" % theme.LINE)
        ll.addWidget(self.lbl_out)
        g = QtWidgets.QGroupBox("Plan to a target")
        f = QtWidgets.QFormLayout(g)
        f.addRow("Target AP", spin("target_ap", -9000, 6000))
        f.addRow("Target ML", spin("target_ml", -6000, 6000))
        f.addRow("Target DV", spin("target_dv", -2000, 8000))
        f.addRow(button("Set entry + distance for this target", slot=self._to_target,
                        tip="keeps the angles and the surface depth"))
        ll.addWidget(g)
        g = QtWidgets.QGroupBox("Probe (NP2.0 4-shank)")
        f = QtWidgets.QFormLayout(g)
        f.addRow("Shanks", spin("n_shanks", 1, 8, 0, "", 1.0))
        f.addRow("Shank spacing", spin("shank_pitch", 0, 2000, 0, " µm", 10.0))
        f.addRow("Tip to lowest site", spin("tip_length", 0, 1000, 0, " µm", 5.0, "check the probe datasheet"))
        f.addRow("Recorded span starts above lowest site", spin("span_start", 0, 10000, 0, " µm", 15.0))
        f.addRow("Recorded span length", spin("span_length", 0, 10000, 0, " µm", 15.0,
                                              "e.g. 96 channels per shank = 48 rows x 15 µm = 720 µm"))
        ll.addWidget(g)
        ll.addStretch(1)
        lay.addWidget(left)
        # right: views + atlas + spreadsheet tables
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(6, 0, 0, 0)
        hb = QtWidgets.QHBoxLayout()
        self.b_atlas = button("Load Allen atlas", slot=self._load_atlas,
                              tip="Allen CCF 2017, 25 µm annotation (~30 MB, downloaded once)")
        hb.addWidget(self.b_atlas)
        self.lbl_atlas = QtWidgets.QLabel("No atlas: schematic views only")
        self.lbl_atlas.setProperty("muted", True)
        hb.addWidget(self.lbl_atlas, 1)
        rl.addLayout(hb)
        grid = QtWidgets.QGridLayout()
        self.v_cor, self.v_sag, self.v_top = SliceView("coronal"), SliceView("sagittal"), SliceView("top")
        grid.addWidget(self.v_cor, 0, 0)
        grid.addWidget(self.v_sag, 0, 1)
        grid.addWidget(self.v_top, 1, 0)
        self.tbl = QtWidgets.QTableWidget(0, 3)
        self.tbl.setHorizontalHeaderLabels(["Distance travelled (µm)", "Horizontal (µm)", "Depth (µm)"])
        self.tbl.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.tbl.verticalHeader().setVisible(False)
        tw = QtWidgets.QWidget()
        twl = QtWidgets.QVBoxLayout(tw)
        twl.setContentsMargins(0, 0, 0, 0)
        tl = QtWidgets.QLabel("Distance calculator (spreadsheet mode 2, at this angle)")
        tl.setProperty("muted", True)
        twl.addWidget(tl)
        twl.addWidget(self.tbl)
        grid.addWidget(tw, 1, 1)
        rl.addLayout(grid, 1)
        lay.addWidget(right, 1)
        self.atlas_progress.connect(lambda n, f: self.lbl_atlas.setText("downloading %s … %d %%" % (n, f * 100)))
        self.atlas_done.connect(self._atlas_loaded)
        self._building = False
        if Atlas.available(atlas_dir()):
            QtCore.QTimer.singleShot(500, self._load_atlas)
        self._changed()

    # ------------------------------------------------------------------ logic
    def _changed(self, *a):
        if self._building:
            return
        for k, s in self.sp.items():
            v = s.value()
            setattr(self.plan, k, int(v) if k == "n_shanks" else v)
        pl = self.plan
        sm = pl.summary()
        rows = ["<b>Depth below surface %.0f µm</b> &nbsp; horizontal travel %.0f µm" % (
            sm["depth_below_surface"], sm["horizontal_travel"]),
            "Lowest site %.0f µm below the surface" % sm["lowest_site_depth"]]
        for i, tip in enumerate(pl.tips()):
            reg = ""
            if self.atlas is not None:
                b, t = pl.span(i)
                tip_r = self.atlas.label(self.atlas.region_at(*tip))
                spans = self.atlas.regions_along(b, t)
                reg = " &nbsp; tip in <b>%s</b>; recorded: %s" % (tip_r, " → ".join(
                    "%s (%.0f)" % (lab, hi - lo) for lo, hi, lab in spans))
            rows.append("<span style='color:%s'>■</span> shank %d tip AP %.0f, ML %.0f, DV %.0f%s" % (
                SHANK_COLORS[i % len(SHANK_COLORS)], i, tip[0], tip[1], tip[2], reg))
        self.lbl_out.setText("<br>".join(rows))
        for v in (self.v_cor, self.v_sag, self.v_top):
            v.set_data(pl, self.atlas)
        ds = [0, 500, 1000, 1500, 2000, 2500, pl.distance]
        tab = ProbePlan.table_mode2(pl.pitch, ds)
        self.tbl.setRowCount(len(tab))
        for r, row in enumerate(tab):
            for c, v in enumerate(row):
                it = QtWidgets.QTableWidgetItem("%.0f" % v)
                if r == len(tab) - 1:
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                self.tbl.setItem(r, c, it)
        self.changed.emit()

    def _to_target(self):
        try:
            r = self.plan.plan_to_target()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Probe", str(e))
            return
        self._building = True
        self.sp["distance"].setValue(r["distance"])
        self.sp["entry_ap"].setValue(r["entry_ap"])
        self.sp["entry_ml"].setValue(r["entry_ml"])
        self._building = False
        self._changed()

    def summary_text(self):
        sm = self.plan.summary()
        return "%.0f° · %.0f µm travelled → depth %.0f µm" % (self.plan.pitch, self.plan.distance,
                                                             sm["depth_below_surface"])

    def meta(self):
        d = {"plan": self.plan.to_dict(), "summary": self.plan.summary(),
             "tips": [list(map(float, t)) for t in self.plan.tips()]}
        if self.atlas is not None:
            d["regions"] = []
            for i, tip in enumerate(self.plan.tips()):
                b, t = self.plan.span(i)
                d["regions"].append({"shank": i, "tip": self.atlas.label(self.atlas.region_at(*tip)),
                                     "recorded": self.atlas.regions_along(b, t)})
        return d

    # ------------------------------------------------------------------ atlas
    def _load_atlas(self):
        folder = atlas_dir()
        if not Atlas.available(folder):
            r = QtWidgets.QMessageBox.question(
                self, "Allen atlas", "Download the Allen CCF 2017 annotation (25 µm, ~30 MB) and the structure "
                "names from the Allen Institute into\n%s ?" % folder)
            if r != QtWidgets.QMessageBox.Yes:
                return
        self.b_atlas.setEnabled(False)
        self.lbl_atlas.setText("loading atlas…")

        def work():
            try:
                if not Atlas.available(folder):
                    Atlas.download(folder, lambda n, f: self.atlas_progress.emit(n, f))
                self.atlas_done.emit(Atlas(folder), "")
            except Exception as e:
                self.atlas_done.emit(None, str(e))
        threading.Thread(target=work, daemon=True).start()

    def _atlas_loaded(self, atlas, err):
        self.b_atlas.setEnabled(True)
        if atlas is None:
            self.lbl_atlas.setText("atlas not loaded: %s" % err)
            return
        self.atlas = atlas
        self.b_atlas.setText("Atlas loaded")
        self.b_atlas.setEnabled(False)
        self.lbl_atlas.setText("Allen CCF 2017 (25 µm). Bregma at CCF (5400, 332, 5739) µm, no stereotaxic "
                               "scaling - treat regions near borders as approximate.")
        self._changed()
