"""Widgets: stimulus parameter form, live pupil view, pupil traces."""
from __future__ import annotations

import collections
import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import theme


# ---------------------------------------------------------------------- parameter form
class ParamForm(QtWidgets.QWidget):
    """Form built from a stimulus' Param list. changed() fires on every edit."""
    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.top = QtWidgets.QVBoxLayout()
        outer.addLayout(self.top)
        self.lay = QtWidgets.QHBoxLayout()
        outer.addLayout(self.lay)
        outer.addStretch(1)
        self.columns = 2
        self.editors = {}
        self.widgets = {}
        self.params = []

    def build(self, params, values):
        for lay in (self.top, self.lay):
            while lay.count():
                it = lay.takeAt(0)
                w = it.widget()
                if w is not None:
                    w.hide()
                    w.deleteLater()
        colw = []
        for _ in range(self.columns):
            cw = QtWidgets.QWidget()
            QtWidgets.QVBoxLayout(cw).setContentsMargins(0, 0, 0, 0)
            self.lay.addWidget(cw, 1, QtCore.Qt.AlignTop)
            colw.append(cw)
        self.editors, self.widgets, self.params = {}, {}, params
        groups = collections.OrderedDict()
        for p in params:
            groups.setdefault(p.group or "Settings", []).append(p)
        cols = [0] * self.columns                 # rows used per column: put each group in the shortest one
        for g, ps in groups.items():
            wide = any(p.kind == "table" for p in ps)
            box = QtWidgets.QGroupBox(g)
            if wide:                                   # tables get the full width, above the columns
                vb = QtWidgets.QVBoxLayout(box)
                fl = QtWidgets.QFormLayout()
                fl.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldsStayAtSizeHint)
                for p in ps:
                    ed = self._editor(p, values.get(p.key, p.default))
                    if p.tip:
                        ed.setToolTip(p.tip)
                    if p.kind == "table":
                        vb.addWidget(ed)
                    else:
                        ed.setMinimumWidth(320 if p.kind in ("file", "floats", "str") else 140)
                        lab = QtWidgets.QLabel(p.label)
                        lab.setToolTip(p.tip)
                        fl.addRow(lab, ed)
                vb.addLayout(fl)
                self.top.addWidget(box)
                continue
            form = QtWidgets.QFormLayout(box)
            form.setLabelAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldsStayAtSizeHint)
            for p in ps:
                ed = self._editor(p, values.get(p.key, p.default))
                lab = QtWidgets.QLabel(p.label)
                if p.tip:
                    lab.setToolTip(p.tip)
                    ed.setToolTip(p.tip)
                ed.setMinimumWidth(320 if p.kind in ("file", "floats", "str") else 140)
                self.widgets[p.key] = ed
                form.addRow(lab, ed)
            c = cols.index(min(cols))
            colw[c].layout().addWidget(box)
            cols[c] += len(ps) + 2

    def _editor(self, p, v):
        if p.kind == "float":
            e = QtWidgets.QDoubleSpinBox()
            e.setRange(p.minimum, p.maximum)
            e.setDecimals(p.decimals)
            e.setSingleStep(p.step)
            e.setValue(float(v))
            e.valueChanged.connect(self.changed)
            get = e.value
        elif p.kind == "int":
            e = QtWidgets.QSpinBox()
            e.setRange(int(max(p.minimum, -2 ** 31)), int(min(p.maximum, 2 ** 31 - 1)))
            e.setValue(int(v))
            e.valueChanged.connect(self.changed)
            get = e.value
        elif p.kind == "bool":
            e = QtWidgets.QCheckBox()
            e.setChecked(bool(v))
            e.toggled.connect(self.changed)
            get = e.isChecked
        elif p.kind == "choice":
            e = QtWidgets.QComboBox()
            e.addItems(list(p.choices))
            if v in p.choices:
                e.setCurrentText(v)
            e.currentTextChanged.connect(self.changed)
            get = e.currentText
        elif p.kind == "file":
            e = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(e)
            h.setContentsMargins(0, 0, 0, 0)
            le = QtWidgets.QLineEdit(str(v or ""))
            le.setPlaceholderText("(none)")
            b = QtWidgets.QPushButton("Browse…")

            def browse(_=False, le=le, p=p):
                flt = "Frames (*.npy)" if "npy" in (p.tip + p.label) else "Tables (*.xlsx *.xlsm *.csv);;All files (*)"
                path, _ = QtWidgets.QFileDialog.getOpenFileName(self, p.label, le.text() or "", flt)
                if path:
                    le.setText(path)
            b.clicked.connect(browse)
            le.textChanged.connect(self.changed)
            h.addWidget(le, 1)
            h.addWidget(b)
            get = le.text
        elif p.kind == "table":
            e = LocationTable(v)
            e.changed.connect(self.changed)
            get = e.rows
            self.widgets[p.key] = e
        elif p.kind == "floats":
            e = QtWidgets.QLineEdit(", ".join("%g" % x for x in v) if isinstance(v, (list, tuple)) else str(v))
            e.textChanged.connect(self.changed)
            get = e.text
        else:
            e = QtWidgets.QLineEdit(str(v))
            e.textChanged.connect(self.changed)
            get = e.text
        self.editors[p.key] = get
        return e

    def values(self):
        return {k: g() for k, g in self.editors.items()}


# ---------------------------------------------------------------------- location table
class LocationTable(QtWidgets.QWidget):
    """Editable stim_sequence table: one row per location. Load / save .xlsx like the PsychoPy file."""
    changed = QtCore.Signal()
    selected = QtCore.Signal(int)

    def __init__(self, rows, parent=None):
        super().__init__(parent)
        from ..stimuli.sc_battery import COLUMNS
        self.cols = list(COLUMNS)
        for r in rows or []:
            for k in r:
                if k not in self.cols:
                    self.cols.append(k)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.t = QtWidgets.QTableWidget(0, len(self.cols))
        self.t.setHorizontalHeaderLabels(self.cols)
        self.t.verticalHeader().setDefaultSectionSize(24)
        self.t.setMinimumHeight(120)
        self.t.setMaximumHeight(200)
        self.t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.t.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.t.itemChanged.connect(lambda *_: self.changed.emit())
        self.t.currentCellChanged.connect(lambda r, *_: self.selected.emit(r))
        lay.addWidget(self.t)
        hb = QtWidgets.QHBoxLayout()
        for txt, fn in (("+ Row", self._add), ("Duplicate", self._dup), ("Remove", self._remove),
                        ("Load .xlsx / .csv…", self._load), ("Save as…", self._save)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            hb.addWidget(b)
        hb.addStretch(1)
        self.info = QtWidgets.QLabel("")
        self.info.setProperty("muted", True)
        hb.addWidget(self.info)
        lay.addLayout(hb)
        self.set_rows(rows)

    def set_rows(self, rows):
        self.t.blockSignals(True)
        self.t.setRowCount(0)
        for r in rows or []:
            self._append(r)
        self.t.blockSignals(False)
        if self.t.rowCount():
            self.t.selectRow(0)
        self.changed.emit()

    def _append(self, r):
        i = self.t.rowCount()
        self.t.insertRow(i)
        for c, k in enumerate(self.cols):
            v = r.get(k, "")
            txt = "" if v is None else ("%g" % v if isinstance(v, float) else str(v))
            self.t.setItem(i, c, QtWidgets.QTableWidgetItem(txt))

    def rows(self):
        out = []
        for i in range(self.t.rowCount()):
            r = {}
            for c, k in enumerate(self.cols):
                it = self.t.item(i, c)
                txt = it.text().strip() if it else ""
                if txt == "":
                    r[k] = None
                    continue
                try:
                    f = float(txt)
                    r[k] = int(f) if f.is_integer() and "." not in txt else f
                except ValueError:
                    r[k] = txt
            out.append(r)
        return out

    def current(self):
        return self.t.currentRow()

    def set_cell(self, row, key, value):
        if 0 <= row < self.t.rowCount() and key in self.cols:
            self.t.item(row, self.cols.index(key)).setText("%g" % value if isinstance(value, float) else str(value))

    def _add(self):
        from ..stimuli.sc_battery import DEFAULT_ROW
        rows = self.rows()
        r = dict(rows[-1] if rows else DEFAULT_ROW)
        r["stimID"] = "loc%02d" % (len(rows) + 1)
        self.t.blockSignals(True)
        self._append(r)
        self.t.blockSignals(False)
        self.t.selectRow(self.t.rowCount() - 1)
        self.changed.emit()

    def _dup(self):
        i = self.t.currentRow()
        rows = self.rows()
        if 0 <= i < len(rows):
            r = dict(rows[i])
            r["stimID"] = "%s_copy" % r.get("stimID", "loc")
            self.t.blockSignals(True)
            self._append(r)
            self.t.blockSignals(False)
            self.changed.emit()

    def _remove(self):
        i = self.t.currentRow()
        if i >= 0:
            self.t.removeRow(i)
            self.changed.emit()

    def _load(self):
        from ..stimuli.sc_battery import load_table
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Location table", "",
                                                        "Tables (*.xlsx *.xlsm *.csv);;All files (*)")
        if not path:
            return
        try:
            rows = load_table(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "VisRig", "Could not read %s:\n%s" % (path, e))
            return
        for r in rows:
            for k in r:
                if k not in self.cols:
                    self.cols.append(k)
        self.t.setColumnCount(len(self.cols))
        self.t.setHorizontalHeaderLabels(self.cols)
        self.set_rows(rows)
        self.info.setText("loaded %s" % path.replace("\\", "/").split("/")[-1])

    def _save(self):
        from ..stimuli.sc_battery import save_table
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save location table", "stim_sequence.xlsx",
                                                        "Excel (*.xlsx);;CSV (*.csv)")
        if path:
            save_table(path, self.rows())
            self.info.setText("saved %s" % path.replace("\\", "/").split("/")[-1])


# ---------------------------------------------------------------------- RF spot finder
class ScreenMap(QtWidgets.QWidget):
    """The stimulus screen in degrees: grid, the table's locations and a spot you can drag."""
    moved = QtCore.Signal(float, float)
    enter = QtCore.Signal()                 # Enter / Return pressed: use the spot position

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 240)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.ext = (85.0, 48.0)          # half width / height (deg)
        self.spot = [20.0, -5.0, 5.0]   # azi, ele, diameter
        self.locs = []                   # [(id, azi, ele, selected)]
        self.pd = None

    def set_extent(self, half_w, half_h):
        self.ext = (half_w, half_h)
        self.update()

    def _tf(self):
        hw, hh = self.ext
        m = 18
        s = min((self.width() - 2 * m) / (2 * hw), (self.height() - 2 * m) / (2 * hh))
        cx, cy = self.width() / 2, self.height() / 2
        return s, cx, cy

    def to_px(self, a, e):
        s, cx, cy = self._tf()
        return QtCore.QPointF(cx + a * s, cy - e * s)

    def to_deg(self, p):
        s, cx, cy = self._tf()
        return (p.x() - cx) / s, -(p.y() - cy) / s

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor("#0b1224"))
        hw, hh = self.ext
        s, cx, cy = self._tf()
        scr = QtCore.QRectF(self.to_px(-hw, hh), self.to_px(hw, -hh))
        p.fillRect(scr, QtGui.QColor("#7f7f7f"))
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 60), 1))
        for d in range(-180, 181, 10):
            if -hw <= d <= hw:
                p.drawLine(self.to_px(d, -hh), self.to_px(d, hh))
            if -hh <= d <= hh:
                p.drawLine(self.to_px(-hw, d), self.to_px(hw, d))
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 140), 1))
        p.drawLine(self.to_px(0, -hh), self.to_px(0, hh))
        p.drawLine(self.to_px(-hw, 0), self.to_px(hw, 0))
        p.setPen(QtGui.QColor("#dfe6f0"))
        f = p.font()
        f.setPointSize(8)
        p.setFont(f)
        for d in range(-80, 81, 20):
            if -hw <= d <= hw:
                p.drawText(self.to_px(d, -hh) + QtCore.QPointF(-8, 13), "%d" % d)
        for d in range(-40, 41, 20):
            if -hh <= d <= hh:
                p.drawText(self.to_px(-hw, d) + QtCore.QPointF(-17, 4), "%d" % d)
        if self.pd:
            x, y, dd = self.pd
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor("#000000"))
            p.drawEllipse(self.to_px(x, y), dd / 2 * s, dd / 2 * s)
        for lid, a, e, sel in self.locs:
            p.setPen(QtGui.QPen(QtGui.QColor(theme.GOLD if sel else "#ffffff"), 2 if sel else 1))
            p.setBrush(QtCore.Qt.NoBrush)
            q = self.to_px(a, e)
            p.drawEllipse(q, 5, 5)
            p.drawText(q + QtCore.QPointF(7, -6), str(lid))
        a, e, d = self.spot
        p.setPen(QtGui.QPen(QtGui.QColor(theme.ACCENT), 2))
        p.setBrush(QtGui.QColor(31, 159, 214, 90))
        p.drawEllipse(self.to_px(a, e), max(3.0, d / 2 * s), max(3.0, d / 2 * s))
        p.setPen(QtGui.QColor("white"))
        p.drawText(QtCore.QRectF(6, 2, self.width() - 12, 16), QtCore.Qt.AlignRight,
                   "spot azi %.1f  ele %.1f  (%.0f deg)" % (a, e, d))

    def _set_from(self, pos):
        a, e = self.to_deg(pos)
        hw, hh = self.ext
        a = max(-hw, min(hw, a))
        e = max(-hh, min(hh, e))
        if QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ShiftModifier:
            a, e = round(a), round(e)
        else:
            a, e = round(a * 2) / 2, round(e * 2) / 2
        self.spot[0], self.spot[1] = a, e
        self.update()
        self.moved.emit(a, e)

    def mousePressEvent(self, ev):
        self.setFocus()
        self._set_from(ev.position())

    def mouseMoveEvent(self, ev):
        if ev.buttons() & QtCore.Qt.LeftButton:
            self._set_from(ev.position())

    def keyPressEvent(self, ev):
        step = 5.0 if ev.modifiers() & QtCore.Qt.ShiftModifier else 1.0
        d = {QtCore.Qt.Key_Left: (-step, 0), QtCore.Qt.Key_Right: (step, 0), QtCore.Qt.Key_Up: (0, step),
             QtCore.Qt.Key_Down: (0, -step)}.get(ev.key())
        if ev.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.enter.emit()
            return
        if d is None:
            return super().keyPressEvent(ev)
        self.spot[0] += d[0]
        self.spot[1] += d[1]
        self.update()
        self.moved.emit(self.spot[0], self.spot[1])


# ---------------------------------------------------------------------- pupil view
class PupilView(QtWidgets.QWidget):
    """Camera preview with the fitted ellipse, centre, ROI and (optionally) the threshold mask.
    Drag a rectangle on the picture to set the region of interest (full-frame pixels)."""
    roi_drawn = QtCore.Signal(tuple)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.img = None
        self.mask = None
        self.scale = 1.0
        self.res = None
        self.roi_mode = False
        self.drag = None
        self.message = "Camera off"
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.CrossCursor)
        self.setToolTip("Drag a box around the eye to set the region the pupil is searched in")

    def set_frame(self, d):
        a = d["img"]
        h, w = a.shape[:2]
        self.img = QtGui.QImage(a.data, w, h, a.strides[0], QtGui.QImage.Format_Grayscale8).copy()
        m = d.get("mask")
        if m is not None:
            rgba = np.zeros((m.shape[0], m.shape[1], 4), np.uint8)
            rgba[m > 0] = (255, 60, 40, 110)
            self.mask = QtGui.QImage(rgba.data, m.shape[1], m.shape[0], m.shape[1] * 4,
                                     QtGui.QImage.Format_RGBA8888).copy()
        else:
            self.mask = None
        self.scale = d["scale"]
        self.res = d["res"]
        self.update()

    def clear(self, msg="Camera off"):
        self.img, self.res, self.message = None, None, msg
        self.update()

    def _target(self):
        if self.img is None:
            return QtCore.QRectF(self.rect())
        iw, ih = self.img.width(), self.img.height()
        s = min(self.width() / iw, self.height() / ih)
        w, h = iw * s, ih * s
        return QtCore.QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _to_frame(self, pos):
        """widget point -> full camera frame pixels"""
        r = self._target()
        sx = r.width() / self.img.width()
        return ((pos.x() - r.x()) / sx / self.scale, (pos.y() - r.y()) / sx / self.scale)

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#0b1224"))
        if self.img is None:
            p.setPen(QtGui.QColor("#9fb3cc"))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, self.message)
            return
        r = self._target()
        p.drawImage(r, self.img)
        if self.mask is not None:
            p.drawImage(r, self.mask)
        k = r.width() / self.img.width() * self.scale        # frame px -> widget px
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        res = self.res or {}
        roi = res.get("roi")
        if roi:
            x, y, w, h = roi
            pen = QtGui.QPen(QtGui.QColor(theme.GOLD), 1.5, QtCore.Qt.DashLine)
            p.setPen(pen)
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawRect(QtCore.QRectF(r.x() + x * k, r.y() + y * k, w * k, h * k))
        if res.get("valid"):
            cx, cy = r.x() + res["cx"] * k, r.y() + res["cy"] * k
            p.save()
            p.translate(cx, cy)
            p.rotate(res.get("angle", 0.0))
            p.setPen(QtGui.QPen(QtGui.QColor(theme.ACCENT), 2))
            p.drawEllipse(QtCore.QPointF(0, 0), res.get("ax1", res["diameter"]) * k / 2,
                          res.get("ax2", res["diameter"]) * k / 2)
            p.restore()
            p.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1.2))
            p.drawLine(QtCore.QPointF(cx - 6, cy), QtCore.QPointF(cx + 6, cy))
            p.drawLine(QtCore.QPointF(cx, cy - 6), QtCore.QPointF(cx, cy + 6))
        elif res:
            p.setPen(QtGui.QColor(theme.BAD))
            p.drawText(r.adjusted(8, 6, 0, 0), QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop, "pupil not found")
        if roi and self.img is not None and roi[2] * self.scale >= self.img.width() - 2 and not self.roi_mode \
                and not self.drag:
            self._hint(p, r, "No ROI yet - drag a box around the eye with the mouse")
        if self.drag:
            p.setPen(QtGui.QPen(QtGui.QColor(theme.GOLD), 2))
            p.drawRect(QtCore.QRectF(self.drag[0], self.drag[1]).normalized())
        if self.roi_mode and not self.drag:
            self._hint(p, r, "Drag a box around the eye")

    @staticmethod
    def _hint(p, r, text):
        """One line on a dark band at the bottom of the picture (elided if the picture is narrow)."""
        fm = p.fontMetrics()
        band = QtCore.QRectF(r.x(), r.bottom() - fm.height() - 8, r.width(), fm.height() + 8)
        p.fillRect(band, QtGui.QColor(11, 18, 36, 190))
        p.setPen(QtGui.QColor(theme.GOLD))
        p.drawText(band.adjusted(8, 0, -8, 0), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                   fm.elidedText(text, QtCore.Qt.ElideRight, int(band.width() - 16)))

    def mousePressEvent(self, ev):
        # drag a box anywhere on the picture to set the ROI (the Draw ROI button does the same)
        if self.img is not None and ev.button() == QtCore.Qt.LeftButton:
            self.drag = [ev.position(), ev.position()]

    def mouseMoveEvent(self, ev):
        if self.drag:
            self.drag[1] = ev.position()
            self.update()

    def mouseReleaseEvent(self, ev):
        if self.drag:
            a, b = self._to_frame(self.drag[0]), self._to_frame(self.drag[1])
            self.drag = None
            self.roi_mode = False
            x0, y0 = min(a[0], b[0]), min(a[1], b[1])
            w, h = abs(a[0] - b[0]), abs(a[1] - b[1])
            if w > 8 and h > 8:
                self.roi_drawn.emit((int(x0), int(y0), int(w), int(h)))
            self.update()


# ---------------------------------------------------------------------- screen preview
class ScreenPreview(QtWidgets.QWidget):
    """Small copy of the stimulus screen, redrawn here from the description the stimulus process sends
    (~12 Hz) with the numpy reference renderer - the stimulus loop never reads pixels back."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.img = None
        self.geom = None
        self.size_px = None
        self.tex = {}                      # last small image per texture name (sent only when it changes)
        self.info = "Open the stimulus window (Rig setup) to see the screen here"
        self.ttl = 0
        self.setMinimumSize(320, 180)

    def set_geometry(self, g):
        self.geom = g

    def show_frame(self, d):
        if self.geom is None:
            return
        import dataclasses
        from ..render import reference_image
        from ..stimuli.base import Frame
        size = d.get("size") or (self.geom.width_px, self.geom.height_px)
        sw, sh = size
        aspect = sw / float(sh)
        W = int(max(160, min(640, self.width())))
        if any(pr.kind == "dots" for pr in d.get("prims", [])):
            W = min(W, 320)                  # dot fields cost more to redraw here; the screen itself is unaffected
        H = int(round(W / aspect))
        k = W / float(sw)
        prims = []
        for pr in d.get("prims", []):
            if pr.kind == "image":
                if pr.image is not None:
                    self.tex[pr.tex] = pr.image
                img = self.tex.get(pr.tex)
                if img is None:
                    continue
                pr = dataclasses.replace(pr, image=img)
            if pr.space == "pix":            # pixel prims: scale to the preview size
                pr = dataclasses.replace(pr, x=pr.x * k, y=pr.y * k, w=pr.w * k, h=pr.h * k)
            prims.append(pr)
        g = self.geom
        try:
            a = reference_image(Frame(tuple(prims), False, d.get("pd")), g, (W, H))
        except Exception as e:                # never let a preview problem disturb the app
            self.info = "preview: %s" % e
            self.update()
            return
        a = np.ascontiguousarray(a)
        self.img = QtGui.QImage(a.data, W, H, 3 * W, QtGui.QImage.Format_RGB888).copy()
        self.ttl = int(d.get("ttl", 0))
        self.info = d.get("label") or ""
        self.update()

    def clear(self, msg):
        self.img, self.info, self.tex = None, msg, {}
        self.update()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#0b1224"))
        if self.img is None:
            p.setPen(QtGui.QColor("#9fb3cc"))
            p.drawText(self.rect().adjusted(10, 10, -10, -10), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,
                       self.info)
            return
        iw, ih = self.img.width(), self.img.height()
        s = min(self.width() / iw, (self.height() - 26) / ih)
        w, h = iw * s, ih * s
        r = QtCore.QRectF((self.width() - w) / 2, 4, w, h)
        p.drawImage(r, self.img)
        p.setPen(QtGui.QPen(QtGui.QColor("#5d6b80"), 1))
        p.drawRect(r)
        # TTL lamp + label under the picture
        y = r.bottom() + 4
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setBrush(QtGui.QColor(theme.OK if self.ttl else "#3a465c"))
        p.setPen(QtCore.Qt.NoPen)
        p.drawEllipse(QtCore.QRectF(r.x(), y + 3, 12, 12))
        p.setPen(QtGui.QColor("#dbe4f0"))
        fm = p.fontMetrics()
        txt = ("TTL HIGH   " if self.ttl else "TTL low   ") + self.info
        p.drawText(QtCore.QRectF(r.x() + 18, y, r.width() - 18, 18), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                   fm.elidedText(txt, QtCore.Qt.ElideRight, int(r.width() - 18)))


# ---------------------------------------------------------------------- traces
class Traces(QtWidgets.QWidget):
    """Last N seconds: pupil diameter, centre x / y, TTL."""
    axes_changed = QtCore.Signal(str)

    def __init__(self, seconds=30.0, parent=None):
        super().__init__(parent)
        import pyqtgraph as pg
        pg.setConfigOptions(antialias=True, background="w", foreground=theme.MUTED)
        self.pg = pg
        self.seconds = seconds
        self.buf = collections.deque()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        kl = QtWidgets.QHBoxLayout()
        kl.setSpacing(10)
        self.key = QtWidgets.QLabel(self._key_html("px"))
        self.key.setWordWrap(True)          # wraps on narrow screens instead of widening the whole window
        self.key.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        kl.addWidget(self.key, 1)
        # which eye movement is shown AND measured: x = left / right (default), y = up / down, or both
        self.axes = "x"
        self.ax_btns = {}
        grp = QtWidgets.QButtonGroup(self)
        grp.setExclusive(True)
        for key, lab, col, tip in (("x", "x  ←→", "#c8463f", "left / right only (shown and measured)"),
                                   ("y", "y  ↑↓", "#2e9e6a", "up / down only (shown and measured)"),
                                   ("xy", "x + y", theme.NAVY_3, "both, and movements in any direction")):
            b = QtWidgets.QToolButton()
            b.setText(lab)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setStyleSheet("QToolButton { color:%s; font-weight:700; padding:1px 8px; border:1px solid #c9d3e0; "
                            "border-radius:6px; background:white; } QToolButton:checked { background:%s; "
                            "color:white; border-color:%s; }" % (col, col, col))
            b.clicked.connect(lambda _=False, k=key: self.set_axes(k, emit=True))
            grp.addButton(b)
            self.ax_btns[key] = b
            kl.addWidget(b)
        self.ax_btns["x"].setChecked(True)
        self.cb_blink = QtWidgets.QCheckBox("hide blinks")
        self.cb_blink.setChecked(True)
        self.cb_blink.setToolTip("leave out frames around a lost pupil and single frames where the pupil suddenly "
                                 "looks much smaller (eyelid, motion blur) - display only, the recording keeps all")
        self.cb_blink.toggled.connect(lambda *_: self.refresh())
        kl.addWidget(self.cb_blink)
        lay.addLayout(kl)                   # the legend (stretch 1) takes the free space and wraps if it must
        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.glw)
        self.p_d = self.glw.addPlot(row=0, col=0)
        self.p_xy = self.glw.addPlot(row=1, col=0)
        self.p_t = self.glw.addPlot(row=2, col=0)
        for pl in (self.p_d, self.p_xy, self.p_t):
            pl.getAxis("left").setWidth(40)
            pl.showGrid(x=True, y=True, alpha=0.15)
            pl.setMouseEnabled(x=False, y=False)
            pl.hideButtons()
        self.p_xy.setXLink(self.p_d)
        self.p_t.setXLink(self.p_d)
        self.p_t.setMaximumHeight(70)
        self.p_t.setYRange(-0.1, 1.1)
        self.p_t.getAxis("left").setTicks([[(0, "0"), (1, "1")]])
        self.p_t.setLabel("bottom", "seconds")
        self.p_d.getAxis("bottom").setStyle(showValues=False)
        self.p_xy.getAxis("bottom").setStyle(showValues=False)
        self.c_d = self.p_d.plot(pen=pg.mkPen(theme.ACCENT, width=1.6), name="pupil diameter (px)")
        self.c_x = self.p_xy.plot(pen=pg.mkPen("#c8463f", width=1.3), name="x (px, right +)")
        self.c_y = self.p_xy.plot(pen=pg.mkPen("#2e9e6a", width=1.3), name="y (px, up +)")
        self.c_t = self.p_t.plot(pen=pg.mkPen(theme.NAVY_3, width=1.3), fillLevel=0,
                                 brush=pg.mkBrush(36, 56, 106, 60), stepMode=None, name="TTL")
        self.px_per_mm = 0.0

    @staticmethod
    def _key_html(unit):
        return ("<span style='color:%s'>━ pupil diameter (%s)</span> &nbsp; <span style='color:%s'>▆ TTL</span>"
                " &nbsp; <span style='color:%s'>eye movement (px from the mean, right / up +):</span>" % (
                    theme.ACCENT, unit, theme.NAVY_3, theme.MUTED))

    def set_axes(self, key, emit=False):
        if key not in self.ax_btns:
            key = "x"
        self.axes = key
        self.ax_btns[key].setChecked(True)
        self.refresh()
        if emit:
            self.axes_changed.emit(key)

    @staticmethod
    def blink_mask(valid, d, pad=3, jump=0.12):
        """True where a sample should be drawn: not within `pad` samples of a lost pupil, and not a short dip
        of the diameter (> `jump` below the median of the 9 surrounding samples: eyelid, motion blur)."""
        ok = valid.copy()
        n = len(ok)
        if n == 0:
            return ok
        bad = np.flatnonzero(~valid)
        for k in range(1, pad + 1):
            ok[np.clip(bad - k, 0, n - 1)] = False
            ok[np.clip(bad + k, 0, n - 1)] = False
        if n >= 9:
            dd = np.where(valid, d, np.nan)
            pad_d = np.concatenate([np.full(4, np.nan), dd, np.full(4, np.nan)])
            win = np.lib.stride_tricks.sliding_window_view(pad_d, 9)
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(win, axis=1)
            dip = np.isfinite(med) & (dd < med * (1.0 - jump))
            ok &= ~dip
        return ok

    def add(self, samples):
        self.buf.extend(samples)
        if self.buf:
            tmax = self.buf[-1][0]
            while self.buf and tmax - self.buf[0][0] > self.seconds:
                self.buf.popleft()

    def clear(self):
        self.buf.clear()
        self.refresh()

    def refresh(self):
        if not self.buf:
            for c in (self.c_d, self.c_x, self.c_y, self.c_t):
                c.setData([], [])
            return
        a = np.array(self.buf, dtype=float)
        t = a[:, 0] - a[-1, 0]
        valid = a[:, 4] > 0
        if self.cb_blink.isChecked():
            valid = self.blink_mask(valid, a[:, 3])
        d = np.where(valid, a[:, 3], np.nan)
        x = np.where(valid, a[:, 1], np.nan)
        y = np.where(valid, a[:, 2], np.nan)
        if self.px_per_mm > 0:
            d = d / self.px_per_mm
        mx = np.nanmean(x) if np.any(valid) else 0.0
        my = np.nanmean(y) if np.any(valid) else 0.0
        self.c_d.setData(t, d, connect="finite")
        if self.axes in ("x", "xy"):
            self.c_x.setData(t, x - mx, connect="finite")
        else:
            self.c_x.setData([], [])
        if self.axes in ("y", "xy"):
            self.c_y.setData(t, -(y - my), connect="finite")     # up = positive
        else:
            self.c_y.setData([], [])
        self.c_t.setData(t, a[:, 5])
        # eye position range from the 1st-99th percentile, so a single wild value cannot squash the trace
        shown = []
        if self.axes in ("x", "xy"):
            shown.append(x - mx)
        if self.axes in ("y", "xy"):
            shown.append(-(y - my))
        vals = np.concatenate(shown) if shown else np.zeros(0)
        vals = vals[np.isfinite(vals)]
        if len(vals) > 5:
            lo, hi = np.percentile(vals, [1, 99])
            mid, half = (lo + hi) / 2, max(3.0, (hi - lo) / 2 * 1.25)
            self.p_xy.setYRange(mid - half, mid + half, padding=0)
        unit = "mm" if self.px_per_mm > 0 else "px"
        if getattr(self, "_unit", None) != unit:
            self._unit = unit
            self.key.setText(self._key_html(unit))
        self.p_d.setXRange(-self.seconds, 0, padding=0)


def status_chip(text, state="off"):
    lab = QtWidgets.QLabel(text)
    set_chip(lab, text, state)
    return lab


def set_chip(lab, text, state):
    col = {"ok": theme.OK, "warn": theme.WARN, "bad": theme.BAD, "off": "#5d6b80", "rec": "#c8463f"}[state]
    lab.setText(text)
    lab.setStyleSheet("QLabel { background:%s; color:white; border-radius:9px; padding:2px 9px; font-weight:600; }"
                      % col)


def fmt_minutes(seconds):
    if not math.isfinite(seconds):
        return "?"
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return ("%d h %02d min" % (h, m)) if h else ("%d min %02d s" % (m, s))
