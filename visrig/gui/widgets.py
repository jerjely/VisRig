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
    In ROI mode, drag a rectangle to set the region of interest (full-frame pixels)."""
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
        if roi and self.img is not None and roi[2] * self.scale >= self.img.width() - 2 and not self.roi_mode:
            p.setPen(QtGui.QColor(theme.GOLD))
            p.drawText(r.adjusted(8, 0, 0, -6), QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom,
                       "No ROI: the black background is darker than the pupil - Draw ROI around the eye")
        if self.drag:
            p.setPen(QtGui.QPen(QtGui.QColor(theme.GOLD), 2))
            p.drawRect(QtCore.QRectF(self.drag[0], self.drag[1]).normalized())
        if self.roi_mode:
            p.setPen(QtGui.QColor(theme.GOLD))
            p.drawText(r.adjusted(8, 0, 0, -6), QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom,
                       "drag a rectangle around the eye")

    def mousePressEvent(self, ev):
        if self.roi_mode and self.img is not None and ev.button() == QtCore.Qt.LeftButton:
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


# ---------------------------------------------------------------------- traces
class Traces(QtWidgets.QWidget):
    """Last N seconds: pupil diameter, centre x / y, TTL."""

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
        self.key = QtWidgets.QLabel(self._key_html("px"))
        lay.addWidget(self.key)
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
        return ("<span style='color:%s'>━ pupil diameter (%s)</span> &nbsp; <span style='color:#c8463f'>━ x</span> "
                "<span style='color:#2e9e6a'>━ y</span> <span style='color:%s'>(%s from mean; right / up +)</span>"
                " &nbsp; <span style='color:%s'>▆ TTL</span>" % (theme.ACCENT, unit, theme.MUTED, "px",
                                                                  theme.NAVY_3))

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
        d = np.where(valid, a[:, 3], np.nan)
        x = np.where(valid, a[:, 1], np.nan)
        y = np.where(valid, a[:, 2], np.nan)
        if self.px_per_mm > 0:
            d = d / self.px_per_mm
        mx = np.nanmean(x) if np.any(valid) else 0.0
        my = np.nanmean(y) if np.any(valid) else 0.0
        self.c_d.setData(t, d, connect="finite")
        self.c_x.setData(t, x - mx, connect="finite")
        self.c_y.setData(t, -(y - my), connect="finite")         # up = positive
        self.c_t.setData(t, a[:, 5])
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
