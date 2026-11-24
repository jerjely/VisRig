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
        self.lay = QtWidgets.QHBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.columns = 2
        self.editors = {}
        self.params = []

    def build(self, params, values):
        while self.lay.count():
            it = self.lay.takeAt(0)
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
        self.editors, self.params = {}, params
        groups = collections.OrderedDict()
        for p in params:
            groups.setdefault(p.group or "Settings", []).append(p)
        cols = [0] * self.columns                 # rows used per column: put each group in the shortest one
        for g, ps in groups.items():
            box = QtWidgets.QGroupBox(g)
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
