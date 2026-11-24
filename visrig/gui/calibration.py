"""Pupil scale calibration: pixels per mm at the eye.

1. Hold a ruler in front of the eye, in the same plane as the pupil.
2. Record a short clip (Record / Stop) - or open an existing video.
3. Scrub to a frame where the ruler is sharp, click two marks, type the distance between them.
4. Add more measurements if you like (they are averaged), then Apply.

The result goes to the Movement tab ("Scale"), so pupil size is shown and plotted in mm, and a
_calibration.json is written next to the clip.
"""
from __future__ import annotations

import datetime
import json
import math
import os

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import theme
from .theme import button


class ClickView(QtWidgets.QWidget):
    """Shows one frame; two clicks mark a distance. A magnifier follows the cursor."""
    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self.setMouseTracking(True)
        self.img = None            # QImage
        self.arr = None
        self.pts = []              # frame pixel coordinates
        self.cursor = None

    def set_frame(self, gray):
        self.arr = gray
        h, w = gray.shape
        self.img = QtGui.QImage(gray.data, w, h, gray.strides[0], QtGui.QImage.Format_Grayscale8).copy()
        self.update()

    def _rect(self):
        iw, ih = self.img.width(), self.img.height()
        s = min(self.width() / iw, self.height() / ih)
        return QtCore.QRectF((self.width() - iw * s) / 2, (self.height() - ih * s) / 2, iw * s, ih * s), s

    def _to_img(self, p):
        r, s = self._rect()
        return ((p.x() - r.x()) / s, (p.y() - r.y()) / s)

    def _to_w(self, x, y):
        r, s = self._rect()
        return QtCore.QPointF(r.x() + x * s, r.y() + y * s)

    def distance(self):
        if len(self.pts) < 2:
            return math.nan
        (x0, y0), (x1, y1) = self.pts[:2]
        return math.hypot(x1 - x0, y1 - y0)

    def mousePressEvent(self, ev):
        if self.img is None or ev.button() != QtCore.Qt.LeftButton:
            return
        x, y = self._to_img(ev.position())
        if not (0 <= x < self.img.width() and 0 <= y < self.img.height()):
            return
        if len(self.pts) >= 2:
            self.pts = []
        self.pts.append((x, y))
        self.update()
        self.changed.emit()

    def mouseMoveEvent(self, ev):
        self.cursor = ev.position()
        self.update()

    def leaveEvent(self, ev):
        self.cursor = None
        self.update()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#0b1224"))
        if self.img is None:
            p.setPen(QtGui.QColor("#9fb3cc"))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter,
                       "Record a clip with the ruler held at the eye, or open a video")
            return
        r, s = self._rect()
        p.drawImage(r, self.img)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pen = QtGui.QPen(QtGui.QColor(theme.GOLD), 2)
        p.setPen(pen)
        wp = [self._to_w(*q) for q in self.pts]
        if len(wp) == 2:
            p.drawLine(wp[0], wp[1])
        for q in wp:
            p.drawLine(q - QtCore.QPointF(7, 0), q + QtCore.QPointF(7, 0))
            p.drawLine(q - QtCore.QPointF(0, 7), q + QtCore.QPointF(0, 7))
        # magnifier
        if self.cursor is not None and r.contains(self.cursor):
            x, y = self._to_img(self.cursor)
            zoom, half = 5, 24                                  # 48 x 48 source px -> 240 px
            src = QtCore.QRectF(x - half, y - half, 2 * half, 2 * half)
            size = 2 * half * zoom
            tx = self.cursor.x() + 30 if self.cursor.x() + 30 + size < self.width() else self.cursor.x() - 30 - size
            ty = max(0, min(self.cursor.y() - size / 2, self.height() - size))
            tgt = QtCore.QRectF(tx, ty, size, size)
            p.save()
            p.setClipRect(tgt)
            p.fillRect(tgt, QtGui.QColor("#000000"))
            p.drawImage(tgt, self.img, src)
            k = zoom
            p.setPen(QtGui.QPen(QtGui.QColor(theme.GOLD), 1.5))
            for (qx, qy) in self.pts:
                c = QtCore.QPointF(tgt.x() + (qx - src.x()) * k, tgt.y() + (qy - src.y()) * k)
                p.drawEllipse(c, 4, 4)
            p.setPen(QtGui.QPen(QtGui.QColor(theme.ACCENT), 1))
            p.drawLine(QtCore.QPointF(tgt.center().x(), tgt.top()), QtCore.QPointF(tgt.center().x(), tgt.bottom()))
            p.drawLine(QtCore.QPointF(tgt.left(), tgt.center().y()), QtCore.QPointF(tgt.right(), tgt.center().y()))
            p.restore()
            p.setPen(QtGui.QPen(QtGui.QColor("white"), 1))
            p.drawRect(tgt)


class CalibrationDialog(QtWidgets.QDialog):
    applied = QtCore.Signal(float)

    def __init__(self, main, parent=None):
        super().__init__(parent or main)
        self.main = main
        self.setWindowTitle("Pupil scale calibration")
        self.resize(1100, 780)
        self.cap = None
        self.video = ""
        self.meas = []                 # (px, mm, frame)
        self.waiting_rec = False
        lay = QtWidgets.QVBoxLayout(self)
        tip = QtWidgets.QLabel(
            "1. Hold a ruler in front of the eye, <b>in the plane of the pupil</b>.  2. <b>Record</b> a few seconds, "
            "then <b>Stop</b> (or open a video).  3. Scrub to a sharp frame, click two ruler marks and type the "
            "distance between them.  4. <b>Add</b> (repeat to average), then <b>Apply</b>.")
        tip.setWordWrap(True)
        lay.addWidget(tip)
        top = QtWidgets.QHBoxLayout()
        self.b_rec = button("● Record clip", "primary", self._rec)
        self.b_stop = button("■ Stop", "danger", self._stop)
        self.b_stop.setEnabled(False)
        top.addWidget(self.b_rec)
        top.addWidget(self.b_stop)
        top.addWidget(button("Open video…", slot=self._open))
        self.lbl_vid = QtWidgets.QLabel("")
        self.lbl_vid.setProperty("muted", True)
        top.addWidget(self.lbl_vid, 1)
        lay.addLayout(top)
        self.view = ClickView()
        self.view.changed.connect(self._update)
        lay.addWidget(self.view, 1)
        sc = QtWidgets.QHBoxLayout()
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._seek)
        self.lbl_frame = QtWidgets.QLabel("–")
        sc.addWidget(QtWidgets.QLabel("Frame"))
        sc.addWidget(self.slider, 1)
        sc.addWidget(self.lbl_frame)
        lay.addLayout(sc)
        bot = QtWidgets.QHBoxLayout()
        self.sp_mm = QtWidgets.QDoubleSpinBox()
        self.sp_mm.setRange(0.1, 200)
        self.sp_mm.setDecimals(2)
        self.sp_mm.setValue(5.0)
        self.sp_mm.setSuffix(" mm")
        self.sp_mm.valueChanged.connect(self._update)
        self.lbl_px = QtWidgets.QLabel("click two marks")
        self.b_add = button("Add measurement", slot=self._add)
        self.b_add.setEnabled(False)
        bot.addWidget(QtWidgets.QLabel("Distance between the marks"))
        bot.addWidget(self.sp_mm)
        bot.addWidget(self.lbl_px)
        bot.addWidget(self.b_add)
        bot.addStretch(1)
        lay.addLayout(bot)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["frame", "pixels", "mm", "px / mm"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.setMaximumHeight(130)
        lay.addWidget(self.table)
        fin = QtWidgets.QHBoxLayout()
        self.lbl_res = QtWidgets.QLabel("")
        self.lbl_res.setStyleSheet("font-size:15px; font-weight:700")
        fin.addWidget(self.lbl_res, 1)
        fin.addWidget(button("Clear", slot=self._clear))
        self.b_apply = button("Apply", "good", self._apply)
        self.b_apply.setEnabled(False)
        fin.addWidget(self.b_apply)
        fin.addWidget(button("Close", slot=self.close))
        lay.addLayout(fin)

    # ------------------------------------------------------------------ recording
    def _rec(self):
        if not self.main.cam_open:
            QtWidgets.QMessageBox.information(self, "Calibration", "Start the camera first (Experiment tab).")
            return
        d = os.path.join(self.main.e_dir.text().strip() or os.path.expanduser("~"), "calibration")
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S") + "_scale")
        self.waiting_rec = True
        self.main.procs.cam_send("rec_start", base)
        self.b_rec.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.lbl_vid.setText("recording…")

    def _stop(self):
        self.main.procs.cam_send("rec_stop")
        self.b_stop.setEnabled(False)
        self.lbl_vid.setText("finishing the clip…")

    def recording_done(self, base):
        """Called by the main window when the camera process has closed the clip."""
        if not self.waiting_rec:
            return
        self.waiting_rec = False
        self.b_rec.setEnabled(True)
        QtCore.QTimer.singleShot(200, lambda: self.load(base + "_pupil.avi"))

    def _open(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Video with the ruler", self.main.e_dir.text(),
                                                        "Videos (*.avi *.mp4 *.mov *.mkv);;All files (*)")
        if path:
            self.load(path)

    def load(self, path):
        if self.cap is not None:
            self.cap.release()
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not cap.isOpened() or n <= 0:
            QtWidgets.QMessageBox.warning(self, "Calibration", "Could not read %s" % path)
            return
        self.cap, self.video = cap, path
        self.lbl_vid.setText("%s - %d frames" % (os.path.basename(path), n))
        self.slider.setEnabled(True)
        self.slider.setRange(0, n - 1)
        self.slider.setValue(n // 2)
        self._seek(n // 2)

    def _seek(self, i):
        if self.cap is None:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = self.cap.read()
        if not ok:
            return
        g = f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        self.view.set_frame(np.ascontiguousarray(g))
        self.lbl_frame.setText("%d / %d" % (i, self.slider.maximum()))

    # ------------------------------------------------------------------ measuring
    def _update(self):
        d = self.view.distance()
        if math.isfinite(d):
            self.lbl_px.setText("%.1f px  →  %.2f px/mm" % (d, d / self.sp_mm.value()))
            self.b_add.setEnabled(d > 2)
        else:
            self.lbl_px.setText("click two marks")
            self.b_add.setEnabled(False)

    def _add(self):
        d = self.view.distance()
        mm = self.sp_mm.value()
        self.meas.append((d, mm, self.slider.value()))
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c, v in enumerate((self.slider.value(), "%.1f" % d, "%.2f" % mm, "%.3f" % (d / mm))):
            self.table.setItem(r, c, QtWidgets.QTableWidgetItem(str(v)))
        self.view.pts = []
        self.view.update()
        self._update()
        self._result()

    def _clear(self):
        self.meas = []
        self.table.setRowCount(0)
        self._result()

    def value(self):
        if not self.meas:
            return math.nan
        return float(np.mean([d / mm for d, mm, _ in self.meas]))

    def _result(self):
        v = self.value()
        if not math.isfinite(v):
            self.lbl_res.setText("")
            self.b_apply.setEnabled(False)
            return
        k = np.array([d / mm for d, mm, _ in self.meas])
        sd = (" ± %.2f (%.1f %%)" % (k.std(ddof=1), 100 * k.std(ddof=1) / v)) if len(k) > 1 else ""
        self.lbl_res.setText("%.3f px per mm%s   (1 px = %.1f µm)" % (v, sd, 1000.0 / v))
        self.b_apply.setEnabled(True)

    def _apply(self):
        v = self.value()
        if not math.isfinite(v):
            return
        if self.video:
            try:
                with open(os.path.splitext(self.video)[0] + "_calibration.json", "w", encoding="utf-8") as f:
                    json.dump({"px_per_mm": v, "video": os.path.basename(self.video),
                               "measurements": [{"frame": fr, "pixels": d, "mm": mm} for d, mm, fr in self.meas],
                               "time": datetime.datetime.now().isoformat(timespec="seconds")}, f, indent=1)
            except Exception:
                pass
        self.applied.emit(v)

    def closeEvent(self, ev):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.waiting_rec:
            self.main.procs.cam_send("rec_stop")
            self.waiting_rec = False
        super().closeEvent(ev)
