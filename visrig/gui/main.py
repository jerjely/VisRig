"""VisRig main window."""
from __future__ import annotations

import datetime
import math
import multiprocessing as mp
import os
import queue
import sys
import time

from PySide6 import QtCore, QtGui, QtWidgets

from .. import stimuli
from ..arduino import list_ports
from ..geometry import Geometry, find_psychopy_monitors, read_psychopy_monitor
from .. import settings as settings_mod
from ..stimuli.base import Context
from ..version import __version__
from . import theme
from .theme import button
from .liverf_mixin import LiveRFMixin
from .widgets import ParamForm, PupilView, ScreenMap, ScreenPreview, Traces, fmt_minutes, set_chip, status_chip

LONG_NAME = "Rig controller for visual Neuropixels recordings"


def _safe(s):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(s).strip()) or "x"


class Procs:
    """The two worker processes and their queues."""

    def __init__(self):
        from ..pupil.camera_process import camera_main
        from ..stim_process import stim_main
        ctx = mp.get_context("spawn")
        self.shared = {"ttl": ctx.Value("b", 0, lock=False), "event": ctx.Value("i", -1, lock=False),
                       "running": ctx.Value("b", 0, lock=False), "ir": ctx.Value("b", 0, lock=False)}
        self.stim_cmd, self.stim_msg = ctx.Queue(), ctx.Queue()
        self.cam_cmd, self.cam_msg = ctx.Queue(maxsize=200), ctx.Queue(maxsize=50)
        crash = os.path.join(settings_mod.config_dir(), "stim_crash.txt")
        self.stim = ctx.Process(target=stim_main, args=(self.stim_cmd, self.stim_msg, self.shared, crash),
                                daemon=True, name="VisRig-stimulus")
        self.cam = ctx.Process(target=camera_main, args=(self.cam_cmd, self.cam_msg, self.shared),
                               daemon=True, name="VisRig-camera")
        self.stim.start()
        self.cam.start()

    def stim_send(self, *cmd):
        self.stim_cmd.put(cmd)

    def cam_send(self, *cmd):
        try:
            self.cam_cmd.put_nowait(cmd)
        except queue.Full:
            pass

    def stop(self):
        for q, p in ((self.stim_cmd, self.stim), (self.cam_cmd, self.cam)):
            try:
                q.put_nowait(("quit",))
            except Exception:
                pass
        t0 = time.time()
        while time.time() - t0 < 3 and (self.stim.is_alive() or self.cam.is_alive()):
            for q in (self.stim_msg, self.cam_msg):
                try:
                    while True:
                        q.get_nowait()
                except Exception:
                    pass
            time.sleep(0.02)
        for p in (self.stim, self.cam):
            if p.is_alive():
                p.terminate()


class MainWindow(LiveRFMixin, QtWidgets.QMainWindow):
    def __init__(self, procs: Procs | None = None):
        super().__init__()
        self.s = settings_mod.load()
        self.setWindowTitle("VisRig %s" % __version__)
        self.procs = procs or Procs()
        self.win_info = {"open": False}
        self.fps = 60.0
        self.running = False
        self.pending_run = None
        self.cam_open = False
        self.recording = False
        self.ir_on = False
        self.serial_ok = False
        self.monitors = []
        self.run_base = ""
        self.geom = Geometry.from_dict(self.s.get("geometry"))
        self._build()
        self._restore()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(15)
        self.trace_timer = QtCore.QTimer(self)
        self.trace_timer.timeout.connect(self.traces.refresh)
        self.trace_timer.start(100)
        self.est_timer = QtCore.QTimer(self)
        self.est_timer.setSingleShot(True)
        self.est_timer.timeout.connect(self._estimate)
        self.procs.stim_send("list_monitors")
        self._refresh_ports()
        if self.s["serial"].get("port"):
            QtCore.QTimer.singleShot(300, self._connect_serial)

    # ================================================================== layout
    def _build(self):
        central = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(central)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        hdr, self.subtitle = theme.header("VisRig", LONG_NAME)
        hl = hdr.layout()
        self.chip_ard = status_chip("Arduino", "off")
        self.chip_disp = status_chip("Display", "off")
        self.chip_cam = status_chip("Camera", "off")
        self.chip_ir = status_chip("IR LED", "off")
        self.chip_rec = status_chip("Rec", "off")
        for c in (self.chip_ard, self.chip_disp, self.chip_ir, self.chip_cam, self.chip_rec):
            hl.addWidget(c)
        v.addWidget(hdr)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(False)
        body = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(body)
        bl.setContentsMargins(10, 8, 10, 8)
        bl.addWidget(self.tabs)
        v.addWidget(body, 1)
        self.setCentralWidget(central)
        self.tabs.addTab(self._experiment_tab(), "Experiment")
        self.tabs.addTab(self._stimuli_tab(), "Stimuli")
        from ..probe import ProbePlan
        from .probe_tab import ProbeTab
        self.probe_tab = ProbeTab(ProbePlan.from_dict(self.s.get("probe")))
        self.probe_tab.changed.connect(self._probe_changed)
        self.tabs.addTab(self.probe_tab, "Probe")
        self.tabs.addTab(self._rig_tab(), "Rig setup")
        self.status = self.statusBar()
        self._menu()

    def _menu(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addAction("Open data folder", self._open_data_dir)
        m.addAction("Show Arduino sketch", self._show_sketch)
        m.addSeparator()
        m.addAction("Quit", self.close)
        t = mb.addMenu("&Tools")
        t.addAction("Pupil scale calibration (ruler)…", self._calibrate)
        t.addSeparator()
        t.addAction("Arduino firmware (upload sketches)…", lambda: self._firmware("rig"))
        t.addAction("Sync tester (second Arduino as the OneBox)…", self._sync_tester)
        h = mb.addMenu("&Help")
        h.addAction("About VisRig", lambda: QtWidgets.QMessageBox.about(
            self, "VisRig", "<b>VisRig %s</b><br>%s<br><br>Stimuli on the second monitor, TTL and photodiode to "
            "the Neuropixels OneBox, live pupil tracking, IR LED.<br>MIT licence, Gergely Szarka" % (
                __version__, LONG_NAME)))

    # ------------------------------------------------------------------ experiment tab
    def _experiment_tab(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        # ---------------- left: session, stimulus, run
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 6, 0)
        g = QtWidgets.QGroupBox("Session")
        f = QtWidgets.QFormLayout(g)
        self.e_mouse = QtWidgets.QLineEdit()
        self.e_mouse.setPlaceholderText("optional - only to tell two animals of one day apart")
        self.e_geno = QtWidgets.QLineEdit()
        self.e_geno.setPlaceholderText("e.g. Thy1GCaMP3_WT")
        self.e_area = QtWidgets.QLineEdit()
        self.e_area.setPlaceholderText("e.g. SC")
        self.c_treat = QtWidgets.QComboBox()
        self.c_treat.setEditable(True)
        self.c_treat.addItems(["C", "BW", ""])
        self.c_treat.setToolTip("C = control, BW = backwash, or type the name of the drug; empty = left out")
        self.lbl_name = QtWidgets.QLabel()
        self.lbl_name.setWordWrap(True)     # wraps on narrow screens instead of widening the whole window
        self.lbl_name.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.lbl_name.setToolTip("date_genotype_area_treatment_<B|G|RFM|S|P><n>, n counted per animal and stimulus")
        self.e_dir = QtWidgets.QLineEdit()
        bdir = button("…", slot=self._browse_dir)
        bdir.setFixedWidth(32)
        hd = QtWidgets.QHBoxLayout()
        hd.addWidget(self.e_dir, 1)
        hd.addWidget(bdir)
        self.e_notes = QtWidgets.QLineEdit()
        self.e_notes.setPlaceholderText("probe depth, treatment, …")
        f.addRow("Genotype", self.e_geno)
        f.addRow("Brain area", self.e_area)
        f.addRow("Treatment", self.c_treat)
        f.addRow("Mouse ID", self.e_mouse)
        f.addRow("Data folder", hd)
        f.addRow("Next run", self.lbl_name)
        for w_ in (self.e_geno, self.e_area, self.e_mouse, self.e_dir):
            w_.textChanged.connect(lambda *_: self._update_name())
        self.c_treat.currentTextChanged.connect(lambda *_: self._update_name())
        f.addRow("Notes", self.e_notes)
        hp = QtWidgets.QHBoxLayout()
        self.lbl_probe = QtWidgets.QLabel("–")
        hp.addWidget(self.lbl_probe, 1)
        hp.addWidget(button("Probe…", slot=lambda: self.tabs.setCurrentWidget(self.probe_tab),
                            tip="angled insertion: depth calculator and planner (Probe tab)"))
        f.addRow("Probe", hp)
        # the Session box can show the stimulus screen instead (Stimulus and Run stay)
        self.left_stack = QtWidgets.QStackedWidget()
        self.left_stack.addWidget(g)
        gs = QtWidgets.QGroupBox("Stimulus screen (preview)")
        gsl = QtWidgets.QVBoxLayout(gs)
        self.screen = ScreenPreview()
        gsl.addWidget(self.screen, 1)
        hb_s = QtWidgets.QHBoxLayout()
        note = QtWidgets.QLabel("Redrawn ~12×/s from what the stimulus program shows; dropped frames do not show "
                                "here (photodiode, _frames.csv).")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        hb_s.addWidget(note, 1)
        hb_s.addWidget(button("Session ◂", slot=lambda: self.b_screen.setChecked(False),
                              tip="back to the session details"))
        gsl.addLayout(hb_s)
        self.left_stack.addWidget(gs)
        ll.addWidget(self.left_stack)

        g = QtWidgets.QGroupBox("Stimulus")
        sl = QtWidgets.QVBoxLayout(g)
        self.stim_list = QtWidgets.QListWidget()
        for s in stimuli.ALL:
            it = QtWidgets.QListWidgetItem(s.label)
            it.setData(QtCore.Qt.UserRole, s.name)
            it.setToolTip(s.description)
            self.stim_list.addItem(it)
        self.stim_list.setMaximumHeight(134)
        self.stim_list.currentItemChanged.connect(self._stim_changed)
        self.stim_list.currentItemChanged.connect(lambda *_: self._update_name())
        sl.addWidget(self.stim_list)
        self.stim_desc = QtWidgets.QLabel()
        self.stim_desc.setWordWrap(True)
        self.stim_desc.setProperty("muted", True)
        sl.addWidget(self.stim_desc)
        self.stim_summary = QtWidgets.QLabel()
        self.stim_summary.setWordWrap(True)
        self.stim_summary.setTextFormat(QtCore.Qt.RichText)
        sl.addWidget(self.stim_summary, 1)
        hr = QtWidgets.QHBoxLayout()
        self.lbl_est = QtWidgets.QLabel()
        self.lbl_est.setWordWrap(True)
        hr.addWidget(self.lbl_est, 1)
        hr.addWidget(button("Edit parameters…", slot=lambda: self.tabs.setCurrentIndex(1),
                            tip="open the Stimuli tab"))
        sl.addLayout(hr)
        ll.addWidget(g, 1)

        g = QtWidgets.QGroupBox("Run")
        rl = QtWidgets.QVBoxLayout(g)
        hb = QtWidgets.QHBoxLayout()
        self.b_run = button("▶  Run stimulus", "primary", self._run)
        self.b_stop = button("■  Stop", "danger", self._stop)
        self.b_stop.setEnabled(False)
        self.cb_rec = QtWidgets.QCheckBox("Record pupil during the run")
        self.cb_irsync = QtWidgets.QCheckBox("IR sync blinks")
        self.cb_irsync.setToolTip("switch the IR LED off for 0.1 s before and after the run: the dip in the eye video\n"
                                  "measures the camera delay, and the pupil file gets exposure-corrected times")
        hb.addWidget(self.b_run)
        hb.addWidget(self.b_stop)
        hb.addStretch(1)
        hb.addWidget(self.cb_rec)
        hb.addWidget(self.cb_irsync)
        rl.addLayout(hb)
        ob = QtWidgets.QHBoxLayout()            # own row: one more box in the row above widens the window
        self.cb_oe = QtWidgets.QCheckBox("Record in Open Ephys")
        self.cb_oe.setEnabled(False)
        self.cb_oe.setToolTip("LiveRF not connected - start the Open Ephys recording by hand")
        self.lbl_oe = QtWidgets.QLabel("")
        self.lbl_oe.setProperty("muted", True)
        self.lbl_oe.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        ob.addWidget(self.cb_oe)
        ob.addWidget(self.lbl_oe, 1)
        rl.addLayout(ob)
        self.prog = QtWidgets.QProgressBar()
        self.prog.setRange(0, 1000)
        rl.addWidget(self.prog)
        self.lbl_run = QtWidgets.QLabel("Idle")
        rl.addWidget(self.lbl_run)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setMinimumHeight(90)
        rl.addWidget(self.log)
        ll.addWidget(g)
        split.addWidget(left)

        # ---------------- right: pupil
        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        rlay.setContentsMargins(6, 0, 0, 0)
        top = QtWidgets.QHBoxLayout()
        self.b_ir = button("IR LED: off", slot=self._toggle_ir, tip="switch the IR LED through the Arduino")
        self.b_ir.setCheckable(True)
        self.b_cam = button("Start camera", "good", self._toggle_camera)
        self.b_rec = button("● Record pupil", slot=self._toggle_rec, tip="record now (independent of runs)")
        self.b_rec.setCheckable(True)
        top.addWidget(self.b_ir)
        top.addWidget(self.b_cam)
        top.addWidget(self.b_rec)
        top.addWidget(button("Draw ROI", slot=self._start_roi, tip="drag a box around the eye in the picture "
                                                                  "(dragging on the picture works too)"))
        self.b_screen = button("🖥 Screen", slot=None,
                               tip="show the stimulus screen in place of the session details")
        self.b_screen.setCheckable(True)
        self.b_screen.toggled.connect(self._toggle_screen)
        top.addWidget(self.b_screen)
        self.b_settings = button("⚙ Settings", slot=self._toggle_det_box,
                                 tip="show / hide the detection, movement and camera settings below")
        self.b_settings.setCheckable(True)
        top.addWidget(self.b_settings)
        self.lbl_camfps = QtWidgets.QLabel("")
        self.lbl_camfps.setProperty("muted", True)
        # takes the space left of the buttons (right-aligned), so changing text never moves the buttons, but
        # it does not reserve a fixed width either: on a 1280-px screen that made the window wider than the screen
        self.lbl_camfps.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.lbl_camfps.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        top.addWidget(self.lbl_camfps, 1)
        rlay.addLayout(top)
        vs = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.view = PupilView()
        self.view.roi_drawn.connect(self._roi_drawn)
        vs.addWidget(self.view)
        rd = QtWidgets.QWidget()
        rdl = QtWidgets.QGridLayout(rd)
        rdl.setContentsMargins(0, 4, 0, 4)
        big = "font-size:16px; font-weight:700;"
        self.r_diam = QtWidgets.QLabel("–")
        self.r_eye = QtWidgets.QLabel("–")
        self.r_size = QtWidgets.QLabel("–")
        self.r_pos = QtWidgets.QLabel("–")
        for w in (self.r_diam, self.r_eye, self.r_size):
            w.setStyleSheet(big)
        for i, (t, w) in enumerate((("Pupil", self.r_diam), ("Eye", self.r_eye), ("Size", self.r_size),
                                    ("Centre", self.r_pos))):
            lab = QtWidgets.QLabel(t)
            lab.setProperty("muted", True)
            rdl.addWidget(lab, 0, i)
            rdl.addWidget(w, 1, i)
            # fixed size: the texts change every frame, and must not push the picture or the columns around
            w.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            w.setFixedHeight(44)
            w.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
            rdl.setColumnStretch(i, (2, 3, 3, 2)[i])
        rd.setFixedHeight(70)
        rdw = QtWidgets.QWidget()
        rdwl = QtWidgets.QVBoxLayout(rdw)
        rdwl.setContentsMargins(0, 0, 0, 0)
        rdwl.addWidget(rd)
        self.traces = Traces(30.0)
        self.traces.axes_changed.connect(lambda *_: self._det_changed())
        rdwl.addWidget(self.traces, 1)
        vs.addWidget(rdw)
        vs.setSizes([330, 420])
        rlay.addWidget(vs, 1)
        rlay.addWidget(self._detector_box())
        self.b_settings.setChecked(True)
        split.addWidget(right)
        split.setSizes([520, 760])
        return split

    def _toggle_screen(self, on):
        self.left_stack.setCurrentIndex(1 if on else 0)
        self.screen.set_geometry(self._geom_from_ui())
        self.procs.stim_send("preview", bool(on))
        if not (self.win_info or {}).get("open"):
            self.screen.clear("Open the stimulus window (Rig setup) to see the screen here")
        self._sync_screen_page()

    def _sync_screen_page(self):
        if self.left_stack.currentIndex() != 1:
            return
        lp = getattr(self, "_last_preview", 0.0)
        if (self.win_info or {}).get("open") and time.time() - lp > 2.0 and time.time() - getattr(
                self, "_preview_asked", 0.0) > 2.0:
            self._preview_asked = time.time()             # ask again (e.g. switched on during a run)
            self.procs.stim_send("preview", True)
            if time.time() - lp > 4.0:
                self.screen.clear("Waiting for the stimulus window…")

    def _toggle_det_box(self, *a):
        self.det_tabs.setVisible(self.b_settings.isChecked())

    def _detector_box(self):
        tb = QtWidgets.QTabWidget()
        self.det_tabs = tb
        tb.setMaximumHeight(230)
        # detection
        w = QtWidgets.QWidget()
        gl = QtWidgets.QGridLayout(w)
        self.c_thrmode = QtWidgets.QComboBox()
        self.c_thrmode.addItems(["auto", "manual"])
        self.sl_thr = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sl_thr.setRange(0, 255)
        self.lbl_thr = QtWidgets.QLabel("40")
        self.sp_off = QtWidgets.QSpinBox()
        self.sp_off.setRange(1, 150)
        self.sp_blur = QtWidgets.QSpinBox()
        self.sp_blur.setRange(0, 31)
        self.sp_close = QtWidgets.QSpinBox()
        self.sp_close.setRange(0, 51)
        self.sp_circ = QtWidgets.QDoubleSpinBox()
        self.sp_circ.setRange(0.1, 1.0)
        self.sp_circ.setSingleStep(0.05)
        self.sp_mind = QtWidgets.QSpinBox()
        self.sp_mind.setRange(2, 500)
        self.sp_open = QtWidgets.QSpinBox()
        self.sp_open.setRange(0, 51)
        self.sp_open.setToolTip("cuts thin bridges between the pupil and the dark iris edge / lashes")
        self.sp_conf = QtWidgets.QDoubleSpinBox()
        self.sp_conf.setRange(0.0, 1.0)
        self.sp_conf.setSingleStep(0.05)
        self.sp_conf.setToolTip("below this a frame counts as lost (blink, half-closed lid); a clear pupil gives ~0.9")
        self.cb_mask = QtWidgets.QCheckBox("show threshold mask")
        b_roi = button("Draw ROI", slot=self._start_roi, tip="drag a rectangle around the eye in the image")
        b_roic = button("Clear ROI", slot=lambda: self._roi_drawn(None))
        gl.addWidget(QtWidgets.QLabel("Threshold"), 0, 0)
        gl.addWidget(self.c_thrmode, 0, 1)
        gl.addWidget(self.sl_thr, 0, 2, 1, 2)
        gl.addWidget(self.lbl_thr, 0, 4)
        gl.addWidget(QtWidgets.QLabel("Auto offset"), 1, 0)
        gl.addWidget(self.sp_off, 1, 1)
        gl.addWidget(QtWidgets.QLabel("Blur"), 1, 2)
        gl.addWidget(self.sp_blur, 1, 3)
        gl.addWidget(QtWidgets.QLabel("Separate (px)"), 2, 0)
        gl.addWidget(self.sp_open, 2, 1)
        gl.addWidget(QtWidgets.QLabel("Close (px)"), 2, 2)
        gl.addWidget(self.sp_close, 2, 3)
        gl.addWidget(QtWidgets.QLabel("Min roundness"), 3, 0)
        gl.addWidget(self.sp_circ, 3, 1)
        gl.addWidget(QtWidgets.QLabel("Min confidence"), 3, 2)
        gl.addWidget(self.sp_conf, 3, 3)
        gl.addWidget(QtWidgets.QLabel("Min diameter (px)"), 4, 0)
        gl.addWidget(self.sp_mind, 4, 1)
        gl.addWidget(self.cb_mask, 4, 2, 1, 2)
        gl.addWidget(b_roi, 0, 5)
        gl.addWidget(b_roic, 1, 5)
        for wd in (self.c_thrmode,):
            wd.currentTextChanged.connect(self._det_changed)
        for wd in (self.sl_thr, self.sp_off, self.sp_blur, self.sp_close, self.sp_mind, self.sp_open):
            wd.valueChanged.connect(self._det_changed)
        self.sp_circ.valueChanged.connect(self._det_changed)
        self.sp_conf.valueChanged.connect(self._det_changed)
        self.cb_mask.toggled.connect(self._det_changed)
        tb.addTab(w, "Detection")
        # movement
        w = QtWidgets.QWidget()
        fl = QtWidgets.QFormLayout(w)
        self.sp_move = QtWidgets.QDoubleSpinBox()
        self.sp_move.setRange(1, 5000)
        self.sp_move.setSuffix(" px/s")
        self.sp_size = QtWidgets.QDoubleSpinBox()
        self.sp_size.setRange(0.1, 200)
        self.sp_size.setSuffix(" %/s")
        self.sp_pxmm = QtWidgets.QDoubleSpinBox()
        self.sp_pxmm.setRange(0, 10000)
        self.sp_pxmm.setDecimals(2)
        self.sp_pxmm.setSpecialValueText("off (pixels)")
        self.sp_pxmm.setToolTip("camera pixels per mm at the eye; 0 = show pixels")
        self.sp_drift = QtWidgets.QDoubleSpinBox()
        self.sp_drift.setRange(0.1, 100)
        self.sp_drift.setSingleStep(0.1)
        self.sp_drift.setSuffix(" px/s")
        self.sp_drift.setToolTip("slow drift over 2 s, e.g. the slow phase of the optokinetic response to "
                                 "drifting gratings; at rest this eye drifts ~0.2 px/s (90 % of the time below 0.9)")
        self.sp_move.setToolTip("fast movements (saccades, the quick reset of the optokinetic response), "
                                "measured over 0.2 s")
        fl.addRow("Eye moving (fast) above", self.sp_move)
        fl.addRow("Eye drifting (slow) above", self.sp_drift)
        fl.addRow("Pupil changing above", self.sp_size)
        hc = QtWidgets.QHBoxLayout()
        hc.addWidget(self.sp_pxmm)
        hc.addWidget(button("Calibrate with a ruler…", slot=self._calibrate))
        fl.addRow("Scale (px per mm)", hc)
        for wd in (self.sp_move, self.sp_size, self.sp_drift):
            wd.valueChanged.connect(self._det_changed)
        self.sp_pxmm.valueChanged.connect(self._det_changed)
        tb.addTab(w, "Movement")
        tb.addTab(self._camera_image_tab(), "Camera")
        return tb

    # ------------------------------------------------------------------ stimuli tab
    def _stimuli_tab(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 6, 0)
        self.stim_list2 = QtWidgets.QListWidget()
        for s in stimuli.ALL:
            it = QtWidgets.QListWidgetItem(s.label)
            it.setData(QtCore.Qt.UserRole, s.name)
            it.setToolTip(s.description)
            self.stim_list2.addItem(it)
        self.stim_list2.currentRowChanged.connect(lambda r: self.stim_list.setCurrentRow(r))
        ll.addWidget(self.stim_list2, 1)
        ll.addWidget(button("Save preset…", slot=self._save_preset, tip="save these parameters to a .json file"))
        ll.addWidget(button("Load preset…", slot=self._load_preset))
        ll.addWidget(button("Reset to PsychoPy defaults", slot=self._defaults))
        split.addWidget(left)
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(6, 0, 0, 0)
        self.stim_title = QtWidgets.QLabel()
        self.stim_title.setProperty("h2", True)
        rl.addWidget(self.stim_title)
        self.stim_desc2 = QtWidgets.QLabel()
        self.stim_desc2.setWordWrap(True)
        self.stim_desc2.setProperty("muted", True)
        rl.addWidget(self.stim_desc2)
        self.form = ParamForm()
        self.form.changed.connect(lambda: self.est_timer.start(400))
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(self.form)
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        rl.addWidget(sc, 1)
        self.lbl_est2 = QtWidgets.QLabel()
        self.lbl_est2.setWordWrap(True)
        rl.addWidget(self.lbl_est2)
        rl.addWidget(self._spot_box())
        split.addWidget(right)
        split.setSizes([280, 1000])
        return split

    def _spot_box(self):
        g = QtWidgets.QGroupBox("RF spot finder - drag the spot (arrow keys nudge 1°, Shift 5°), watch the "
                                "responses in Open Ephys, then copy the position to a location row")
        self.spot_box = g
        h = QtWidgets.QHBoxLayout(g)
        self.map = ScreenMap()
        self.map.setMinimumHeight(210)
        self.map.moved.connect(lambda *_: self._spot_send())
        h.addWidget(self.map, 1)
        c = QtWidgets.QVBoxLayout()
        self.cb_spot = QtWidgets.QCheckBox("Show spot on the stimulus screen")
        self.cb_spot.toggled.connect(lambda *_: self._spot_send())
        self.sp_spotd = QtWidgets.QDoubleSpinBox()
        self.sp_spotd.setRange(1, 120)
        self.sp_spotd.setValue(10)
        self.sp_spotd.setSuffix(" deg")
        self.sp_spotd.valueChanged.connect(lambda *_: self._spot_send())
        self.c_spotm = QtWidgets.QComboBox()
        self.c_spotm.addItems(["flash", "loom black", "loom white", "black", "white"])
        self.c_spotm.currentTextChanged.connect(lambda *_: self._spot_send())

        def dspin(lo, hi, val, suf, step, dec=2):
            w = QtWidgets.QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setDecimals(dec)
            w.setSingleStep(step)
            w.setValue(val)
            w.setSuffix(suf)
            w.valueChanged.connect(lambda *_: self._spot_send())
            return w
        self.sp_spothz = dspin(0.1, 10, 1.0, " Hz", 0.5)
        self.sp_loom0 = dspin(0.5, 60, 2.0, " deg", 1.0, 1)
        self.sp_loomg = dspin(0.1, 10, 1.0, " s", 0.1)
        self.sp_loomev = dspin(1.0, 30, 3.0, " s", 0.5, 1)
        self.sp_loom0.setToolTip("size at the start of the loom; it grows to 'Diameter'")
        self.sp_loomev.setToolTip("one loom every this many seconds (hold 0.5 s, grow, hold 0.5 s, then grey)")
        fl = QtWidgets.QFormLayout()
        self.spot_form = fl
        fl.addRow("Spot", self.c_spotm)
        fl.addRow("Diameter", self.sp_spotd)
        fl.addRow("Flash rate", self.sp_spothz)
        fl.addRow("Loom from", self.sp_loom0)
        fl.addRow("Grow time", self.sp_loomg)
        fl.addRow("Loom every", self.sp_loomev)
        c.addWidget(self.cb_spot)
        c.addLayout(fl)
        self.b_spot_row = button("Set azi, ele of the selected row here", "primary", self._spot_to_row,
                                 tip="copies the spot's current position into the selected location row "
                                     "(Enter in the map does the same)")
        c.addWidget(self.b_spot_row)
        c.addWidget(button("+ New row here", slot=self._spot_new_row,
                           tip="adds a location row at the spot's current position"))
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(button("→ All rows", slot=lambda: self._spot_to_row(all_rows=True),
                            tip="sets azi, ele of every row to the spot's position"))
        hb.addWidget(button("Spot to row", slot=self._row_to_spot, tip="moves the spot to the selected row"))
        c.addLayout(hb)
        self.map.enter.connect(self._spot_to_row)
        self._spot_mode_rows()
        n = QtWidgets.QLabel("No TTL is sent. The spot is hidden during runs.")
        n.setProperty("muted", True)
        n.setWordWrap(True)
        c.addWidget(n)
        c.addStretch(1)
        h.addLayout(c)
        g.setVisible(False)
        return g

    def _loc_table(self):
        return self.form.widgets.get("locations")

    def _spot_mode_rows(self):
        m = self.c_spotm.currentText()
        loom = m.startswith("loom")
        self.spot_form.setRowVisible(self.sp_spothz, m == "flash")
        for w in (self.sp_loom0, self.sp_loomg, self.sp_loomev):
            self.spot_form.setRowVisible(w, loom)
        self.spot_form.labelForField(self.sp_spotd).setText("Diameter (end)" if loom else "Diameter")

    def _spot_send(self):
        if hasattr(self, "spot_form"):
            self._spot_mode_rows()
        a, e, _ = self.map.spot
        self.map.spot[2] = self.sp_spotd.value()
        self.map.update()
        show = self.cb_spot.isChecked() and self.spot_box.isVisible() and not self.running
        self.procs.stim_send("spot", {"azi": a, "ele": e, "diam": self.sp_spotd.value(),
                                      "mode": self.c_spotm.currentText(), "hz": self.sp_spothz.value(),
                                      "start": self.sp_loom0.value(), "grow": self.sp_loomg.value(),
                                      "every": self.sp_loomev.value()}
                             if show else None)
        if show and not self.win_info.get("open"):
            self.status.showMessage("Open the stimulus window (Rig setup) to see the spot", 5000)

    def _spot_to_row(self, all_rows=False):
        t = self._loc_table()
        if t is None:
            return
        a, e, _ = self.map.spot
        rows = t.rows()
        if not rows:
            return self._spot_new_row()
        cur = t.current()
        if cur < 0:                                   # nothing selected: take the first row
            cur = 0
            t.t.selectRow(0)
        sel = range(len(rows)) if all_rows else [cur]
        for r in sel:
            t.set_cell(r, "azi", a)
            t.set_cell(r, "ele", e)
        self._update_map()
        who = "all rows" if all_rows else str(rows[cur].get("stimID") or "row %d" % (cur + 1))
        self.status.showMessage("%s: azi %g, ele %g" % (who, a, e), 6000)
        self._log("Spot position -> %s: azi %g, ele %g" % (who, a, e))

    def _spot_new_row(self):
        t = self._loc_table()
        if t is None:
            return
        t._add()
        self._spot_to_row()

    def _row_to_spot(self):
        t = self._loc_table()
        if t is None or t.current() < 0:
            return
        r = t.rows()[t.current()]
        try:
            self.map.spot[0], self.map.spot[1] = float(r["azi"]), float(r["ele"])
        except (TypeError, ValueError, KeyError):
            return
        self._spot_send()

    def _update_map(self):
        g = self._geom_from_ui()
        if g.mode == "linear":
            w, h = g.screen_deg_linear()
        else:
            w, h = g.screen_deg_true()
        self.map.set_extent(w / 2, h / 2)
        self.map.pd = (g.pd_x_deg, g.pd_y_deg, g.pd_size_deg) if g.mode == "linear" else None
        t = self._loc_table()
        locs = []
        if t is not None:
            cur = t.current()
            for i, r in enumerate(t.rows()):
                try:
                    locs.append((r.get("stimID", i + 1), float(r["azi"]), float(r["ele"]), i == cur))
                except (TypeError, ValueError, KeyError):
                    pass
        self.map.locs = locs
        self.map.update()

    def _probe_changed(self):
        self.lbl_probe.setText(self.probe_tab.summary_text())

    def _save_preset(self):
        st = self._cur_stim()
        if st is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save preset", "%s_preset.json" % st.name,
                                                        "Preset (*.json)")
        if path:
            import json
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"stimulus": st.name, "params": st.clean(self.form.values())}, f, indent=1)
            self._log("Preset saved: %s" % path)

    def _load_preset(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load preset", "", "Preset (*.json)")
        if not path:
            return
        import json
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            name = d["stimulus"]
            stimuli.get(name)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "VisRig", "Not a VisRig preset: %s" % e)
            return
        self.s.setdefault("stim_params", {})[name] = d.get("params", {})
        names = [s.name for s in stimuli.ALL]
        if self._cur_stim() and self._cur_stim().name == name:
            st = stimuli.get(name)
            self.form.build(st.params, st.clean(d.get("params", {})))
            self._after_form()
            self._estimate()
        else:
            self.stim_list.setCurrentRow(names.index(name))
        self._log("Preset loaded: %s" % path)

    # ------------------------------------------------------------------ rig tab
    def _rig_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        col1 = QtWidgets.QVBoxLayout()
        col2 = QtWidgets.QVBoxLayout()
        lay.addLayout(col1, 1)
        lay.addLayout(col2, 1)
        # display
        g = QtWidgets.QGroupBox("Stimulus display")
        f = QtWidgets.QFormLayout(g)
        self.c_mon = QtWidgets.QComboBox()
        self.c_mode = QtWidgets.QComboBox()
        self.c_mode.addItems(["fullscreen", "borderless", "window (test)"])
        self.c_mode.setToolTip("fullscreen = exclusive full screen, the most reliable vsync (like PsychoPy).\n"
                               "borderless = a frameless window over the monitor.\nwindow = for testing on one screen.")
        self.sp_fps = QtWidgets.QDoubleSpinBox()
        self.sp_fps.setRange(0, 500)
        self.sp_fps.setDecimals(3)
        self.sp_fps.setSpecialValueText("measure")
        self.sp_fps.setToolTip("leave on 'measure': the refresh is measured when the window opens")
        self.c_idle = QtWidgets.QComboBox()
        self.c_idle.addItems(["grey", "pd_white", "grid", "white", "black"])
        self.c_idle.setToolTip("what the screen shows between runs: grey; grey with the photodiode patch white "
                               "(to place the sensor); alignment grid every 10 deg; full white; full black")
        self.c_idle.currentTextChanged.connect(lambda t: self.procs.stim_send("idle", t))
        hb = QtWidgets.QHBoxLayout()
        self.b_win = button("Open stimulus window", "primary", self._toggle_window)
        hb.addWidget(self.b_win)
        hb.addWidget(button("↻ monitors", slot=lambda: self.procs.stim_send("list_monitors")))
        hb.addStretch(1)
        f.addRow("Monitor", self.c_mon)
        f.addRow("Mode", self.c_mode)
        f.addRow("Refresh (Hz)", self.sp_fps)
        f.addRow("Between runs show", self.c_idle)
        f.addRow(hb)
        self.lbl_win = QtWidgets.QLabel("closed")
        self.lbl_win.setWordWrap(True)
        self.lbl_win.setProperty("muted", True)
        f.addRow(self.lbl_win)
        col1.addWidget(g)
        # geometry
        g = QtWidgets.QGroupBox("Screen geometry")
        f = QtWidgets.QFormLayout(g)

        def dsp(lo, hi, dec=2, suf=""):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setSuffix(suf)
            s.valueChanged.connect(self._geom_changed)
            return s
        self.g_width = dsp(1, 500, 2, " cm")
        self.g_width.setToolTip("width of the lit picture area (measure the image, not the bezel)")
        self.g_dist = dsp(1, 500, 2, " cm")
        self.g_mode = QtWidgets.QComboBox()
        self.g_mode.addItems(["linear", "spherical"])
        self.g_mode.setToolTip("linear = PsychoPy 'deg' units (same as your old experiments)\n"
                               "spherical = per-pixel perspective correction, true visual angle")
        self.g_mode.currentTextChanged.connect(self._geom_changed)
        self.g_ex = dsp(-200, 200, 2, " cm")
        self.g_ey = dsp(-200, 200, 2, " cm")
        self.g_pdx = dsp(-500, 500, 2, " deg")
        self.g_pdy = dsp(-500, 500, 2, " deg")
        self.g_pds = dsp(0.1, 100, 2, " deg")
        f.addRow("Picture width", self.g_width)
        f.addRow("Eye – screen distance", self.g_dist)
        f.addRow("Degrees", self.g_mode)
        he = QtWidgets.QHBoxLayout()
        he.addWidget(self.g_ex)
        he.addWidget(self.g_ey)
        f.addRow("Eye offset x / y (spherical)", he)
        hp = QtWidgets.QHBoxLayout()
        hp.addWidget(self.g_pdx)
        hp.addWidget(self.g_pdy)
        hp.addWidget(self.g_pds)
        f.addRow("Photodiode patch x / y / size", hp)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(button("Import from PsychoPy Monitor Center", slot=self._import_psychopy,
                            tip="reads width and distance of e.g. OKN_monitors"))
        hb.addWidget(button("Place photodiode patch…", "primary", self._place_pd,
                            tip="move the patch under the sensor, live on the stimulus screen"))
        hb.addStretch(1)
        f.addRow(hb)
        self.lbl_geom = QtWidgets.QLabel()
        self.lbl_geom.setWordWrap(True)
        self.lbl_geom.setProperty("muted", True)
        f.addRow(self.lbl_geom)
        col1.addWidget(g)
        col1.addStretch(1)
        # arduino
        g = QtWidgets.QGroupBox("Arduino (TTL, IR LED, photodiode power)")
        f = QtWidgets.QFormLayout(g)
        self.c_port = QtWidgets.QComboBox()
        self.c_port.setEditable(True)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(self.c_port, 1)
        hb.addWidget(button("↻", slot=self._refresh_ports))
        f.addRow("Port", hb)
        hb = QtWidgets.QHBoxLayout()
        self.b_ser = button("Connect", "primary", self._toggle_serial)
        hb.addWidget(self.b_ser)
        hb.addWidget(button("TTL test pulse", slot=lambda: self.procs.stim_send("ttl_test", 0.5),
                            tip="0.5 s TTL high - check it arrives in Open Ephys"))
        hb.addWidget(button("Upload firmware…", slot=lambda: self._firmware("rig"),
                            tip="compile and upload the rig sketch with your pin numbers (arduino-cli)"))
        hb.addWidget(button("Sync tester…", slot=self._sync_tester,
                            tip="a second Arduino standing in for the OneBox, to check TTLs and timing"))
        hb.addStretch(1)
        f.addRow(hb)
        self.lbl_ser = QtWidgets.QLabel("not connected")
        self.lbl_ser.setWordWrap(True)
        self.lbl_ser.setProperty("muted", True)
        f.addRow(self.lbl_ser)
        col2.addWidget(g)
        col2.addWidget(self._lrf_group())
        col2.addWidget(self._camera_group())
        g = QtWidgets.QGroupBox("Wiring and timing")
        gl = QtWidgets.QVBoxLayout(g)
        t = QtWidgets.QLabel(
            "<b>Arduino</b> (sketch: File → Show Arduino sketch): TTL pin → OneBox; IR LED driver pin; photodiode "
            "powered from the Arduino.<br><b>Photodiode</b> signal + ground → OneBox ADC, sensor on the patch in "
            "the bottom-left corner (<i>Place photodiode patch…</i> moves the patch under it).<br><br>"
            "<b>Timing:</b> every frame is drawn, flipped on the vertical refresh and time-stamped; the TTL edge is "
            "sent right after the flip that shows the change. The photodiode in the OneBox gives the true screen "
            "time. Run <i>Sync test</i> once to measure the TTL → light delay of the rig.<br><br>"
            "<b>Files per run</b> (data folder / date_genotype / date_genotype_area_treatment_RFM1 …): <tt>_events.csv</tt> one row per stimulus "
            "presentation with flip times; <tt>_ttl.csv</tt> every TTL edge (PC time) to match the OneBox edges; "
            "<tt>_frames.csv</tt> every frame; <tt>_run.json</tt> settings; <tt>.avi</tt> eye video, <tt>_pupil.csv</tt> "
            "and pupil per frame, on the same PC clock.")
        t.setWordWrap(True)
        t.setTextFormat(QtCore.Qt.RichText)
        gl.addWidget(t)
        col2.addWidget(g)
        col2.addStretch(1)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        sc.setWidget(w)
        return sc

    # camera properties: name -> (label, step, tooltip)
    CAM_PROPS = (
        ("exposure", "Exposure", 1.0, "DirectShow: log2 seconds, e.g. -6 = 1/64 s, -5 = 1/32 s (must stay shorter "
                                      "than one frame); other drivers: their own units"),
        ("gain", "Gain", 1.0, "sensor gain; more gain = brighter but noisier"),
        ("brightness", "Brightness", 1.0, ""),
        ("contrast", "Contrast", 1.0, ""),
        ("gamma", "Gamma", 1.0, ""),
        ("saturation", "Saturation", 1.0, "no effect on IR / monochrome cameras"),
        ("sharpness", "Sharpness", 1.0, ""),
        ("focus", "Focus", 1.0, "only with autofocus off"),
    )

    def _camera_group(self):
        box = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(box)
        bl.setContentsMargins(0, 0, 0, 0)
        g = QtWidgets.QGroupBox("Eye camera")
        fl = QtWidgets.QFormLayout(g)
        self.sp_cam = QtWidgets.QSpinBox()
        self.sp_cam.setRange(-1, 20)
        self.sp_cam.setSpecialValueText("simulated eye")
        self.sp_cw = QtWidgets.QSpinBox()
        self.sp_cw.setRange(0, 4096)
        self.sp_ch = QtWidgets.QSpinBox()
        self.sp_ch.setRange(0, 4096)
        self.sp_cfps = QtWidgets.QSpinBox()
        self.sp_cfps.setRange(0, 1000)
        self.c_back = QtWidgets.QComboBox()
        self.c_back.addItems(["auto", "dshow", "msmf", "any"])
        hz = QtWidgets.QHBoxLayout()
        hz.addWidget(self.sp_cw)
        hz.addWidget(QtWidgets.QLabel("×"))
        hz.addWidget(self.sp_ch)
        hz.addWidget(QtWidgets.QLabel("at"))
        hz.addWidget(self.sp_cfps)
        hz.addWidget(QtWidgets.QLabel("fps"))
        fl.addRow("Camera index", self.sp_cam)
        fl.addRow("Size (0 = camera default)", hz)
        fl.addRow("Driver", self.c_back)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(button("Start / stop camera", slot=self._toggle_camera))
        hb.addWidget(button("Play a recorded eye video…", slot=self._open_video,
                            tip="run an existing .avi through the tracker to tune the detection"))
        hb.addStretch(1)
        fl.addRow(hb)
        bl.addWidget(g)
        return box

    def _camera_image_tab(self):
        """Experiment panel, Camera tab: the camera's image settings and the software adjustment."""
        w = QtWidgets.QWidget()
        gl = QtWidgets.QGridLayout(w)
        gl.setContentsMargins(8, 6, 8, 6)
        gl.setVerticalSpacing(4)
        self.cam_spin, self.cam_now = {}, {}
        self.cam_overrides = {}           # properties changed by you, re-applied whenever the camera opens
        self.cam_defaults = {}            # what the camera reported before VisRig changed anything
        self.c_autoexp = QtWidgets.QComboBox()
        self.c_autoexp.addItems(["camera default", "on", "off (manual)"])
        self.c_autoexp.currentIndexChanged.connect(self._autoexp_changed)
        self.c_autofocus = QtWidgets.QComboBox()
        self.c_autofocus.addItems(["camera default", "on", "off"])
        self.c_autofocus.currentIndexChanged.connect(self._autofocus_changed)
        # 3 settings per row: the most used first
        pos = {"brightness": (0, 0), "contrast": (0, 2), "gamma": (0, 4), "exposure": (1, 0), "gain": (1, 2),
               "saturation": (2, 0), "sharpness": (2, 2), "focus": (2, 4)}
        gl.addWidget(QtWidgets.QLabel("Auto exposure"), 1, 4)
        gl.addWidget(self.c_autoexp, 1, 5)
        gl.addWidget(QtWidgets.QLabel("Autofocus"), 3, 0)
        gl.addWidget(self.c_autofocus, 3, 1)
        for i, (k, lab, step, tip) in enumerate(self.CAM_PROPS):
            r, c0 = pos[k]
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(-100000, 100000)
            sp.setDecimals(1 if k == "exposure" else 0)
            sp.setSingleStep(step)
            sp.setKeyboardTracking(False)
            sp.setEnabled(False)
            if tip:
                sp.setToolTip(tip)
            sp.valueChanged.connect(lambda v, k=k: self._cam_prop_changed(k, v))
            self.cam_spin[k] = sp
            gl.addWidget(QtWidgets.QLabel(lab), r, c0)
            gl.addWidget(sp, r, c0 + 1)
        r = 3
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(button("Read from camera", slot=lambda: self.procs.cam_send("camera_read")))
        hb.addWidget(button("Reset to camera values", slot=self._cam_reset,
                            tip="forget your changes and put back what the camera had when it opened"))
        hb.addWidget(button("Driver settings…", slot=lambda: self.procs.cam_send("camera_prop", "settings", 1),
                            tip="the camera's own settings dialog (DirectShow cameras on Windows)"))
        hb.addStretch(1)
        gl.addLayout(hb, r, 2, 1, 4)
        self.lbl_camprops = QtWidgets.QLabel("Start the camera to read its settings. Values the driver ignores "
                                             "jump back after you change them. Camera index, size and driver: "
                                             "Rig setup.")
        self.lbl_camprops.setWordWrap(True)
        self.lbl_camprops.setProperty("muted", True)
        gl.addWidget(self.lbl_camprops, r + 2, 0, 1, 6)
        # software adjustment
        sw = QtWidgets.QGroupBox("Software adjustment (when the camera can't do it)")
        sl = QtWidgets.QHBoxLayout(sw)
        self.sp_sbright = QtWidgets.QSpinBox()
        self.sp_sbright.setRange(-128, 128)
        self.sp_scontr = QtWidgets.QDoubleSpinBox()
        self.sp_scontr.setRange(0.2, 8.0)
        self.sp_scontr.setSingleStep(0.1)
        self.sp_scontr.setValue(1.0)
        self.sp_scontr.setSuffix(" ×")
        self.sp_sgamma = QtWidgets.QDoubleSpinBox()
        self.sp_sgamma.setRange(0.2, 5.0)
        self.sp_sgamma.setSingleStep(0.1)
        self.sp_sgamma.setValue(1.0)
        self.sp_sgamma.setToolTip("> 1 brightens the dark parts (the eye) without saturating the bright ones")
        for lab, w_ in (("Brightness", self.sp_sbright), ("Contrast", self.sp_scontr), ("Gamma", self.sp_sgamma)):
            w_.valueChanged.connect(self._soft_changed)
            sl.addWidget(QtWidgets.QLabel(lab))
            sl.addWidget(w_)
        sl.addWidget(button("Reset", slot=lambda: (self.sp_sbright.setValue(0), self.sp_scontr.setValue(1.0),
                                                   self.sp_sgamma.setValue(1.0))))
        sw.setToolTip("Changes the image used for tracking and the recorded video. Prefer exposure, gain and IR "
                      "light: they add real signal, this only stretches it.")
        gl.addWidget(sw, r + 1, 0, 1, 6)
        gl.setRowStretch(r + 3, 1)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        sc.setWidget(w)
        return sc

    def _soft_params(self):
        return {"brightness": self.sp_sbright.value(), "contrast": self.sp_scontr.value(),
                "gamma": self.sp_sgamma.value()}

    def _soft_changed(self, *a):
        self.procs.cam_send("set", {"soft": self._soft_params()})

    def _cam_prop_changed(self, k, v):
        if getattr(self, "_cam_filling", False):
            return
        self.cam_overrides[k] = float(v)
        if k == "exposure" and self.c_autoexp.currentIndex() != 2:
            self.c_autoexp.blockSignals(True)          # manual exposure needs auto exposure off
            self.c_autoexp.setCurrentIndex(2)
            self.c_autoexp.blockSignals(False)
            self.cam_overrides["auto_exposure"] = "off"
            self.procs.cam_send("camera_props", {"auto_exposure": "off"})
        self.procs.cam_send("camera_props", {k: float(v)})

    def _autoexp_changed(self, i):
        v = [None, "on", "off"][i]
        if v is None:
            self.cam_overrides.pop("auto_exposure", None)
            return
        self.cam_overrides["auto_exposure"] = v
        self.procs.cam_send("camera_props", {"auto_exposure": v})

    def _autofocus_changed(self, i):
        v = [None, 1.0, 0.0][i]
        if v is None:
            self.cam_overrides.pop("autofocus", None)
            return
        self.cam_overrides["autofocus"] = v
        self.procs.cam_send("camera_props", {"autofocus": v})

    def _cam_reset(self):
        self.cam_overrides = {}
        for cb in (self.c_autoexp, self.c_autofocus):
            cb.blockSignals(True)
            cb.setCurrentIndex(0)
            cb.blockSignals(False)
        if self.cam_defaults:
            self.procs.cam_send("camera_props", dict(self.cam_defaults))
        self._log("Camera settings reset to the values the camera had when it opened")

    def _cam_props_msg(self, d):
        vals = d.get("values") or {}
        if d.get("defaults") and not self.cam_defaults:
            self.cam_defaults = {k: v for k, v in vals.items() if v is not None and k in self.cam_spin}
        self._cam_filling = True
        for k, sp in self.cam_spin.items():
            v = vals.get(k)
            if v is None:
                continue
            sp.setEnabled(True)
            sp.setValue(float(v))
        self._cam_filling = False
        ign = [k for k, want in (d.get("requested") or {}).items()
               if k in vals and vals[k] is not None and isinstance(want, float) and abs(vals[k] - want) > 1e-3]
        if ign:
            self.lbl_camprops.setText("The camera did not take: %s (it reports %s). Try another driver, or the "
                                      "driver settings / software adjustment." % (
                                          ", ".join(ign), ", ".join("%g" % vals[k] for k in ign)))
        elif d.get("requested"):
            self.lbl_camprops.setText("Applied: " + ", ".join(
                "%s %s" % (k, v if isinstance(v, str) else "%g" % v) for k, v in d["requested"].items()))

    # ================================================================== settings
    def _restore(self):
        s = self.s
        se = s["session"]
        self.e_mouse.setText(se.get("mouse", ""))
        self.e_geno.setText(se.get("genotype", ""))
        self.e_area.setText(se.get("area", "SC"))
        self.c_treat.setCurrentText(se.get("treatment", "C"))
        self.e_dir.setText(se.get("data_dir", ""))
        self.e_notes.setText(se.get("notes", ""))
        self.cb_rec.setChecked(bool(s.get("record_pupil", True)))
        self.cb_irsync.setChecked(bool(s.get("ir_sync", True)))
        self.cb_oe.setChecked(bool(s.get("oe_record", False)))
        d = s["display"]
        self.c_mode.setCurrentIndex({"fullscreen": 0, "borderless": 1}.get(d.get("mode"), 2))
        self.sp_fps.setValue(float(d.get("assume_fps", 0)))
        self.c_idle.setCurrentText(d.get("idle", "grey"))
        g = self.geom
        for wdg in (self.g_width, self.g_dist, self.g_ex, self.g_ey, self.g_pdx, self.g_pdy, self.g_pds, self.g_mode):
            wdg.blockSignals(True)
        self.g_width.setValue(g.width_cm)
        self.g_dist.setValue(g.distance_cm)
        self.g_mode.setCurrentText(g.mode)
        self.g_ex.setValue(g.eye_x_cm)
        self.g_ey.setValue(g.eye_y_cm)
        self.g_pdx.setValue(g.pd_x_deg)
        self.g_pdy.setValue(g.pd_y_deg)
        self.g_pds.setValue(g.pd_size_deg)
        for wdg in (self.g_width, self.g_dist, self.g_ex, self.g_ey, self.g_pdx, self.g_pdy, self.g_pds, self.g_mode):
            wdg.blockSignals(False)
        self._update_geom_label()
        self.b_settings.setChecked(bool(s.get("show_settings", True)))
        self._toggle_det_box()
        tr = s.get("traces") or {}
        self.traces.set_axes(tr.get("axes", "x"))
        self.traces.cb_blink.setChecked(bool(tr.get("hide_blinks", True)))
        c = s["camera"]
        self.sp_cam.setValue(int(c.get("index", 0)))
        self.sp_cw.setValue(int(c.get("width", 640)))
        self.sp_ch.setValue(int(c.get("height", 480)))
        self.sp_cfps.setValue(int(c.get("fps", 60)))
        self.c_back.setCurrentText(c.get("backend", "auto"))
        self.cam_overrides = dict(c.get("props") or {})
        for cb, key, opts in ((self.c_autoexp, "auto_exposure", [None, "on", "off"]),
                              (self.c_autofocus, "autofocus", [None, 1.0, 0.0])):
            cb.blockSignals(True)
            v = self.cam_overrides.get(key)
            cb.setCurrentIndex(opts.index(v) if v in opts else 0)
            cb.blockSignals(False)
        sw = c.get("soft") or {}
        for w_, k, dv in ((self.sp_sbright, "brightness", 0), (self.sp_scontr, "contrast", 1.0),
                          (self.sp_sgamma, "gamma", 1.0)):
            w_.blockSignals(True)
            w_.setValue(sw.get(k, dv))
            w_.blockSignals(False)
        from ..pupil.detector import DEFAULTS
        dt = dict(DEFAULTS)
        dt.update(s.get("detector") or {})
        self._det_roi = dt.get("roi")
        widgets = (self.c_thrmode, self.sl_thr, self.sp_off, self.sp_blur, self.sp_close, self.sp_circ, self.sp_mind,
                   self.sp_move, self.sp_size, self.sp_drift, self.sp_pxmm, self.sp_open, self.sp_conf)
        for wdg in widgets:
            wdg.blockSignals(True)
        self.c_thrmode.setCurrentText(dt["threshold_mode"])
        self.sl_thr.setValue(int(dt["threshold"]))
        self.lbl_thr.setText(str(int(dt["threshold"])))
        self.sp_off.setValue(int(dt["auto_offset"]))
        self.sp_blur.setValue(int(dt["blur"]))
        self.sp_close.setValue(int(dt["close"]))
        self.sp_circ.setValue(float(dt["min_circularity"]))
        self.sp_mind.setValue(int(dt["min_diam"]))
        self.sp_open.setValue(int(dt["open"]))
        self.sp_conf.setValue(float(dt["min_confidence"]))
        self.sp_move.setValue(float(s["kin"].get("move_thresh", 20)))
        self.sp_drift.setValue(float(s["kin"].get("drift_thresh", 1.0)))
        self.sp_size.setValue(float(s["kin"].get("size_thresh", 8)))
        self.sp_pxmm.setValue(float(s.get("px_per_mm", 0)))
        for wdg in widgets:
            wdg.blockSignals(False)
        self._det_changed()
        name = s.get("stimulus", "baden")
        for i in range(self.stim_list.count()):
            if self.stim_list.item(i).data(QtCore.Qt.UserRole) == name:
                self.stim_list.setCurrentRow(i)
                break
        else:
            self.stim_list.setCurrentRow(0)
        self._probe_changed()
        geo = s.get("window", {}).get("geometry")
        if geo:
            try:
                self.restoreGeometry(QtCore.QByteArray.fromHex(geo.encode()))
            except Exception:
                pass
        else:
            self.resize(1360, 880)
        self._start_maximized = bool(s.get("window", {}).get("maximized", self.isMaximized()))

    def fit_to_screen(self):
        """Called once the window is shown. Restoring a maximized window before it is shown sometimes leaves
        it wider than the screen on Windows (mostly with two monitors of different sizes): the right side is
        cut off until it is un-maximized and maximized again. Do exactly that, and keep the normal (not
        maximized) size inside the screen the window is on."""
        want_max = self._start_maximized or self.isMaximized()
        if self.isMaximized():
            self.showNormal()
        scr = QtWidgets.QWidget.screen(self) or QtWidgets.QApplication.primaryScreen()   # self.screen is the preview
        if scr is not None:
            av = scr.availableGeometry()
            fr = self.frameGeometry()
            extra_w = max(0, fr.width() - self.width())
            extra_h = max(0, fr.height() - self.height())
            w = min(self.width(), av.width() - extra_w)
            h = min(self.height(), av.height() - extra_h)
            if (w, h) != (self.width(), self.height()):
                self.resize(max(w, 400), max(h, 300))
            fr = self.frameGeometry()
            x = min(max(fr.x(), av.x()), av.right() - fr.width() + 1)
            y = min(max(fr.y(), av.y()), av.bottom() - fr.height() + 1)
            if (x, y) != (fr.x(), fr.y()):
                self.move(x, y)
        if want_max:
            QtCore.QTimer.singleShot(0, self.showMaximized)

    def _collect(self):
        s = self.s
        s["session"] = {"mouse": self.e_mouse.text().strip(), "genotype": self.e_geno.text().strip(),
                        "area": self.e_area.text().strip(), "treatment": self.c_treat.currentText().strip(),
                        "data_dir": self.e_dir.text().strip(), "notes": self.e_notes.text()}
        s["record_pupil"] = self.cb_rec.isChecked()
        s["ir_sync"] = self.cb_irsync.isChecked()
        s["oe_record"] = self.cb_oe.isChecked()
        s["display"] = {"monitor": self.c_mon.currentIndex() if self.c_mon.count() else s["display"].get("monitor", 1),
                        "mode": ["fullscreen", "borderless", "window"][self.c_mode.currentIndex()],
                        "assume_fps": self.sp_fps.value(), "idle": self.c_idle.currentText()}
        s["geometry"] = self._geom_from_ui().to_dict()
        s["serial"] = {"port": self.c_port.currentText().split(" - ")[0].strip()}
        s["show_settings"] = self.b_settings.isChecked()
        s["traces"] = {"axes": self.traces.axes, "hide_blinks": self.traces.cb_blink.isChecked()}
        s["camera"] = {"index": self.sp_cam.value(), "width": self.sp_cw.value(), "height": self.sp_ch.value(),
                       "fps": self.sp_cfps.value(), "backend": self.c_back.currentText(),
                       "props": dict(self.cam_overrides), "soft": self._soft_params()}
        s["detector"] = self._det_params()
        s["kin"] = {"move_thresh": self.sp_move.value(), "size_thresh": self.sp_size.value(),
                    "drift_thresh": self.sp_drift.value()}
        s["px_per_mm"] = self.sp_pxmm.value()
        s["probe"] = self.probe_tab.plan.to_dict()
        cur = self._cur_stim()
        if cur:
            s["stimulus"] = cur.name
            s.setdefault("stim_params", {})[cur.name] = self.form.values()
        s["window"] = {"geometry": bytes(self.saveGeometry().toHex()).decode(), "maximized": self.isMaximized()}
        return s

    def closeEvent(self, ev):
        if self.running:
            r = QtWidgets.QMessageBox.question(self, "VisRig", "A stimulus is running. Stop it and quit?")
            if r != QtWidgets.QMessageBox.Yes:
                ev.ignore()
                return
            self.procs.stim_send("stop")
        try:
            settings_mod.save(self._collect())
        except Exception as e:
            print("settings not saved:", e)
        self._lrf_close()
        self.procs.stop()
        ev.accept()

    # ================================================================== stimulus selection
    def _cur_stim(self):
        it = self.stim_list.currentItem()
        return stimuli.get(it.data(QtCore.Qt.UserRole)) if it else None

    def _stim_changed(self, cur, prev):
        if prev is not None:
            self.s.setdefault("stim_params", {})[prev.data(QtCore.Qt.UserRole)] = self.form.values()
        st = self._cur_stim()
        if st is None:
            return
        row = self.stim_list.currentRow()
        if self.stim_list2.currentRow() != row:
            self.stim_list2.blockSignals(True)
            self.stim_list2.setCurrentRow(row)
            self.stim_list2.blockSignals(False)
        self.stim_desc.setText(st.description)
        self.stim_desc2.setText(st.description)
        self.stim_title.setText(st.label)
        vals = st.defaults()
        vals.update(self.s.get("stim_params", {}).get(st.name, {}))
        self.form.build(st.params, st.clean(vals))
        self._after_form()
        self._estimate()

    def _after_form(self):
        st = self._cur_stim()
        is_sc = st is not None and st.name == "sc_battery"
        self.spot_box.setVisible(is_sc)
        t = self._loc_table()
        if t is not None:
            t.changed.connect(self._update_map)
            t.selected.connect(lambda *_: self._update_map())
        self._update_map()
        self._spot_send()

    def _defaults(self):
        st = self._cur_stim()
        if st:
            self.form.build(st.params, st.defaults())
            self._after_form()
            self._estimate()

    def _ctx(self):
        size = self.win_info.get("size") or [self.geom.width_px, self.geom.height_px]
        g = self._geom_from_ui()
        g.width_px, g.height_px = size
        return Context(fps=self.fps, width_px=size[0], height_px=size[1], ppd=g.ppd)

    def _estimate(self):
        st = self._cur_stim()
        if st is None:
            return
        p = st.clean(self.form.values())
        c = self._ctx()
        self._summary(st, p)
        probs = st.check(p, c)
        if probs:
            self._set_est("⚠ " + "; ".join(probs))
            return
        try:
            n = st.count_frames(p, c)
            extra = ""
            if st.name == "rfm":
                inf = st.info(p)
                extra = " - %d frames of %d × %d, values %.2g … %.2g" % (inf["n_frames"], inf["frame_w"],
                                                                         inf["frame_h"], inf["min"], inf["max"])
            self._set_est("<b>Duration %s</b>  (%d frames at %.2f Hz)%s" % (fmt_minutes(n / c.fps), n, c.fps, extra))
        except Exception as e:
            self._set_est("⚠ %s" % e)

    def _set_est(self, txt):
        self.lbl_est.setText(txt)
        self.lbl_est2.setText(txt)

    def _summary(self, st, p):
        """Changed parameters (vs. the PsychoPy defaults) shown on the Experiment tab."""
        d = st.defaults()
        lab = {q.key: q.label for q in st.params}
        diff = []
        for k, v in p.items():
            if k == "locations":
                locs = ["%s (azi %s, ele %s)" % (r.get("stimID", "?"), r.get("azi"), r.get("ele")) for r in v]
                diff.append("Locations: <b>%s</b>" % ("; ".join(locs) if locs else "none"))
                continue
            dv = st.clean({k: d[k]})[k]
            if v != dv:
                diff.append("%s: <b>%s</b>" % (lab.get(k, k), ", ".join("%g" % x for x in v) if isinstance(v, list)
                                               else (os.path.basename(v) if isinstance(v, str) and os.sep in v else v)))
        self.stim_summary.setText(("Changed from the defaults: " + "; ".join(diff)) if diff else
                                  "<span style='color:%s'>All parameters at the PsychoPy defaults.</span>" % theme.MUTED)

    # ================================================================== run
    def _out_base(self, st_name):
        from .. import naming
        return naming.run_base(self.e_dir.text().strip() or os.path.expanduser("~"), self.e_mouse.text(),
                               self.e_geno.text(), self.e_area.text(), self.c_treat.currentText(), st_name)

    def _update_name(self):
        if not hasattr(self, "lbl_name"):
            return
        st = self._cur_stim() if hasattr(self, "stim_list") else None
        if st is None:
            self.lbl_name.setText("–")
            return
        base = self._out_base(st.name)
        self.lbl_name.setText("<b>%s</b> <span style='color:%s'>in %s</span>" % (
            os.path.basename(base), theme.MUTED, os.path.basename(os.path.dirname(base))))

    def _run(self):
        if self.running:
            return
        st = self._cur_stim()
        if st is None:
            return
        p = st.clean(self.form.values())
        probs = st.check(p, self._ctx())
        if probs:
            QtWidgets.QMessageBox.warning(self, "VisRig", "\n".join(probs))
            return
        if not self.e_geno.text().strip() or not self.e_area.text().strip():
            r = QtWidgets.QMessageBox.question(self, "VisRig", "Genotype or brain area is empty - the file name "
                                               "will say 'genotype' / 'area'. Run anyway?")
            if r != QtWidgets.QMessageBox.Yes:
                return
        if not self.serial_ok:
            r = QtWidgets.QMessageBox.question(
                self, "VisRig", "The Arduino is not connected, so NO TTLs will reach the OneBox.\nRun anyway?")
            if r != QtWidgets.QMessageBox.Yes:
                return
        base = self._out_base(st.name)
        self._launch(st, p, base, self._run_meta(base))

    def _run_meta(self, base):
        return {"mouse": self.e_mouse.text().strip(), "genotype": self.e_geno.text().strip(),
                "area": self.e_area.text().strip(), "treatment": self.c_treat.currentText().strip(),
                "run_name": os.path.basename(base),
                "notes": self.e_notes.text(), "ir_led": self.ir_on, "camera_recording": False,
                "pupil_px_per_mm": self.sp_pxmm.value(), "probe": self.probe_tab.meta(),
                "ir_sync": self.cb_irsync.isChecked() and self.ir_on and self.cb_rec.isChecked() and self.cam_open,
                "pc_time": datetime.datetime.now().isoformat(timespec="seconds")}

    def _launch(self, st, p, base, meta):
        """Start a checked run (also used by LiveRF's blocks). If the run is to be recorded in Open Ephys
        through LiveRF, ask LiveRF first and start only when the recording is running (liverf_mixin)."""
        if self._oe_wanted(st):
            self._oe_begin(st, p, base, meta)
            return
        self._launch_now(st, p, base, meta)

    def _launch_now(self, st, p, base, meta):
        """Opens the stimulus window first if needed, then starts the run."""
        self.pending_run = (st, p, base, meta)
        self._set_running(True)
        self.lbl_run.setText("Preparing…")
        settings_mod.save(self._collect())
        if not self.win_info.get("open"):
            self._log("Opening the stimulus window…")
            self._open_window()
        else:
            self._start_pending()

    def _start_pending(self):
        if not self.pending_run:
            return
        st, p, base, meta = self.pending_run
        self.run_stim = st.name                     # what is (about to be) running, for LiveRF's stop_stimulus
        if self.cb_rec.isChecked() and not self.cam_open \
                and not getattr(self, "_cam_wait_done", False):
            # start the camera BEFORE the stimulus: opening a USB camera mid-run costs frames, and the
            # pupil would not be recorded at all
            self._cam_wait_done = True
            self._cam_wait_until = time.time() + 12.0
            self._log("Starting the camera first (Record pupil is on)…")
            self.lbl_run.setText("Starting the camera…")
            self._toggle_camera()
            return
        self._cam_wait_done = False
        self._cam_wait_until = None
        self.pending_run = None
        meta["ir_sync"] = self.cb_irsync.isChecked() and self.ir_on and self.cb_rec.isChecked() and self.cam_open
        os.makedirs(os.path.dirname(base), exist_ok=True)
        self.run_base = base
        self._rec_by_run = False
        if self.cb_rec.isChecked() and self.cam_open and not self.recording:
            self.procs.cam_send("rec_start", base)
            meta["camera_recording"] = True
            self._rec_by_run = True
        self._last_progress = time.time()       # the 'no frames' watchdog starts from this run
        self._noprog_warned = True               # armed when the run has really started
        if self.b_screen.isChecked():
            self.procs.stim_send("preview", True)
        try:
            self._lrf_run_start(st, p, base, meta)      # before the run command: arrives before the first TTL
        except Exception as e:
            self._log("⚠ LiveRF link: %s" % e)
        self.procs.stim_send("run", st.name, p, base, meta)
        self._log("Run %s → %s" % (st.label, os.path.basename(base)))
        self.subtitle.setText("Running: %s" % st.label)

    def _stop(self):
        if self._oe_wait is not None:          # still waiting for the Open Ephys recording: Stop = Cancel
            self._oe_cancel("cancelled on VisRig")
            return
        self._cam_wait_done = False
        self._cam_wait_until = None
        if self.pending_run:
            self.pending_run = None
            self._set_running(False)
        self.procs.stim_send("stop")

    def _set_running(self, on):
        self.running = on
        if hasattr(self, "map"):
            self._spot_send()
        self.b_run.setEnabled(not on)
        self.b_stop.setEnabled(on)
        self.stim_list.setEnabled(not on)
        self.stim_list2.setEnabled(not on)
        self.form.setEnabled(not on)
        if not on:
            self.subtitle.setText(LONG_NAME)

    def _run_done(self, d):
        try:
            self._lrf_run_end(d)
            self._files_run_done(d)
        except Exception as e:
            self._log("⚠ LiveRF link: %s" % e)
        QtCore.QTimer.singleShot(300, self._update_name)        # the next number
        self._set_running(False)
        if getattr(self, "_rec_by_run", False):
            self.procs.cam_send("rec_stop")
            self._rec_by_run = False
            if d.get("ir_sync"):
                self._pending_camsync = (d["base"] + "_pupil.csv", d["ir_sync"])
        if not d.get("ok"):
            self._log("Run not started: %s" % d.get("error"))
            self.lbl_run.setText("Not started: %s" % d.get("error"))
            QtWidgets.QMessageBox.warning(self, "VisRig", str(d.get("error")))
            return
        word = "STOPPED" if d.get("aborted") else "finished"
        msg = ("Run %s: %d frames, %d dropped, frame %.3f ± %.3f ms (max %.1f), %d presentations, %d TTL edges%s"
               % (word, d["frames"], d["dropped"], d["mean_interval_ms"], d["sd_interval_ms"], d["max_interval_ms"],
                  d["events"], d["ttl_edges"], "" if d.get("ttl_sent") else " - NO ARDUINO, TTLs not sent"))
        self._log(msg)
        self.lbl_run.setText(msg)
        if d["dropped"]:
            why = d.get("drop_causes") or {}
            self._log("⚠ %d dropped frames%s - see _frames.csv (dropped, prep_ms, draw_ms columns)" % (
                d["dropped"], (" - time went to: " + ", ".join("%s %d" % kv for kv in
                                                              sorted(why.items(), key=lambda kv: -kv[1])))
                if why else ""))
        self.prog.setValue(1000 if not d.get("aborted") else self.prog.value())
        self._append_session_log(d)

    def _append_session_log(self, d):
        try:
            base = d["base"]
            path = os.path.join(os.path.dirname(base), "session_log.csv")
            new = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as f:
                if new:
                    f.write("time,files,stimulus,frames,dropped,aborted,ttl_sent,notes\n")
                st = os.path.basename(base).split("_")[-1]
                f.write('%s,%s,%s,%d,%d,%d,%d,"%s"\n' % (datetime.datetime.now().isoformat(timespec="seconds"),
                                                       os.path.basename(base), st, d["frames"], d["dropped"],
                                                       int(bool(d.get("aborted"))), int(bool(d.get("ttl_sent"))),
                                                       self.e_notes.text().replace('"', "'")))
        except Exception as e:
            self._log("session log not written: %s" % e)

    # ================================================================== display / geometry
    def _geom_from_ui(self):
        g = Geometry.from_dict(self.geom.to_dict())
        g.width_cm, g.distance_cm = self.g_width.value(), self.g_dist.value()
        g.mode = self.g_mode.currentText()
        g.eye_x_cm, g.eye_y_cm = self.g_ex.value(), self.g_ey.value()
        g.pd_x_deg, g.pd_y_deg, g.pd_size_deg = self.g_pdx.value(), self.g_pdy.value(), self.g_pds.value()
        if self.win_info.get("size"):
            g.width_px, g.height_px = self.win_info["size"]
        return g

    def _geom_changed(self, *a):
        self.geom = self._geom_from_ui()
        self._update_geom_label()
        if self.win_info.get("open"):
            self.procs.stim_send("geometry", self.geom.to_dict())
        self.est_timer.start(400)

    def _update_geom_label(self):
        self.lbl_geom.setText(self._geom_from_ui().describe())
        if hasattr(self, "map"):
            self._update_map()

    def _import_psychopy(self):
        mons = find_psychopy_monitors()
        path = None
        if mons:
            names = sorted(mons)
            pre = names.index("OKN_monitors") if "OKN_monitors" in names else 0
            name, ok = QtWidgets.QInputDialog.getItem(self, "PsychoPy monitor", "Monitor Center entry:", names, pre,
                                                      False)
            if not ok:
                return
            path = mons[name]
        else:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "PsychoPy monitor file (…/psychopy3/monitors/*.json)", os.environ.get("APPDATA", ""),
                "PsychoPy monitor (*.json)")
            if not path:
                return
        try:
            d = read_psychopy_monitor(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "VisRig", "Could not read %s:\n%s" % (path, e))
            return
        if "width_cm" in d:
            self.g_width.setValue(d["width_cm"])
        if "distance_cm" in d:
            self.g_dist.setValue(d["distance_cm"])
        self._log("Imported from PsychoPy %s: %s" % (os.path.basename(path), d))

    def _place_pd(self):
        if not self.win_info.get("open"):
            r = QtWidgets.QMessageBox.question(self, "Photodiode patch", "Open the stimulus window to see the patch?")
            if r == QtWidgets.QMessageBox.Yes:
                self._open_window()
        d = PdDialog(self)
        d.exec()
        self.procs.stim_send("idle", self.c_idle.currentText())

    def _toggle_window(self):
        if self.win_info.get("open"):
            self.procs.stim_send("close_window")
        else:
            self._open_window()

    def _open_window(self):
        mode = ["fullscreen", "borderless", "window"][self.c_mode.currentIndex()]
        idx = self.c_mon.currentIndex() if self.c_mon.count() else int(self.s["display"].get("monitor", 1))
        self.lbl_win.setText("opening… (measuring the refresh rate)")
        self.procs.stim_send("open_window", idx, mode, self._geom_from_ui().to_dict(), self.sp_fps.value())
        self.procs.stim_send("idle", self.c_idle.currentText())

    # ================================================================== Arduino
    def _refresh_ports(self):
        cur = self.c_port.currentText().split(" - ")[0].strip() or self.s["serial"].get("port", "")
        self.c_port.clear()
        ports = list_ports()
        for dev, desc in ports:
            self.c_port.addItem(desc, dev)
        if cur:
            i = next((k for k, (dev, _) in enumerate(ports) if dev == cur), -1)
            if i >= 0:
                self.c_port.setCurrentIndex(i)
            else:
                self.c_port.setEditText(cur)

    def _port(self):
        return self.c_port.currentText().split(" - ")[0].strip()

    def _connect_serial(self):
        port = self._port()
        if port:
            self.lbl_ser.setText("connecting to %s…" % port)
            self.procs.stim_send("serial_open", port)

    def _toggle_serial(self):
        if self.serial_ok:
            self.procs.stim_send("serial_close")
        else:
            self._connect_serial()

    def _toggle_ir(self):
        self.procs.stim_send("ir", not self.ir_on)

    # ================================================================== camera
    def _toggle_camera(self):
        if self.cam_open:
            self.procs.cam_send("close")
        else:
            self.procs.cam_send("open", self.sp_cam.value(), self.sp_cw.value(), self.sp_ch.value(),
                                self.sp_cfps.value(), self.c_back.currentText())
            self.cam_defaults = {}
            if self.cam_overrides:                       # your settings, every time the camera opens
                self.procs.cam_send("camera_props", dict(self.cam_overrides))
            self.procs.cam_send("set", {"soft": self._soft_params()})
            self.view.clear("opening camera…")

    def _open_video(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Eye video", self.e_dir.text(),
                                                        "Videos (*.avi *.mp4 *.mov *.mkv);;All files (*)")
        if path:
            self.procs.cam_send("open_file", path)
            self.view.clear("opening video…")

    def _calibrate(self):
        from .calibration import CalibrationDialog
        if getattr(self, "calib", None) is None:
            self.calib = CalibrationDialog(self)
            self.calib.applied.connect(self._calib_applied)
            self.calib.finished.connect(lambda *_: setattr(self, "calib", None))
            self.calib.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.calib.show()
        self.calib.raise_()

    def _firmware(self, kind):
        from .tools import FirmwareDialog
        d = FirmwareDialog(self, kind)
        d.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        d.show()

    def _sync_tester(self):
        from .tools import SyncTesterDialog
        if getattr(self, "tester", None) is None:
            self.tester = SyncTesterDialog(self)
            self.tester.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            self.tester.destroyed.connect(lambda *_: setattr(self, "tester", None))
        self.tester.show()
        self.tester.raise_()

    def _camsync(self, path, blinks):
        from ..camsync import analyze
        try:
            r = analyze(path, blinks)
        except Exception as e:
            self._log("Camera sync: could not analyse %s (%s)" % (os.path.basename(path), e))
            return
        if "delay_ms" in r:
            self._log("Camera sync: frames arrive %.0f ms after the light change (spread %.0f ms over %d transitions, "
                      "frame %.1f ms) - pupil CSV has t_exposure = t - %.0f ms" % (
                          r["delay_ms"], r["delay_spread_ms"], r["n_transitions"], r["frame_interval_ms"],
                          r["delay_ms"]))
        else:
            errs = "; ".join(b.get("error", "") for b in r["blinks"] if b.get("error"))
            self._log("⚠ Camera sync: no delay measured - %s" % (errs or "no blinks found"))

    def _calib_applied(self, v):
        self.sp_pxmm.setValue(v)
        self._log("Pupil scale set: %.3f px per mm" % v)

    def _toggle_rec(self):
        if self.recording:
            self.procs.cam_send("rec_stop")
        else:
            if not self.cam_open:
                self.b_rec.setChecked(False)
                return
            base = self._out_base("pupil_only")
            os.makedirs(os.path.dirname(base), exist_ok=True)
            self.procs.cam_send("rec_start", base)

    def _det_params(self):
        return {"threshold_mode": self.c_thrmode.currentText(), "threshold": self.sl_thr.value(),
                "auto_offset": self.sp_off.value(), "blur": self.sp_blur.value(), "close": self.sp_close.value(),
                "min_circularity": self.sp_circ.value(), "min_diam": self.sp_mind.value(),
                "open": self.sp_open.value(), "min_confidence": self.sp_conf.value(), "roi": self._det_roi}

    def _det_changed(self, *a):
        self.lbl_thr.setText(str(self.sl_thr.value()))
        self.sl_thr.setEnabled(self.c_thrmode.currentText() == "manual")
        self.sp_off.setEnabled(self.c_thrmode.currentText() == "auto")
        p = self._det_params()
        p.update(show_mask=self.cb_mask.isChecked(), move_thresh=self.sp_move.value(),
                 size_thresh=self.sp_size.value(), drift_thresh=self.sp_drift.value(), axes=self.traces.axes)
        self.procs.cam_send("set", p)
        self.traces.px_per_mm = self.sp_pxmm.value()

    def _start_roi(self):
        self.view.roi_mode = True
        self.view.update()

    def _roi_drawn(self, roi):
        self._det_roi = list(roi) if roi else None
        self.traces.clear()                       # positions from the old region would distort the plots
        self._det_changed()

    # ================================================================== messages from the processes
    def _poll(self):
        self._sync_screen_page()
        try:
            self._lrf_poll()
        except Exception as e:                       # the LiveRF link must never stop the rig
            self._log("⚠ LiveRF link: %s" % e)
        wu = getattr(self, "_cam_wait_until", None)
        if wu and self.pending_run and not self.cam_open and time.time() > wu:
            self._log("⚠ The camera did not start - running WITHOUT pupil recording")
            self._start_pending()
        for _ in range(50):
            try:
                m = self.procs.stim_msg.get_nowait()
            except queue.Empty:
                break
            self._stim_msg(m)
        last_frame = None
        for _ in range(20):
            try:
                m = self.procs.cam_msg.get_nowait()
            except queue.Empty:
                break
            if m[0] == "frame":
                self.traces.add(m[1]["samples"])
                try:
                    self._lrf_samples(m[1]["samples"])
                except Exception as e:
                    self._log("⚠ LiveRF link (eye): %s" % e)
                last_frame = m[1]
            else:
                self._cam_msg(m)
        if last_frame is not None:
            self._show_frame(last_frame)
        if self.running and not self.pending_run and not getattr(self, "_noprog_warned", True) and \
                time.time() - getattr(self, "_last_progress", time.time()) > 3.0:
            self._noprog_warned = True
            self._log("⚠ No frames from the stimulus screen for 3 s - is the stimulus window minimised, covered, or on "
                      "the wrong monitor? (Rig setup → Monitor, Mode: fullscreen)")
        if not self.procs.stim.is_alive() and not getattr(self, "_stim_dead", False):
            self._stim_dead = True
            self._log("⚠ The stimulus process stopped (exit code %s). Restart VisRig." % self.procs.stim.exitcode)
            set_chip(self.chip_disp, "Display", "bad")

    def _stim_msg(self, m):
        kind, d = m[0], (m[1] if len(m) > 1 else None)
        if kind == "monitors":
            self.monitors = d
            cur = self.s["display"].get("monitor", 1)
            self.c_mon.clear()
            for mo in d:
                self.c_mon.addItem("%d: %s  %d×%d @ %d Hz  (at %d, %d)" % (
                    mo["index"] + 1, mo["name"], mo["width"], mo["height"], mo["refresh"], mo["x"], mo["y"]))
            if d:
                self.c_mon.setCurrentIndex(min(int(cur), len(d) - 1))
        elif kind == "window":
            self.win_info = d
            if self.b_screen.isChecked():           # the new window needs to know the preview is wanted
                self.procs.stim_send("preview", bool(d.get("open")))
                self.screen.set_geometry(self._geom_from_ui())
                if not d.get("open"):
                    self.screen.clear("Stimulus window closed")
            if d.get("open"):
                self.fps = float(d["fps"])
                self.b_win.setText("Close stimulus window")
                txt = ("%d × %d px, %.3f Hz (%s; driver says %g Hz), %s<br>%s" % (
                    d["size"][0], d["size"][1], d["fps"], d["fps_source"], d["fps_reported"], d["renderer"],
                    d["geometry"]))
                self.lbl_win.setText(txt)
                bad = "vsync" in d["fps_source"] or "llvmpipe" in d["renderer"].lower()
                if d.get("primary") and d.get("mode") != "window":
                    bad = True
                    self._log("⚠ The stimulus window opened on your MAIN screen (the one with VisRig). Choose the rig "
                              "monitor in Rig setup → Monitor, or it will stall whenever VisRig covers it.")
                set_chip(self.chip_disp, "Display %.1f Hz" % d["fps"], "warn" if bad else "ok")
                if bad:
                    self._log("⚠ Display: %s, renderer %s" % (d["fps_source"], d["renderer"]))
                self._update_geom_label()
                self._estimate()
                if self.pending_run:
                    self._start_pending()
            else:
                self.b_win.setText("Open stimulus window")
                self.lbl_win.setText("closed")
                set_chip(self.chip_disp, "Display", "off")
        elif kind == "serial":
            self.serial_ok = bool(d.get("ok"))
            self.b_ser.setText("Disconnect" if self.serial_ok else "Connect")
            if self.serial_ok:
                ident = d.get("ident") or "no answer to '?' - old sketch? (TTL works, IR LED needs the VisRig sketch)"
                self.lbl_ser.setText("connected to %s - %s" % (d["port"], ident))
                set_chip(self.chip_ard, "Arduino %s" % d["port"], "ok")
            else:
                self.lbl_ser.setText("not connected" + (": %s" % d["error"] if d.get("error") else ""))
                set_chip(self.chip_ard, "Arduino", "bad" if d.get("error") not in ("", "closed") else "off")
                if d.get("error") not in ("", "closed", None):
                    self._log("Arduino: %s" % d["error"])
        elif kind == "ir":
            self.ir_on = bool(d["on"]) and bool(d["ok"])
            self.b_ir.setChecked(self.ir_on)
            self.b_ir.setText("IR LED: on" if self.ir_on else "IR LED: off")
            set_chip(self.chip_ir, "IR LED", "ok" if self.ir_on else "off")
            if not d["ok"]:
                self._log("IR LED: Arduino not connected")
        elif kind == "run_started":
            self._last_progress = time.time()
            self._stall_warned = False
            self._noprog_warned = False
            self.prog.setValue(0)
            self._run_total = d["frames"]
            self._run_fps = d["fps"]
        elif kind == "stall":
            if not getattr(self, "_stall_warned", False):
                self._stall_warned = True
                why = ("it was minimised - VisRig restored it" if d.get("iconified") else
                       "it is probably covered by another window")
                where = (" It is on your MAIN screen: choose the rig monitor in Rig setup → Monitor."
                         if d.get("primary") else "")
                self._log("⚠ The stimulus screen stopped refreshing for %.1f s (%s).%s Frames and TTLs pause while "
                          "this happens." % (d["seconds"], why, where))
                QtWidgets.QMessageBox.warning(self, "VisRig", "The stimulus screen stopped refreshing (%s).%s\n\n"
                                              "Keep the stimulus window on the rig monitor, in fullscreen, and "
                                              "uncovered." % (why, where))
        elif kind == "preview":
            self._last_preview = time.time()
            if self.left_stack.currentIndex() == 1:
                self.screen.show_frame(d)
        elif kind == "progress":
            self._last_progress = time.time()
            tot = max(1, d["total"])
            self.prog.setValue(int(1000 * d["frame"] / tot))
            left = (tot - d["frame"]) / getattr(self, "_run_fps", 60.0)
            self.lbl_run.setText("%s   |   %s elapsed, %s left   |   TTL %s   |   dropped frames: %d" % (
                d["label"], fmt_minutes(d["elapsed"]), fmt_minutes(left), "HIGH" if d["ttl"] else "low", d["dropped"]))
        elif kind == "run_done":
            self._run_done(d)
        elif kind == "status":
            self._log(str(d))
        elif kind == "error":
            self._log("⚠ " + str(d))
            if self.pending_run and "open_window" in str(d):
                self.pending_run = None
                self._set_running(False)
                self.lbl_win.setText("could not open: %s" % str(d).splitlines()[0])
        elif kind == "hello":
            self._log("Stimulus process ready (VisRig %s)" % d.get("version"))

    def _cam_msg(self, m):
        kind, d = m[0], (m[1] if len(m) > 1 else None)
        if kind == "camera":
            self.cam_open = bool(d.get("open"))
            self.b_cam.setText("Stop camera" if self.cam_open else "Start camera")
            self.b_cam.setProperty("good", not self.cam_open)
            self.b_cam.style().unpolish(self.b_cam)
            self.b_cam.style().polish(self.b_cam)
            if self.cam_open and self.pending_run and getattr(self, "_cam_wait_until", None):
                QtCore.QTimer.singleShot(1500, self._start_pending)   # let the camera settle, then run
            if self.cam_open:
                set_chip(self.chip_cam, "Camera", "ok")
                self._log("Camera: %s %d×%d" % (d["name"], d["width"], d["height"]))
                self.traces.clear()
            else:
                set_chip(self.chip_cam, "Camera", "off")
                self.view.clear()
                self.lbl_camfps.setText("")
        elif kind == "camera_props":
            self._cam_props_msg(d)
        elif kind == "recording":
            self.recording = bool(d["on"])
            self.b_rec.setChecked(self.recording)
            set_chip(self.chip_rec, "● Rec" if self.recording else "Rec", "rec" if self.recording else "off")
            self._log(("Pupil recording → %s.avi" % os.path.basename(d["base"])) if self.recording else
                      "Pupil recording stopped (%d frames)" % d.get("frames", 0))
            if not self.recording and getattr(self, "calib", None) is not None:
                self.calib.recording_done(d["base"])
            pend = getattr(self, "_pending_camsync", None)
            if not self.recording and pend and os.path.normpath(pend[0]) == os.path.normpath(d["base"] + "_pupil.csv"):
                self._pending_camsync = None
                QtCore.QTimer.singleShot(300, lambda p=pend: self._camsync(*p))
        elif kind == "error":
            self._log("⚠ " + str(d).splitlines()[0])
            if "did not open" in str(d):
                self.view.clear("camera did not open")

    def _show_frame(self, d):
        self.view.set_frame(d)
        r, k = d["res"], d["kin"]
        mm = self.sp_pxmm.value()
        self.lbl_camfps.setText("%.1f fps%s%s" % (d["fps"], ("  ·  %d dropped" % d["dropped"]) if d["dropped"] else "",
                                                  ("  ·  rec %d" % d["rec_frames"]) if d["rec_frames"] >= 0 else ""))
        if r.get("valid"):
            self.r_diam.setText(("%.2f mm" % (r["diameter"] / mm)) if mm > 0 else ("%.1f px" % r["diameter"]))
            self.r_pos.setText("x %.0f  y %.0f\nconf %.2f" % (r["cx"], r["cy"], r["confidence"]))
        else:
            self.r_diam.setText("–")
            self.r_pos.setText("not found\n ")
        mv = k.get("moving", "")
        arrows = {"right": "→", "up-right": "↗", "up": "↑", "up-left": "↖", "left": "←", "down-left": "↙",
                  "down": "↓", "down-right": "↘"}
        if mv in arrows:
            self.r_eye.setText("%s moving %s" % (arrows[mv], mv))
            self.r_eye.setStyleSheet("font-size:16px; font-weight:700; color:%s" % theme.WARN)
        elif mv.startswith("drift-") and mv[6:] in arrows:
            sp = math.hypot(k.get("drift_vx", 0.0), k.get("drift_vy", 0.0))
            self.r_eye.setText("%s drifting %s\n%.1f px/s" % (arrows[mv[6:]], mv[6:], sp))
            self.r_eye.setStyleSheet("font-size:15px; font-weight:700; color:%s" % theme.ACCENT)
        else:
            self.r_eye.setText({"still": "● still", "lost": "lost / blink"}.get(mv, "–"))
            self.r_eye.setStyleSheet("font-size:16px; font-weight:700; color:%s" % (
                theme.OK if mv == "still" else theme.MUTED))
        sz = k.get("size", "")
        pct = k.get("dd_pct", math.nan)
        col = {"dilating": theme.BAD, "constricting": theme.ACCENT, "stable": theme.OK}.get(sz, theme.MUTED)
        txt = {"dilating": "▲ dilating", "constricting": "▼ constricting", "stable": "● stable",
               "lost": "lost / blink"}.get(sz, "–")
        if sz in ("dilating", "constricting", "stable") and math.isfinite(pct):
            txt += "  %+.0f %%/s" % pct
        self.r_size.setText(txt)
        self.r_size.setStyleSheet("font-size:16px; font-weight:700; color:%s" % col)

    # ================================================================== misc
    def _log(self, msg):
        self.log.appendPlainText("%s  %s" % (time.strftime("%H:%M:%S"), msg))
        self.status.showMessage(msg.splitlines()[0][:200], 8000)

    def _browse_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Data folder", self.e_dir.text())
        if d:
            self.e_dir.setText(d)

    def _open_data_dir(self):
        d = self.e_dir.text().strip()
        if d:
            os.makedirs(d, exist_ok=True)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

    def _show_sketch(self):
        p = theme.resource("arduino")
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(p))


class PdDialog(QtWidgets.QDialog):
    """Place the photodiode patch under the sensor: the patch flashes on the stimulus screen while you
    move it. Position in pixels from the bottom-left corner of the picture (stored as PsychoPy degrees)."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Place the photodiode patch")
        g = main._geom_from_ui()
        self.W, self.H, self.ppd = g.width_px, g.height_px, g.ppd
        x, y, d = g.pd_px()
        lay = QtWidgets.QVBoxLayout(self)
        t = QtWidgets.QLabel("The patch flashes white / black on the stimulus screen. Move it until it sits fully "
                             "under the sensor (arrow keys: 1 px, Shift: 10 px; + / - change the size). A patch a bit "
                             "larger than the sensor is fine - it may run off the screen edge.")
        t.setWordWrap(True)
        lay.addWidget(t)
        f = QtWidgets.QFormLayout()
        self.sx, self.sy, self.sd = QtWidgets.QSpinBox(), QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for sp, lo, hi in ((self.sx, -200, self.W + 200), (self.sy, -200, self.H + 200), (self.sd, 4, 600)):
            sp.setRange(lo, hi)
            sp.setSuffix(" px")
            sp.valueChanged.connect(self._apply)
        self.sx.blockSignals(True)
        self.sy.blockSignals(True)
        self.sx.setValue(int(round(x + self.W / 2)))
        self.sy.setValue(int(round(y + self.H / 2)))
        self.sd.blockSignals(True)
        self.sd.setValue(int(round(d)))
        for sp in (self.sx, self.sy, self.sd):
            sp.blockSignals(False)
        f.addRow("Centre from the left edge", self.sx)
        f.addRow("Centre from the bottom edge", self.sy)
        f.addRow("Diameter", self.sd)
        lay.addLayout(f)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(button("Into the corner", slot=self._corner, tip="centre 30 px from both edges, 70 px wide"))
        hb.addWidget(button("PsychoPy position", slot=self._legacy, tip="(-78, -42) deg, 5 deg - as the old files"))
        self.cb_flash = QtWidgets.QCheckBox("Flash")
        self.cb_flash.setChecked(True)
        self.cb_flash.toggled.connect(self._idle)
        hb.addWidget(self.cb_flash)
        hb.addStretch(1)
        lay.addLayout(hb)
        self.lbl = QtWidgets.QLabel()
        self.lbl.setProperty("muted", True)
        lay.addWidget(self.lbl)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok)
        bb.accepted.connect(self.accept)
        lay.addWidget(bb)
        self._idle()
        self._apply()

    def _idle(self):
        self.main.procs.stim_send("idle", "pd_flash" if self.cb_flash.isChecked() else "pd_white")

    def _corner(self):
        self.sx.setValue(30)
        self.sy.setValue(30)
        self.sd.setValue(70)

    def _legacy(self):
        self.sx.setValue(int(round(-78 * self.ppd + self.W / 2)))
        self.sy.setValue(int(round(-42 * self.ppd + self.H / 2)))
        self.sd.setValue(int(round(5 * self.ppd)))

    def _apply(self, *a):
        m = self.main
        xd = (self.sx.value() - self.W / 2) / self.ppd
        yd = (self.sy.value() - self.H / 2) / self.ppd
        dd = self.sd.value() / self.ppd
        for sp, v in ((m.g_pdx, xd), (m.g_pdy, yd), (m.g_pds, dd)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        m._geom_changed()
        self.lbl.setText("= (%.2f, %.2f) deg, %.2f deg wide (PsychoPy degrees, %.2f px/deg)" % (xd, yd, dd, self.ppd))

    def keyPressEvent(self, ev):
        st = 10 if ev.modifiers() & QtCore.Qt.ShiftModifier else 1
        k = ev.key()
        if k == QtCore.Qt.Key_Left:
            self.sx.setValue(self.sx.value() - st)
        elif k == QtCore.Qt.Key_Right:
            self.sx.setValue(self.sx.value() + st)
        elif k == QtCore.Qt.Key_Up:
            self.sy.setValue(self.sy.value() + st)
        elif k == QtCore.Qt.Key_Down:
            self.sy.setValue(self.sy.value() - st)
        elif k in (QtCore.Qt.Key_Plus, QtCore.Qt.Key_Equal):
            self.sd.setValue(self.sd.value() + 2 * st)
        elif k == QtCore.Qt.Key_Minus:
            self.sd.setValue(self.sd.value() - 2 * st)
        else:
            super().keyPressEvent(ev)


# ====================================================================== entry
def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    if "--version" in argv:
        print(__version__)
        return 0
    if "--selftest" in argv:
        from ..selftest import run_selftest
        i = argv.index("--selftest")
        out = argv[i + 1] if len(argv) > i + 1 else "visrig_selftest.txt"
        return run_selftest(out)
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(argv[:1])
    app.setApplicationName("VisRig")
    theme.apply_theme(app)
    splash = theme.Splash(__version__, LONG_NAME)
    splash.show()
    splash.step("Starting the stimulus and camera processes…", 0.3)
    procs = Procs()
    splash.step("Building the window…", 0.7)
    w = MainWindow(procs)
    splash.step("Ready", 1.0)
    w.show()
    QtCore.QTimer.singleShot(0, w.fit_to_screen)       # re-maximize once shown (see fit_to_screen)
    splash.close()
    return app.exec()
