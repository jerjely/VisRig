"""Tools: Arduino firmware upload and the sync tester (second Arduino as a stand-in OneBox)."""
from __future__ import annotations

import glob
import json
import os
import tempfile
import threading
import time

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import firmware as fw
from .. import synctest as st
from ..arduino import list_ports
from . import theme
from .theme import button


def _port_combo():
    c = QtWidgets.QComboBox()
    c.setEditable(True)
    for dev, desc in list_ports():
        c.addItem(desc, dev)
    return c


def _port(c):
    return c.currentText().split(" - ")[0].strip()


# ====================================================================== firmware
class FirmwareDialog(QtWidgets.QDialog):
    """Write a sketch with the chosen pins, compile and upload it with arduino-cli."""

    def __init__(self, main, kind="rig"):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Arduino firmware")
        self.resize(760, 640)
        s = main.s.setdefault("firmware", {})
        lay = QtWidgets.QVBoxLayout(self)
        g = QtWidgets.QGroupBox("Sketch")
        f = QtWidgets.QFormLayout(g)
        self.c_kind = QtWidgets.QComboBox()
        self.c_kind.addItems(["Rig Arduino (TTL, IR LED, photodiode power)",
                              "Sync tester (second Arduino standing in for the OneBox)"])
        self.c_kind.setCurrentIndex(0 if kind == "rig" else 1)
        self.c_kind.currentIndexChanged.connect(self._kind)
        f.addRow("Sketch", self.c_kind)
        self.c_board = QtWidgets.QComboBox()
        for lab, fq in fw.BOARDS:
            self.c_board.addItem(lab, fq)
        self.c_board.setCurrentIndex(int(s.get("board", 0)))
        f.addRow("Board", self.c_board)
        hp = QtWidgets.QHBoxLayout()
        self.c_port = _port_combo()
        hp.addWidget(self.c_port, 1)
        hp.addWidget(button("↻", slot=self._ports))
        f.addRow("Port", hp)
        lay.addWidget(g)
        self.g_rig = QtWidgets.QGroupBox("Rig Arduino pins")
        f = QtWidgets.QFormLayout(self.g_rig)
        self.sp_ttl = QtWidgets.QSpinBox()
        self.sp_ttl.setRange(0, 69)
        self.sp_ttl.setValue(int(s.get("ttl_pin", 8)))
        self.sp_ir = QtWidgets.QSpinBox()
        self.sp_ir.setRange(0, 69)
        self.sp_ir.setValue(int(s.get("ir_pin", 9)))
        self.sp_pdp = QtWidgets.QSpinBox()
        self.sp_pdp.setRange(-1, 69)
        self.sp_pdp.setSpecialValueText("5V pin (no digital pin)")
        self.sp_pdp.setValue(int(s.get("pd_power_pin", -1)))
        self.cb_irs = QtWidgets.QCheckBox("IR LED on at power-up")
        self.cb_irs.setChecked(bool(s.get("ir_start", False)))
        f.addRow("TTL out pin (→ OneBox)", self.sp_ttl)
        f.addRow("IR LED pin", self.sp_ir)
        f.addRow("Photodiode power pin", self.sp_pdp)
        f.addRow(self.cb_irs)
        lay.addWidget(self.g_rig)
        self.g_tst = QtWidgets.QGroupBox("Tester pins")
        f = QtWidgets.QFormLayout(self.g_tst)
        self.c_tin = QtWidgets.QComboBox()
        self.c_tin.addItems(["2", "3"])
        self.c_tin.setCurrentText(str(s.get("ttl_in", 2)))
        self.c_pdin = QtWidgets.QComboBox()
        self.c_pdin.addItems(["A0", "A1", "A2", "A3", "A4", "A5"])
        self.c_pdin.setCurrentText(str(s.get("pd_pin", "A0")))
        f.addRow("TTL in (interrupt pin) D", self.c_tin)
        f.addRow("Photodiode signal in", self.c_pdin)
        w = QtWidgets.QLabel("Wire: rig Arduino TTL pin → this D pin; photodiode signal → this analog pin; "
                             "connect the GNDs of both Arduinos and the photodiode.")
        w.setWordWrap(True)
        w.setProperty("muted", True)
        f.addRow(w)
        lay.addWidget(self.g_tst)
        hb = QtWidgets.QHBoxLayout()
        self.b_up = button("Compile and upload", "primary", self._upload)
        hb.addWidget(self.b_up)
        hb.addWidget(button("Save .ino…", slot=self._save))
        hb.addStretch(1)
        self.lbl_cli = QtWidgets.QLabel()
        self.lbl_cli.setProperty("muted", True)
        hb.addWidget(self.lbl_cli)
        lay.addLayout(hb)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        lay.addWidget(self.log, 1)
        self.proc = None
        self.queue = []
        self._kind()
        self._cli_label()

    def _ports(self):
        cur = _port(self.c_port)
        self.c_port.clear()
        for dev, desc in list_ports():
            self.c_port.addItem(desc, dev)
        if cur:
            self.c_port.setEditText(cur)

    def _kind(self):
        rig = self.c_kind.currentIndex() == 0
        self.g_rig.setVisible(rig)
        self.g_tst.setVisible(not rig)

    def _opts(self):
        if self.c_kind.currentIndex() == 0:
            return "rig", {"ttl_pin": self.sp_ttl.value(), "ir_pin": self.sp_ir.value(),
                           "pd_power_pin": self.sp_pdp.value(), "ir_start": self.cb_irs.isChecked()}
        return "tester", {"ttl_in": int(self.c_tin.currentText()), "pd_pin": self.c_pdin.currentText()}

    def _remember(self):
        kind, o = self._opts()
        s = self.main.s.setdefault("firmware", {})
        s.update(o)
        s["board"] = self.c_board.currentIndex()

    def _cli_label(self):
        c = fw.find_cli(self.main.s.get("firmware", {}).get("cli", ""))
        self.lbl_cli.setText(("arduino-cli: %s" % c) if c else "arduino-cli not found yet")

    def _save(self):
        kind, o = self._opts()
        name = "visrig_ttl.ino" if kind == "rig" else "visrig_tester.ino"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save sketch", name, "Arduino sketch (*.ino)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(fw.render(kind, o))
            self.log.appendPlainText("Saved %s" % path)
            self._remember()

    def _msg(self, s):
        self.log.appendPlainText(s)

    def _upload(self):
        port = _port(self.c_port)
        if not port:
            QtWidgets.QMessageBox.warning(self, "Firmware", "Choose the Arduino's port.")
            return
        self._remember()
        cli = fw.find_cli(self.main.s.get("firmware", {}).get("cli", ""))
        if not cli:
            r = QtWidgets.QMessageBox.question(
                self, "arduino-cli",
                "Uploading needs arduino-cli (the Arduino command-line tool, ~30 MB). No Arduino IDE 2 / arduino-cli "
                "was found.\n\nDownload it from arduino.cc into the VisRig settings folder?")
            if r != QtWidgets.QMessageBox.Yes:
                return
            self.b_up.setEnabled(False)
            self._msg("Downloading arduino-cli from %s …" % fw.cli_download_url())
            done = {}

            def work():
                try:
                    done["cli"] = fw.download_cli()
                except Exception as e:
                    done["err"] = str(e)
            th = threading.Thread(target=work, daemon=True)
            th.start()
            while th.is_alive():
                QtWidgets.QApplication.processEvents()
                time.sleep(0.05)
            self.b_up.setEnabled(True)
            if not done.get("cli"):
                self._msg("Download failed: %s" % done.get("err", "arduino-cli not found after download"))
                return
            cli = done["cli"]
            self._cli_label()
        # the rig Arduino's port is held by the stimulus process: free it while uploading
        self._reconnect = False
        if self.main.serial_ok and self.main._port() == port:
            self.main.procs.stim_send("serial_close")
            self._reconnect = True
            self._msg("Disconnected VisRig from %s for the upload" % port)
            time.sleep(0.3)
        kind, o = self._opts()
        sk = fw.write_sketch(kind, o, os.path.join(tempfile.gettempdir(), "visrig_sketches"))
        self._msg("Sketch written: %s" % sk)
        self.cli, self.sketch, self.port = cli, sk, port
        self.fqbn = self.c_board.currentData()
        self.b_up.setEnabled(False)
        # is the board core there?
        self._run([cli, "core", "list"], self._after_core_list, quiet=True)

    def _after_core_list(self, code, out):
        core = ":".join(self.fqbn.split(":")[:2])
        have = code == 0 and core in out
        if not have:
            r = QtWidgets.QMessageBox.question(
                self, "Board core", "arduino-cli needs the %s board core (first time only, downloaded from "
                "arduino.cc, ~50 MB). Install it?" % core)
            if r != QtWidgets.QMessageBox.Yes:
                self._finish(False)
                return
        self.queue = fw.steps(self.cli, self.sketch, self.fqbn, self.port, have)
        self._next(0, "")

    def _next(self, code, out):
        if code != 0:
            self._msg("✗ failed (exit code %s)" % code)
            self._finish(False)
            return
        if not self.queue:
            self._msg("✓ Uploaded.")
            self._finish(True)
            return
        desc, argv = self.queue.pop(0)
        self._msg("— %s …" % desc)
        self._run(argv, self._next)

    def _run(self, argv, then, quiet=False):
        p = QtCore.QProcess(self)
        p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        buf = []

        def read():
            t = bytes(p.readAll()).decode("utf-8", "replace")
            buf.append(t)
            if not quiet:
                self.log.insertPlainText(t)
                self.log.ensureCursorVisible()
        p.readyRead.connect(read)
        p.finished.connect(lambda code, _st: (read(), then(code, "".join(buf))))
        p.errorOccurred.connect(lambda e: (self._msg("could not start %s (%s)" % (argv[0], e)), then(-1, "")))
        self.proc = p
        p.start(argv[0], argv[1:])

    def _finish(self, ok):
        self.b_up.setEnabled(True)
        if getattr(self, "_reconnect", False):
            QtCore.QTimer.singleShot(800, self.main._connect_serial)
            self._msg("Reconnecting VisRig to %s" % self.port)
            self._reconnect = False


# ====================================================================== sync tester
class _Reader(QtCore.QObject):
    lines = QtCore.Signal(list)
    status = QtCore.Signal(str)

    def __init__(self, port):
        super().__init__()
        self.port = port
        self.running = True
        self.ser = None

    def run(self):
        try:
            import serial
            self.ser = serial.Serial(self.port, fw.TESTER_BAUD, timeout=0.05)
            time.sleep(2.0)
            self.ser.reset_input_buffer()
            self.ser.write(b"?")
            self.status.emit("connected to %s" % self.port)
        except Exception as e:
            self.status.emit("could not open %s: %s" % (self.port, e))
            return
        buf = b""
        batch, t_last = [], time.time()
        while self.running:
            try:
                buf += self.ser.read(4096)
            except Exception as e:
                self.status.emit("serial error: %s" % e)
                break
            *done, buf = buf.split(b"\n")
            batch += [d.decode("ascii", "replace") for d in done]
            if batch and time.time() - t_last > 0.05:
                self.lines.emit(batch)
                batch, t_last = [], time.time()
        try:
            self.ser.close()
        except Exception:
            pass

    def send(self, text):
        try:
            self.ser.write(text.encode())
        except Exception:
            pass


class _Ring:
    """Fixed-size numpy ring buffer of (t, value) - cheap to append and to read the last N seconds."""

    def __init__(self, n):
        self.t = np.zeros(n)
        self.v = np.zeros(n)
        self.n, self.i, self.full = n, 0, False

    def append(self, item):
        self.t[self.i], self.v[self.i] = item
        self.i += 1
        if self.i == self.n:
            self.i, self.full = 0, True

    def clear(self):
        self.i, self.full = 0, False

    def __len__(self):
        return self.n if self.full else self.i

    def __bool__(self):
        return len(self) > 0

    def __iter__(self):
        t, v = self.arrays()
        return iter(zip(t, v))

    def arrays(self, seconds=None):
        if self.full:
            t = np.concatenate([self.t[self.i:], self.t[:self.i]])
            v = np.concatenate([self.v[self.i:], self.v[:self.i]])
        else:
            t, v = self.t[:self.i], self.v[:self.i]
        if seconds is not None and t.size:
            k = np.searchsorted(t, t[-1] - seconds)
            t, v = t[k:], v[k:]
        return t, v


def _envelope(t, v, bins=1200):
    """Min/max per time bin: what a plot of thousands of points looks like, in at most 2 x bins points."""
    if t.size <= 2 * bins:
        return t, v
    edges = np.linspace(0, t.size, bins + 1).astype(int)
    lo = np.minimum.reduceat(v, edges[:-1])
    hi = np.maximum.reduceat(v, edges[:-1])
    tc = t[edges[:-1]]
    return np.repeat(tc, 2), np.column_stack([lo, hi]).ravel()


class SyncTesterDialog(QtWidgets.QDialog):
    """Second Arduino as a stand-in OneBox: TTL edges and photodiode changes with µs time stamps,
    TTL → light delay, and a comparison with a VisRig run's TTL log."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Sync tester - second Arduino as the OneBox")
        self.resize(1050, 760)
        self.reader = None
        self.thread = None
        self.clear()
        lay = QtWidgets.QVBoxLayout(self)
        tip = QtWidgets.QLabel(
            "Upload the <b>tester sketch</b> to a second Arduino (Tools → Arduino firmware). Wire the rig Arduino's TTL "
            "pin to its D2, the photodiode signal to its A0, and connect the grounds. Connect here, run a stimulus "
            "(the <i>Sync test</i> is ideal), then <b>Compare with the last run</b>.")
        tip.setWordWrap(True)
        lay.addWidget(tip)
        hb = QtWidgets.QHBoxLayout()
        self.c_port = _port_combo()
        hb.addWidget(QtWidgets.QLabel("Tester port"))
        hb.addWidget(self.c_port, 1)
        self.b_con = button("Connect", "primary", self._connect)
        hb.addWidget(self.b_con)
        hb.addWidget(button("Clear", slot=self._clear))
        self.lbl_st = QtWidgets.QLabel("not connected")
        self.lbl_st.setProperty("muted", True)
        hb.addWidget(self.lbl_st, 1)
        lay.addLayout(hb)
        th = QtWidgets.QHBoxLayout()
        self.sp_lo = QtWidgets.QSpinBox()
        self.sp_lo.setRange(0, 1023)
        self.sp_lo.setValue(300)
        self.sp_hi = QtWidgets.QSpinBox()
        self.sp_hi.setRange(0, 1023)
        self.sp_hi.setValue(700)
        th.addWidget(QtWidgets.QLabel("Photodiode thresholds low / high"))
        th.addWidget(self.sp_lo)
        th.addWidget(self.sp_hi)
        th.addWidget(button("Set", slot=self._send_thr))
        th.addWidget(button("Auto from the trace", slot=self._auto_thr,
                            tip="flash the patch first (Rig setup → Place photodiode patch…, Flash on)"))
        self.cb_auto = QtWidgets.QCheckBox("keep automatic")
        self.cb_auto.setChecked(True)
        self.cb_auto.setToolTip("set the thresholds from the trace by itself as soon as dark and bright levels are seen")
        th.addWidget(self.cb_auto)
        th.addSpacing(16)
        th.addWidget(QtWidgets.QLabel("Flicker hold"))
        self.sp_hold = QtWidgets.QDoubleSpinBox()
        self.sp_hold.setRange(0, 100)
        self.sp_hold.setDecimals(1)
        self.sp_hold.setValue(8.0)
        self.sp_hold.setSuffix(" ms")
        self.sp_hold.setToolTip("LCD backlights flicker (PWM): the light only counts as off after staying dark this long.\n"
                                "Must be longer than one backlight flicker period; shorter than the shortest dark phase.")
        self.sp_hold.valueChanged.connect(self._send_hold)
        th.addWidget(self.sp_hold)
        th.addSpacing(16)
        th.addWidget(QtWidgets.QLabel("Input range"))
        self.c_range = QtWidgets.QComboBox()
        self.c_range.addItems(["0 – 5 V", "0 – 1.1 V (weak signals)"])
        self.c_range.setToolTip("a photodiode made for the OneBox often swings only a few tens of mV: use 1.1 V")
        self.c_range.currentIndexChanged.connect(self._send_range)
        th.addWidget(self.c_range)
        th.addStretch(1)
        lay.addLayout(th)
        self.lbl_live = QtWidgets.QLabel("signal: –")
        self.lbl_live.setStyleSheet("font-weight:600")
        lay.addWidget(self.lbl_live)
        import pyqtgraph as pg
        self.pw = pg.PlotWidget()
        self.pw.setBackground("w")
        self.pw.setLabel("left", "photodiode (ADC)")
        self.pw.setLabel("bottom", "seconds")
        self.pw.showGrid(x=True, y=True, alpha=0.15)
        self.c_a = self.pw.plot(pen=pg.mkPen(theme.ACCENT, width=1), antialias=False)
        self.c_t = self.pw.plot(pen=pg.mkPen(theme.NAVY_3, width=1.3), stepMode=None, antialias=False)
        self.l_lo = pg.InfiniteLine(angle=0, pen=pg.mkPen("#c8463f", style=QtCore.Qt.DashLine))
        self.l_hi = pg.InfiniteLine(angle=0, pen=pg.mkPen("#2e9e6a", style=QtCore.Qt.DashLine))
        self.pw.addItem(self.l_lo)
        self.pw.addItem(self.l_hi)
        self.pw.setMinimumHeight(240)
        lay.addWidget(self.pw, 1)
        self.res = QtWidgets.QLabel()
        self.res.setTextFormat(QtCore.Qt.RichText)
        self.res.setWordWrap(True)
        self.res.setStyleSheet("background:white; border:1px solid %s; border-radius:6px; padding:8px" % theme.LINE)
        lay.addWidget(self.res)
        bb = QtWidgets.QHBoxLayout()
        bb.addWidget(button("Compare with the last run", "good", self._compare_last))
        bb.addWidget(button("Compare with a run…", slot=self._compare_pick))
        bb.addWidget(button("Save results…", slot=self._save))
        bb.addStretch(1)
        bb.addWidget(button("Close", slot=self.close))
        lay.addLayout(bb)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(250)
        self.cmp = None

    def clear(self):
        self.unwrap = st.Unwrapper()
        self.ttl, self.pd = [], []
        self.analog = _Ring(30000)            # 30 s of analog peaks at 1 kHz, numpy ring buffer
        self.t_ref = None
        self._last_auto = 0.0

    def _clear(self):
        self.clear()
        self.cmp = None

    def _connect(self):
        if self.reader is not None:
            self._disconnect()
            return
        port = _port(self.c_port)
        if self.main.serial_ok and self.main._port() == port:
            QtWidgets.QMessageBox.warning(self, "Sync tester", "%s is the rig Arduino. Choose the tester's port." % port)
            return
        self.reader = _Reader(port)
        self.thread = QtCore.QThread(self)
        self.reader.moveToThread(self.thread)
        self.thread.started.connect(self.reader.run)
        self.reader.lines.connect(self._lines)
        self.reader.status.connect(self.lbl_st.setText)
        self.thread.start()
        self.b_con.setText("Disconnect")
        QtCore.QTimer.singleShot(2600, self._send_thr)
        QtCore.QTimer.singleShot(2700, self._send_range)
        QtCore.QTimer.singleShot(2800, self._send_hold)

    def _disconnect(self):
        if self.reader is not None:
            self.reader.running = False
            self.thread.quit()
            self.thread.wait(1500)
        self.reader = self.thread = None
        self.b_con.setText("Connect")
        self.lbl_st.setText("not connected")

    def _send_hold(self, *a):
        if self.reader is not None:
            self.reader.send("H%d\nR1000\n" % int(self.sp_hold.value() * 1000))

    def _send_range(self, *a):
        if self.reader is not None:
            self.reader.send("V1\n" if self.c_range.currentIndex() == 1 else "V5\n")
        self.analog.clear()

    def _send_thr(self):
        if self.reader is not None:
            self.reader.send("L%d,%d\n" % (self.sp_lo.value(), self.sp_hi.value()))
        self.l_lo.setValue(self.sp_lo.value())
        self.l_hi.setValue(self.sp_hi.value())

    def _auto_quiet(self):
        """Automatic thresholds: update when the trace shows clear dark and bright levels and the current
        thresholds don't sit between them."""
        if not self.cb_auto.isChecked() or len(self.analog) < 500 or time.time() - self._last_auto < 1.0:
            return
        self._last_auto = time.time()
        _, v = self.analog.arrays(15)
        dark, bright = np.percentile(v, [2, 98])
        if bright - dark < 40:                     # flicker / noise only, no flashes yet
            return
        r = st.suggest_thresholds(v)
        if r is None:
            return
        lo, hi = self.sp_lo.value(), self.sp_hi.value()
        if not (dark < lo < hi < bright):
            self.sp_lo.setValue(r[0])
            self.sp_hi.setValue(r[1])
            self._send_thr()
            self.lbl_st.setText(self.lbl_st.text().split("  ·")[0] + "  ·  thresholds set automatically: %d / %d" % r)

    def _auto_thr(self):
        r = st.suggest_thresholds(self.analog.arrays(15)[1])
        if r is None:
            QtWidgets.QMessageBox.information(self, "Sync tester", "The trace has no clear dark / bright levels yet - "
                                              "flash the photodiode patch a few times first.")
            return
        self.sp_lo.setValue(r[0])
        self.sp_hi.setValue(r[1])
        self._send_thr()

    def _lines(self, lines):
        for ln in lines:
            if ln.startswith("VISRIG-TESTER") or ln.startswith("RANGE"):
                txt = ln.strip()
                if txt.startswith("VISRIG-TESTER") and txt.split()[-1] in ("1", "2"):
                    txt += "  ⚠ old tester sketch - upload the new one (Tools → Arduino firmware)"
                self.lbl_st.setText("connected - %s" % txt)
                continue
            r = st.parse_line(ln, self.unwrap)
            if r is None:
                continue
            k, t, v = r
            if k == "T":
                self.ttl.append((t, v))
            elif k == "P":
                self.pd.append((t, v))
            else:
                self.analog.append((t, v))

    def _refresh(self):
        if not self.analog and self.reader is not None:
            self.lbl_live.setText("signal: no analog samples arriving - is the tester sketch uploaded (Tools → Arduino "
                                  "firmware → Sync tester)?")
        if self.analog:
            self._auto_quiet()
            ta, va = self.analog.arrays(10.0)
            t_end = ta[-1]
            last = va
            vref = 1.1 if self.c_range.currentIndex() == 1 else 5.0
            sw = float(last.max() - last.min())
            if sw < 40:
                hint = ("no flashes - is the patch flashing under the sensor? (stimulus window on the rig monitor, "
                        "Sync test running or Place photodiode patch with Flash on)")
            elif sw < 40 and self.c_range.currentIndex() == 0:
                hint = "small swing - try the 1.1 V input range"
            else:
                hint = "OK - press Auto from the trace"
            self.lbl_live.setText("signal now %d (%.0f mV) · last 10 s: min %d, max %d, swing %d steps (%.0f mV)  →  %s" % (
                va[-1], va[-1] * vref / 1023 * 1000, last.min(), last.max(), sw, sw * vref / 1023 * 1000, hint))
            et, ev = _envelope(ta - t_end, va)
            self.c_a.setData(et, ev)
            tt = [(t, v) for t, v in self.ttl if t > t_end - 10]
            if tt:
                xs, ys = [], []
                prev = 1 - tt[0][1]
                for t, v in tt:
                    xs += [t - t_end, t - t_end]
                    ys += [prev, v]
                    prev = v
                xs.append(0)
                ys.append(prev)
                self.c_t.setData(np.array(xs), np.array(ys) * max(60.0, float(last.max()) * 1.15))
        pairs = st.pair_edges(self.ttl, self.pd)
        s = st.delay_stats(pairs)
        html = ("<b>Tester:</b> %d TTL edges, %d photodiode changes<br>"
                "<b>TTL → light</b> (all): %s<br>&nbsp;&nbsp;TTL up → patch white: %s<br>"
                "&nbsp;&nbsp;TTL down → patch black: %s" % (len(self.ttl), len(self.pd), st.fmt(s), st.fmt(s, "on"),
                                                             st.fmt(s, "off")))
        if self.cmp:
            c = self.cmp
            if "error" in c:
                html += "<br><br><b>Run comparison:</b> %s" % c["error"]
            else:
                bad = c["missing"] or c["extra"]
                html += ("<br><br><b>Run %s:</b> %d of %d logged TTL edges seen by the tester "
                         "<span style='color:%s'>(%d missing, %d extra)</span>, levels agree %.0f %%<br>"
                         "TTL send timing vs. the tester: jitter SD %.3f ms (max %.3f ms), clock drift %.1f ppm" % (
                             c.get("name", ""), c["matched"], c["pc_edges"], theme.BAD if bad else theme.OK,
                             c["missing"], c["extra"], 100 * c["levels_agree"], c["send_jitter_sd_ms"],
                             c["send_jitter_max_ms"], c["drift_ppm"]))
                if "flip_to_light_mean_ms" in c:
                    html += ("<br>Flip → light (monitor delay, without the ~1 ms USB delay): %.2f ± %.2f ms "
                             "(min %.2f, max %.2f, n=%d)" % (c["flip_to_light_mean_ms"], c["flip_to_light_sd_ms"],
                                                           c["flip_to_light_min_ms"], c["flip_to_light_max_ms"],
                                                           c["flip_to_light_n"]))
        self.res.setText(html)

    def _compare(self, path):
        try:
            run = st.read_run_ttl(path)
        except Exception as e:
            self.cmp = {"error": str(e)}
            return
        c = st.compare_run(run, self.ttl, self.pd)
        c["name"] = os.path.basename(path).replace("_ttl.csv", "")
        self.cmp = c
        self._refresh()

    def _compare_last(self):
        d = self.main.e_dir.text().strip()
        files = glob.glob(os.path.join(d, "**", "*_ttl.csv"), recursive=True)
        if not files:
            QtWidgets.QMessageBox.information(self, "Sync tester", "No run found in %s" % d)
            return
        self._compare(max(files, key=os.path.getmtime))

    def _compare_pick(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Run TTL log", self.main.e_dir.text(),
                                                        "VisRig TTL log (*_ttl.csv)")
        if path:
            self._compare(path)

    def _save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save sync test", "sync_test.json", "JSON (*.json)")
        if not path:
            return
        pairs = st.pair_edges(self.ttl, self.pd)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"ttl": self.ttl, "photodiode": self.pd, "ttl_to_light": st.delay_stats(pairs),
                       "pairs": pairs, "run_comparison": self.cmp,
                       "thresholds": [self.sp_lo.value(), self.sp_hi.value()]}, f, indent=1)

    def closeEvent(self, ev):
        self._disconnect()
        super().closeEvent(ev)
