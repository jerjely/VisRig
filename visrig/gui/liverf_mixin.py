"""LiveRF link for VisRig's main window.

During RFM runs VisRig also sends the pupil position for every sparse-noise frame (median of the
camera samples taken while that frame's event was on), so LiveRF can shift each frame by the eye
rotation and map receptive fields in eye coordinates.

LiveRF (a separate app, usually on the Open Ephys PC) maps receptive fields live from the Open Ephys
spikes. VisRig tells it when a run starts (before the first TTL edge) and ends, keeps it up to date
with the screen geometry and the RF spot, and accepts 'set_spot' commands: LiveRF's
"Centre stimuli here" moves the RF spot finder and, if asked, the SC battery location rows.

Stimulus search: LiveRF can also send a probe_block (a block of trials it chose for the selected cells).
VisRig plays it as the "probe" stimulus (visrig/stimuli/probe.py) through the normal run machinery, so it
has the same frame timing, TTL line and log files as every other stimulus, and saves the block itself as
<run name>_probe_block.json with the frame number of every trial onset. A block with "record": true is
LiveRF's recorded battery: same playback, but as the "pref" stimulus (run name ..._PREF<n>), with the
per-trial labels saved in the trial list and the events. VisRig refuses a block
(probe_refused) when it is malformed, when another stimulus is running, or when the Arduino is not
connected (no TTLs would reach the OneBox). probe_stop ends the block at the next frame.

Open Ephys recording: when LiveRF says it can start Open Ephys (caps "oe_record" in its hello), the
"Record in Open Ephys" box asks LiveRF to start a recording named after the run before the run starts
(record_request -> record_ready, then the run; record_release if cancelled first). LiveRF's recorded
battery always asks. LiveRF stops the recording itself after run_end.

Sparse noise on request: LiveRF's Find receptive fields / Map more send play_stimulus {stimulus: "rfm"};
when idle VisRig starts its normal RFM run exactly as if Run were pressed with RFM selected (RFM's own
settings, next ..._RFM<n> name, Open Ephys handshake if the box is ticked). stop_stimulus stops it like Stop.

Apart from starting search and RFM runs, nothing here touches the stimulus process, so frame timing is
unaffected. The link is off until it is switched on in Rig setup → LiveRF link.
"""
from __future__ import annotations

import json
import os
import time

from PySide6 import QtWidgets

from PySide6 import QtCore, QtWidgets

from .. import liverf_probe, run_files
from ..liverf_link import LIVERF_PORT, VISRIG_PORT, Link, frame_crc

LINK_FIELDS = ("app", "proto", "seq", "type", "t", "_from")
REMOTE_CAP = "remote_rfm"
REMOTE_STIMULI = ("rfm",)    # what LiveRF may start with play_stimulus
OE_CAP = "oe_record"
FILES_CAP = "run_files"      # LiveRF takes a recorded run's files (run_files.py)
FILES_DELAY_S = 3.0          # after the run: the camera closes its video, the IR-sync check writes its file
OE_TIMEOUT_S = 60.0          # no record_ready in this time = could not start (spec)


class LiveRFMixin:
    # ------------------------------------------------------------------ UI
    def _lrf_group(self):
        g = QtWidgets.QGroupBox("LiveRF link (live receptive fields on the Open Ephys PC)")
        f = QtWidgets.QFormLayout(g)
        c = self.s.setdefault("liverf", {"enabled": False, "host": "192.168.10.1"})
        self.cb_lrf = QtWidgets.QCheckBox("Send runs to LiveRF and accept its stimulus centre")
        self.cb_lrf.setChecked(bool(c.get("enabled")))
        self.cb_lrf.toggled.connect(lambda *_: self._lrf_apply())
        f.addRow(self.cb_lrf)
        self.e_lrf = QtWidgets.QLineEdit(c.get("host", "192.168.10.1"))
        self.e_lrf.setToolTip("IP address of the PC running LiveRF (the Open Ephys PC)")
        self.e_lrf.editingFinished.connect(self._lrf_apply)
        f.addRow("LiveRF PC", self.e_lrf)
        self.lbl_lrf = QtWidgets.QLabel("off")
        self.lbl_lrf.setProperty("muted", True)
        self.lbl_lrf.setWordWrap(True)
        f.addRow(self.lbl_lrf)
        self.cb_files = QtWidgets.QCheckBox("After a run recorded in Open Ephys, send its files to LiveRF "
                                            "(eye video, pupil and stimulus logs)")
        self.cb_files.setChecked(bool(c.get("send_files", True)))
        self.cb_files.setToolTip("LiveRF puts them in a folder inside that run's Open Ephys recording, so a recording and "
                                 "its video stay together.\nThe files also stay here. Sending waits while a stimulus is "
                                 "playing. Runs that were not recorded are not sent.")
        self.cb_files.toggled.connect(lambda *_: self._lrf_apply())
        f.addRow(self.cb_files)
        hb = QtWidgets.QHBoxLayout()
        self.b_files = QtWidgets.QPushButton("Send unsent recorded runs")
        self.b_files.setToolTip("looks in today's data folder for runs recorded through LiveRF whose files have not "
                                "arrived there yet (no _sent.json) and sends them")
        self.b_files.clicked.connect(self._files_send_unsent)
        hb.addWidget(self.b_files)
        self.lbl_files = QtWidgets.QLabel("")
        self.lbl_files.setProperty("muted", True)
        self.lbl_files.setWordWrap(True)
        hb.addWidget(self.lbl_files, 1)
        f.addRow(hb)
        t = QtWidgets.QLabel("UDP ports %d (LiveRF) and %d (VisRig) - allow them in Windows Firewall on both PCs; "
                             "run files go to TCP port %d on the LiveRF PC."
                             % (LIVERF_PORT, VISRIG_PORT, run_files.PORT))
        t.setProperty("muted", True)
        t.setWordWrap(True)
        f.addRow(t)
        self._files = None              # run_files.Sender, made when the first run is sent
        self._files_port = run_files.PORT
        self._files_recorded = set()    # runs LiveRF started an Open Ephys recording for
        self._files_wait = []           # finished runs waiting FILES_DELAY_S: [run name, base, time]
        self.lrf = None
        self._lrf_hello = 0.0
        self._lrf_rfm_cache = {}
        self._lrf_spot_last = None
        self._lrf_eye = None            # during an RFM run: {"run", "acc": {event: [(cx, cy, valid)]}, "sent"}
        self._lrf_probe = None          # search block being played: {"block_id", "block", "started", "base"}
        self._lrf_peer_caps = set()     # caps from LiveRF's hello (e.g. "oe_record")
        self._oe_wait = None            # waiting for record_ready: {"run_name", "args", "t0", "block_id", "asking"}
        QtCore.QTimer.singleShot(500, self._lrf_apply)
        return g

    def _lrf_apply(self):
        on = self.cb_lrf.isChecked()
        host = self.e_lrf.text().strip() or "127.0.0.1"
        self.s["liverf"] = {"enabled": on, "host": host, "send_files": self.cb_files.isChecked()}
        if not on:
            if self.lrf is not None:
                self.lrf.close()
                self.lrf = None
            self.lbl_lrf.setText("off")
            return
        if self.lrf is None:
            try:
                self.lrf = Link("VisRig", VISRIG_PORT, (host, LIVERF_PORT))
            except OSError as e:
                self.lbl_lrf.setText("⚠ UDP port %d is in use (%s)" % (VISRIG_PORT, e))
                self.lrf = None
                return
        else:
            self.lrf.set_peer(host, LIVERF_PORT)
        self._lrf_hello = 0.0

    # ------------------------------------------------------------------ messages
    def _lrf_rfm_info(self, p):
        """Frames-file facts LiveRF checks against its own copy (cached per file)."""
        path = (p or {}).get("frames_path") or ""
        if not path or not os.path.exists(path):
            return None
        key = (path, os.path.getsize(path), int(os.path.getmtime(path)))
        base = self._lrf_rfm_cache.get(key)
        if base is None:
            import numpy as np
            a = np.load(path, mmap_mode="r")
            if a.ndim != 3:
                return None
            base = {"frames_file": os.path.basename(path), "frames_path": path, "n_frames": int(a.shape[0]),
                    "frame_h": int(a.shape[1]), "frame_w": int(a.shape[2]), "crc0": frame_crc(a[0])}
            self._lrf_rfm_cache = {key: base}
        d = dict(base)
        d.update(hold_frames=int(p.get("hold_frames", 6)), n_repeats=int(p.get("n_repeats", 1)),
                 size_w=int(p.get("size_w", 0) or 0), size_h=int(p.get("size_h", 0) or 0))
        return d

    def _lrf_spot(self):
        try:
            a, e, d = self.map.spot
            return [float(a), float(e), float(d)]
        except (AttributeError, TypeError, ValueError):
            return None

    def _lrf_current_rfm(self):
        try:
            if self._cur_stim() is not None and self._cur_stim().name == "rfm":
                return self._lrf_rfm_info(self.form.values())
            return self._lrf_rfm_info(self.s.get("stim_params", {}).get("rfm"))
        except Exception:
            return None

    def _lrf_poll(self):
        """Called from the GUI timer."""
        self._oe_update_box()
        if self.lrf is None:
            if self._oe_wait is not None and not self._oe_wait["asking"]:
                self._oe_failed("the LiveRF link was switched off")
            return
        now = time.time()
        if now - self._lrf_hello > 5.0:
            self._lrf_hello = now
            self.lrf.send("hello", version=self._lrf_version(), geometry=self._geom_from_ui().to_dict(),
                          spot=self._lrf_spot(), running=bool(self.running), rfm=self._lrf_current_rfm(),
                          caps=[liverf_probe.PROBE_CAP, REMOTE_CAP])
        sp = self._lrf_spot()
        if sp != self._lrf_spot_last:
            self._lrf_spot_last = sp
            self.lrf.send("spot", spot=sp)
        for m in self.lrf.recv():
            t = m.get("type")
            if t == "hello":
                self._lrf_peer_caps = set(m.get("caps") or [])
                try:
                    self._files_port = int(m.get("run_files_port") or run_files.PORT)
                except (TypeError, ValueError):
                    self._files_port = run_files.PORT
            elif t == "record_ready":
                self._oe_ready(m)
            elif t == "set_spot":
                self._lrf_set_spot(m)
            elif t == "probe_block":
                self._lrf_probe_block(m)
            elif t == "probe_stop":
                self._lrf_probe_stop(m)
            elif t == "play_stimulus":
                self._lrf_play_stimulus(m)
            elif t == "stop_stimulus":
                self._lrf_stop_stimulus(m)
            elif t == "_undelivered":
                self._log("⚠ LiveRF did not confirm a message - is LiveRF running at %s?" % self.lrf.peer[0])
        self._files_poll(now)
        w = self._oe_wait
        if w is not None and not w["asking"] and now - w["t0"] > OE_TIMEOUT_S:
            self._oe_failed("no answer from LiveRF within %d s" % OE_TIMEOUT_S)
        pr = self._lrf_probe
        if pr is not None and not pr["started"] and not self.pending_run and not self.running:
            # dropped before its run started (stimulus window did not open, Stop pressed, camera wait ...)
            self._lrf_probe = None
            self._lrf_refuse(pr["block_id"], "the run could not be started on VisRig (see VisRig's log)")
        self.lbl_lrf.setText("connected to LiveRF at %s" % self.lrf.peer[0] if self.lrf.connected()
                             else "waiting for LiveRF at %s …" % self.lrf.peer[0])

    # ------------------------------------------------------------------ Open Ephys recording
    def _oe_available(self):
        return self.lrf is not None and self.lrf.connected() and OE_CAP in self._lrf_peer_caps

    def _oe_update_box(self):
        ok = self._oe_available()
        if self.cb_oe.isEnabled() != ok:
            self.cb_oe.setEnabled(ok)
            self.cb_oe.setToolTip(
                "LiveRF starts an Open Ephys recording named after the run, waits its pre-padding, then VisRig "
                "starts the stimulus; LiveRF stops it after the run" if ok else
                "LiveRF not connected - start the Open Ephys recording by hand")

    def _oe_wanted(self, st):
        """Ask LiveRF for an Open Ephys recording before this run? Runs started here: when the box is ticked.
        LiveRF's recorded battery ("pref"): always. Search blocks: never (one recording per block)."""
        if not self._oe_available():
            return False
        if st.name == "pref":
            return True
        return st.name != "probe" and self.cb_oe.isChecked()

    def _oe_begin(self, st, p, base, meta):
        name = os.path.basename(base)
        pr = self._lrf_probe
        self._oe_wait = {"run_name": name, "args": (st, p, base, meta), "t0": time.time(),
                         "block_id": pr["block_id"] if pr is not None else None, "asking": False}
        self.lrf.send("record_request", reliable=True, run_name=name)
        self._set_running(True)
        self.b_stop.setText("■  Cancel")
        self.lbl_run.setText("waiting for the Open Ephys recording… (Cancel to stop)")
        self.lbl_oe.setText("asked LiveRF to start recording %s" % name)
        self._log("Open Ephys: asked LiveRF to record %s" % name)

    def _oe_end_wait(self):
        self._oe_wait = None
        self.b_stop.setText("■  Stop")

    def _oe_ready(self, m):
        w = self._oe_wait
        if w is None or w["asking"] or str(m.get("run_name", "")) != w["run_name"]:
            return
        if not m.get("ok"):
            self._oe_failed(str(m.get("reason") or "Open Ephys did not start recording"))
            return
        st, p, base, meta = w["args"]
        meta["open_ephys"] = {"recorded": True, "already": bool(m.get("already")), "padded_s": m.get("padded_s"),
                              "run_name": w["run_name"]}
        self._oe_end_wait()
        if not m.get("already"):
            self._files_recorded.add(w["run_name"])
        if m.get("already"):
            self.lbl_oe.setText("Open Ephys was already recording - this run goes into that recording")
            self._log("Open Ephys: already recording by hand; LiveRF will not stop it")
        else:
            self.lbl_oe.setText("Open Ephys recording %s (%s s padding)" % (w["run_name"], m.get("padded_s")))
            self._log("Open Ephys: recording %s, starting the run" % w["run_name"])
        self._launch_now(st, p, base, meta)

    def _oe_ask_play_anyway(self, reason):
        """True = play without recording. A method of its own so the self-test can answer it."""
        b = QtWidgets.QMessageBox.question(
            self, "Open Ephys recording", "The Open Ephys recording could not be started:\n%s\n\n"
            "Play the stimulus without recording?" % reason,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
        return b == QtWidgets.QMessageBox.Yes

    def _oe_failed(self, reason):
        w = self._oe_wait
        if w is None or w["asking"]:
            return
        w["asking"] = True
        self._log("⚠ Open Ephys recording not started: %s" % reason)
        play = self._oe_ask_play_anyway(reason)
        if self._oe_wait is not w:            # cancelled meanwhile (Stop, probe_stop)
            return
        if not play:
            self._oe_cancel("Open Ephys recording could not be started (%s); cancelled on VisRig" % reason)
            return
        st, p, base, meta = w["args"]
        meta["open_ephys"] = {"recorded": False, "reason": reason, "run_name": w["run_name"]}
        self._oe_end_wait()
        self.lbl_oe.setText("not recorded in Open Ephys: %s" % reason)
        self._launch_now(st, p, base, meta)

    def _oe_cancel(self, reason):
        """Cancelled before run_start: release the recording, refuse a battery block, back to idle."""
        w = self._oe_wait
        if w is None:
            return
        self._oe_end_wait()
        if self.lrf is not None:
            self.lrf.send("record_release", reliable=True, run_name=w["run_name"])
        pr = self._lrf_probe
        if pr is not None and not pr["started"] and pr["block_id"] == w["block_id"]:
            self._lrf_probe = None
            self._lrf_refuse(pr["block_id"], reason)
        self._set_running(False)
        self.lbl_run.setText("Idle")
        self.lbl_oe.setText("Open Ephys recording cancelled")
        self._log("Open Ephys: %s" % reason)

    # ------------------------------------------------------------------ run files to LiveRF
    def _files_playing(self):
        """True while a stimulus is on the screen: sending waits (the stimulus PC does nothing else then)."""
        return bool(self.running) and self._oe_wait is None

    def _files_sender(self):
        host = self.lrf.peer[0] if self.lrf is not None else self.s.get("liverf", {}).get("host", "127.0.0.1")
        if self._files is None:
            self._files = run_files.Sender(host, self._files_port, busy=self._files_playing)
        else:
            self._files.set_host(host, self._files_port)
        return self._files

    def _files_run_done(self, d):
        """After every run: if LiveRF recorded it in Open Ephys, queue its files."""
        base = d.get("base") or ""
        run = os.path.basename(base)
        if not run or run not in self._files_recorded:
            return
        self._files_recorded.discard(run)
        if not self.cb_files.isChecked():
            return
        if self.lrf is None or FILES_CAP not in self._lrf_peer_caps:
            self._log("Files of %s stay here: this LiveRF does not take run files (LiveRF 1.2 or later, and the box in "
                      "its Setup → Connections)" % run)
            return
        self._files_wait.append([run, base, time.time()])

    def _files_poll(self, now):
        for w in [w for w in self._files_wait if now - w[2] >= FILES_DELAY_S and not getattr(self, "recording", False)
                  or now - w[2] >= 20.0]:
            self._files_wait.remove(w)
            self._files_sender().add(w[0], w[1])
            self._log("Sending the files of %s to LiveRF…" % w[0])
        if self._files is None:
            return
        for ev in self._files.events():
            if ev[0] == "log":
                self._log(ev[1])
                continue
            _, run, ok, info = ev
            if ok:
                new = [f for f in info["files"] if not f["already_there"]]
                self._log("Files of %s are with its recording: %d file%s, %.0f MB in %.0f s → %s" % (
                    run, len(new), "" if len(new) == 1 else "s", info["bytes"] / 1e6, info["seconds"],
                    info.get("folder") or "LiveRF"))
            else:
                self._log("⚠ Files of %s NOT sent to LiveRF: %s%s" % (
                    run, info.get("reason"),
                    " - they are still here; 'Send unsent recorded runs' tries again" if info.get("retry") else ""))
        st = self._files.state
        if st["run"]:
            pct = 100.0 * st["done"] / st["size"] if st["size"] else 0.0
            self.lbl_files.setText("%s %s%s  %.0f %%" % ("waiting (stimulus playing):" if self._files_playing() else
                                                         "sending", st["file"],
                                                         " (+%d runs)" % (st["queued"] - 1) if st["queued"] > 1 else "", pct))
        elif self.lbl_files.text().startswith(("sending", "waiting")):
            self.lbl_files.setText("")

    def _files_send_unsent(self):
        if self.lrf is None or not self.lrf.connected() or FILES_CAP not in self._lrf_peer_caps:
            self._log("⚠ Cannot send run files: LiveRF is not connected, or it does not take run files")
            return
        folder = os.path.dirname(self._out_base("rfm"))
        queued = {w[0] for w in self._files_wait}
        now_running = os.path.basename(self.run_base or "") if self.running else ""
        runs = [(r, b) for r, b in run_files.unsent_recorded_runs(folder) if r not in queued and r != now_running]
        if not runs:
            self._log("No unsent recorded runs in %s" % folder)
            return
        self._log("Sending %d unsent recorded run%s from %s" % (len(runs), "" if len(runs) == 1 else "s", folder))
        for r, b in runs:
            self._files_sender().add(r, b)

    # ------------------------------------------------------------------ sparse noise on request
    def _lrf_play_stimulus(self, m):
        """play_stimulus {stimulus: "rfm"}: start RFM as if Run were pressed with RFM selected. Ignored (logged)
        when busy - LiveRF waits for running: false and asks again - or when the run could not record TTLs."""
        name = str(m.get("stimulus", ""))
        who = str(m.get("requested_by") or "LiveRF")
        if name not in REMOTE_STIMULI:
            self._log("⚠ %s asked for stimulus %r - only %s can be started from LiveRF" % (who, name, ", ".join(REMOTE_STIMULI)))
            return
        if self.running or self.pending_run or self._oe_wait is not None or self._lrf_probe is not None:
            self._log("%s asked for %s while VisRig is busy - ignored" % (who, name.upper()))
            return
        from .. import stimuli
        st = stimuli.get(name)
        cur = self._cur_stim()
        if cur is not None and cur.name == name:
            vals = self.form.values()                 # what is on screen now, even if not saved yet
        else:
            vals = st.defaults()
            vals.update(self.s.get("stim_params", {}).get(name, {}))
        p = st.clean(vals)
        probs = st.check(p, self._ctx())
        if probs:
            self._log("⚠ %s asked for %s, not started: %s" % (who, name.upper(), "; ".join(probs)))
            return
        if not self.serial_ok:
            self._log("⚠ %s asked for %s, not started: the Arduino is not connected (no TTLs for LiveRF)"
                      % (who, name.upper()))
            return
        base = self._out_base(st.name)
        meta = self._run_meta(base)
        meta["requested_by"] = who
        self._log("%s started by %s → %s" % (name.upper(), who, os.path.basename(base)))
        self._launch(st, p, base, meta)

    def _lrf_stop_stimulus(self, m):
        """stop_stimulus {stimulus}: stop that stimulus like the Stop button (also while waiting for Open Ephys)."""
        name = str(m.get("stimulus", ""))
        w = self._oe_wait
        if w is not None:
            current = w["args"][0].name
        elif self.pending_run:
            current = self.pending_run[0].name
        elif self.running:
            current = getattr(self, "run_stim", None)
        else:
            return
        if name and name != current:
            return
        self._log("LiveRF stopped %s" % (current or "the run").upper())
        self._stop()

    # ------------------------------------------------------------------ stimulus search
    def _lrf_refuse(self, block_id, reason):
        if self.lrf is not None:
            self.lrf.send("probe_refused", reliable=True, block_id=block_id, reason=reason)
        self._log("LiveRF search block %s refused: %s" % (block_id, reason))

    def _lrf_probe_block(self, m):
        block = {k: v for k, v in m.items() if k not in LINK_FIELDS}
        bid = str(block.get("block_id", ""))
        try:
            if not bid:
                raise ValueError("no block_id")
            liverf_probe.validate_block(block)
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            self._lrf_refuse(bid, "invalid block: %s" % e)
            return
        if self.running or self.pending_run or self._lrf_probe is not None:
            self._lrf_refuse(bid, "VisRig is busy with another stimulus")
            return
        if not self.serial_ok:
            self._lrf_refuse(bid, "the Arduino is not connected on VisRig, so no TTLs would reach the OneBox")
            return
        from .. import stimuli
        st = stimuli.get("pref" if block.get("record") else "probe")
        p = st.clean({"block": block})
        probs = st.check(p, self._ctx())
        if probs:
            self._lrf_refuse(bid, "; ".join(probs))
            return
        base = self._out_base(st.name)
        meta = self._run_meta(base)
        meta.update(liverf_block_id=bid, search=str(block.get("name", "")), liverf_host=m.get("_from", ""),
                    liverf_record=bool(block.get("record")))
        self._lrf_probe = {"block_id": bid, "block": block, "started": False, "base": base}
        self._log("LiveRF %s %s (%s, %d trials, %d targets) → %s" % (
            "recorded battery" if block.get("record") else "search block", bid, block.get("name", ""),
            len(block["trials"]), len(block["targets"]), os.path.basename(base)))
        self._launch(st, p, base, meta)

    def _lrf_probe_stop(self, m):
        pr = self._lrf_probe
        bid = str(m.get("block_id", ""))
        if pr is None or (bid and bid != pr["block_id"]):
            return
        self._log("LiveRF stopped search block %s" % pr["block_id"])
        self._stop()

    @staticmethod
    def _lrf_trial_drops(base, d):
        """Dropped frames inside trials (frames.csv rows that belong to an event); the grey between trials
        does not matter for LiveRF. Falls back to the whole run's count if the file cannot be read."""
        try:
            import csv
            with open(base + "_frames.csv", newline="", encoding="utf-8") as f:
                return sum(1 for r in csv.DictReader(f) if r.get("event") not in ("", None) and r.get("dropped") == "1")
        except (OSError, ValueError):
            return int(d.get("dropped") or 0)

    def _lrf_probe_save(self, base, block, summary=None):
        """<run>_probe_block.json: the block as LiveRF sent it, the run name, and (after the run) the frame
        number of every trial onset from the run's events."""
        d = {"run_name": os.path.basename(base), "block_id": block.get("block_id"),
             "record": bool(block.get("record")), "probe_block": block}
        if summary is not None:
            onsets = []
            try:
                with open(base + "_events.jsonl", encoding="utf-8") as f:
                    for line in f:
                        e = json.loads(line)
                        if "trial" in e:
                            tr = block["trials"][e["trial"]] if 0 <= int(e["trial"]) < len(block["trials"]) else {}
                            onsets.append({"trial": e["trial"], "labels": tr.get("labels") or {},
                                           "onset_frame": e.get("onset_frame"),
                                           "onset_flip": e.get("onset_flip"), "offset_frame": e.get("offset_frame"),
                                           "ttl_level": e.get("ttl_level"), "aborted": bool(e.get("aborted"))})
            except OSError:
                pass
            d["trial_onsets"] = onsets
            d["summary"] = summary
        with open(base + "_probe_block.json", "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, default=str)

    def _lrf_version(self):
        from ..version import __version__
        return __version__

    def _lrf_set_spot(self, m):
        try:
            azi, ele = float(m["azi"]), float(m["ele"])
        except (KeyError, TypeError, ValueError):
            return
        if self.running:
            self._log("LiveRF centre (azi %.1f, ele %.1f) ignored - a stimulus is running" % (azi, ele))
            return
        self.map.spot[0], self.map.spot[1] = azi, ele
        if m.get("diam"):
            self.sp_spotd.setValue(float(m["diam"]))
        if m.get("show") and hasattr(self, "cb_spot"):
            self.cb_spot.setChecked(True)
        self._spot_send()
        rows = m.get("to_rows") or ""
        where = "RF spot"
        if rows in ("selected", "all"):
            if self._loc_table() is not None:
                self._spot_to_row(all_rows=(rows == "all"))
                where += " and %s location row%s" % ("all" if rows == "all" else "the selected",
                                                       "s" if rows == "all" else "")
            else:
                # SC battery not on screen: change its saved table (first row, or all rows)
                sp = self.s.setdefault("stim_params", {}).setdefault("sc_battery", {})
                from ..stimuli.sc_battery import DEFAULT_ROW
                locs = [dict(r) for r in (sp.get("locations") or [dict(DEFAULT_ROW)])]
                for r in (locs if rows == "all" else locs[:1]):
                    r["azi"], r["ele"] = azi, ele
                sp["locations"] = locs
                where += " and the SC battery's %s" % ("location rows" if rows == "all" else "first location row")
        self._log("LiveRF → %s: azi %.1f, ele %.1f%s" % (where, azi, ele,
                                                          (" (%s)" % m["note"]) if m.get("note") else ""))
        self.status.showMessage("LiveRF moved the %s to azi %.1f, ele %.1f" % (where, azi, ele), 8000)

    def _lrf_run_start(self, st, p, base, meta):
        """Before the run command goes to the stimulus process (so before the first TTL edge)."""
        if st.name in ("probe", "pref"):
            self._lrf_probe_start(p, base)
            return
        if self.lrf is None:
            return
        rfm = self._lrf_rfm_info(p) if st.name == "rfm" else None
        g = self._geom_from_ui()
        eye = bool(rfm) and bool(getattr(self, "cam_open", False))
        self.lrf.send("run_start", reliable=True, stimulus=st.name, run_name=os.path.basename(base),
                      params=p, fps=float(self.fps), geometry=g.to_dict(), screen=[g.width_px, g.height_px],
                      rfm=rfm, eye_tracking=eye)
        self._lrf_eye = {"run": os.path.basename(base), "acc": {}, "sent": -1, "t": time.time()} if eye else None

    def _lrf_probe_start(self, p, base):
        pr = self._lrf_probe
        block = p["block"]
        try:
            self._lrf_probe_save(base, block)
        except OSError as e:
            self._log("⚠ search block not saved: %s" % e)
        if pr is not None:
            pr["started"] = True
            pr["base"] = base
        if self.lrf is not None:
            self.lrf.send("run_start", reliable=True, stimulus="probe", block_id=block.get("block_id"),
                          run_name=os.path.basename(base), fps=float(self.fps), n_trials=len(block["trials"]),
                          geometry=self._geom_from_ui().to_dict(), search=block.get("name"),
                          record=bool(block.get("record")))

    def _lrf_samples(self, samples):
        """Camera samples (t, cx, cy, diameter, valid, ttl, event) -> per-frame eye positions for LiveRF."""
        e = self._lrf_eye
        if e is None or self.lrf is None:
            return
        for smp in samples:
            if len(smp) < 7 or smp[6] is None or int(smp[6]) < 0:
                continue
            e["acc"].setdefault(int(smp[6]), []).append((smp[1], smp[2], smp[4]))
        if time.time() - e["t"] >= 0.5:
            self._lrf_eye_flush(final=False)

    def _lrf_eye_flush(self, final):
        e = self._lrf_eye
        if e is None or not e["acc"]:
            return
        e["t"] = time.time()
        last = max(e["acc"])
        done = sorted(k for k in e["acc"] if final or k < last)   # the newest frame may still get samples
        if not done:
            return
        import math
        ks, cx, cy, ok = [], [], [], []
        for k in done:
            v = [(x, y) for x, y, val in e["acc"].pop(k) if val and x is not None and y is not None
                 and math.isfinite(x) and math.isfinite(y)]
            ks.append(k)
            if v and len(v) >= 1:
                xs = sorted(a for a, _ in v)
                ys = sorted(b for _, b in v)
                cx.append(round(xs[len(xs) // 2], 2))
                cy.append(round(ys[len(ys) // 2], 2))
                ok.append(True)
            else:                                    # blink / pupil lost during this frame
                cx.append(None)
                cy.append(None)
                ok.append(False)
        for i in range(0, len(ks), 400):             # keep each datagram small
            self.lrf.send("eye", reliable=True, run_name=e["run"], frames=ks[i:i + 400], cx=cx[i:i + 400],
                          cy=cy[i:i + 400], valid=ok[i:i + 400], px_per_mm=float(self.sp_pxmm.value()))

    def _lrf_run_end(self, d):
        pr = self._lrf_probe
        if pr is not None and pr["started"]:
            self._lrf_probe = None
            summary = {"ttl_edges": int(d.get("ttl_edges") or 0), "aborted": bool(d.get("aborted")) or not d.get("ok"),
                       "dropped_frames": self._lrf_trial_drops(pr["base"], d), "dropped_all": int(d.get("dropped") or 0),
                       "ok": bool(d.get("ok")),
                       "frames": d.get("frames"), "frames_planned": d.get("frames_planned"),
                       "ttl_sent": d.get("ttl_sent"), "error": d.get("error")}
            try:
                self._lrf_probe_save(pr["base"], pr["block"], summary)
            except OSError as e:
                self._log("⚠ search block not saved: %s" % e)
            if self.lrf is not None:
                self.lrf.send("run_end", reliable=True, block_id=pr["block_id"],
                              run_name=os.path.basename(pr["base"]), summary=summary)
            return
        if self.lrf is None:
            return
        try:
            self._lrf_eye_flush(final=True)
        finally:
            self._lrf_eye = None
        self.lrf.send("run_end", reliable=True, run_name=os.path.basename(self.run_base or ""),
                      summary={k: d.get(k) for k in ("ok", "aborted", "frames", "frames_planned", "dropped",
                                                     "ttl_edges", "events", "ttl_sent", "error")})

    def _lrf_close(self):
        if getattr(self, "_files", None) is not None:
            self._files.close()
            self._files = None
        if getattr(self, "lrf", None) is not None:
            self.lrf.close()
            self.lrf = None
