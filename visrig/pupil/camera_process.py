"""Camera process: grabs eye-camera frames, tracks the pupil live, records video + per-frame CSV.

Runs in its own process so neither the GUI nor the stimulus can slow it down. A grab thread
reads the camera as fast as it delivers and timestamps every frame with time.perf_counter() the
moment it arrives (the same clock the stimulus process uses for flips and TTLs); the main loop
tracks the pupil, writes the recording and sends a preview + the latest samples to the GUI.

Camera index -1 is a simulated eye (for trying the app and the self-test).

Recording files (base path given by the GUI):
    <base>.avi         MJPG video (grey)
    <base>_pupil.csv   frame, t (perf_counter s), cam_ms (driver time stamp if any), cx, cy,
                       diameter, major, minor, angle, area, confidence, valid, ttl, event, ir,
                       lum (mean image brightness - shows the IR sync blinks)
"""
from __future__ import annotations

import math
import os
import queue
import threading
import time
import traceback

import cv2
import numpy as np

from .detector import Kinematics, PupilDetector, SyntheticEye


class _Grabber(threading.Thread):
    def __init__(self, cap, sim=None, sim_fps=60.0, file_fps=0.0, ir=None, sim_delay=0.05):
        super().__init__(daemon=True)
        self.cap, self.sim, self.sim_fps, self.file_fps = cap, sim, sim_fps, file_fps
        self.ir, self.sim_delay = ir, sim_delay         # simulated eye: IR state, camera delay to simulate
        self.ir_hist = []
        self.q = queue.Queue(maxsize=240)
        self.running = True
        self.dropped = 0
        self.n = 0

    def run(self):
        next_t = time.perf_counter()
        while self.running:
            if self.sim is not None:
                next_t += 1.0 / self.sim_fps
                d = next_t - time.perf_counter()
                if d > 0:
                    time.sleep(d)
                frame = self.sim.frame(1.0 / self.sim_fps)
                t, cam_ms = time.perf_counter(), math.nan
                if self.ir is not None:                  # the simulated image dims while the IR LED was off,
                    self.ir_hist.append((t, self.ir.value))   # sim_delay ago (a fake camera delay)
                    self.ir_hist = [h for h in self.ir_hist if h[0] > t - 1.0]
                    past = [v for tt, v in self.ir_hist if tt <= t - self.sim_delay]
                    if past and past[-1] == 0:
                        frame = (frame * 0.3).astype(frame.dtype)
            else:
                if self.file_fps > 0:              # video file: play at its own frame rate, loop at the end
                    next_t += 1.0 / self.file_fps
                    d = next_t - time.perf_counter()
                    if d > 0:
                        time.sleep(d)
                    else:
                        next_t = time.perf_counter()
                ok, frame = self.cap.read()
                t = time.perf_counter()
                if (not ok or frame is None) and self.file_fps > 0:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if not ok or frame is None:
                    time.sleep(0.005)
                    continue
                try:
                    cam_ms = float(self.cap.get(cv2.CAP_PROP_POS_MSEC))
                except Exception:
                    cam_ms = math.nan
            self.n += 1
            try:
                self.q.put_nowait((self.n - 1, t, cam_ms, frame))
            except queue.Full:
                self.dropped += 1


def camera_main(cmd_q, out_q, shared):
    cam = CameraWorker(cmd_q, out_q, shared)
    try:
        cam.loop()
    except Exception:
        cam.send("error", "camera process crashed:\n" + traceback.format_exc())
    finally:
        cam.close_camera()
        try:
            out_q.cancel_join_thread()      # do not hang on exit if the GUI stopped reading
        except Exception:
            pass


def soft_lut(brightness=0, contrast=1.0, gamma=1.0):
    """8-bit lookup table: gamma (> 1 brightens the dark parts), then contrast about mid-grey, then brightness.
    None when it would change nothing."""
    brightness, contrast, gamma = float(brightness), float(contrast), float(gamma)
    if brightness == 0 and abs(contrast - 1) < 1e-6 and abs(gamma - 1) < 1e-6:
        return None
    x = np.arange(256, dtype=np.float64) / 255.0
    y = x ** (1.0 / max(gamma, 1e-3))
    y = (y - 0.5) * contrast + 0.5 + brightness / 255.0
    return np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)


class CameraWorker:
    def __init__(self, cmd_q, out_q, shared):
        self.cmd_q, self.out_q, self.shared = cmd_q, out_q, shared
        self.cap = None
        self.grab = None
        self.det = PupilDetector()
        self.kin = Kinematics()
        self.writer = None
        self.csv = None
        self.rec_base = ""
        self.rec_frames = 0
        self.quit = False
        self.show_mask = False
        self.samples = []
        self.last_preview = 0.0
        self.fps_t = []
        self.preview_w = 480
        self.info = {}

    def send(self, *msg):
        try:
            self.out_q.put_nowait(msg)
        except Exception:
            pass

    # ------------------------------------------------------------------ commands
    def handle(self, cmd):
        name, args = cmd[0], cmd[1:]
        try:
            getattr(self, "cmd_" + name)(*args)
        except Exception as e:
            self.send("error", "camera %s: %s\n%s" % (name, e, traceback.format_exc()))

    def cmd_quit(self):
        self.quit = True

    def cmd_open(self, index, width=0, height=0, fps=0, backend="auto"):
        self.close_camera()
        index = int(index)
        if index < 0:
            self.grab = _Grabber(None, SyntheticEye(int(width or 640), int(height or 480)), float(fps or 60),
                                 ir=self.shared.get("ir"))
            self.info = {"index": index, "name": "simulated eye", "width": int(width or 640),
                         "height": int(height or 480), "fps_set": float(fps or 60)}
        else:
            api = cv2.CAP_ANY
            if backend == "dshow" or (backend == "auto" and os.name == "nt"):
                api = cv2.CAP_DSHOW
            elif backend == "msmf":
                api = cv2.CAP_MSMF
            cap = cv2.VideoCapture(index, api)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError("camera %d did not open" % index)
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            if width and height:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
            if fps:
                cap.set(cv2.CAP_PROP_FPS, float(fps))
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            self.cap = cap
            self.grab = _Grabber(cap)
            self.info = {"index": index, "name": "camera %d" % index,
                         "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         "fps_set": float(cap.get(cv2.CAP_PROP_FPS) or 0)}
            self.send("camera_props", {"values": self._read_props(), "defaults": True})
        self.grab.start()
        self.fps_t = []
        self.det.prev = None
        self.send("camera", dict(self.info, open=True))

    def cmd_open_file(self, path):
        """Play a recorded eye video through the tracker (to tune the detection)."""
        self.close_camera()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("video did not open: %s" % path)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.cap = cap
        self.grab = _Grabber(cap, file_fps=fps)
        self.info = {"index": path, "name": "video " + os.path.basename(path),
                     "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     "fps_set": fps}
        self.grab.start()
        self.fps_t = []
        self.det.prev = None
        self.send("camera", dict(self.info, open=True))

    def cmd_close(self):
        self.close_camera()
        self.send("camera", {"open": False})

    def cmd_set(self, params):
        det = {k: v for k, v in params.items() if k in self.det.p}
        if det:
            self.det.set(**det)
        for k in ("move_thresh", "size_thresh", "window", "size_window", "drift_thresh", "drift_window"):
            if k in params:
                setattr(self.kin, k, float(params[k]))
        if params.get("axes") in ("x", "y", "xy"):
            self.kin.axes = params["axes"]
        if "show_mask" in params:
            self.show_mask = bool(params["show_mask"])
        if "soft" in params:
            self.soft_lut = soft_lut(**(params["soft"] or {}))

    PROPS = {"exposure": cv2.CAP_PROP_EXPOSURE, "gain": cv2.CAP_PROP_GAIN, "brightness": cv2.CAP_PROP_BRIGHTNESS,
             "contrast": cv2.CAP_PROP_CONTRAST, "gamma": cv2.CAP_PROP_GAMMA, "saturation": cv2.CAP_PROP_SATURATION,
             "sharpness": cv2.CAP_PROP_SHARPNESS, "focus": cv2.CAP_PROP_FOCUS, "autofocus": cv2.CAP_PROP_AUTOFOCUS,
             "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE}

    def _auto_exposure_value(self, on):
        """Auto exposure on/off in the convention of the driver in use."""
        be = ""
        try:
            be = self.cap.getBackendName().upper()
        except Exception:
            pass
        if "DSHOW" in be:
            return 1.0 if on else 0.0
        return 0.75 if on else 0.25            # V4L2 / MSMF convention

    def _read_props(self):
        out = {}
        if not isinstance(self.cap, cv2.VideoCapture):
            return out
        for k, pid in self.PROPS.items():
            if k == "auto_exposure":
                continue
            try:
                v = float(self.cap.get(pid))
            except Exception:
                v = None
            out[k] = v
        return out

    def cmd_camera_prop(self, prop, value):
        """Single property; 'settings' opens the driver's own dialog."""
        if prop == "settings":
            if isinstance(self.cap, cv2.VideoCapture):
                self.cap.set(cv2.CAP_PROP_SETTINGS, 1)
            return
        self.cmd_camera_props({prop: value})

    def cmd_camera_props(self, props):
        """Set several camera properties, then report what the camera now says."""
        if not isinstance(self.cap, cv2.VideoCapture):
            self.send("camera_props", {"values": {}, "requested": props, "sim": True})
            return
        req = {}
        for k, v in (props or {}).items():
            pid = self.PROPS.get(k)
            if pid is None or v is None:
                continue
            if k == "auto_exposure":
                if v in ("on", "off"):
                    self.cap.set(pid, self._auto_exposure_value(v == "on"))
                    req[k] = v
                continue
            try:
                self.cap.set(pid, float(v))
                req[k] = float(v)
            except Exception:
                pass
        self.send("camera_props", {"values": self._read_props(), "requested": req})

    def cmd_camera_read(self):
        self.send("camera_props", {"values": self._read_props()})

    def cmd_rec_start(self, base):
        self.cmd_rec_stop()
        if self.grab is None:
            self.send("error", "camera is not open - nothing to record")
            return
        os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
        self.rec_base = base
        self.rec_frames = 0
        self.writer = None                       # created at the first frame (needs the frame size)
        self.csv = open(base + "_pupil.csv", "w", encoding="utf-8", buffering=1 << 16)
        self.csv.write("frame,t,cam_ms,cx,cy,diameter,major,minor,angle,area,confidence,valid,ttl,event,ir,lum\n")
        self.rec_t0 = time.perf_counter()
        self.send("recording", {"on": True, "base": base})

    def cmd_rec_stop(self):
        was = self.csv is not None
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.csv is not None:
            self.csv.close()
            self.csv = None
        if was:
            self.send("recording", {"on": False, "base": self.rec_base, "frames": self.rec_frames})

    def close_camera(self):
        self.cmd_rec_stop()
        if self.grab is not None:
            self.grab.running = False
            self.grab.join(1.0)
            self.grab = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    # ------------------------------------------------------------------ main loop
    def loop(self):
        self.send("hello", {"pid": os.getpid()})
        while not self.quit:
            try:
                while True:
                    self.handle(self.cmd_q.get_nowait())
            except queue.Empty:
                pass
            if self.grab is None:
                time.sleep(0.02)
                continue
            try:
                n, t, cam_ms, frame = self.grab.q.get(timeout=0.05)
            except queue.Empty:
                continue
            self.process(n, t, cam_ms, frame)

    def process(self, n, t, cam_ms, frame):
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lut = getattr(self, "soft_lut", None)
        if lut is not None:                      # software brightness / contrast / gamma
            gray = cv2.LUT(gray, lut)
        res = self.det.process(gray, want_mask=self.show_mask)
        kin = self.kin.update(t, res)
        ttl = int(self.shared["ttl"].value)
        ev = int(self.shared["event"].value)
        ir = int(self.shared["ir"].value)
        if self.csv is not None:
            if self.writer is None:
                h, w = gray.shape
                fps = max(5.0, min(500.0, self._fps() or self.info.get("fps_set") or 30.0))
                self.writer = cv2.VideoWriter(self.rec_base + ".avi", cv2.VideoWriter_fourcc(*"MJPG"),
                                              fps, (w, h), True)
            self.writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
            lum = float(cv2.mean(gray)[0])
            self.csv.write("%d,%.6f,%s,%s,%s,%s,%s,%s,%s,%s,%.3f,%d,%d,%d,%d,%.2f\n" % (
                n, t, _f(cam_ms, 3), _f(res["cx"]), _f(res["cy"]), _f(res["diameter"]), _f(res["major"]),
                _f(res["minor"]), _f(res["angle"], 1), _f(res["area"], 1), res["confidence"], int(res["valid"]),
                ttl, ev, ir, lum))
            self.rec_frames += 1
        self.fps_t.append(t)
        if len(self.fps_t) > 120:
            self.fps_t = self.fps_t[-120:]
        self.samples.append((t, res["cx"], res["cy"], res["diameter"], int(res["valid"]), ttl, ev))
        if t - self.last_preview > 0.04:
            self.last_preview = t
            h, w = gray.shape
            s = min(1.0, self.preview_w / float(w))
            small = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else gray
            mask = None
            if self.show_mask and "mask" in res:
                x0, y0, rw, rh = res["roi"]
                full = np.zeros_like(gray)
                full[y0:y0 + rh, x0:x0 + rw] = res["mask"]
                mask = cv2.resize(full, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
            r = {k: v for k, v in res.items() if k != "mask"}
            self.send("frame", {"img": np.ascontiguousarray(small), "mask": mask, "scale": s, "res": r, "kin": kin,
                                "samples": self.samples, "fps": self._fps(),
                                "dropped": self.grab.dropped if self.grab else 0,
                                "rec_frames": self.rec_frames if self.csv is not None else -1,
                                "size": (w, h)})
            self.samples = []

    def _fps(self):
        if len(self.fps_t) < 10:
            return 0.0
        dt = self.fps_t[-1] - self.fps_t[0]
        return (len(self.fps_t) - 1) / dt if dt > 0 else 0.0


def _f(v, nd=3):
    try:
        return "" if v is None or not math.isfinite(v) else ("%." + str(nd) + "f") % v
    except TypeError:
        return ""
