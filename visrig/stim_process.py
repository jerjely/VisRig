"""Stimulus process: owns the stimulus window, the OpenGL context and the Arduino.

It runs in its own process (started by the GUI) at high priority, so the GUI, the camera and the
pupil tracking cannot delay a frame. The loop for a run is:

    draw frame i  ->  swap buffers (vsync)  ->  glFinish  ->  t = flip time of frame i
    -> if the TTL level changes on this frame: send G/H to the Arduino, note the send time
    -> log the frame, open/close events

So every TTL edge follows the flip that shows the change by well under a millisecond, plus the
USB delay (~1 ms). The photodiode on the OneBox ADC stays the ground truth for when the screen
actually changed.

Commands arrive on a multiprocessing queue as tuples (name, *args); messages go back the same way.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import queue
import sys
import time
import traceback

from .arduino import Arduino
from .geometry import Geometry
from .version import __version__


def _high_priority():
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00000080)        # HIGH_PRIORITY_CLASS
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass


def stim_main(cmd_q, msg_q, shared, log_path=None):
    """Process entry point."""
    if log_path:
        try:
            import faulthandler
            faulthandler.enable(open(log_path, "w"))
        except Exception:
            pass
    _high_priority()
    eng = Engine(cmd_q, msg_q, shared)
    try:
        eng.loop()
    except Exception:
        eng.send("error", "stimulus process crashed:\n" + traceback.format_exc())
    finally:
        eng.shutdown()
        try:
            msg_q.cancel_join_thread()
        except Exception:
            pass


LOOM_HOLD = 0.5          # s at the start and end size, as the SC battery's looms


def spot_diameter(sp, t):
    """RF spot finder: (diameter deg, colour) of the spot t s after it was (re)started, or None = not shown.
    flash: diam, black/white alternating at hz; black/white: steady;
    loom black/white: hold at 'start' deg, grow linearly to diam over 'grow' s, hold, then grey until the
    next loom ('every' s from loom start, at least the loom itself + 0.5 s)."""
    mode = sp.get("mode", "flash")
    diam = float(sp.get("diam", 10.0))
    if mode == "flash":
        hz = float(sp.get("hz", 1.0)) or 1.0
        return diam, (1.0 if int(t * hz * 2) % 2 == 0 else -1.0)
    if mode.startswith("loom"):
        c = 1.0 if "white" in mode else -1.0
        d0, grow = float(sp.get("start", 2.0)), max(0.05, float(sp.get("grow", 1.0)))
        length = 2 * LOOM_HOLD + grow
        tt = t % max(float(sp.get("every", 3.0)), length + 0.5)
        if tt < LOOM_HOLD:
            return d0, c
        if tt < LOOM_HOLD + grow:
            return d0 + (diam - d0) * (tt - LOOM_HOLD) / grow, c
        if tt < length:
            return diam, c
        return None
    return diam, (1.0 if mode == "white" else -1.0)


class Engine:
    def __init__(self, cmd_q, msg_q, shared):
        self.cmd_q, self.msg_q, self.shared = cmd_q, msg_q, shared
        self.ard = Arduino()
        self.geom = Geometry()
        self.win = None
        self.ctx = None
        self.renderer = None
        self.fps = 60.0
        self.idle_mode = "grey"
        self.spot = None              # RF spot finder: dict(azi, ele, diam, mode) shown between runs
        self.preview_on = False       # GUI "Screen" view open: send a light description of the frame ~12 Hz
        self._pv_t = 0.0
        self._pv_tex = {}
        self.stop_req = False
        self.quit = False
        self.glfw = None
        self.win_info = {}

    # ------------------------------------------------------------------ plumbing
    def send(self, *msg):
        try:
            self.msg_q.put(msg)
        except Exception:
            pass

    def _glfw(self):
        if self.glfw is None:
            import glfw
            if not glfw.init():
                raise RuntimeError("GLFW could not start (no display / graphics driver?)")
            self.glfw = glfw
        return self.glfw

    def loop(self):
        self.send("hello", {"version": __version__, "pid": os.getpid()})
        while not self.quit:
            if self.win is not None:
                self._idle_frame()
                while True:
                    try:
                        cmd = self.cmd_q.get_nowait()
                    except queue.Empty:
                        break
                    self.handle(cmd)
                    if self.quit or self.win is None:
                        break
            else:
                try:
                    cmd = self.cmd_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                self.handle(cmd)

    def handle(self, cmd):
        name, args = cmd[0], cmd[1:]
        try:
            fn = getattr(self, "cmd_" + name)
        except AttributeError:
            self.send("error", "unknown command %s" % name)
            return
        try:
            fn(*args)
        except Exception as e:
            self.send("error", "%s: %s\n%s" % (name, e, traceback.format_exc()))

    def shutdown(self):
        try:
            self.ard.close()
        except Exception:
            pass
        self._close_window()
        if self.glfw is not None:
            try:
                self.glfw.terminate()
            except Exception:
                pass

    # ------------------------------------------------------------------ commands
    def cmd_quit(self):
        self.quit = True

    def cmd_ping(self):
        self.send("pong", time.perf_counter())

    def cmd_list_monitors(self):
        glfw = self._glfw()
        out = []
        for i, m in enumerate(glfw.get_monitors() or []):
            vm = glfw.get_video_mode(m)
            x, y = glfw.get_monitor_pos(m)
            out.append({"index": i, "name": glfw.get_monitor_name(m).decode("utf-8", "replace")
                        if isinstance(glfw.get_monitor_name(m), bytes) else str(glfw.get_monitor_name(m)),
                        "width": vm.size.width, "height": vm.size.height, "refresh": vm.refresh_rate,
                        "x": x, "y": y})
        self.send("monitors", out)

    def cmd_serial_open(self, port):
        ok = self.ard.open(port)
        self.send("serial", {"ok": ok, "port": port, "ident": self.ard.ident, "error": self.ard.error})
        if ok:
            self.shared["ttl"].value = 0

    def cmd_serial_close(self):
        self.ard.close()
        self.send("serial", {"ok": False, "port": "", "ident": "", "error": "closed"})

    def cmd_ir(self, on):
        ok = self.ard.ir(bool(on))
        if "ir" in self.shared:
            self.shared["ir"].value = 1 if on else 0
        self.send("ir", {"on": bool(on), "ok": ok, "t": time.perf_counter()})

    def cmd_ttl_test(self, seconds=0.5):
        if not self.ard.ok:
            self.send("error", "TTL test: the Arduino is not connected")
            return
        self.ard.ttl(True)
        self.shared["ttl"].value = 1
        t_end = time.perf_counter() + float(seconds)
        while time.perf_counter() < t_end:
            if self.win is not None:
                self._idle_frame()
            else:
                time.sleep(0.005)
        self.ard.ttl(False)
        self.shared["ttl"].value = 0
        self.send("status", "TTL test pulse sent (%.2f s)" % seconds)

    def cmd_geometry(self, gdict):
        self.geom = Geometry.from_dict(gdict)
        if self.renderer is not None:
            self.renderer.set_geometry(self.geom)
            self.send("window", self._window_info())

    def cmd_idle(self, mode):
        self.idle_mode = mode

    def cmd_spot(self, spec):
        """Show (dict) or hide (None) the RF spot-finder spot between runs. A loom restarts when the mode,
        its timing or the position changes (so it always starts small where you just put it)."""
        key = None if not spec else (spec.get("mode"), spec.get("azi"), spec.get("ele"), spec.get("diam"),
                                     spec.get("start"), spec.get("grow"), spec.get("every"))
        if key != getattr(self, "_spot_key", None):
            self._spot_key = key
            self._spot_t0 = time.perf_counter()
        self.spot = spec

    def cmd_open_window(self, monitor_index, mode, gdict, assume_fps=0.0):
        self._close_window()
        glfw = self._glfw()
        import moderngl
        self.geom = Geometry.from_dict(gdict)
        mons = glfw.get_monitors() or []
        if not mons:
            raise RuntimeError("no monitor found")
        mon = mons[min(max(int(monitor_index), 0), len(mons) - 1)]
        vm = glfw.get_video_mode(mon)
        glfw.default_window_hints()
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.AUTO_ICONIFY, False)        # stay up when the GUI gets the focus
        glfw.window_hint(glfw.DOUBLEBUFFER, True)
        try:
            glfw.window_hint(glfw.FOCUS_ON_SHOW, False)
        except Exception:
            pass
        w, h = vm.size.width, vm.size.height
        if mode == "fullscreen":
            glfw.window_hint(glfw.REFRESH_RATE, vm.refresh_rate)
            win = glfw.create_window(w, h, "VisRig stimulus", mon, None)
        else:
            if mode == "borderless":
                glfw.window_hint(glfw.DECORATED, False)
                glfw.window_hint(glfw.FLOATING, True)
            else:
                w, h = max(320, w // 2), max(180, h // 2)
            glfw.window_hint(glfw.VISIBLE, False)
            win = glfw.create_window(w, h, "VisRig stimulus", None, None)
            if win:
                mx, my = glfw.get_monitor_pos(mon)
                glfw.set_window_pos(win, mx + (0 if mode == "borderless" else 40), my + (0 if mode == "borderless" else 60))
                glfw.show_window(win)
        if not win:
            raise RuntimeError("could not open the stimulus window (OpenGL 3.3 needed)")
        self.win = win
        glfw.make_context_current(win)
        glfw.swap_interval(1)
        glfw.set_input_mode(win, glfw.CURSOR, glfw.CURSOR_HIDDEN)
        glfw.set_key_callback(win, self._on_key)
        self.ctx = moderngl.create_context()
        fw, fh = glfw.get_framebuffer_size(win)
        self.fb_size = (fw, fh)
        self.ctx.viewport = (0, 0, fw, fh)
        from .render import Renderer
        self.renderer = Renderer(self.ctx, (fw, fh), self.geom)
        try:
            prim = glfw.get_primary_monitor()
            self.win_info = {"primary": bool(prim) and glfw.get_monitor_name(prim) == glfw.get_monitor_name(mon)
                             and glfw.get_monitor_pos(prim) == glfw.get_monitor_pos(mon),
                             "monitor": str(glfw.get_monitor_name(mon)), "mode": mode}
        except Exception:
            self.win_info = {"primary": False, "mode": mode}
        self.fps_reported = float(vm.refresh_rate or 60)
        meas = self._measure_refresh()
        self.fps_measured = meas
        if assume_fps and float(assume_fps) > 0:
            self.fps = float(assume_fps)
            self.fps_source = "set by hand"
        elif meas and abs(meas - self.fps_reported) < 0.1 * self.fps_reported:
            self.fps = meas
            self.fps_source = "measured"
        else:
            self.fps = self.fps_reported
            self.fps_source = "reported by the driver" + (" (measured %.2f Hz - vsync may be off!)" % meas
                                                          if meas else "")
        self.send("window", self._window_info())

    def _window_info(self):
        fw, fh = self.renderer.size
        return {"open": True, "size": [fw, fh], "fps": self.fps, "fps_reported": self.fps_reported,
                "fps_measured": self.fps_measured, "fps_source": self.fps_source,
                "renderer": self.ctx.info.get("GL_RENDERER", "?"), "ppd": self.renderer.g.ppd,
                "primary": self.win_info.get("primary", False), "mode": self.win_info.get("mode", ""),
                "geometry": self.renderer.g.describe()}

    def cmd_close_window(self):
        self._close_window()
        self.send("window", {"open": False})

    def _close_window(self):
        if self.renderer is not None:
            self.renderer.release()
            self.renderer = None
        if self.ctx is not None:
            try:
                self.ctx.release()
            except Exception:
                pass
            self.ctx = None
        if self.win is not None and self.glfw is not None:
            try:
                self.glfw.destroy_window(self.win)
            except Exception:
                pass
        self.win = None

    def _on_key(self, win, key, scancode, action, mods):
        if action == self.glfw.PRESS and key == self.glfw.KEY_ESCAPE:
            self.stop_req = True

    def cmd_stop(self):
        self.stop_req = True

    def _ir_blink(self, off_s=0.1, after_s=0.5):
        """Camera sync: IR LED off for off_s (the eye image dims), then on again; screen keeps refreshing.
        Returns [t_off_sent, t_on_sent] on the perf_counter clock."""
        self.ard.ir(False)
        t_off = time.perf_counter()
        self.shared["ir"].value = 0
        while time.perf_counter() < t_off + off_s:
            self._idle_frame()
        self.ard.ir(True)
        t_on = time.perf_counter()
        self.shared["ir"].value = 1
        while time.perf_counter() < t_on + after_s:
            self._idle_frame()
        return [t_off, t_on]

    # ------------------------------------------------------------------ drawing
    def _flip(self):
        t0 = time.perf_counter()
        self.glfw.swap_buffers(self.win)
        self.ctx.finish()
        t = time.perf_counter()
        self.glfw.poll_events()
        if t - t0 > 0.25:
            self._stalled(t - t0)
        return t

    def _stalled(self, seconds):
        """A flip took far longer than a frame: the window is probably minimised or covered (Windows stops
        refreshing it). Bring it back and tell the GUI."""
        glfw = self.glfw
        try:
            iconified = bool(glfw.get_window_attrib(self.win, glfw.ICONIFIED))
            if iconified:
                glfw.restore_window(self.win)
        except Exception:
            iconified = False
        now = time.perf_counter()
        if now - getattr(self, "_last_stall_msg", 0.0) > 2.0:
            self._last_stall_msg = now
            self.send("stall", {"seconds": seconds, "iconified": iconified,
                                "primary": self.win_info.get("primary", False)})

    def cmd_preview(self, on):
        self.preview_on = bool(on)
        self._pv_tex = {}

    def _preview(self, fr, ttl=False, label=""):
        """Send what is on the screen (shapes, not pixels) for the GUI's small preview, at most ~12 Hz.
        Images (RFM) go as an 8x smaller copy, only when they change; nothing is read back from the GPU."""
        if not self.preview_on:
            return
        now = time.perf_counter()
        if now - self._pv_t < 0.08:
            return
        self._pv_t = now
        import dataclasses
        prims = []
        for pr in fr.prims:
            if pr.kind == "image" and pr.image is not None:
                if self._pv_tex.get(pr.tex) != pr.tex_index:
                    self._pv_tex[pr.tex] = pr.tex_index
                    import numpy as np
                    a = np.asarray(pr.image)
                    small = np.ascontiguousarray(a[::8, ::8] if a.shape[1] > 128 else a)   # small patches as they are
                else:
                    small = None                    # unchanged: the GUI keeps the last one
                prims.append(dataclasses.replace(pr, image=small, next_image=None))
            else:
                prims.append(dataclasses.replace(pr, image=None, next_image=None) if pr.kind == "image" else pr)
        self.send("preview", {"prims": prims, "pd": fr.pd, "ttl": int(bool(ttl)), "label": label,
                              "size": getattr(self, "fb_size", None)})

    def _idle_frame(self):
        from .stimuli.base import Frame, Prim
        m = self.idle_mode
        if m == "white":
            fr = Frame((Prim("fill", color=(1.0, 1.0, 1.0)),), False, False)
        elif m == "black":
            fr = Frame((Prim("fill", color=(-1.0, -1.0, -1.0)),), False, False)
        elif m == "pd_white":
            fr = Frame((), False, True)
        elif m == "pd_flash":                       # placing the photodiode: patch flashes at 2 Hz
            fr = Frame((), False, int(time.perf_counter() * 4) % 2 == 0)
        elif m == "grid":
            fr = Frame(self._grid_prims(), False, True)
        else:
            fr = Frame((), False, False)
        if self.spot:
            sp = self.spot
            d = spot_diameter(sp, time.perf_counter() - getattr(self, "_spot_t0", 0.0))
            if d is not None:
                diam, c = d
                fr = Frame(tuple(fr.prims) + (Prim("ellipse", float(sp["azi"]), float(sp["ele"]), diam, diam, 0.0,
                                                   (c, c, c)),), False, fr.pd)
        self.renderer.draw(fr)
        t = self._flip()
        self._preview(fr, False, {"grey": "", "pd_flash": "placing the photodiode patch"}.get(self.idle_mode, "")
                      + (" · RF spot finder" if self.spot else ""))
        return t

    def _grid_prims(self):
        """Alignment pattern: lines every 10 deg (thick every 30), centre cross."""
        from .stimuli.base import Prim
        wl, hl = self.renderer.g.screen_deg_linear()
        span = max(wl, hl) * 1.5 if self.renderer.g.mode == "linear" else 180
        out = []
        for d in range(-90, 91, 10):
            lw = 0.6 if d % 30 else 1.2
            c = (1.0, 1.0, 1.0) if d else (1.0, -1.0, -1.0)
            out.append(Prim("rect", d, 0, lw, span, 0, c))
            out.append(Prim("rect", 0, d, span, lw, 0, c if d else (-1.0, 1.0, -1.0)))
        return tuple(out)

    def _measure_refresh(self, n=90):
        ts = [self._idle_frame() for _ in range(n)]
        import statistics
        iv = [b - a for a, b in zip(ts[10:], ts[11:])]
        if not iv:
            return None
        med = statistics.median(iv)
        return 1.0 / med if med > 0 else None

    # ------------------------------------------------------------------ runs
    def cmd_run(self, name, params, out_base, meta):
        from . import stimuli
        from .stimuli.base import END, Context
        if self.win is None:
            self.send("run_done", {"ok": False, "error": "the stimulus window is not open"})
            return
        stim = stimuli.get(name)
        p = stim.clean(params)
        fw, fh = self.renderer.size
        seed = int(meta.get("seed") or int(time.time() * 1000) % 2 ** 31)
        c = Context(fps=self.fps, width_px=fw, height_px=fh, ppd=self.renderer.g.ppd, seed=seed)
        problems = stim.check(p, c)
        if problems:
            self.send("run_done", {"ok": False, "error": "; ".join(problems)})
            return
        total = stim.count_frames(p, c)
        os.makedirs(os.path.dirname(out_base) or ".", exist_ok=True)
        info = {"app": "VisRig", "version": __version__, "stimulus": name, "label": stim.label, "params": p,
                "meta": meta, "seed": seed, "geometry": self.renderer.g.to_dict(), "window": self._window_info(),
                "arduino": {"port": self.ard.port, "ident": self.ard.ident, "connected": self.ard.ok},
                "frames_planned": total, "clock": "time.perf_counter() seconds (QueryPerformanceCounter on Windows); "
                "the same clock in the camera files", "start_unix": time.time(), "start_perf": time.perf_counter()}
        if not self.ard.ok:
            info["warning"] = "no Arduino - TTLs were NOT sent"
        with open(out_base + "_run.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1, default=str)
        f_frames = open(out_base + "_frames.csv", "w", newline="", encoding="utf-8", buffering=1 << 16)
        f_frames.write("frame,t_flip,interval_ms,ttl,pd,event,dropped,prep_ms,draw_ms\n")
        f_ttl = open(out_base + "_ttl.csv", "w", newline="", encoding="utf-8")
        w_ttl = csv.writer(f_ttl)
        w_ttl.writerow(["edge", "level", "t_sent", "t_flip", "frame", "event"])
        f_ev = open(out_base + "_events.jsonl", "w", encoding="utf-8")
        events = []
        cur = None
        ttl_level = False
        edge = 0
        dropped = 0
        drop_why = {}
        frame_dt = 1.0 / self.fps
        prev_t = None
        intervals_sum = intervals_sq = 0.0
        max_iv = 0.0
        self.stop_req = False
        aborted = False
        ev_index = -1
        if self.ard.ok:
            self.ard.ttl(False)
        self.shared["running"].value = 1
        self.send("run_started", {"stimulus": name, "frames": total, "fps": self.fps, "base": out_base})
        ir_sync = []
        do_blink = bool(meta.get("ir_sync")) and self.ard.ok and self.ard.ir_state
        if do_blink:
            t_end = time.perf_counter() + 0.5            # let the camera settle on the lit image first
            while time.perf_counter() < t_end:
                self._idle_frame()
            ir_sync.append(self._ir_blink())
        t_run0 = None
        last_msg = 0.0
        label = ""
        gc.collect()
        gc.disable()
        try:
            i = -1
            t_free = time.perf_counter()
            for i, fr in enumerate(stim.frames(p, c)):
                t_got = time.perf_counter()        # prep_ms: making the frame (stimulus code, disk)
                # commands from the GUI (stop, IR LED) between frames
                try:
                    while True:
                        cmd = self.cmd_q.get_nowait()
                        if cmd[0] == "stop":
                            self.stop_req = True
                        elif cmd[0] == "ir":
                            self.cmd_ir(*cmd[1:])
                        elif cmd[0] == "preview":
                            self.cmd_preview(*cmd[1:])
                        elif cmd[0] == "quit":
                            self.stop_req = True
                            self.quit = True
                except queue.Empty:
                    pass
                if self.stop_req:
                    aborted = True
                    break
                self.renderer.draw(fr)
                t_drawn = time.perf_counter()      # draw_ms: drawing + texture uploads
                t = self._flip()
                t_sent = ""
                if fr.ttl != ttl_level:
                    ttl_level = fr.ttl
                    if self.ard.ok:
                        self.ard.ttl(ttl_level)
                    t_sent = time.perf_counter()
                    self.shared["ttl"].value = 1 if ttl_level else 0
                if t_run0 is None:
                    t_run0 = t
                # events
                if fr.event is not None and cur is not None:
                    cur.update(offset_flip=t, offset_frame=i, duration_s=t - cur["onset_flip"])
                    events.append(cur)
                    f_ev.write(json.dumps(cur, default=str) + "\n")
                    cur = None
                if isinstance(fr.event, dict):
                    ev_index += 1
                    cur = {"event": ev_index, "stimulus": name}
                    cur.update(fr.event)
                    cur.update(onset_flip=t, onset_frame=i, ttl_level=int(ttl_level))
                    self.shared["event"].value = ev_index
                elif fr.event == END:
                    self.shared["event"].value = -1
                if t_sent != "":
                    w_ttl.writerow([edge, int(ttl_level), "%.6f" % t_sent, "%.6f" % t, i,
                                    cur["event"] if cur else ""])
                    edge += 1
                    if cur is not None and cur["onset_frame"] == i:
                        cur["ttl_sent"] = t_sent
                # frame timing
                if prev_t is None:
                    iv = 0.0
                    dr = 0
                else:
                    iv = t - prev_t
                    dr = 1 if iv > 1.5 * frame_dt else 0
                    dropped += dr
                    if dr:                         # what took the time between the two flips
                        pm, dm = t_got - t_free, t_drawn - t_got
                        why = ("disk / stimulus code" if pm >= dm else "drawing / texture upload") \
                            if pm + dm > 0.6 * frame_dt else "display / driver (swap)"
                        drop_why[why] = drop_why.get(why, 0) + 1
                    intervals_sum += iv
                    intervals_sq += iv * iv
                    if iv > max_iv:
                        max_iv = iv
                prev_t = t
                f_frames.write("%d,%.6f,%.3f,%d,%s,%s,%d,%.2f,%.2f\n" % (
                    i, t, iv * 1000.0, ttl_level, "" if fr.pd is None else int(bool(fr.pd)),
                    cur["event"] if cur else "", dr, (t_got - t_free) * 1000.0, (t_drawn - t_got) * 1000.0))
                if fr.label:
                    label = fr.label
                if t - last_msg > 0.25:
                    last_msg = t
                    self.send("progress", {"frame": i + 1, "total": total, "label": label, "dropped": dropped,
                                           "elapsed": t - t_run0, "ttl": int(ttl_level),
                                           "event": cur["event"] if cur else -1})
                self._preview(fr, ttl_level, label)
                t_free = time.perf_counter()
            # one grey frame after the last stimulus frame: its flip ends the last event
            from .stimuli.base import Frame as _F
            self.renderer.draw(_F((), False, False))
            t = self._flip()
            if ttl_level:
                if self.ard.ok:
                    self.ard.ttl(False)
                ts = time.perf_counter()
                w_ttl.writerow([edge, 0, "%.6f" % ts, "%.6f" % t, i + 1, cur["event"] if cur else ""])
                edge += 1
                ttl_level = False
                self.shared["ttl"].value = 0
            if cur is not None:
                cur.update(offset_flip=t, offset_frame=i + 1, duration_s=t - cur["onset_flip"])
                if aborted:
                    cur["aborted"] = True
                events.append(cur)
                f_ev.write(json.dumps(cur, default=str) + "\n")
            n_frames = i + 1
            if do_blink and not self.quit:
                ir_sync.append(self._ir_blink())
        finally:
            gc.enable()
            self.shared["running"].value = 0
            self.shared["event"].value = -1
            f_frames.close()
            f_ttl.close()
            f_ev.close()
        self._write_events_csv(out_base + "_events.csv", events)
        n_iv = max(n_frames - 1, 1)
        mean_iv = intervals_sum / n_iv if n_frames > 1 else 0.0
        sd_iv = max(intervals_sq / n_iv - mean_iv ** 2, 0.0) ** 0.5 if n_frames > 1 else 0.0
        summary = {"ok": True, "aborted": aborted, "frames": n_frames, "frames_planned": total,
                   "dropped": dropped, "drop_causes": drop_why, "mean_interval_ms": mean_iv * 1000, "sd_interval_ms": sd_iv * 1000,
                   "max_interval_ms": max_iv * 1000, "events": len(events), "ttl_edges": edge,
                   "duration_s": (prev_t - t_run0) if (prev_t and t_run0) else 0.0, "base": out_base,
                   "ttl_sent": self.ard.ok, "ir_sync": ir_sync}
        info["summary"] = summary
        if ir_sync:
            info["ir_sync"] = {"blinks": ir_sync, "note": "IR LED switched off/on (send times, perf_counter s) to "
                               "measure the camera delay; see _camera_sync.json"}
        info["end_unix"] = time.time()
        with open(out_base + "_run.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1, default=str)
        self.send("run_done", summary)
        self.stop_req = False

    @staticmethod
    def _write_events_csv(path, events):
        first = ["event", "stimulus", "stimType", "onset_flip", "offset_flip", "duration_s", "onset_frame",
                 "offset_frame", "ttl_sent", "ttl_level"]
        keys = list(first)
        for e in events:
            for k in e:
                if k not in keys:
                    keys.append(k)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for e in events:
                w.writerow({k: ("%.6f" % v if isinstance(v, float) and k in ("onset_flip", "offset_flip", "ttl_sent", "duration_s")
                                else v) for k, v in e.items()})


if __name__ == "__main__":       # pragma: no cover
    sys.exit("start VisRig with vis_rig.py")
