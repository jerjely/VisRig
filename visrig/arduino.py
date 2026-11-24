"""The rig Arduino over USB serial (115200 baud, one byte per command).

    G  TTL high          H  TTL low          (same bytes as the PsychoPy experiments)
    I  IR LED on         O  IR LED off
    ?  identify -> the sketch answers "VISRIG <version>"

The photodiode is only powered from the Arduino; its signal goes straight into the OneBox ADC.
The sketch is in arduino/visrig_ttl/visrig_ttl.ino. An older sketch that only knows G/H still
works for the TTL; the IR LED buttons then do nothing.
"""
from __future__ import annotations

import time


def list_ports():
    try:
        from serial.tools import list_ports as lp
        return [(p.device, "%s - %s" % (p.device, p.description or "")) for p in lp.comports()]
    except Exception:
        return []


class Arduino:
    def __init__(self):
        self.ser = None
        self.port = ""
        self.ident = ""
        self.error = ""
        self.ttl_state = False
        self.ir_state = False

    @property
    def ok(self):
        return self.ser is not None and getattr(self.ser, "is_open", False)

    def open(self, port, baud=115200, reset_wait=2.0):
        self.close()
        self.error = ""
        if not port:
            self.error = "no port chosen"
            return False
        try:
            import serial
            if port.startswith("loop://"):
                self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0)
            else:
                self.ser = serial.Serial(port, baud, timeout=0, write_timeout=0.1)
                time.sleep(reset_wait)            # opening the port resets an Uno
            self.port = port
            try:
                self.ser.reset_input_buffer()
                self.ser.write(b"?")
                t0 = time.perf_counter()
                buf = b""
                while time.perf_counter() - t0 < 0.4:
                    buf += self.ser.read(64)
                    if b"\n" in buf:
                        break
                    time.sleep(0.01)
                self.ident = buf.decode("ascii", "replace").strip()
            except Exception:
                self.ident = ""
            self.ttl(False)
            return True
        except Exception as e:
            self.ser = None
            self.error = str(e)
            return False

    def _write(self, b):
        if self.ser is None:
            return False
        try:
            self.ser.write(b)
            return True
        except Exception as e:
            self.error = str(e)
            return False

    def ttl(self, on):
        self.ttl_state = bool(on)
        return self._write(b"G" if on else b"H")

    def ir(self, on):
        self.ir_state = bool(on)
        return self._write(b"I" if on else b"O")

    def close(self):
        if self.ser is not None:
            try:
                self.ser.write(b"H")
                self.ser.flush()
                time.sleep(0.02)
                self.ser.close()
            except Exception:
                pass
        self.ser = None
        self.port = ""
