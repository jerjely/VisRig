"""Building blocks shared by all stimuli.

A stimulus is a Python generator that yields one :class:`Frame` per screen refresh. Timing is
counted in frames (like the Baden battery in PsychoPy), so durations are exact multiples of the
refresh period and nothing depends on how long Python takes to draw.

Each Frame says what to draw (a few primitives), the TTL level, the photodiode patch level, and
optionally starts or ends an *event* (one stimulus presentation). The engine records the flip time
of the first and last frame of every event and the time the TTL edge was sent.
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass

END = "end"          # Frame.event value that closes the current event without opening a new one


@dataclass(slots=True)
class Prim:
    """One shape. Colours are PsychoPy rgb (-1 black, 0 grey, +1 white).

    kind:  fill | rect | ellipse | grating | image | dots
    space: deg (stimulus degrees; linear or spherical depending on the rig) | pix | norm
    Positions are centre-based, x right, y up; ori in degrees clockwise (PsychoPy)."""
    kind: str
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0
    ori: float = 0.0
    color: tuple = (1.0, 1.0, 1.0)
    space: str = "deg"
    sf: float = 0.0          # grating: cycles per unit of `space`
    phase: float = 0.0       # grating: cycles
    contrast: float = 1.0
    tex: str = ""            # image: texture name
    tex_index: int = 0       # image: which frame of the texture stack
    image: object = None     # image: 2-D float array (-1..1) or uint8 ((v + 1) * 127.5), uploaded when tex_index changes
    next_image: object = None   # image coming next: uploaded in advance, while this frame is on screen
    next_index: int = -1
    smooth: bool = True      # image: linear (True, PsychoPy default) or nearest-pixel sampling
    extra: object = None     # dots: dict made by dots() below


@dataclass(slots=True)
class Frame:
    prims: tuple = ()
    ttl: bool = False
    pd: object = False       # True = white patch, False = black patch, None = no patch
    event: object = None     # dict = start a new event, END = end the current one, None = nothing
    label: str = ""          # shown in the GUI


GREY = ()                    # nothing on top of the grey background


@dataclass
class Param:
    key: str
    label: str
    kind: str                # float | int | str | bool | choice | floats | file | table
    default: object
    tip: str = ""
    choices: tuple = ()
    minimum: float = -1e9
    maximum: float = 1e9
    step: float = 0.1
    decimals: int = 3
    group: str = ""


@dataclass
class Context:
    """What a stimulus needs to know about the display."""
    fps: float = 60.0
    width_px: int = 1600
    height_px: int = 900
    ppd: float = 9.41
    seed: int = 0

    @property
    def dt(self):
        return 1.0 / self.fps

    def n(self, seconds):
        """Number of frames for a duration, rounded like the PsychoPy Baden code."""
        return max(0, int(round(float(seconds) * self.fps)))


class Stimulus:
    name = "base"
    label = "Base"
    description = ""
    params: list = []

    def defaults(self):
        return {p.key: p.default for p in self.params}

    def clean(self, values):
        """Fill in missing values and convert types."""
        out = self.defaults()
        for p in self.params:
            if p.key not in (values or {}):
                continue
            v = values[p.key]
            try:
                if p.kind == "float":
                    v = float(v)
                elif p.kind == "int":
                    v = int(round(float(v)))
                elif p.kind == "bool":
                    v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
                elif p.kind == "floats":
                    v = parse_floats(v)
                elif p.kind == "choice":
                    v = v if v in p.choices else p.default
                elif p.kind == "table":
                    v = [dict(r) for r in v] if isinstance(v, (list, tuple)) else p.default
                else:
                    v = str(v)
            except (TypeError, ValueError):
                v = p.default
            out[p.key] = v
        return out

    def frames(self, p, ctx: Context):
        raise NotImplementedError
        yield

    def count_frames(self, p, ctx: Context) -> int:
        n = 0
        for _ in self.frames(p, ctx):
            n += 1
        return n

    def check(self, p, ctx: Context):
        """Problems that stop a run (missing files ...) as a list of strings."""
        return []


# ---------------------------------------------------------------------- helpers
def parse_floats(v):
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    s = str(v).strip().strip("[]()")
    if not s:
        return []
    return [float(x) for x in s.replace(";", ",").replace(" ", ",").split(",") if x.strip()]


NAMED = {"black": (-1.0, -1.0, -1.0), "white": (1.0, 1.0, 1.0), "grey": (0.0, 0.0, 0.0),
         "gray": (0.0, 0.0, 0.0), "red": (1.0, -1.0, -1.0), "green": (-1.0, 1.0, -1.0),
         "blue": (-1.0, -1.0, 1.0), "uv": (-1.0, -1.0, 1.0)}


def parse_color(c, default=(-1.0, -1.0, -1.0)):
    """PsychoPy-style colour: name, number (-1..1) or [r, g, b] (-1..1)."""
    if c is None or c == "":
        return default
    if isinstance(c, (int, float)):
        return (float(c),) * 3
    if isinstance(c, (list, tuple)) and len(c) == 3:
        return tuple(float(x) for x in c)
    s = str(c).strip().lower()
    if s in NAMED:
        return NAMED[s]
    try:
        v = ast.literal_eval(s)
        return parse_color(v, default)
    except (ValueError, SyntaxError):
        return default


def hold(n, prims=GREY, ttl=False, pd=False, event=None, label=""):
    """n identical frames; the event (if any) is attached to the first one."""
    for i in range(n):
        yield Frame(prims, ttl, pd, event if i == 0 else None, label)


def fill(lum):
    """Full-screen luminance (-1..1) or colour."""
    c = lum if isinstance(lum, tuple) else (float(lum),) * 3
    return (Prim("fill", color=c),)


def circle(x, y, d, color):
    return Prim("ellipse", x, y, d, d, 0.0, color)


def dots(dot_deg, density=0.9, contrast=1.0, seed=0, offset=(0.0, 0.0), mask=None, show="all",
         color=(1.0, 1.0, 1.0)):
    """A field of random light and dark dots covering the whole screen, drawn by the GPU (render.py).

    Dots sit at random places (several may overlap) and each is drawn whole or not at all. `density` is the
    mean number of dots per square of one dot width (at most 2). The same seed always gives the same field;
    `offset` (deg) slides the whole field. With mask = (x, y, radius) in degrees, show = "inside" draws only
    the dots whose centre is inside that disc and show = "outside" only the others - two such layers, one
    with each, look exactly like one field as long as nothing moves."""
    slots = 4
    prob = clamp(float(density) / slots, 0.0, 0.5)
    mode = {"all": 0, "inside": 1, "outside": 2}[show] if mask is not None else 0
    m = (float(mask[0]), float(mask[1]), float(mask[2]), mode) if mode else (0.0, 0.0, 0.0, 0)
    return Prim("dots", float(offset[0]), float(offset[1]), float(dot_deg), float(dot_deg), 0.0, color,
                contrast=float(contrast),
                extra={"slots": slots, "prob": prob, "seed": int(seed) & 0x7FFFFFFF, "mask": m})


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def isfinite(*v):
    return all(math.isfinite(float(x)) for x in v)
