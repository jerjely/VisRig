"""Stimulus catalogue. To add one: subclass Stimulus in a module here and list it in ALL."""
from .baden import Baden
from .base import END, Context, Frame, Param, Prim, Stimulus  # noqa: F401
from .grating import Grating
from .sc_battery import SCBattery
from .simple import RFM, Spontaneous, SyncTest

ALL = [Baden(), Grating(), SCBattery(), RFM(), Spontaneous(), SyncTest()]
BY_NAME = {s.name: s for s in ALL}


def get(name) -> Stimulus:
    return BY_NAME[name]
