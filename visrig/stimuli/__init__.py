"""Stimulus catalogue. To add one: subclass Stimulus in a module here and list it in ALL."""
from .baden import Baden
from .base import END, Context, Frame, Param, Prim, Stimulus  # noqa: F401
from .grating import Grating
from .motion_object import MotionObject
from .probe import Probe, RecordedBattery
from .sc_battery import SCBattery
from .simple import RFM, Spontaneous, SyncTest

ALL = [Baden(), Grating(), SCBattery(), MotionObject(), RFM(), Spontaneous(), SyncTest()]
BY_NAME = {s.name: s for s in ALL}
BY_NAME["probe"] = Probe()      # LiveRF stimulus search: started by LiveRF, not in the list
BY_NAME["pref"] = RecordedBattery()   # LiveRF recorded battery ("record": true): same, run code PREF


def get(name) -> Stimulus:
    return BY_NAME[name]
