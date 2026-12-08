"""App settings (JSON in the user's config folder)."""
from __future__ import annotations

import json
import os


def config_dir():
    base = os.environ.get("APPDATA") if os.name == "nt" else os.path.expanduser("~/.config")
    d = os.path.join(base or os.path.expanduser("~"), "VisRig")
    os.makedirs(d, exist_ok=True)
    return d


def settings_path():
    return os.path.join(config_dir(), "settings.json")


DEFAULTS = {
    "session": {"mouse": "", "genotype": "", "area": "SC", "treatment": "C", "data_dir": os.path.join(os.path.expanduser("~"), "VisRig data"),
                "notes": ""},
    "stimulus": "baden",
    "stim_params": {},
    "record_pupil": True,
    "display": {"monitor": 1, "mode": "fullscreen", "assume_fps": 0.0, "idle": "grey"},
    "geometry": {},
    "serial": {"port": "COM3"},
    "camera": {"index": 0, "width": 640, "height": 480, "fps": 30, "backend": "auto",
               "props": {}, "soft": {"brightness": 0, "contrast": 1.0, "gamma": 1.0}},
    "detector": {},
    "kin": {"move_thresh": 20.0, "size_thresh": 8.0, "drift_thresh": 1.0},
    "px_per_mm": 0.0,
    "probe": {},
    "liverf": {"enabled": False, "host": "192.168.10.1"},
    "window": {},
}


def load():
    s = json.loads(json.dumps(DEFAULTS))
    try:
        with open(settings_path(), encoding="utf-8") as f:
            saved = json.load(f)
        for k, v in saved.items():
            if isinstance(v, dict) and isinstance(s.get(k), dict):
                s[k].update(v)
            else:
                s[k] = v
    except FileNotFoundError:
        pass
    except Exception:
        pass
    return s


def save(s):
    p = settings_path()
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)
    os.replace(tmp, p)
