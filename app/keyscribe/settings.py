"""User preferences, stored as JSON in the data folder."""
from __future__ import annotations

import threading

from . import paths
from .engrave import read_json, write_json

DEFAULTS = {
    "export_dir": None,          # None -> Documents\Keyscribe
    "paper": "letter",           # letter | a4
    "device": "auto",            # auto | gpu | cpu
    "quality": "auto",           # auto | fast | high | max  (auto: High with an NVIDIA GPU, else Fast)
    "layout": "vocal_piano",     # vocal_piano | piano
    "detail": "full",            # full | simple
    "chords": True,
    "pedal": True,
    "dynamics": True,
    "language": None,            # None = detect automatically
    "theme": "dark",             # dark | light
    "open_after_export": True,
    "welcome_done": False,
}

_lock = threading.Lock()


def _file():
    return paths.data_dir() / "settings.json"


def load() -> dict:
    data = read_json(_file(), {}) or {}
    return {**DEFAULTS, **{k: v for k, v in data.items() if k in DEFAULTS}}


def save(changes: dict) -> dict:
    with _lock:
        cur = load()
        for k, v in changes.items():
            if k in DEFAULTS:
                cur[k] = v
        write_json(_file(), cur)
        return cur


def export_dir():
    from pathlib import Path

    s = load()
    p = Path(s["export_dir"]) if s.get("export_dir") else paths.default_export_dir()
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        p = paths.default_export_dir()
        p.mkdir(parents=True, exist_ok=True)
    return p


def project_options() -> dict:
    s = load()
    return {k: s[k] for k in ("layout", "detail", "chords", "pedal", "dynamics", "paper", "language", "quality")}
