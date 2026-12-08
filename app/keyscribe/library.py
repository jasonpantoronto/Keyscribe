"""Saved sheets ("projects"): one folder per song inside the user's data directory."""
from __future__ import annotations

import datetime as dt
import re
import secrets
import shutil
from pathlib import Path

from . import paths
from .store import read_json, update_json, write_json

ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-f0-9]{6}$")

DEFAULT_OPTIONS = {
    "layout": "vocal_piano",   # vocal_piano | piano
    "detail": "full",          # full | simple
    "chords": True,
    "pedal": True,
    "dynamics": True,
    "consistency": True,       # make repeated bars agree (music/consistency.py)
    "mix_check": False,        # recover notes the vocal removal muffled (ml/fusion.py)
    "vocals": True,
    "quality": "auto",         # auto | fast | high | max
    "paper": "letter",
    "source_mode": "auto",     # auto | piano | full
    "language": None,
}


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def project_dir(pid: str) -> Path:
    if not ID_RE.match(pid or ""):
        raise ValueError("invalid project id")
    return paths.library_dir() / pid


def new_blank_project(title: str, composer: str = "", voice: bool = False) -> dict:
    """A sheet written from scratch in the editor: no recording, nothing to analyse."""
    now = dt.datetime.now()
    pid = now.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    pdir = paths.library_dir() / pid
    pdir.mkdir(parents=True, exist_ok=False)
    proj = {
        "id": pid, "title": (title or "").strip()[:200] or "Untitled", "artist": (composer or "").strip()[:200],
        "album": "", "source_path": None, "source_name": None, "duration": None, "blank": True,
        "created": _now(), "updated": _now(), "status": "ready", "error": None, "edited": True,
        "options": {**DEFAULT_OPTIONS, "layout": "vocal_piano" if voice else "piano"},
        "overrides": {}, "analysis": {}, "lyrics_text": "", "lyrics_user": "", "version": 0,
    }
    write_json(pdir / "project.json", proj)
    return proj


def _clean_title(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[_]+", " ", stem)
    stem = re.sub(r"\s*[\(\[](official|lyrics?|audio|video|hd|hq|4k|music video|visualizer)[^\)\]]*[\)\]]", "",
                  stem, flags=re.I)
    stem = re.sub(r"\s{2,}", " ", stem).strip(" -")
    return stem or "Untitled"


def new_project(source_path: str, options: dict | None = None, info: dict | None = None) -> dict:
    now = dt.datetime.now()
    pid = now.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    pdir = paths.library_dir() / pid
    pdir.mkdir(parents=True, exist_ok=False)
    info = info or {}
    title = info.get("title") or _clean_title(source_path)
    artist = info.get("artist") or ""
    if not info.get("title") and " - " in title and not artist:
        a, t = title.split(" - ", 1)
        artist, title = a.strip(), t.strip()
    proj = {
        "id": pid,
        "title": title,
        "artist": artist,
        "album": info.get("album") or "",
        "source_path": str(source_path),
        "source_name": Path(source_path).name,
        "duration": info.get("duration"),
        "created": _now(),
        "updated": _now(),
        "status": "queued",
        "error": None,
        "options": {**DEFAULT_OPTIONS, **(options or {})},
        "overrides": {},
        "analysis": {},
        "lyrics_text": "",
        "lyrics_user": "",
        "version": 0,
    }
    write_json(pdir / "project.json", proj)
    return proj


def get_project(pid: str) -> dict | None:
    p = project_dir(pid) / "project.json"
    return read_json(p) if p.exists() else None


def update_project(pid: str, _replace: tuple = (), **fields) -> dict | None:
    """Change some fields of a project. Dict fields are merged unless named in ``_replace``.
    Returns the updated project, or None if it no longer exists."""
    def change(proj):
        for k, v in fields.items():
            if isinstance(v, dict) and isinstance(proj.get(k), dict) and k not in _replace:
                proj[k] = {**proj[k], **v}
            else:
                proj[k] = v
        proj["updated"] = _now()

    return update_json(project_dir(pid) / "project.json", change)


def list_projects() -> list[dict]:
    out = []
    for d in paths.library_dir().iterdir():
        if not d.is_dir() or not ID_RE.match(d.name):
            continue
        proj = read_json(d / "project.json")
        if not proj:
            continue
        out.append(proj)
    out.sort(key=lambda p: p.get("created", ""), reverse=True)
    return out


def delete_project(pid: str) -> None:
    d = project_dir(pid)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)


def recover_interrupted() -> None:
    """Projects left 'processing' by a crash or power loss are marked as interrupted."""
    for proj in list_projects():
        if proj.get("status") in ("processing", "queued"):
            update_project(proj["id"], status="error",
                           error="Processing was interrupted. Click “Try again” to finish this song.")


def disk_usage() -> int:
    total = 0
    for f in paths.library_dir().rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total
