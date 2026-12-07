"""Filesystem locations used by Keyscribe."""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "Keyscribe"


def app_dir() -> Path:
    """Folder containing the `keyscribe` package and the `web` UI."""
    return Path(__file__).resolve().parent.parent


def install_dir() -> Path:
    """Root of the installation (where Keyscribe.exe lives)."""
    env = os.environ.get("KEYSCRIBE_HOME")
    if env:
        return Path(env)
    return app_dir().parent


def web_dir() -> Path:
    return app_dir() / "web"


def models_dir() -> Path:
    env = os.environ.get("KEYSCRIBE_MODELS")
    return Path(env) if env else install_dir() / "models"


def engine_dir() -> Path:
    env = os.environ.get("KEYSCRIBE_ENGINE")
    return Path(env) if env else install_dir() / "engine"


def engine_site() -> Path:
    return engine_dir() / "site-packages"


def runtime_python() -> Path:
    """Python interpreter used to run background workers."""
    if os.name == "nt":
        p = install_dir() / "runtime" / "python.exe"
        if p.is_file():
            return p
    exe = Path(sys.executable)
    if exe.name.lower().startswith("keyscribe"):
        cand = exe.parent / "runtime" / "python.exe"
        if cand.is_file():
            return cand
    return exe


def data_dir() -> Path:
    env = os.environ.get("KEYSCRIBE_DATA")
    if env:
        p = Path(env)
    elif os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        p = Path(base) / APP_NAME
    else:
        p = Path.home() / ".keyscribe"
    p.mkdir(parents=True, exist_ok=True)
    return p


def library_dir() -> Path:
    p = data_dir() / "library"
    p.mkdir(parents=True, exist_ok=True)
    return p


def logs_dir() -> Path:
    p = data_dir() / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def documents_dir() -> Path:
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            # CSIDL_PERSONAL = 5 (Documents), honours OneDrive/folder redirection
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:
                return Path(buf.value)
        except Exception:
            pass
    return Path.home() / "Documents"


def default_export_dir() -> Path:
    return documents_dir() / APP_NAME


def add_runtime_dll_dirs() -> None:
    """Windows: make the bundled Visual C++ runtime visible to every native module."""
    if os.name != "nt":
        return
    for d in {Path(sys.base_prefix), Path(sys.executable).parent, install_dir() / "runtime"}:
        try:
            if (d / "msvcp140.dll").is_file():
                os.add_dll_directory(str(d))
        except Exception:
            pass


def activate_engine() -> None:
    """Put the downloaded AI engine (PyTorch etc.) on sys.path."""
    site = engine_site()
    if site.is_dir() and str(site) not in sys.path:
        import site as _site

        _site.addsitedir(str(site))
        if os.name == "nt":
            for sub in ("torch/lib",):
                d = site / sub
                if d.is_dir():
                    try:
                        os.add_dll_directory(str(d))
                    except Exception:
                        pass
