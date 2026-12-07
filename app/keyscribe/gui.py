"""Desktop window (Microsoft Edge WebView2 via pywebview) hosting the Keyscribe UI."""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

from . import __version__, paths

log = logging.getLogger("keyscribe")

WINDOW_TITLE = "Keyscribe"
AUDIO_FILTER = ("Audio files (*.mp3;*.wav;*.flac;*.m4a;*.aac;*.ogg;*.opus;*.wma;*.aiff;*.aif;*.alac;*.mp4;*.mov;*.mkv;*.webm)",
                "All files (*.*)")


def _setup_logging():
    log_file = paths.logs_dir() / "keyscribe.log"
    handler = logging.handlers.RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        handlers=[handler], force=True)
    if sys.stdout is None or sys.stderr is None:  # pythonw / GUI subsystem
        sink = open(os.devnull, "w", encoding="utf-8")
        sys.stdout = sys.stdout or sink
        sys.stderr = sys.stderr or sink


def _instance_file() -> Path:
    return paths.data_dir() / "instance.json"


def _forward_to_running_instance(files: list[str]) -> bool:
    """If Keyscribe is already open, hand the files to it and focus its window."""
    info_path = _instance_file()
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{info['port']}/api/state",
                                     headers={"X-KS-Token": info["token"], "Host": "127.0.0.1"})
        urllib.request.urlopen(req, timeout=2).read()
    except Exception:
        return False
    if files:
        body = json.dumps({"paths": files}).encode("utf-8")
        req = urllib.request.Request(f"http://127.0.0.1:{info['port']}/api/open", data=body, method="POST",
                                     headers={"X-KS-Token": info["token"], "Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=10).read()
        except Exception:
            pass
    if os.name == "nt":
        try:
            import ctypes

            hwnd = ctypes.windll.user32.FindWindowW(None, WINDOW_TITLE)
            if hwnd:
                ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass
    return True


def _single_instance_lock():
    if os.name != "nt":
        return True
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel32.CreateMutexW(None, False, "Local\\KeyscribeSingleInstance")
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        return False
    globals()["_mutex_handle"] = handle
    return True


def _style_title_bar(window, theme: str = "dark"):
    """Windows 11: a caption bar that matches the app's sidebar colour."""
    if os.name != "nt":
        return
    try:
        import ctypes

        hwnd = int(window.native.Handle.ToInt64()) if hasattr(window.native, "Handle") else None
        if not hwnd:
            return
        dwm = ctypes.windll.dwmapi
        dark = theme != "light"
        val = ctypes.c_int(1 if dark else 0)
        dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))   # immersive dark mode
        # COLORREF is 0x00BBGGRR: dark #0E0F15 / light #EEECE6
        caption = ctypes.c_int(0x00150F0E if dark else 0x00E6ECEE)
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption), ctypes.sizeof(caption))
        text = ctypes.c_int(0x00F5F0EE if dark else 0x001D1716)
        dwm.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text), ctypes.sizeof(text))
    except Exception as exc:  # cosmetic only
        log.debug("Title bar styling skipped: %s", exc)


def _webview_missing(url: str, exc: Exception):
    """WebView2 is part of Windows 11; if it is missing or broken, offer the browser instead."""
    msg = ("Keyscribe needs the Microsoft Edge WebView2 Runtime to show its window, "
           "and it could not be started on this PC.\n\n"
           "Click OK to install it from Microsoft (it is free and quick), or Cancel to use Keyscribe in your "
           "web browser for now.")
    try:
        import ctypes
        import webbrowser

        res = ctypes.windll.user32.MessageBoxW(0, msg, "Keyscribe", 0x1 | 0x30)
        if res == 1:
            webbrowser.open("https://go.microsoft.com/fwlink/p/?LinkId=2124703")
        else:
            webbrowser.open(url)
            ctypes.windll.user32.MessageBoxW(0, "Keyscribe is running in your browser.\n\n"
                                             "Click OK to quit Keyscribe.", "Keyscribe", 0x40)
    except Exception:
        pass


class NativeBridge:
    """Exposed to JavaScript as window.pywebview.api."""

    def __init__(self, app):
        self._app = app
        self._window = None

    def pick_audio_files(self):
        import webview

        res = self._window.create_file_dialog(webview.FileDialog.OPEN, allow_multiple=True, file_types=AUDIO_FILTER)
        return list(res or [])

    def pick_folder(self, start: str = ""):
        import webview

        res = self._window.create_file_dialog(webview.FileDialog.FOLDER, directory=start or "")
        return res[0] if res else None

    def save_file(self, name: str, kind: str):
        import webview

        filters = {
            "pdf": ("PDF document (*.pdf)",), "musicxml": ("MusicXML (*.musicxml)",),
            "midi": ("MIDI file (*.mid)",), "midi_perf": ("MIDI file (*.mid)",),
        }.get(kind, ("All files (*.*)",))
        from . import settings

        res = self._window.create_file_dialog(webview.FileDialog.SAVE, directory=str(settings.export_dir()),
                                              save_filename=name, file_types=filters)
        if not res:
            return None
        return res if isinstance(res, str) else res[0]

    def app_version(self):
        return __version__

    def set_theme(self, theme: str):
        if self._window is not None:
            _style_title_bar(self._window, theme)
        return True


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--selftest":
        from .selftest import run

        paths.add_runtime_dll_dirs()
        return run(argv[1] if len(argv) > 1 else str(paths.data_dir() / "selftest.json"))
    paths.add_runtime_dll_dirs()
    _setup_logging()
    files = [a for a in argv if not a.startswith("-") and Path(a).exists()]
    log.info("Keyscribe %s starting (python %s)", __version__, sys.version.split()[0])

    if not _single_instance_lock():
        if _forward_to_running_instance(files):
            return 0
    elif files and _forward_to_running_instance(files):
        return 0

    from .server import App, Server

    app = App()
    server = Server(app).start()
    try:
        _instance_file().write_text(json.dumps({"port": server.port, "token": app.token, "pid": os.getpid()}),
                                    encoding="utf-8")
    except OSError:
        pass
    if files:
        threading.Thread(target=lambda: app.events.append({"type": "opened", **app.open_files(files)}),
                         daemon=True).start()

    if "--browser" in argv or os.environ.get("KEYSCRIBE_BROWSER") == "1":
        # development: use the system browser
        import webbrowser

        webbrowser.open(server.url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        server.stop()
        return 0

    import webview
    from webview.dom import DOMEventHandler

    bridge = NativeBridge(app)
    window = webview.create_window(WINDOW_TITLE, server.url, js_api=bridge, width=1320, height=860,
                                   min_size=(980, 640), background_color="#0E0F15", text_select=True)
    bridge._window = window
    app.native = bridge

    last_drop = {"key": None, "t": 0.0}
    drop_lock = threading.Lock()

    def on_drop(e):
        try:
            dropped = [f.get("pywebviewFullPath") for f in e.get("dataTransfer", {}).get("files", [])]
            dropped = [d for d in dropped if d]
            with drop_lock:
                key = tuple(sorted(dropped))
                if key and key == last_drop["key"] and time.time() - last_drop["t"] < 3:
                    return  # the same drop delivered twice (e.g. after a page reload)
                last_drop["key"], last_drop["t"] = key, time.time()
            if dropped:
                res = app.open_files(dropped)
                app.events.append({"type": "opened", **res})
        except Exception:
            log.exception("drop failed")

    def on_loaded():
        try:
            window.dom.document.events.dragover += DOMEventHandler(lambda e: None, True, True)
            window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)
        except Exception:
            log.exception("could not attach drop handler")

    def on_shown():
        from . import settings as _settings

        _style_title_bar(window, _settings.load().get("theme", "dark"))

    window.events.loaded += on_loaded
    window.events.shown += on_shown

    def on_closing():
        running = [j for j in app.jobs.jobs() if j["status"] in ("running", "queued")]
        if not running or os.name != "nt":
            return True
        if any(j["kind"] == "setup" for j in running):
            text = ("Keyscribe is still downloading its AI engine.\n\n"
                    "If you close now, the download pauses and continues the next time you open Keyscribe.")
        else:
            n = sum(1 for j in running if j["kind"] == "process")
            text = (f"Keyscribe is still working on {n} song{'s' if n != 1 else ''}.\n\n"
                    "If you close now, that progress is lost and you can restart it later.")
        try:
            import ctypes

            hwnd = 0
            try:
                hwnd = int(window.native.Handle.ToInt64())
            except Exception:
                pass
            # MB_OKCANCEL | MB_ICONWARNING | MB_DEFBUTTON2
            res = ctypes.windll.user32.MessageBoxW(hwnd, text + "\n\nClose Keyscribe?", "Keyscribe", 0x1 | 0x30 | 0x100)
            return res == 1
        except Exception:
            return True

    window.events.closing += on_closing
    storage = paths.data_dir() / "webview"
    try:
        webview.start(gui="edgechromium", private_mode=False, storage_path=str(storage), debug=False)
    except Exception as exc:
        log.exception("Could not open the window")
        _webview_missing(server.url, exc)
    finally:
        server.stop()
        try:
            _instance_file().unlink(missing_ok=True)
        except OSError:
            pass
    return 0
