"""Local HTTP backend for the UI (bound to 127.0.0.1, protected by a random token)."""
from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__, engine, library, paths, quality, settings
from .audio_io import AUDIO_EXTENSIONS, AudioError, probe
from .engrave import engrave_project, read_json
from .jobs import Job, JobManager

log = logging.getLogger("keyscribe.server")

AUDIO_NAMES = {"mix", "vocals", "accompaniment", "piano"}
SAFE_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_filename(name: str, fallback: str = "Untitled") -> str:
    name = SAFE_NAME.sub(" ", name or "").strip().strip(".")
    name = re.sub(r"\s{2,}", " ", name)
    return (name or fallback)[:120]


class App:
    """All backend state; the HTTP handler and the native window both talk to this."""

    def __init__(self):
        self.token = secrets.token_urlsafe(24)
        self.jobs = JobManager()
        self.engrave_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engrave")
        self.engrave_lock = threading.Lock()
        self.native = None          # set by gui.py (pywebview bridge)
        self._gpu = None
        self.events: list[dict] = []  # toasts for the UI (e.g. files opened from Explorer)
        library.recover_interrupted()

    # -- state ------------------------------------------------------------------------
    def gpu(self):
        if self._gpu is None:
            info = engine.engine_info().get("gpu")
            self._gpu = info if info else engine.detect_gpu()
        return self._gpu

    def state(self) -> dict:
        st = engine.status()
        return {
            "version": __version__,
            "platform": os.name,
            "engine": st,
            "gpu": self.gpu(),
            "variant_hint": engine.choose_variant(self.gpu())[1],
            "settings": settings.load(),
            "quality": {"auto": quality.default_preset(self.gpu()),
                        "current": quality.resolve(settings.load().get("quality"), self.gpu())},
            "export_dir": str(settings.export_dir()),
            "jobs": self.jobs.jobs(),
            "library": [self._summary(p) for p in library.list_projects()],
            "native": self.native is not None,
            "events": self.pop_events(),
        }

    def pop_events(self):
        ev, self.events = self.events, []
        return ev

    @staticmethod
    def _summary(p: dict) -> dict:
        a = p.get("analysis", {})
        return {
            "id": p["id"], "title": (p.get("overrides") or {}).get("title") or p.get("title"),
            "artist": p.get("artist"), "status": p.get("status"), "created": p.get("created"),
            "duration": p.get("duration"), "error": p.get("error"), "version": p.get("version", 0),
            "key": a.get("key_short"), "bpm": a.get("bpm"), "time_signature": a.get("time_signature"),
            "pages": a.get("pages"),
        }

    def project(self, pid: str) -> dict:
        proj = library.get_project(pid)
        if not proj:
            raise KeyError("This sheet no longer exists.")
        pdir = library.project_dir(pid)
        pages = sorted((pdir / "score" / "pages").glob("page-*.svg"),
                       key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
        proj["pages"] = len(pages)
        proj["timing"] = read_json(pdir / "score" / "timing.json", {})
        proj["audio"] = [n for n in ("mix", "piano", "accompaniment", "vocals") if (pdir / "audio" / f"{n}.flac").exists()]
        if (pdir / "score" / "spec.json").exists() and (pdir / "score" / "timing.json").exists():
            proj["audio"].append("notes")
        proj["busy"] = self.jobs.busy_project(pid)
        return proj

    # -- actions ----------------------------------------------------------------------
    def open_files(self, file_paths: list[str]) -> dict:
        created, errors = [], []
        if not engine.status()["ready"] and os.environ.get("KEYSCRIBE_DEV") != "1":
            return {"created": [], "errors": ["Finish installing the AI engine first."]}
        for fp in file_paths:
            if not fp:
                continue
            path = Path(fp)
            if path.is_dir():
                errors.append(f"{path.name} is a folder. Drop audio files instead.")
                continue
            if not path.is_file():
                errors.append(f"{path.name} could not be found.")
                continue
            try:
                info = probe(path)
            except AudioError as exc:
                errors.append(f"{path.name}: {exc}")
                continue
            if not info.get("has_audio") and path.suffix.lower() not in AUDIO_EXTENSIONS:
                errors.append(f"{path.name} isn't an audio file Keyscribe can read.")
                continue
            if not info.get("has_audio"):
                errors.append(f"{path.name} doesn't contain any audio.")
                continue
            if info.get("duration") and info["duration"] < 1.0:
                errors.append(f"{path.name} is too short.")
                continue
            if info.get("duration") and info["duration"] > 30 * 60:
                errors.append(f"{path.name} is longer than 30 minutes. Trim it to a single song and try again.")
                continue
            opts = settings.project_options()
            self.ensure_models(opts.get("quality"))
            proj = library.new_project(str(path), opts, info)
            self.jobs.submit(Job("process", proj["id"], "full"))
            created.append(proj["id"])
        return {"created": created, "errors": errors}

    def update_project(self, pid: str, body: dict) -> dict:
        proj = library.get_project(pid)
        if not proj:
            raise KeyError("This sheet no longer exists.")
        fields = {}
        if "options" in body and isinstance(body["options"], dict):
            allowed = set(library.DEFAULT_OPTIONS)
            fields["options"] = {k: v for k, v in body["options"].items() if k in allowed}
        if "overrides" in body and isinstance(body["overrides"], dict):
            ov = dict(proj.get("overrides") or {})
            for k, v in body["overrides"].items():
                if k not in ("title", "composer", "subtitle", "bpm", "time_signature", "key", "bar_offset",
                             "transpose", "tempo_scale"):
                    continue
                if v in (None, "", "auto"):
                    ov.pop(k, None)
                else:
                    ov[k] = v
            fields["overrides"] = ov
        if fields:
            if "overrides" in fields:
                proj = library.get_project(pid)
                proj["overrides"] = fields.pop("overrides")
                from .engrave import write_json

                write_json(library.project_dir(pid) / "project.json", proj)
            if fields:
                library.update_project(pid, **fields)
        if body.get("reprocess"):
            if self.jobs.busy_project(pid):
                return {"queued": True}
            self.ensure_models(((library.get_project(pid) or {}).get("options") or {}).get("quality"))
            self.jobs.submit(Job("process", pid, "full"))
            return {"queued": True}
        proj = library.get_project(pid)
        if proj.get("status") == "ready" and not self.jobs.busy_project(pid):
            return {"summary": self.engrave(pid)}
        return {"saved": True}

    def engrave(self, pid: str) -> dict:
        with self.engrave_lock:
            fut = self.engrave_pool.submit(engrave_project, library.project_dir(pid))
            return fut.result(timeout=300)

    def set_lyrics(self, pid: str, text: str | None) -> dict:
        proj = library.get_project(pid)
        if not proj:
            raise KeyError("This sheet no longer exists.")
        if self.jobs.busy_project(pid):
            raise RuntimeError("This song is still being processed.")
        if not (library.project_dir(pid) / "audio" / "vocals.flac").exists() or \
                not (proj.get("analysis") or {}).get("has_vocals"):
            raise RuntimeError("No singing was detected in this song, so there is nothing to match lyrics to.")
        library.update_project(pid, lyrics_user=(text or "").strip())
        job = self.jobs.submit(Job("process", pid, "lyrics"))
        return {"job": job.id}

    def retry(self, pid: str, preset: str | None = None) -> dict:
        if self.jobs.busy_project(pid):
            return {"queued": True}
        if preset is not None:
            if preset not in quality.PRESETS + ("auto",):
                raise ValueError("Unknown accuracy setting.")
            proj = library.get_project(pid)
            if not proj:
                raise KeyError("This sheet no longer exists.")
            library.update_project(pid, options={**(proj.get("options") or {}), "quality": preset})
        proj = library.get_project(pid) or {}
        self.ensure_models((proj.get("options") or {}).get("quality"))
        self.jobs.submit(Job("process", pid, "full"))
        return {"queued": True}

    def ensure_models(self, preset: str | None) -> dict:
        """Queue the download of the optional models an accuracy setting needs (if any are missing).
        Processing jobs queued afterwards run once the download has finished."""
        resolved = quality.resolve(preset, self.gpu())
        if resolved == "fast" or not engine.status()["ready"]:
            return {"queued": False}
        if engine.pack_status(resolved)["ready"]:
            return {"queued": False}
        running = self.jobs.pack_job()
        if running and (running.pack == resolved or running.pack == "max"):
            return {"queued": True, "job": running.id}
        job = self.jobs.submit(Job("models", None, "models", pack=resolved))
        return {"queued": True, "job": job.id}

    def delete(self, pid: str) -> dict:
        self.jobs.cancel_project(pid)
        for _ in range(20):
            if not self.jobs.busy_project(pid):
                break
            time.sleep(0.25)
        library.delete_project(pid)
        return {"deleted": True}

    def export(self, pid: str, kind: str, dest: str | None = None) -> dict:
        from .music.midi import write_performance_midi, write_score_midi
        from .music.render import svgs_to_pdf

        proj = library.get_project(pid)
        if not proj:
            raise KeyError("This sheet no longer exists.")
        pdir = library.project_dir(pid)
        title = (proj.get("overrides") or {}).get("title") or proj.get("title") or "Untitled"
        base = safe_filename(title)
        out_dir = Path(dest).parent if dest else settings.export_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        opts = proj.get("options", {})
        if kind == "pdf":
            target = Path(dest) if dest else out_dir / f"{base}.pdf"
            pages = sorted((pdir / "score" / "pages").glob("page-*.svg"),
                           key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
            if not pages:
                raise RuntimeError("The sheet has not been engraved yet.")
            svgs = [p.read_text(encoding="utf-8") for p in pages]
            svgs_to_pdf(svgs, target, opts.get("paper", "letter"), title=title, author=proj.get("artist", ""))
        elif kind == "musicxml":
            target = Path(dest) if dest else out_dir / f"{base}.musicxml"
            shutil.copyfile(pdir / "score" / "score.musicxml", target)
        elif kind == "midi":
            target = Path(dest) if dest else out_dir / f"{base}.mid"
            write_score_midi(read_json(pdir / "score" / "spec.json"), target)
        elif kind == "midi_perf":
            target = Path(dest) if dest else out_dir / f"{base} - performance.mid"
            data = read_json(pdir / "data" / "notes.json", {"notes": [], "pedals": []})
            write_performance_midi(data["notes"], data["pedals"], target)
        elif kind == "stems":
            import soundfile as sf

            folder = Path(dest) if dest else out_dir / f"{base} - stems"
            folder.mkdir(parents=True, exist_ok=True)
            names = {"vocals": "Vocals", "accompaniment": "Instrumental", "piano": "Piano"}
            for key, label in names.items():
                src = pdir / "audio" / f"{key}.flac"
                if src.exists():
                    data, sr = sf.read(str(src), dtype="int16", always_2d=True)
                    sf.write(str(folder / f"{base} - {label}.wav"), data, sr, subtype="PCM_16")
            target = folder
        else:
            raise ValueError("Unknown export type.")
        return {"path": str(target), "name": Path(target).name}

    def reveal(self, path: str) -> dict:
        p = Path(path)
        if not p.exists():
            raise RuntimeError("That file no longer exists.")
        if os.name == "nt":
            if p.is_dir():
                os.startfile(str(p))  # noqa: S606 - opens Explorer
            else:
                subprocess.Popen(["explorer", "/select,", str(p)])
        return {"ok": True}

    def open_path(self, path: str) -> dict:
        p = Path(path)
        if not p.exists():
            raise RuntimeError("That file no longer exists.")
        if os.name == "nt":
            os.startfile(str(p))  # noqa: S606
        return {"ok": True}

    def start_setup(self, variant: str | None = None, repair: bool = False) -> dict:
        for j in self.jobs.jobs():
            if j["kind"] == "setup" and j["status"] in ("queued", "running"):
                return {"job": j["id"]}
        job = self.jobs.submit(Job("setup", None, "setup", variant, repair=repair))
        self._gpu = None
        return {"job": job.id}

    def cancel_setup(self) -> dict:
        for j in self.jobs.jobs():
            if j["kind"] == "setup" and j["status"] in ("queued", "running"):
                self.jobs.cancel(j["id"])
        return {"ok": True}


# ---------------------------------------------------------------------------------------


def make_handler(app: App):
    web = paths.web_dir()

    class Handler(BaseHTTPRequestHandler):
        server_version = "Keyscribe"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet
            log.debug("%s - %s", self.address_string(), fmt % args)

        # -- helpers --------------------------------------------------------------
        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").split(":")[0]
            return host in ("127.0.0.1", "localhost")

        def _token_ok(self, query) -> bool:
            tok = self.headers.get("X-KS-Token") or (query.get("t") or [None])[0]
            return bool(tok) and secrets.compare_digest(tok, app.token)

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _error(self, code, message):
            self._json({"error": message}, code)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            if n > 5_000_000:
                raise ValueError("request too large")
            raw = self.rfile.read(n)
            return json.loads(raw.decode("utf-8") or "{}")

        def _file(self, path: Path, ctype: str | None = None):
            if not path.is_file():
                return self._error(404, "not found")
            ctype = ctype or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            size = path.stat().st_size
            rng = self.headers.get("Range")
            start, end = 0, size - 1
            code = 200
            if rng and rng.startswith("bytes="):
                try:
                    a, b = rng[6:].split("-", 1)
                    if a:
                        start = int(a)
                        end = int(b) if b else size - 1
                    else:
                        start = max(0, size - int(b))
                    end = min(end, size - 1)
                    if start > end:
                        raise ValueError
                    code = 206
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            length = end - start + 1
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-cache")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            try:
                with open(path, "rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(1 << 16, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        # -- routing --------------------------------------------------------------
        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if not self._host_ok():
                return self._error(403, "forbidden")
            url = urllib.parse.urlsplit(self.path)
            q = urllib.parse.parse_qs(url.query)
            path = url.path
            try:
                if path == "/" or path == "/index.html":
                    return self._file(web / "index.html", "text/html; charset=utf-8")
                if path.startswith("/static/"):
                    rel = urllib.parse.unquote(path[len("/static/"):])
                    target = (web / rel).resolve()
                    if web.resolve() not in target.parents:
                        return self._error(404, "not found")
                    return self._file(target)
                if not self._token_ok(q):
                    return self._error(401, "unauthorized")
                if path == "/api/state":
                    return self._json(app.state())
                m = re.match(r"^/api/project/([\w-]+)$", path)
                if m:
                    return self._json(app.project(m.group(1)))
                m = re.match(r"^/media/([\w-]+)/page-(\d+)\.svg$", path)
                if m:
                    pdir = library.project_dir(m.group(1))
                    return self._file(pdir / "score" / "pages" / f"page-{int(m.group(2))}.svg", "image/svg+xml")
                m = re.match(r"^/media/([\w-]+)/audio/notes\.flac$", path)
                if m:
                    from .music.synth import render_project

                    pdir = library.project_dir(m.group(1))
                    if not (pdir / "score" / "spec.json").exists():
                        return self._error(404, "not found")
                    return self._file(render_project(pdir), "audio/flac")
                m = re.match(r"^/media/([\w-]+)/audio/(\w+)\.flac$", path)
                if m and m.group(2) in AUDIO_NAMES:
                    pdir = library.project_dir(m.group(1))
                    return self._file(pdir / "audio" / f"{m.group(2)}.flac", "audio/flac")
                return self._error(404, "not found")
            except KeyError as exc:
                return self._error(404, str(exc).strip("'\""))
            except ValueError:
                return self._error(400, "bad request")
            except Exception as exc:  # pragma: no cover
                log.exception("GET %s failed", path)
                return self._error(500, str(exc))

        def do_POST(self):
            if not self._host_ok():
                return self._error(403, "forbidden")
            url = urllib.parse.urlsplit(self.path)
            q = urllib.parse.parse_qs(url.query)
            if not self._token_ok(q):
                return self._error(401, "unauthorized")
            path = url.path
            try:
                body = self._body()
                if path == "/api/open":
                    return self._json(app.open_files(list(body.get("paths") or [])))
                if path == "/api/settings":
                    s = settings.save(body or {})
                    if "quality" in (body or {}):
                        app.ensure_models(s.get("quality"))
                    return self._json({"settings": s, "export_dir": str(settings.export_dir())})
                if path == "/api/models/download":
                    return self._json(app.ensure_models(body.get("pack")))
                if path == "/api/setup/start":
                    return self._json(app.start_setup(body.get("variant"), bool(body.get("repair"))))
                if path == "/api/setup/cancel":
                    return self._json(app.cancel_setup())
                if path == "/api/jobs/cancel":
                    return self._json({"ok": app.jobs.cancel(body.get("id", ""))})
                if path == "/api/reveal":
                    return self._json(app.reveal(body.get("path", "")))
                if path == "/api/open-path":
                    return self._json(app.open_path(body.get("path", "")))
                m = re.match(r"^/api/project/([\w-]+)/(\w+)$", path)
                if m:
                    pid, action = m.group(1), m.group(2)
                    library.project_dir(pid)  # validates the id
                    if action == "settings":
                        return self._json(app.update_project(pid, body))
                    if action == "lyrics":
                        return self._json(app.set_lyrics(pid, body.get("text")))
                    if action == "retry":
                        return self._json(app.retry(pid, body.get("quality")))
                    if action == "cancel":
                        app.jobs.cancel_project(pid)
                        return self._json({"ok": True})
                    if action == "delete":
                        return self._json(app.delete(pid))
                    if action == "export":
                        return self._json(app.export(pid, body.get("kind", "pdf"), body.get("dest")))
                return self._error(404, "not found")
            except KeyError as exc:
                return self._error(404, str(exc).strip("'\""))
            except (ValueError, RuntimeError, AudioError, PermissionError, OSError) as exc:
                log.warning("POST %s failed: %s", path, exc)
                msg = str(exc)
                if isinstance(exc, PermissionError):
                    msg = "Keyscribe doesn't have permission to write there. Choose another folder."
                return self._error(400, msg)
            except Exception as exc:  # pragma: no cover
                log.exception("POST %s failed", path)
                return self._error(500, f"Unexpected error: {exc}")

    return Handler


class Server:
    def __init__(self, app: App, port: int = 0):
        self.app = app
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="http", daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/#t={self.app.token}"

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.app.jobs.shutdown()
