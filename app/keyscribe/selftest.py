"""`Keyscribe.exe --selftest <report.json>`: verifies the installed runtime without the UI."""
from __future__ import annotations

import importlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

MODULES = ["numpy", "scipy.signal", "soundfile", "soxr", "librosa", "librosa.beat", "librosa.onset", "numba",
           "llvmlite.binding", "einops", "julius", "yaml", "tqdm", "pretty_midi", "mido", "mir_eval", "moduleconf",
           "tiktoken", "pyphen", "verovio", "pymupdf", "mutagen", "imageio_ffmpeg", "resampy", "sympy", "networkx",
           "jinja2", "fsspec", "filelock", "keyscribe.engrave", "keyscribe.server", "keyscribe.jobs",
           "keyscribe.music.midi", "keyscribe.music.render", "keyscribe.ml.lyrics", "keyscribe.ml.melody",
           "keyscribe.engine", "keyscribe.download", "webview", "bottle", "proxy_tools"]
TORCH_MODULES = ["torch", "torchaudio", "transkun.ModelTransformer", "beat_this.inference", "torchcrepe",
                 "demucs.apply", "whisper", "stable_whisper", "keyscribe.pipeline", "keyscribe.ml.separation"]


def run(report_path: str) -> int:
    results = {"python": sys.version, "platform": platform.platform(), "executable": sys.executable,
               "prefix": sys.prefix, "checks": {}}
    checks = results["checks"]

    def check(name, fn):
        t0 = time.time()
        try:
            val = fn()
            checks[name] = {"ok": True, "value": val, "s": round(time.time() - t0, 2)}
        except Exception as exc:  # noqa: BLE001
            checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                            "trace": traceback.format_exc()[-1500:], "s": round(time.time() - t0, 2)}

    for m in MODULES:
        check(f"import:{m}", lambda m=m: (importlib.import_module(m), "ok")[1])

    def numba_jit():
        import numba
        import numpy as np

        @numba.njit(cache=False)
        def f(x):
            s = 0.0
            for v in x:
                s += v * v
            return s

        return float(f(np.arange(10.0)))

    check("numba_jit", numba_jit)

    def ffmpeg_decode():
        import numpy as np

        from .audio_io import load_audio, probe, save_audio

        with tempfile.TemporaryDirectory() as d:
            sr = 44100
            t = np.arange(sr * 2) / sr
            x = np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32)
            wav = Path(d) / "tone.wav"
            save_audio(wav, x)
            from .audio_io import ffmpeg_exe, _run

            mp3 = Path(d) / "tone.mp3"
            res = _run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(wav), str(mp3)])
            if res.returncode != 0:
                raise RuntimeError(res.stderr.decode(errors="replace")[-300:])
            y = load_audio(mp3)
            info = probe(mp3)
            return {"shape": list(y.shape), "duration": info.get("duration"), "has_audio": info.get("has_audio")}

    check("ffmpeg_decode", ffmpeg_decode)

    def engrave():
        from fractions import Fraction

        from .music import score as S
        from .music.arrange import NEvent, build_spec
        from .music.grid import Grid
        from .music.midi import write_score_midi
        from .music.musicxml import write_musicxml
        from .music.quantize import QNote
        from .music.render import render_svgs, svg_to_png, svgs_to_pdf
        from .music.theory import Key

        grid = Grid(beats=[i * 0.5 for i in range(40)], bar_start=0, beats_per_bar=4, pickup_beats=0, ts_num=4,
                    ts_den=4, compound=False, subdivision="binary", bpm=120.0)
        notes = []
        for i, p in enumerate([60, 64, 67, 72, 71, 67, 64, 62]):
            notes.append(QNote(on=Fraction(i, 2), off=Fraction(i + 1, 2), pitch=p, velocity=80, t_on=0, t_off=0))
            notes.append(QNote(on=Fraction(i, 2), off=Fraction(i + 1, 2), pitch=p - 24, velocity=70, t_on=0, t_off=0))
        vocal = [NEvent(on=Fraction(i), off=Fraction(i + 1), pitches=[72 + i], lyric=w, syllabic="single")
                 for i, w in enumerate(["Self", "test", "is", "fine"])]
        spec = build_spec(title="Self-test", composer="Keyscribe", grid=grid, key=Key(0, "major", 0), piano=notes,
                          pedals=[], vocal_events=vocal)
        doc = S.from_spec(spec, [i * 0.5 for i in range(40)], meta={})
        xml = write_musicxml(doc)
        svgs = render_svgs(xml, "letter", header={"title": "Self-test", "composer": "Keyscribe"})
        out = {"pages": len(svgs), "svg_bytes": len(svgs[0])}
        with tempfile.TemporaryDirectory() as d:
            svg_to_png(svgs[0], Path(d) / "p.png", 0.5)
            pdf = Path(d) / "t.pdf"
            svgs_to_pdf(svgs, pdf)
            out["pdf_bytes"] = pdf.stat().st_size
            write_score_midi(doc, Path(d) / "t.mid")
            out["midi_bytes"] = (Path(d) / "t.mid").stat().st_size
        return out

    check("engrave_render_pdf_midi", engrave)

    def pip_available():
        from . import paths

        py = paths.runtime_python()
        flags = 0x08000000 if os.name == "nt" else 0
        res = subprocess.run([str(py), "-m", "pip", "--version"], capture_output=True, text=True, timeout=120,
                             creationflags=flags)
        if res.returncode != 0:
            raise RuntimeError(res.stderr[-400:])
        return res.stdout.strip()

    check("pip", pip_available)

    def worker_roundtrip():
        """Spawn the worker exactly like the app does and read its JSON output."""
        from . import paths

        py = paths.runtime_python()
        env = os.environ.copy()
        env["PYTHONPATH"] = str(paths.app_dir())
        flags = 0x08000000 if os.name == "nt" else 0
        code = "import keyscribe.worker, sys; print('{\"type\": \"done\"}')"
        res = subprocess.run([str(py), "-X", "utf8", "-c", code], capture_output=True, text=True, timeout=180,
                             env=env, creationflags=flags)
        if res.returncode != 0:
            raise RuntimeError(res.stderr[-600:])
        return res.stdout.strip()

    check("worker_spawn", worker_roundtrip)

    def paths_info():
        from . import paths

        return {"install": str(paths.install_dir()), "app": str(paths.app_dir()), "models": str(paths.models_dir()),
                "engine": str(paths.engine_dir()), "data": str(paths.data_dir()), "web": str(paths.web_dir()),
                "web_index": (paths.web_dir() / "index.html").is_file()}

    check("paths", paths_info)

    def engine_status():
        from . import engine

        st = engine.status()
        gpu = engine.detect_gpu()
        return {"status": st, "gpu": gpu, "variant": engine.choose_variant(gpu)}

    check("engine_status", engine_status)

    def server_smoke():
        import urllib.request

        from .server import App, Server

        app = App()
        srv = Server(app).start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{srv.port}/api/state", headers={"X-KS-Token": app.token})
            data = json.loads(urllib.request.urlopen(req, timeout=10).read())
            html = urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/", timeout=10).read()
            return {"keys": sorted(data.keys()), "html_bytes": len(html)}
        finally:
            srv.stop()

    check("server", server_smoke)

    if "--with-torch" in sys.argv:
        from . import paths

        paths.activate_engine()
        for m in TORCH_MODULES:
            check(f"import:{m}", lambda m=m: (importlib.import_module(m), "ok")[1])

    results["ok"] = all(c["ok"] for c in checks.values())
    results["failed"] = [k for k, c in checks.items() if not c["ok"]]
    Path(report_path).write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    return 0 if results["ok"] else 1
