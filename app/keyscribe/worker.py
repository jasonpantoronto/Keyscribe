"""Background worker process. Emits JSON lines on stdout; the app reads them for progress.

Usage:
    python -m keyscribe.worker process <project_dir> [--mode full|lyrics] [--device auto|gpu|cpu]
    python -m keyscribe.worker setup [--variant cu128|cu126|cpu]
    python -m keyscribe.worker models --pack high|max
    python -m keyscribe.worker verify
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback
from pathlib import Path


def _setup_logging(log_file: Path | None):
    handlers = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        handlers=handlers, force=True)
    import warnings

    warnings.filterwarnings("ignore")


def _friendly(exc: BaseException) -> str:
    from .audio_io import AudioError
    from .download import DownloadError

    if isinstance(exc, (AudioError, DownloadError)):
        return str(exc)
    if type(exc).__name__ == "ModelLoadError":
        return f"{exc} Open Settings and click Repair next to “AI engine” to fix it."
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if "out of memory" in low:
        return "Your computer ran out of memory while processing this song. Close other apps and try again."
    if "no space left" in low or "errno 28" in low:
        return "Your disk is full. Free some space and try again."
    if isinstance(exc, FileNotFoundError):
        return f"A required file is missing: {Path(getattr(exc, 'filename', '') or '').name or exc}"
    return f"Something went wrong ({type(exc).__name__}). Details were saved to the log."


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="keyscribe.worker")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process")
    p.add_argument("project")
    p.add_argument("--mode", default="full", choices=["full", "lyrics", "engrave"])
    p.add_argument("--device", default="auto")
    s = sub.add_parser("setup")
    s.add_argument("--variant", default=None)
    s.add_argument("--repair", action="store_true")
    mp = sub.add_parser("models")
    mp.add_argument("--pack", required=True, choices=["high", "max"])
    sub.add_parser("verify")
    args = parser.parse_args(argv)

    # keep every model cache inside the installation
    from . import paths

    os.environ.setdefault("TORCH_HOME", str(paths.models_dir() / "torch"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
    paths.add_runtime_dll_dirs()
    paths.activate_engine()

    from .progress import Cancelled, JsonLineReporter

    out = sys.stdout
    # anything printed by libraries must not corrupt the JSON stream
    sys.stdout = sys.stderr
    reporter = JsonLineReporter(out)

    log_file = None
    if args.cmd == "process":
        log_file = Path(args.project) / "log.txt"
        reporter.cancel_file = Path(args.project) / "cancel.flag"
    else:
        log_file = paths.logs_dir() / "engine-setup.log"
        reporter.cancel_file = paths.engine_dir() / "cancel.flag"
    _setup_logging(log_file)
    log = logging.getLogger("keyscribe.worker")
    try:
        if args.cmd == "process":
            from . import pipeline

            if args.mode == "full":
                result = pipeline.run_full(Path(args.project), reporter, args.device)
            elif args.mode == "lyrics":
                result = pipeline.run_lyrics(Path(args.project), reporter, args.device)
            else:
                from .engrave import engrave_project

                reporter.stage("engrave", "Engraving the sheet music")
                result = engrave_project(Path(args.project), progress=reporter.progress)
        elif args.cmd == "setup":
            from . import engine

            if args.repair:
                engine.repair_check(reporter)
            result = engine.install(reporter, args.variant)
            if engine.engine_info().get("variant") not in (None, "cpu"):
                # with a GPU the default accuracy is High: fetch its two small extra models now
                from .download import DownloadError

                try:
                    result = engine.install_pack(reporter, "high")
                except DownloadError as exc:
                    log.warning("Optional High-accuracy models not downloaded yet: %s", exc)
            reporter.stage("verify", "Checking the AI engine")
            try:
                result["check"] = _verify_subprocess()
            except Exception as exc:  # pragma: no cover
                result["check"] = {"error": str(exc)}
        elif args.cmd == "models":
            from . import engine

            result = engine.install_pack(reporter, args.pack)
        else:
            from . import engine

            result = engine.verify_install(reporter)
        reporter.emit({"type": "done", "result": result})
        return 0
    except Cancelled:
        reporter.emit({"type": "cancelled"})
        return 2
    except BaseException as exc:  # noqa: BLE001 - report everything to the UI
        log.error("Worker failed: %s\n%s", exc, traceback.format_exc())
        reporter.emit({"type": "error", "message": _friendly(exc), "detail": traceback.format_exc()[-4000:]})
        return 1


def _verify_subprocess() -> dict:
    """Import torch in a fresh interpreter (the current one may not see a just-installed engine)."""
    import json
    import subprocess

    from . import paths

    flags = 0x08000000 if os.name == "nt" else 0
    res = subprocess.run([str(paths.runtime_python()), "-m", "keyscribe.worker", "verify"], capture_output=True,
                         text=True, timeout=300, creationflags=flags, env=os.environ.copy())
    for line in res.stdout.splitlines()[::-1]:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "done":
            return ev["result"]
        if ev.get("type") == "error":
            raise RuntimeError(ev.get("message"))
    raise RuntimeError("The AI engine could not be started.")


if __name__ == "__main__":
    sys.exit(main())
