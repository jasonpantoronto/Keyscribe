"""Progress reporting shared by the pipeline stages."""
from __future__ import annotations

import json
import sys
import threading
import time


class Cancelled(Exception):
    """Raised inside the pipeline when the user cancels a job."""


class Reporter:
    """Reports stage/progress events. The default implementation is silent."""

    def __init__(self):
        self._cancel = threading.Event()
        self._stage = None
        self._last_emit = 0.0
        self.cancel_file = None
        self._last_flag_check = 0.0

    # -- override in subclasses ------------------------------------------------
    def emit(self, event: dict) -> None:  # pragma: no cover - trivial
        pass

    # -- helpers ----------------------------------------------------------------
    def stage(self, key: str, label: str) -> None:
        self.check()
        self._stage = key
        self.emit({"type": "stage", "stage": key, "label": label})
        self.progress(0.0, force=True)

    def progress(self, value: float, force: bool = False) -> None:
        self.check()
        now = time.monotonic()
        if not force and now - self._last_emit < 0.2 and value < 1.0:
            return
        self._last_emit = now
        self.emit({"type": "progress", "stage": self._stage, "value": max(0.0, min(1.0, float(value)))})

    def info(self, key: str, value) -> None:
        self.emit({"type": "info", "key": key, "value": value})

    def warn(self, message: str) -> None:
        self.emit({"type": "warning", "message": message})

    def cancel(self) -> None:
        self._cancel.set()

    def check(self) -> None:
        if self.cancel_file is not None:
            now = time.monotonic()
            if now - self._last_flag_check > 0.3:
                self._last_flag_check = now
                try:
                    if self.cancel_file.exists():
                        self._cancel.set()
                except OSError:
                    pass
        if self._cancel.is_set():
            raise Cancelled()

    def sub(self, start: float, end: float):
        """Return a callable mapping local progress [0,1] into [start,end]."""
        def cb(v: float):
            self.progress(start + (end - start) * max(0.0, min(1.0, v)))
        return cb


class JsonLineReporter(Reporter):
    """Writes events as JSON lines to a stream (used by the worker process)."""

    def __init__(self, stream=None):
        super().__init__()
        self._stream = stream or sys.stdout
        self._lock = threading.Lock()

    def emit(self, event: dict) -> None:
        line = json.dumps(event, ensure_ascii=True)
        with self._lock:
            try:
                self._stream.write(line + "\n")
                self._stream.flush()
            except Exception:
                pass


class ListReporter(Reporter):
    """Collects events in memory (used by tests)."""

    def __init__(self):
        super().__init__()
        self.events: list[dict] = []

    def emit(self, event: dict) -> None:
        self.events.append(event)
