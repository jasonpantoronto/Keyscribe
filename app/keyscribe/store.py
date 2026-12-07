"""Small JSON files shared by the app and the worker process (project.json, settings.json, ...).

Two processes read and write these files at the same time: the app (requests from the window and
the job runner) and the worker that analyses a song. So:

* writes go to a temporary file that then replaces the original in one step, so nobody ever reads
  half a file;
* on Windows, replacing a file fails while another process happens to be reading it, and reading
  can fail for a moment while it is being replaced: both are retried briefly;
* changes that read, modify and write a file (``update_json``) hold a lock on it, so two
  processes changing different fields of the same file do not undo each other's change; and a
  file that exists but cannot be read is never overwritten with only the new fields.
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

RETRY_S = 2.0


class StoreError(OSError):
    """A file exists but could not be read (it is not silently replaced)."""


def _retry(fn, what: str):
    deadline = time.monotonic() + RETRY_S
    while True:
        try:
            return fn()
        except FileNotFoundError:
            raise
        except (PermissionError, OSError) as exc:
            if time.monotonic() > deadline:
                raise StoreError(f"{what}: {exc}") from exc
            time.sleep(0.02)


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_json(path, default=None):
    """The file's content, or ``default`` if it is missing or not valid JSON."""
    path = Path(path)
    try:
        return _retry(lambda: _load(path), f"reading {path.name}")
    except FileNotFoundError:
        return default
    except (StoreError, ValueError):
        return default


def write_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        _retry(lambda: os.replace(tmp, path), f"writing {path.name}")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


_thread_locks: dict[str, threading.RLock] = {}
_guard = threading.Lock()


@contextmanager
def locked(path, timeout: float = 15.0):
    """Exclusive lock on ``path`` across threads and processes (a ``.lock`` file beside it)."""
    path = Path(path)
    key = str(path.resolve())
    with _guard:
        tl = _thread_locks.setdefault(key, threading.RLock())
    with tl:
        lock_path = path.with_name(path.name + ".lock")
        f = open(lock_path, "a+b")   # FileNotFoundError when the folder is gone
        try:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise StoreError(f"{path.name} is locked by another process")
                    time.sleep(0.02)
            try:
                yield
            finally:
                try:
                    if os.name == "nt":
                        import msvcrt

                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            f.close()


def update_json(path, fn, create: bool = False):
    """Read the file, let ``fn(data)`` change it (in place, or return a new value), write it back,
    all under the file's lock. Returns the new content.

    A missing file is left alone and None returned (a project deleted while its job was finishing
    must not come back as a half-empty folder), unless ``create`` is set: then ``fn`` starts from
    {}. A file that exists but cannot be read raises StoreError instead of being replaced."""
    path = Path(path)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        return None
    try:
        lock = locked(path)
        lock.__enter__()
    except FileNotFoundError:
        return None
    try:
        try:
            data = _retry(lambda: _load(path), f"reading {path.name}")
        except FileNotFoundError:
            if not create:
                return None
            data = {}
        except ValueError as exc:
            raise StoreError(f"{path.name} is damaged: {exc}") from exc
        out = fn(data)
        if out is not None:
            data = out
        write_json(path, data)
        return data
    finally:
        lock.__exit__(None, None, None)
