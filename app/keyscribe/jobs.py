"""Job queue: runs the AI pipeline in a separate process and tracks its progress."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from . import library, paths, settings
from .pipeline import STAGES

log = logging.getLogger("keyscribe.jobs")

STAGE_WEIGHTS = {k: w for k, _l, w in STAGES}
SETUP_LABEL = "Installing the AI engine"


class Job:
    def __init__(self, kind: str, project_id: str | None = None, mode: str = "full", variant: str | None = None,
                 repair: bool = False, pack: str | None = None):
        self.id = uuid.uuid4().hex[:10]
        self.kind = kind            # process | setup | models
        self.pack = pack            # models jobs: "high" | "max"
        self.project_id = project_id
        self.mode = mode
        self.variant = variant
        self.repair = repair
        self.status = "queued"      # queued | running | done | error | cancelled
        self.stage = None
        self.stage_label = None
        self.stage_progress = 0.0
        self.progress = 0.0
        self.done_stages: list[str] = []
        self.skipped_weight = 0.0
        self.created = time.time()
        self.started = None
        self.finished = None
        self.message = None
        self.detail = None
        self.warnings: list[str] = []
        self.info: dict = {}
        self.result = None
        self.proc: subprocess.Popen | None = None
        self.cancel_requested = False

    def to_dict(self) -> dict:
        eta = None
        if self.status == "running" and self.started and self.progress > 0.08:
            elapsed = time.time() - self.started
            eta = max(0.0, elapsed / self.progress * (1 - self.progress))
        return {
            "id": self.id, "kind": self.kind, "project_id": self.project_id, "mode": self.mode,
            "status": self.status, "stage": self.stage, "stage_label": self.stage_label,
            "stage_progress": round(self.stage_progress, 4), "progress": round(self.progress, 4),
            "done_stages": list(self.done_stages), "eta": eta,
            "elapsed": (time.time() - self.started) if self.started else 0,
            "message": self.message, "warnings": self.warnings[-5:], "info": self.info, "pack": self.pack,
        }


class JobManager:
    def __init__(self):
        self._lock = threading.RLock()
        self._queue: deque[Job] = deque()
        self._jobs: dict[str, Job] = {}
        self._current: Job | None = None
        self._wake = threading.Event()
        self._stop = False
        self.listeners = []
        self._thread = threading.Thread(target=self._loop, name="job-runner", daemon=True)
        self._thread.start()

    # -- public API ----------------------------------------------------------------
    def submit(self, job: Job) -> Job:
        with self._lock:
            self._jobs[job.id] = job
            self._queue.append(job)
            if job.project_id:
                library.update_project(job.project_id, status="queued", error=None)
        self._wake.set()
        return job

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job.status == "queued":
                self._queue.remove(job)
                job.status = "cancelled"
                if job.project_id:
                    library.update_project(job.project_id, status="cancelled")
                return True
            if job.status == "running":
                job.cancel_requested = True
                self._signal_cancel(job)
                return True
        return False

    def cancel_project(self, project_id: str) -> None:
        with self._lock:
            for job in list(self._jobs.values()):
                if job.project_id == project_id and job.status in ("queued", "running"):
                    self.cancel(job.id)

    def jobs(self) -> list[dict]:
        with self._lock:
            active = [j for j in self._jobs.values() if j.status in ("queued", "running")]
            recent = [j for j in self._jobs.values() if j.status not in ("queued", "running")
                      and j.finished and time.time() - j.finished < 30]
            return [j.to_dict() for j in sorted(active + recent, key=lambda j: j.created)]

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def pack_job(self, pack: str | None = None) -> Job | None:
        """The queued/running download of optional models, if any."""
        with self._lock:
            for j in self._jobs.values():
                if j.kind == "models" and j.status in ("queued", "running") and (pack is None or j.pack == pack):
                    return j
        return None

    def busy_project(self, project_id: str) -> bool:
        with self._lock:
            return any(j.project_id == project_id and j.status in ("queued", "running") and j.kind == "process"
                       for j in self._jobs.values())

    def shutdown(self):
        self._stop = True
        with self._lock:
            if self._current and self._current.proc:
                try:
                    self._current.proc.kill()
                except Exception:
                    pass
        self._wake.set()

    # -- internals ------------------------------------------------------------------
    def _signal_cancel(self, job: Job):
        flag = self._cancel_flag(job)
        if flag:
            try:
                flag.write_text("cancel", encoding="utf-8")
            except OSError:
                pass

        def killer():
            time.sleep(4.0)
            if job.proc and job.proc.poll() is None:
                try:
                    job.proc.kill()
                except Exception:
                    pass

        threading.Thread(target=killer, daemon=True).start()

    def _cancel_flag(self, job: Job) -> Path | None:
        if job.kind == "process" and job.project_id:
            return library.project_dir(job.project_id) / "cancel.flag"
        if job.kind in ("setup", "models"):
            paths.engine_dir().mkdir(parents=True, exist_ok=True)
            return paths.engine_dir() / "cancel.flag"
        return None

    def _loop(self):
        while not self._stop:
            self._wake.wait(1.0)
            self._wake.clear()
            while not self._stop:
                with self._lock:
                    if not self._queue:
                        break
                    job = self._queue.popleft()
                    self._current = job
                try:
                    self._run(job)
                except Exception as exc:  # pragma: no cover - defensive
                    log.exception("Job crashed")
                    job.status = "error"
                    job.message = f"Unexpected error: {exc}"
                finally:
                    job.finished = time.time()
                    with self._lock:
                        self._current = None
                    self._notify(job)

    def _notify(self, job):
        for cb in list(self.listeners):
            try:
                cb(job)
            except Exception:
                pass

    def _worker_cmd(self, job: Job) -> list[str]:
        py = str(paths.runtime_python())
        base = [py, "-X", "utf8", "-m", "keyscribe.worker"]
        if job.kind == "setup":
            cmd = base + ["setup"]
            if job.variant:
                cmd += ["--variant", job.variant]
            if job.repair:
                cmd += ["--repair"]
            return cmd
        if job.kind == "models":
            return base + ["models", "--pack", job.pack or "max"]
        pdir = library.project_dir(job.project_id)
        return base + ["process", str(pdir), "--mode", job.mode, "--device", settings.load().get("device", "auto")]

    def _env(self) -> dict:
        env = os.environ.copy()
        app = str(paths.app_dir())
        env["PYTHONPATH"] = app + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["KEYSCRIBE_HOME"] = str(paths.install_dir())
        return env

    def _run(self, job: Job):
        job.status = "running"
        job.started = time.time()
        if job.project_id:
            library.update_project(job.project_id, status="processing", error=None)
        flag = self._cancel_flag(job)
        if flag and flag.exists():
            flag.unlink(missing_ok=True)
        if job.mode == "lyrics":
            job.skipped_weight = 0.0
        cmd = self._worker_cmd(job)
        log.info("Starting worker: %s", " ".join(cmd))
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        stderr_path = (library.project_dir(job.project_id) / "worker-stderr.txt" if job.project_id
                       else paths.logs_dir() / f"{job.kind}-stderr.txt")
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stderr_path, "w", encoding="utf-8", errors="replace") as errf:
            job.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf, stdin=subprocess.DEVNULL,
                                        env=self._env(), cwd=str(paths.app_dir()), creationflags=flags,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1)
            final = None
            for line in job.proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                final = self._handle_event(job, ev) or final
            rc = job.proc.wait()
        if flag:
            flag.unlink(missing_ok=True)
        if job.cancel_requested:
            job.status = "cancelled"
        elif final == "done":
            job.status = "done"
            job.progress = 1.0
        elif final == "cancelled":
            job.status = "cancelled"
        elif final == "error":
            job.status = "error"
        else:
            job.status = "error"
            job.message = job.message or ("The processing engine stopped unexpectedly"
                                          f" (code {rc}). Please try again.")
            try:
                tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                log.error("Worker exited with %s: %s", rc, tail)
            except OSError:
                pass
        if job.project_id:
            status = {"done": "ready", "cancelled": "cancelled"}.get(job.status, "error")
            pdir = library.project_dir(job.project_id)
            has_sheet = (pdir / "score" / "pages" / "page-1.svg").exists()
            if job.status != "done" and has_sheet:
                status = "ready"  # keep showing the previous sheet if an update fails or is cancelled
            library.update_project(job.project_id, status=status,
                                   error=job.message if job.status == "error" else None)

    def _handle_event(self, job: Job, ev: dict):
        t = ev.get("type")
        if t == "stage":
            if job.stage and job.stage not in job.done_stages:
                job.done_stages.append(job.stage)
            job.stage = ev.get("stage")
            job.stage_label = ev.get("label")
            job.stage_progress = 0.0
        elif t == "progress":
            job.stage_progress = float(ev.get("value", 0))
        elif t == "info":
            job.info[ev.get("key")] = ev.get("value")
        elif t == "warning":
            job.warnings.append(ev.get("message"))
        elif t == "done":
            if job.stage and job.stage not in job.done_stages:
                job.done_stages.append(job.stage)
            job.result = ev.get("result")
            return "done"
        elif t == "cancelled":
            return "cancelled"
        elif t == "error":
            job.message = ev.get("message")
            job.detail = ev.get("detail")
            return "error"
        job.progress = self._overall(job)
        return None

    def _overall(self, job: Job) -> float:
        if job.kind == "setup":
            stages = ["torch", "torch_install"] + [f"model:{m}" for m in ("vocals", "stems", "beats", "lyrics")]
            weights = {"repair": 0.02, "torch": 0.40, "torch_install": 0.08, "model:vocals": 0.08,
                       "model:stems": 0.01, "model:beats": 0.01, "model:lyrics": 0.40, "model:beats1": 0.01,
                       "model:beats2": 0.01, "model:piano_hft": 0.01, "model:stems_sw": 0.08, "verify": 0.02}
            done = sum(weights.get(s, 0) for s in job.done_stages)
            cur = weights.get(job.stage, 0) * job.stage_progress
            total = sum(weights.values())
            return min(0.999, (done + cur) / total)
        if job.kind == "models":
            from . import engine

            weights = {f"model:{m['id']}": float(m["approx"]) for m in engine.pack_models(job.pack or "max")}
            total = sum(weights.values()) or 1.0
            done = sum(weights.get(s, 0) for s in job.done_stages)
            cur = weights.get(job.stage, 0) * job.stage_progress
            return min(0.999, (done + cur) / total)
        if job.mode == "lyrics":
            weights = {"lyrics": 0.85, "engrave": 0.15}
        elif job.mode == "engrave":
            weights = {"engrave": 1.0}
        else:
            weights = job.info.get("stage_weights") or STAGE_WEIGHTS
        done = sum(weights.get(s, 0) for s in job.done_stages)
        cur = weights.get(job.stage, 0) * job.stage_progress
        # stages that were skipped (e.g. no vocals) count as done once we pass them
        order = list(weights)
        if job.stage in order:
            idx = order.index(job.stage)
            done = sum(weights[s] for s in order[:idx])
        return min(0.999, done + cur)
