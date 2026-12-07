"""Device selection and memory hygiene for the AI models."""
from __future__ import annotations

import gc
import logging
import os

log = logging.getLogger("keyscribe.ml")

_DEVICE = None


class ModelLoadError(Exception):
    """A model file is missing, incomplete or damaged."""


def get_device(preference: str = "auto"):
    """Return the torch device to use. preference: auto | gpu | cpu."""
    import torch

    global _DEVICE
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        if _DEVICE is None:
            try:
                name = torch.cuda.get_device_name(0)
                mem = torch.cuda.get_device_properties(0).total_memory / 2**30
                log.info("Using GPU: %s (%.1f GB)", name, mem)
            except Exception:  # pragma: no cover - informational only
                pass
            _DEVICE = torch.device("cuda")
            # Allow TF32 for big speedups on Ampere+ with no audible difference.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
        return _DEVICE
    if preference == "gpu":
        log.warning("GPU requested but CUDA is not available; falling back to CPU")
    return torch.device("cpu")


def gpu_memory_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    try:
        return torch.cuda.get_device_properties(0).total_memory / 2**30
    except Exception:
        return 0.0


def configure_cpu_threads():
    import torch

    try:
        n = os.cpu_count() or 4
        torch.set_num_threads(max(1, n - 1))
    except Exception:
        pass


def free_memory():
    """Release cached GPU memory between pipeline stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "out of memory" in text or "outofmemory" in text or "cublas_status_alloc_failed" in text
