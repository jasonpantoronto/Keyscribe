"""The AI engine: PyTorch + model weights, downloaded once on first launch."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import paths
from .download import DownloadError, download, fetch_text

log = logging.getLogger("keyscribe.engine")

TORCH_VERSION = "2.8.0"
TORCH_RANGE = ((2, 7), (2, 10))   # acceptable fallback versions [min, max)
PY_TAG = "cp312"
PLATFORM = os.environ.get("KEYSCRIBE_WHEEL_PLATFORM", "win_amd64")   # overridable for automated tests
TORCH_INDEX = os.environ.get("KEYSCRIBE_TORCH_INDEX", "https://download.pytorch.org/whl")
MODEL_MIRROR = os.environ.get("KEYSCRIBE_MODEL_MIRROR")  # tests only: serve all model files from one URL
ENGINE_SCHEMA = 1

MODELS = [
    {
        "id": "vocals",
        "name": "Vocal separation · BS-RoFormer",
        "file": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "url": "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
               "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "sha256": "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa",
        "size": 639331213,
        "approx": 639_331_213,
    },
    {
        "id": "stems",
        "name": "Piano isolation · HT-Demucs 6-stem",
        "file": "5c90dfd2-34c22ccb.th",
        "url": "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th",
        "sha256_prefix": "34c22ccb",
        "approx": 55_000_000,
    },
    {
        "id": "beats",
        "name": "Beat & meter · Beat This!",
        "file": "beat_this-final0.ckpt",
        "url": "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt",
        "approx": 85_000_000,
    },
    {
        "id": "lyrics",
        "name": "Lyrics · Whisper large-v2",
        "file": "whisper-large-v2.pt",
        "url": "https://openaipublic.azureedge.net/main/whisper/models/"
               "81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt",
        "sha256": "81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524",
        "approx": 3_086_999_982,
    },
]


# Optional models for the High and Maximum accuracy settings, downloaded when first needed
# (on a GPU the small High set is fetched during the first-run setup).
# "pack": the lowest accuracy setting that uses the model (Maximum also uses the High models).
EXTRA_MODELS = [
    {
        "id": "beats1",
        "pack": "high",
        "name": "Beat & meter · Beat This! (2nd model)",
        "file": "beat_this-final1.ckpt",
        "url": "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final1.ckpt",
        "approx": 85_000_000,
    },
    {
        "id": "beats2",
        "pack": "high",
        "name": "Beat & meter · Beat This! (3rd model)",
        "file": "beat_this-final2.ckpt",
        "url": "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final2.ckpt",
        "approx": 85_000_000,
    },
    {
        "id": "stems_sw",
        "pack": "high",
        "name": "Piano isolation · BS-RoFormer SW",
        "file": "BS-Rofo-SW-Fixed.ckpt",
        "url": "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt",
        "mirrors": ["https://huggingface.co/ChanTrail/BS-RoFormer/resolve/main/BS-Rofo-SW-Fixed.ckpt"],
        "sha256": "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e",
        "size": 699412152,
        "approx": 699_412_152,
    },
    {
        "id": "vocals_mel",
        "pack": "max",
        "name": "Vocal separation · Mel-Band RoFormer",
        "file": "vocals_mel_band_roformer.ckpt",
        "url": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/"
               "vocals_mel_band_roformer.ckpt",
        "sha256": "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e",
        "size": 913106900,
        "approx": 913_106_900,
    },
    {
        "id": "piano_hft",
        "pack": "high",
        "name": "Piano · hFT-Transformer",
        "file": "hft-transformer-maestro-v3.pkl",
        "url": "https://github.com/sony/hFT-Transformer/releases/download/ismir2023/checkpoint.zip",
        "archive": {"sha256": "bb3c88758e4802e6b3881ccb6dc7927417fb43f76980df3739ab2bbc418d70c5",
                    "size": 20540269, "member": "checkpoint/MAESTRO-V3/model_016_003.pkl"},
        "sha256": "f3a90cf0b82895f9923f3e766bff7e0a4759bc477370f015496ded2ad63e127f",
        "size": 22136000,
        "approx": 20_540_269,
    },
    {
        "id": "piano_aria",
        "pack": "max",
        "name": "Piano · Aria-AMT",
        "file": "aria-amt-piano-medium-double-1.0.safetensors",
        "url": "https://huggingface.co/datasets/loubb/aria-midi/resolve/main/piano-medium-double-1.0.safetensors",
        "sha256": "089d3129dbe93246aeda55efe668c8a48af08afaf9dd15c64cef0a07c0fb30a4",
        "size": 446577344,
        "approx": 446_577_344,
    },
]
PACKS = ("high", "max")


if os.environ.get("KEYSCRIBE_MODELS_JSON"):  # automated tests replace the model list
    MODELS = json.loads(os.environ["KEYSCRIBE_MODELS_JSON"])
if os.environ.get("KEYSCRIBE_EXTRA_MODELS_JSON"):
    EXTRA_MODELS = json.loads(os.environ["KEYSCRIBE_EXTRA_MODELS_JSON"])


def _all_models() -> list[dict]:
    return MODELS + EXTRA_MODELS


def model_path(model_id: str) -> Path:
    for m in _all_models():
        if m["id"] == model_id:
            return paths.models_dir() / m["file"]
    raise KeyError(model_id)


def model_ready(model_id: str) -> bool:
    for m in _all_models():
        if m["id"] == model_id:
            return model_present(m)
    return False


def pack_models(pack: str) -> list[dict]:
    """Models used by an accuracy setting beyond the standard ones (Maximum includes High's)."""
    want = {"high": ("high",), "max": ("high", "max")}.get(pack, ())
    return [m for m in EXTRA_MODELS if m.get("pack") in want]


def pack_status(pack: str) -> dict:
    models = pack_models(pack)
    missing = [m for m in models if not model_present(m)]
    return {"ready": not missing, "missing": [m["name"] for m in missing],
            "bytes": int(sum(m["approx"] for m in missing)), "total_bytes": int(sum(m["approx"] for m in models))}


def model_present(m: dict) -> bool:
    p = paths.models_dir() / m["file"]
    if not p.is_file():
        return False
    if m.get("size") and p.stat().st_size != m["size"]:
        return False
    return p.stat().st_size > 1_000_000


# ---------------------------------------------------------------------------------------
# GPU detection


def _no_window():
    return 0x08000000 if os.name == "nt" else 0


def detect_gpu() -> dict:
    """Query the NVIDIA driver without needing PyTorch."""
    info = {"nvidia": False, "name": None, "vram_gb": 0.0, "driver": None, "compute_cap": None}
    exe = shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.is_file() else None
    if not exe:
        return info
    for fields in ("name,memory.total,driver_version,compute_cap", "name,memory.total,driver_version"):
        try:
            res = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20, creationflags=_no_window())
        except Exception:
            return info
        if res.returncode == 0 and res.stdout.strip():
            first = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            info["nvidia"] = True
            info["name"] = parts[0]
            try:
                info["vram_gb"] = round(float(parts[1]) / 1024.0, 1)
            except Exception:
                pass
            info["driver"] = parts[2] if len(parts) > 2 else None
            if len(parts) > 3:
                try:
                    info["compute_cap"] = float(parts[3])
                except Exception:
                    pass
            break
    return info


def choose_variant(gpu: dict) -> tuple[str, str]:
    """Return (variant, note). variant: cu128 | cu126 | cpu."""
    if not gpu.get("nvidia"):
        return "cpu", "No NVIDIA GPU found — Keyscribe will run on the CPU (slower)."
    drv = gpu.get("driver") or "0"
    try:
        major = int(drv.split(".")[0])
    except ValueError:
        major = 0
    if major and major < 528:
        return "cpu", (f"Your NVIDIA driver ({drv}) is too old for GPU acceleration. "
                       "Update it from nvidia.com, then reinstall the engine in Settings.")
    cc = gpu.get("compute_cap")
    if cc is not None and cc < 7.0:
        return "cu126", f"{gpu['name']} detected — using the CUDA 12.6 build for older GPUs."
    return "cu128", f"{gpu['name']} ({gpu.get('vram_gb', 0):g} GB) detected — GPU acceleration enabled."


# ---------------------------------------------------------------------------------------
# wheel resolution


_HREF = re.compile(r'href="([^"]+)"[^>]*>([^<]+)</a>', re.I)


def parse_index(html: str, index_url: str) -> list[dict]:
    """Parse a PEP 503 'simple' index page into wheel entries."""
    import html as _html
    import urllib.parse

    out = []
    for href, text in _HREF.findall(html):
        name = _html.unescape(text.strip())
        if not name.endswith(".whl"):
            continue
        url, _, frag = _html.unescape(href).partition("#")
        sha = frag.split("=", 1)[1] if frag.startswith("sha256=") else None
        out.append({"filename": name, "url": urllib.parse.urljoin(index_url, url), "sha256": sha})
    return out


def _version_of(filename: str) -> tuple:
    m = re.match(r"^[a-z_]+-(\d+)\.(\d+)\.(\d+)", filename)
    return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)


def pick_wheels(torch_files: list[dict], audio_files: list[dict], variant: str) -> tuple[dict, dict]:
    def ok(f):
        n = f["filename"]
        return f"-{PY_TAG}-{PY_TAG}-{PLATFORM}.whl" in n and f"+{variant}" in n

    tf = [f for f in torch_files if ok(f)]
    af = [f for f in audio_files if ok(f)]
    if not tf or not af:
        raise DownloadError("No compatible PyTorch build was found for this PC.")
    want = tuple(int(x) for x in TORCH_VERSION.split("."))
    by_ver_t = {_version_of(f["filename"]): f for f in tf}
    by_ver_a = {_version_of(f["filename"]): f for f in af}
    if want in by_ver_t and want in by_ver_a:
        return by_ver_t[want], by_ver_a[want]
    lo, hi = TORCH_RANGE
    common = sorted(v for v in by_ver_t if v in by_ver_a and lo <= v[:2] < hi)
    if not common:
        raise DownloadError("No compatible PyTorch build was found for this PC.")
    v = common[-1]
    return by_ver_t[v], by_ver_a[v]


# ---------------------------------------------------------------------------------------
# status


def engine_marker() -> Path:
    return paths.engine_dir() / "engine.json"


def engine_info() -> dict:
    try:
        return json.loads(engine_marker().read_text(encoding="utf-8"))
    except Exception:
        return {}


def torch_ready() -> bool:
    info = engine_info()
    if info.get("schema") == ENGINE_SCHEMA and (paths.engine_site() / "torch").is_dir():
        return True
    # development installs: torch already importable from the interpreter
    if os.environ.get("KEYSCRIBE_DEV") == "1":
        try:
            import importlib.util

            return importlib.util.find_spec("torch") is not None
        except Exception:
            return False
    return False


def status() -> dict:
    models = [{"id": m["id"], "name": m["name"], "present": model_present(m), "approx": m["approx"]}
              for m in MODELS]
    return {
        "torch": torch_ready(),
        "variant": engine_info().get("variant"),
        "models": models,
        "ready": torch_ready() and all(x["present"] for x in models),
        "packs": {p: pack_status(p) for p in PACKS},
    }


# ---------------------------------------------------------------------------------------
# installation (runs inside the worker process)


def repair_check(reporter) -> None:
    """Remove damaged pieces so install() downloads them again."""
    from .download import file_sha256

    reporter.stage("repair", "Checking the AI engine")
    every = _all_models()
    total = len(every) + 1
    for i, m in enumerate(every):
        p = paths.models_dir() / m["file"]
        if p.is_file() and (m.get("sha256") or m.get("sha256_prefix")):
            digest = file_sha256(p, check=reporter.check)
            if (m.get("sha256") and digest != m["sha256"]) or \
                    (m.get("sha256_prefix") and not digest.startswith(m["sha256_prefix"])):
                log.warning("Model %s is damaged; it will be downloaded again", m["id"])
                p.unlink(missing_ok=True)
        reporter.progress((i + 1) / total)
    if torch_ready():
        try:
            from .worker import _verify_subprocess

            _verify_subprocess()
        except Exception as exc:
            log.warning("PyTorch check failed (%s); it will be reinstalled", exc)
            engine_marker().unlink(missing_ok=True)
    reporter.progress(1.0)


def install(reporter, force_variant: str | None = None) -> dict:
    gpu = detect_gpu()
    variant, note = choose_variant(gpu)
    if force_variant:
        variant = force_variant
    reporter.info("gpu", {"gpu": gpu, "variant": variant, "note": note})
    models_dir = paths.models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.engine_dir() / "downloads"
    tmp.mkdir(parents=True, exist_ok=True)

    # -- PyTorch ----------------------------------------------------------------------
    if not torch_ready() or (force_variant and engine_info().get("variant") != force_variant):
        reporter.stage("torch", "Downloading PyTorch")
        base = f"{TORCH_INDEX.rstrip('/')}/{variant}"
        tfiles = parse_index(fetch_text(f"{base}/torch/"), f"{base}/torch/")
        afiles = parse_index(fetch_text(f"{base}/torchaudio/"), f"{base}/torchaudio/")
        t_whl, a_whl = pick_wheels(tfiles, afiles, variant)
        files = []
        sizes = {}

        def prog_for(name, offset_frac, span):
            def cb(done, total):
                sizes[name] = (done, total)
                reporter.progress(offset_frac + span * (done / total if total else 0))
            return cb

        for i, (w, frac, span) in enumerate(((t_whl, 0.0, 0.97), (a_whl, 0.97, 0.03))):
            dest = tmp / w["filename"]
            if not dest.exists():
                download(w["url"], dest, sha256=w.get("sha256"), progress=prog_for(w["filename"], frac, span),
                         check=reporter.check)
            files.append(dest)
        reporter.stage("torch_install", "Installing PyTorch")
        reporter.progress(0.05, force=True)
        target_new = paths.engine_dir() / "site-packages.new"
        if target_new.exists():
            shutil.rmtree(target_new, ignore_errors=True)
        cmd = [str(paths.runtime_python()), "-m", "pip", "install", "--no-deps", "--no-index",
               "--disable-pip-version-check", "--no-warn-script-location", "--no-compile",
               "--target", str(target_new)] + [str(f) for f in files]
        res = subprocess.run(cmd, capture_output=True, text=True, creationflags=_no_window())
        if res.returncode != 0:
            log.error("pip failed: %s", res.stderr[-2000:])
            raise DownloadError("Installing PyTorch failed. Make sure you have about 10 GB of free disk space.")
        final = paths.engine_site()
        if final.exists():
            shutil.rmtree(final, ignore_errors=True)
        os.replace(target_new, final)
        engine_marker().write_text(json.dumps({
            "schema": ENGINE_SCHEMA, "variant": variant, "torch": t_whl["filename"], "gpu": gpu,
        }, indent=1), encoding="utf-8")
        for f in files:
            f.unlink(missing_ok=True)
        reporter.progress(1.0, force=True)

    # -- models ----------------------------------------------------------------------
    for m in MODELS:
        if model_present(m):
            continue
        reporter.stage(f"model:{m['id']}", f"Downloading {m['name']}")
        fetch_model(m, reporter)
    shutil.rmtree(tmp, ignore_errors=True)
    return status()


def fetch_model(m: dict, reporter) -> Path:
    """Download (and, for archives, unpack) one model file into the models folder."""
    import zipfile

    models_dir = paths.models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / m["file"]

    def cb(done, total, _m=m):
        reporter.progress(done / (total or _m["approx"]))

    arc = m.get("archive")
    src_name = (m["file"] + ".zip") if arc else m["file"]
    url = f"{MODEL_MIRROR.rstrip('/')}/{src_name}" if MODEL_MIRROR else m["url"]
    if not arc:
        urls = [url] + ([] if MODEL_MIRROR else list(m.get("mirrors", [])))
        for i, u in enumerate(urls):
            try:
                return download(u, dest, sha256=m.get("sha256"), sha256_prefix=m.get("sha256_prefix"),
                                size=m.get("size"), progress=cb, check=reporter.check)
            except DownloadError as exc:
                if i == len(urls) - 1:
                    raise
                log.warning("%s: %s; trying another source", m["name"], exc)
    zpath = models_dir / src_name
    download(url, zpath, sha256=arc.get("sha256"), size=arc.get("size"), progress=cb, check=reporter.check)
    part = dest.with_name(dest.name + ".part")
    try:
        with zipfile.ZipFile(zpath) as z, z.open(arc["member"]) as fin, open(part, "wb") as fout:
            shutil.copyfileobj(fin, fout, 1 << 20)
    except (KeyError, zipfile.BadZipFile) as exc:
        part.unlink(missing_ok=True)
        zpath.unlink(missing_ok=True)
        raise DownloadError(f"{m['name']}: the downloaded archive is not the expected one.") from exc
    finally:
        zpath.unlink(missing_ok=True)
    from .download import file_sha256

    if (m.get("size") and part.stat().st_size != m["size"]) or \
            (m.get("sha256") and file_sha256(part, check=reporter.check) != m["sha256"]):
        part.unlink(missing_ok=True)
        raise DownloadError(f"{m['name']} was corrupted during download. Please retry.")
    os.replace(part, dest)
    return dest


def install_pack(reporter, pack: str) -> dict:
    """Download the extra models of an accuracy setting (runs in the worker)."""
    for m in pack_models(pack):
        if model_present(m):
            continue
        reporter.stage(f"model:{m['id']}", f"Downloading {m['name']}")
        fetch_model(m, reporter)
    return status()


def verify_install(reporter) -> dict:
    """Import torch from the engine and report CUDA availability (runs in the worker)."""
    paths.activate_engine()
    import torch

    cuda = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if cuda else None
    return {"torch": torch.__version__, "cuda": cuda, "device": name}
