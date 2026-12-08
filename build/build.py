"""Assemble the Windows installation folder and build the installer.

Runs on Linux (or WSL) with Python 3.12, the same minor version as the bundled runtime.
Needs makensis and the mingw-w64 toolchain; missing inputs are downloaded into build/cache.
    python build/build.py [--skip-installer] [--reuse-runtime]
See docs/BUILDING.md.
"""
from __future__ import annotations

import argparse
import compileall
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
APP = PROJECT / "app"
STAGE = ROOT / "stage" / "Keyscribe"
OUT = ROOT / "out"
# Downloaded build inputs (Windows Python runtime, wheels without a Windows build on PyPI,
# the Visual C++ runtime wheel) are cached here; fetch_inputs() fills it on the first build.
CACHE = Path(os.environ.get("KEYSCRIBE_BUILD_CACHE", ROOT / "cache"))
RUNTIME_URL = ("https://github.com/astral-sh/python-build-standalone/releases/download/20260718/"
               "cpython-3.12.13%2B20260718-x86_64-pc-windows-msvc-install_only.tar.gz")
RUNTIME_SHA256 = "56c9dd9681c4810cb8bfdec277ee2606d8ab17e678e5bc2bd138eb8098e330b6"
RUNTIME_TGZ = CACHE / "downloads" / "cpython-win.tar.gz"
LOCAL_WHEELS = CACHE / "wheels" / "local"
SDIST_ONLY = ["openai-whisper==20250625", "stable-ts==2.19.1", "proxy_tools==0.1.0"]
MSVC_RUNTIME = "msvc-runtime==14.51.36231"
PIP = os.environ.get("KEYSCRIBE_PIP_PYTHON", sys.executable)  # any Python 3.12 that has pip
VERSION = "1.4.0"

PRUNE_RUNTIME = [
    "Lib/test", "Lib/idlelib", "Lib/turtledemo", "Lib/tkinter", "Lib/lib2to3", "Lib/ensurepip/_bundled",
    "tcl", "include", "libs", "Scripts", "DLLs/_tkinter.pyd", "DLLs/tcl86t.dll", "DLLs/tk86t.dll",
    "Lib/turtle.py", "Lib/site-packages/setuptools", "Lib/site-packages/_distutils_hack",
]
PRUNE_SITE_DIRS = {"tests", "testing_data", "benchmarks"}
KEEP_TESTS = {"numpy/testing", "numpy/_core/tests"}  # numpy.testing is imported by scipy/librosa


def log(msg):
    print(f"[build] {msg}", flush=True)


def run(cmd, **kw):
    log(" ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def extract_runtime():
    dest = STAGE / "runtime"
    with tarfile.open(RUNTIME_TGZ) as tf:
        members = []
        for m in tf.getmembers():
            if not m.name.startswith("python/"):
                continue
            m.name = m.name[len("python/"):]
            if not m.name:
                continue
            members.append(m)
        tf.extractall(dest, members=members, filter="data")
    for rel in PRUNE_RUNTIME:
        p = dest / rel
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    for pdb in dest.rglob("*.pdb"):
        pdb.unlink()
    for pyc in dest.rglob("__pycache__"):
        shutil.rmtree(pyc, ignore_errors=True)


VC_WHEEL_DIR = CACHE / "wheels" / "msvc"


def fetch_inputs():
    """Download whatever build inputs are missing from the cache."""
    import hashlib
    import urllib.request

    if not RUNTIME_TGZ.exists():
        log("downloading the Windows Python runtime (python-build-standalone)")
        RUNTIME_TGZ.parent.mkdir(parents=True, exist_ok=True)
        tmp = RUNTIME_TGZ.with_suffix(".part")
        urllib.request.urlretrieve(RUNTIME_URL, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != RUNTIME_SHA256:
            tmp.unlink()
            raise SystemExit("the downloaded Python runtime does not match its checksum")
        tmp.replace(RUNTIME_TGZ)
    if len(list(LOCAL_WHEELS.glob("*.whl"))) < len(SDIST_ONLY):
        log("building pure-Python wheels for packages published as source only")
        LOCAL_WHEELS.mkdir(parents=True, exist_ok=True)
        run([PIP, "-m", "pip", "wheel", "--no-deps", "--quiet", "-w", LOCAL_WHEELS, *SDIST_ONLY])
    if not list(VC_WHEEL_DIR.glob("msvc_runtime-*-win_amd64.whl")):
        log("downloading the Visual C++ runtime wheel")
        VC_WHEEL_DIR.mkdir(parents=True, exist_ok=True)
        run([PIP, "-m", "pip", "download", "--no-deps", "--quiet", "--only-binary=:all:", "--platform", "win_amd64",
             "--python-version", "3.12", "-d", VC_WHEEL_DIR, MSVC_RUNTIME])
VC_DLLS = ["vcruntime140.dll", "vcruntime140_1.dll", "vcruntime140_threads.dll", "msvcp140.dll", "msvcp140_1.dll",
           "msvcp140_2.dll", "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "concrt140.dll", "vcomp140.dll"]


def add_vc_runtime():
    """Bundle Microsoft's (signed) Visual C++ runtime so no separate redistributable is needed."""
    import zipfile

    wheel = next(VC_WHEEL_DIR.glob("msvc_runtime-*-win_amd64.whl"))
    dest = STAGE / "runtime"
    with zipfile.ZipFile(wheel) as zf:
        names = {Path(n).name.lower(): n for n in zf.namelist() if n.lower().endswith(".dll")}
        for dll in VC_DLLS:
            src = names.get(dll)
            if not src:
                raise SystemExit(f"{dll} missing from {wheel.name}")
            (dest / dll).write_bytes(zf.read(src))
        lic = next(n for n in zf.namelist() if n.endswith("LICENSE"))
        (STAGE / "licenses").mkdir(exist_ok=True)
        (STAGE / "licenses" / "MSVC_RUNTIME_LICENSE.txt").write_bytes(zf.read(lic))


def install_packages():
    site = STAGE / "runtime" / "Lib" / "site-packages"
    common = [PIP, "-m", "pip", "install", "--no-deps", "--target", site, "--platform", "win_amd64",
              "--python-version", "3.12", "--implementation", "cp", "--abi", "cp312", "--only-binary=:all:",
              "--find-links", LOCAL_WHEELS, "--no-compile", "--upgrade", "--quiet", "--disable-pip-version-check"]
    run(common + ["-r", ROOT / "requirements-bundle.txt", "-r", ROOT / "requirements-win.txt"])
    # remove test suites and caches that are never used at runtime
    for d in sorted(site.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if d.is_dir() and d.name in PRUNE_SITE_DIRS:
            rel = d.relative_to(site).as_posix()
            if any(rel.startswith(k) for k in KEEP_TESTS):
                continue
            shutil.rmtree(d, ignore_errors=True)
    for d in site.rglob("__pycache__"):
        shutil.rmtree(d, ignore_errors=True)
    # transkun ships training/eval scripts we never import; keep the package intact otherwise
    return site


def copy_app():
    dest = STAGE / "app"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(APP / "keyscribe", dest / "keyscribe", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(APP / "web", dest / "web", ignore=shutil.ignore_patterns("*.map"))
    shutil.copytree(APP / "assets", dest / "assets")    # piano samples for "Notes" playback
    shutil.copytree(APP / "models", dest / "models")    # small bundled models (hand separation)


def compile_all():
    """Pre-compile bytecode (CPython 3.12 .pyc files are platform independent)."""
    from py_compile import PycInvalidationMode

    for target in (STAGE / "app", STAGE / "runtime" / "Lib"):
        ok = compileall.compile_dir(str(target), quiet=1, workers=os.cpu_count() or 2,
                                    invalidation_mode=PycInvalidationMode.UNCHECKED_HASH,
                                    ddir=None, force=True)
        if not ok:
            log(f"warning: some files in {target} did not compile (usually harmless syntax in tests)")


def launcher():
    lb = ROOT / "launcher"
    run(["x86_64-w64-mingw32-windres", lb / "launcher.rc", "-O", "coff", "-o", lb / "launcher.res"], cwd=lb)
    run(["x86_64-w64-mingw32-gcc", "-O2", "-municode", "-mwindows", "-s", "-o", lb / "Keyscribe.exe",
         lb / "launcher.c", lb / "launcher.res", "-lshell32", "-luser32"], cwd=lb)
    shutil.copy2(lb / "Keyscribe.exe", STAGE / "Keyscribe.exe")


def extras():
    shutil.copy2(ROOT / "art" / "keyscribe.ico", STAGE / "keyscribe.ico")
    lic = STAGE / "licenses"
    lic.mkdir(exist_ok=True)
    shutil.copy2(PROJECT / "THIRD_PARTY_NOTICES.txt", lic / "THIRD_PARTY_NOTICES.txt")
    shutil.copy2(PROJECT / "LICENSE", lic / "LICENSE-Keyscribe.txt")


def installer():
    OUT.mkdir(exist_ok=True)
    run(["makensis", "-V2", f"-DVERSION={VERSION}", f"-DSTAGE={STAGE}", f"-DART={ROOT / 'art'}",
         f"-DOUTFILE={OUT / f'Keyscribe-Setup-{VERSION}.exe'}", ROOT / "installer" / "keyscribe.nsi"])


def size_of(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-installer", action="store_true")
    ap.add_argument("--reuse-runtime", action="store_true")
    args = ap.parse_args()
    if not args.reuse_runtime and STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True, exist_ok=True)
    if not args.reuse_runtime:
        fetch_inputs()
        log("extracting Python runtime")
        extract_runtime()
        log("installing packages")
        install_packages()
        log("adding Visual C++ runtime")
        add_vc_runtime()
    log("copying app")
    copy_app()
    log("compiling bytecode")
    compile_all()
    log("building launcher")
    launcher()
    extras()
    log(f"stage size: {size_of(STAGE) / 1e6:.0f} MB")
    if not args.skip_installer:
        log("building installer")
        installer()
        for f in OUT.glob("*.exe"):
            log(f"{f.name}: {f.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
