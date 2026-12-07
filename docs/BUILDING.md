# Building Keyscribe

The Windows installer is cross-built on Linux. WSL2 on Windows works too. The build never runs Windows code; it only assembles files:

1. Unpacks an official standalone Windows build of CPython 3.12.
2. Installs the Windows wheels of every dependency into it, using `pip install --platform win_amd64`.
3. Adds the Visual C++ runtime.
4. Compiles the small C launcher with mingw-w64.
5. Packs everything with NSIS.

## Requirements

| Tool | Tested with | Ubuntu / Debian package |
|---|---|---|
| Python 3.12 with pip | 3.12 | `python3.12`, `python3.12-venv` |
| NSIS | 3.09 | `nsis` |
| mingw-w64 (gcc and windres) | GCC 13 | `gcc-mingw-w64-x86-64`, `binutils-mingw-w64-x86-64` |

```bash
sudo apt install python3.12 python3.12-venv nsis gcc-mingw-w64-x86-64 binutils-mingw-w64-x86-64
```

## Build

```bash
git clone https://github.com/jasonpantoronto/Keyscribe.git
cd Keyscribe
python3.12 -m venv .venv
.venv/bin/python build/build.py
```

The installer is written to `build/out/Keyscribe-Setup-<version>.exe`. It is about 320 MB.

On the first build, `build.py` downloads its inputs into `build/cache/`. You can choose another folder with `KEYSCRIBE_BUILD_CACHE`. The inputs are:

- **The Windows Python runtime**, from [python-build-standalone](https://github.com/astral-sh/python-build-standalone): CPython 3.12.13, verified by SHA-256.
- **Wheels for three pure-Python packages** that are published only as source on PyPI: `openai-whisper`, `stable-ts` and `proxy_tools`. These are built locally with `pip wheel`.
- **Microsoft's Visual C++ runtime DLLs**, from the `msvc-runtime` wheel. They are bundled so users don't need to install a redistributable.

Every other dependency is pinned in [`build/requirements-bundle.txt`](../build/requirements-bundle.txt) and [`build/requirements-win.txt`](../build/requirements-win.txt), and installed as Windows wheels from PyPI. PyTorch is not bundled: the app downloads the right build (CUDA 12.8, CUDA 12.6 or CPU) on first launch.

### Options

| | |
|---|---|
| `--skip-installer` | Assemble `build/stage/Keyscribe/` but don't run NSIS. Useful for inspecting the install folder. |
| `--reuse-runtime` | Keep the runtime and packages already in `build/stage` and only refresh the app files, launcher and installer. This is much faster while working on the app. |
| `KEYSCRIBE_PIP_PYTHON` | The Python used to run pip. Defaults to the interpreter running `build.py`. |

## What's in the install folder

```
Keyscribe.exe           native launcher (build/launcher/launcher.c)
runtime\                Python 3.12 + all dependencies except PyTorch, pre-compiled to .pyc
app\keyscribe\          the application package
app\web\                the user interface
app\assets\piano\       piano samples for the Notes player
app\models\             bundled small models (hand separation)
licenses\               THIRD_PARTY_NOTICES.txt, LICENSE, Visual C++ runtime licence
engine\, models\        created on first launch (PyTorch and model downloads)
```

The installer:

- lets the user choose the install folder, and counts the roughly 11 GB engine download in the space it needs;
- creates a Start-menu shortcut, plus an optional desktop shortcut and an optional "Create sheet music with Keyscribe" entry when you right-click an audio file;
- registers an uninstaller. Uninstalling also removes the downloaded engine and models. It then asks before deleting the user's library of sheets in `%LOCALAPPDATA%\Keyscribe`.

## Running from source (Windows)

For working on the app without building an installer:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r build\requirements-bundle.txt -r build\requirements-win.txt
.venv\Scripts\pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
$env:KEYSCRIBE_DEV = "1"            # use the PyTorch installed in the venv
cd app
..\.venv\Scripts\python -m keyscribe
```

On first start, the setup screen downloads the models into `models\` at the repository root. You can point `KEYSCRIBE_MODELS` at another folder. `KEYSCRIBE_DATA` moves the library and settings.

## Artwork

The icon and the installer images in `build/art/` are rendered from `app/web/logo.svg` by `build/art/render_art.py`, which uses Playwright with Chromium. The rendered files are committed, so you only need this after changing the logo. `docs/images/logo.png` is a copy of `build/art/logo_128.png`.

## Piano samples

`app/assets/piano` is a reduced Salamander Grand Piano: 30 pitches × 4 velocities, trimmed and saved as Ogg Vorbis. To rebuild it, download the sfzinstruments FLAC edition and run:

```bash
python build/tools/make_piano_samples.py <folder with the FLAC samples> app/assets/piano
```
