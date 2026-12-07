"""Backend in 'engine not installed' state, with a local fake download server, for UI setup tests."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from devpaths import DEV, REPO, TMP  # noqa: E402,F401  (development data location)
import json, os, sys, threading, time, tempfile, hashlib, zipfile, http.server, socketserver
from pathlib import Path
ROOT = Path(tempfile.mkdtemp(prefix="ks-uisetup-"))
SERVE = ROOT / "srv"
for d in ("whl/cu128/torch", "whl/cu128/torchaudio", "whl/cpu/torch", "whl/cpu/torchaudio", "models"):
    (SERVE / d).mkdir(parents=True, exist_ok=True)
PLAT = "linux_x86_64"
def wheel(variant, name, version, src):
    fn = f"{name}-{version}+{variant}-cp312-cp312-{PLAT}.whl"
    p = SERVE / "whl" / variant / fn
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(f"{name}/__init__.py", src)
        di = f"{name}-{version}.dist-info"
        z.writestr(f"{di}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}+{variant}\n")
        z.writestr(f"{di}/WHEEL", f"Wheel-Version: 1.0\nGenerator: t\nRoot-Is-Purelib: false\nTag: cp312-cp312-{PLAT}\n")
        z.writestr(f"{di}/RECORD", "")
    return fn, hashlib.sha256(p.read_bytes()).hexdigest()
for variant in ("cu128", "cpu"):
    t = wheel(variant, "torch", "2.8.0", "__version__='2.8.0'\nclass cuda:\n  is_available=staticmethod(lambda: False)\n#" + "x" * 8_000_000)
    a = wheel(variant, "torchaudio", "2.8.0", "")
    for name, (fn, sha) in (("torch", t), ("torchaudio", a)):
        (SERVE / "whl" / variant / name / "index.html").write_text(f'<a href="/whl/{variant}/{fn.replace("+", "%2B")}#sha256={sha}">{fn}</a>')
models = []
for mid, size in (("vocals", 6_000_000), ("stems", 2_000_000), ("beats", 2_000_000), ("lyrics", 9_000_000)):
    (SERVE / "models" / f"{mid}.bin").write_bytes(os.urandom(size))
    models.append({"id": mid, "name": {"vocals": "Vocal separation · BS-RoFormer", "stems": "Piano isolation · HT-Demucs 6-stem",
                   "beats": "Beat & meter · Beat This!", "lyrics": "Lyrics · Whisper large-v2"}[mid], "file": f"{mid}.bin", "url": "x", "approx": size})
class H(http.server.SimpleHTTPRequestHandler):
    def __init__(s, *a, **k): super().__init__(*a, directory=str(SERVE), **k)
    def log_message(s, *a): pass
    def translate_path(s, path):
        return super().translate_path(path.replace("%2B", "+"))
    def copyfile(s, src, dst):
        while True:
            b = src.read(32768)
            if not b: break
            dst.write(b); time.sleep(0.01)  # slow enough to watch progress
class TS(socketserver.ThreadingMixIn, http.server.HTTPServer): daemon_threads = True
srv = TS(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"
install = ROOT / "install"; (install / "engine").mkdir(parents=True); (install / "models").mkdir()
os.environ.update(KEYSCRIBE_HOME=str(install), KEYSCRIBE_DATA=str(ROOT / "data"), KEYSCRIBE_TORCH_INDEX=f"{base}/whl",
                  KEYSCRIBE_MODEL_MIRROR=f"{base}/models", KEYSCRIBE_WHEEL_PLATFORM=PLAT, KEYSCRIBE_MODELS_JSON=json.dumps(models),
                  NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
    os.environ.pop(k, None)
sys.path.insert(0, f"{REPO}/app")
from keyscribe.server import App, Server
app = App(); s = Server(app, port=8766).start()
json.dump({"url": s.url}, open(f"{TMP}/ks_ui_setup.json", "w"))
print("READY", s.url, flush=True)
while True: time.sleep(1)
