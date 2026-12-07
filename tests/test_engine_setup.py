"""End-to-end test of the first-run engine installer against a local fake server."""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import hashlib, http.server, json, os, shutil, socketserver, subprocess, sys, tempfile, threading, time, zipfile
from pathlib import Path

APP = f"{REPO}/app"
sys.path.insert(0, APP)
ROOT = Path(tempfile.mkdtemp(prefix="ks-setup-"))
SERVE = ROOT / "srv"; (SERVE / "whl" / "cu128" / "torch").mkdir(parents=True); (SERVE / "whl" / "cu128" / "torchaudio").mkdir(parents=True)
(SERVE / "models").mkdir()
PLAT = "linux_x86_64"

def make_wheel(name, version, files):
    fn = f"{name}-{version}-cp312-cp312-{PLAT}.whl"
    path = SERVE / "whl" / "cu128" / fn
    dist = f"{name}-{version.split('+')[0]}.dist-info"
    with zipfile.ZipFile(path, "w") as z:
        for rel, content in files.items():
            z.writestr(rel, content)
        z.writestr(f"{dist}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        z.writestr(f"{dist}/WHEEL", f"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\nTag: cp312-cp312-{PLAT}\n")
        z.writestr(f"{dist}/RECORD", "")
    return fn, hashlib.sha256(path.read_bytes()).hexdigest()

torch_src = '__version__ = "2.8.0+cu128"\nclass cuda:\n    @staticmethod\n    def is_available():\n        return False\n    @staticmethod\n    def get_device_name(i):\n        return "none"\n' + "# padding\n" + "#" * 3_000_000
t_fn, t_sha = make_wheel("torch", "2.8.0+cu128", {"torch/__init__.py": torch_src})
t_old, t_old_sha = make_wheel("torch", "2.7.1+cu128", {"torch/__init__.py": "__version__='2.7.1'\n"})
a_fn, a_sha = make_wheel("torchaudio", "2.8.0+cu128", {"torchaudio/__init__.py": "__version__ = '2.8.0'\n"})
a_old, a_old_sha = make_wheel("torchaudio", "2.7.1+cu128", {"torchaudio/__init__.py": ""})
def index(entries):
    return "<html><body>" + "".join(f'<a href="/whl/cu128/{fn.replace("+", "%2B")}#sha256={sha}" data-requires-python="&gt;=3.9">{fn}</a><br/>' for fn, sha in entries) + "</body></html>"
(SERVE / "whl" / "cu128" / "torch" / "index.html").write_text(index([(t_old, t_old_sha), (t_fn, t_sha)]))
(SERVE / "whl" / "cu128" / "torchaudio" / "index.html").write_text(index([(a_old, a_old_sha), (a_fn, a_sha)]))
models = []
for mid, size in (("vocals", 3_500_000), ("stems", 1_500_000), ("beats", 1_200_000), ("lyrics", 4_000_000)):
    data = os.urandom(size)
    fn = f"{mid}.bin"
    (SERVE / "models" / fn).write_bytes(data)
    m = {"id": mid, "name": f"Test {mid}", "file": fn, "url": "unused", "approx": size}
    if mid in ("vocals", "lyrics"):
        m["sha256"] = hashlib.sha256(data).hexdigest()
    if mid == "vocals":
        m["size"] = size
    models.append(m)

FLAKY = {"count": 0}
class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(SERVE), **k)
    def log_message(self, *a):
        pass
    def do_GET(self):
        p = self.path.split("?")[0]
        f = SERVE / p.lstrip("/")
        if f.is_dir():
            f = f / "index.html"
        f = Path(str(f).replace("%2B", "+"))
        if not f.exists():
            self.send_error(404); return
        data = f.read_bytes()
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        # simulate a dropped connection on the first big transfer of the lyrics model
        if f.name == "lyrics.bin" and not rng and FLAKY["count"] == 0:
            FLAKY["count"] += 1
            self.wfile.write(body[: len(body) // 3])
            self.wfile.flush()
            self.connection.shutdown(2)
            return
        if os.environ.get("SLOW") and f.name == "lyrics.bin":
            for i in range(0, len(body), 65536):
                self.wfile.write(body[i:i+65536]); time.sleep(0.05)
            return
        self.wfile.write(body)

class TS(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
srv = TS(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"

install = ROOT / "install"; (install / "engine").mkdir(parents=True); (install / "models").mkdir()
env = dict(os.environ, KEYSCRIBE_HOME=str(install), KEYSCRIBE_DATA=str(ROOT / "data"), PYTHONPATH=APP,
           KEYSCRIBE_TORCH_INDEX=f"{base}/whl", KEYSCRIBE_MODEL_MIRROR=f"{base}/models",
           KEYSCRIBE_WHEEL_PLATFORM=PLAT, KEYSCRIBE_MODELS_JSON=json.dumps(models), KEYSCRIBE_EXTRA_MODELS_JSON="[]",
           NO_PROXY="127.0.0.1",
           no_proxy="127.0.0.1", HTTPS_PROXY="", HTTP_PROXY="", https_proxy="", http_proxy="")

def run_setup(extra_env=None, cancel_after=None):
    e = dict(env, **(extra_env or {}))
    p = subprocess.Popen([sys.executable, "-m", "keyscribe.worker", "setup", "--variant", "cu128"], env=e,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=APP)
    events = []
    t0 = time.time()
    for line in p.stdout:
        ev = json.loads(line)
        events.append(ev)
        if cancel_after and ev.get("type") == "stage" and ev.get("stage") == cancel_after:
            (install / "engine" / "cancel.flag").write_text("x")
    p.wait()
    (install / "engine" / "cancel.flag").unlink(missing_ok=True)
    return events, p.returncode, p.stderr.read()

ok = True
def expect(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)

# 1) cancel while downloading the lyrics model (slow transfer so the flag is noticed)
ev, rc, err = run_setup({"SLOW": "1"}, cancel_after="model:lyrics")
expect(any(e["type"] == "cancelled" for e in ev), f"cancel is reported (rc={rc})")
part = install / "models" / "lyrics.bin.part"
expect(not (install / "models" / "lyrics.bin").exists(), "cancelled model is not marked complete")
# 2) resume: complete install; the first lyrics transfer is cut by the server and must resume via Range
FLAKY["count"] = 0
ev, rc, err = run_setup()
done = [e for e in ev if e["type"] == "done"]
expect(rc == 0 and done, f"setup completes (rc={rc}) {err[-400:] if rc else ''}")
if done:
    res = done[0]["result"]
    expect(res.get("ready") is True, "engine reports ready")
    expect(res.get("check", {}).get("torch") == "2.8.0+cu128", f"torch imports from engine: {res.get('check')}")
info = json.loads((install / "engine" / "engine.json").read_text())
expect(info["variant"] == "cu128" and t_fn in info["torch"], "engine.json records the exact wheel")
for m in models:
    f = install / "models" / m["file"]
    expect(f.exists() and f.read_bytes() == (SERVE / "models" / m["file"]).read_bytes(), f"model {m['id']} intact")
expect(not (install / "engine" / "downloads").exists(), "temporary downloads removed")
# 3) a second run is a no-op
ev, rc, err = run_setup()
expect(rc == 0 and not any(e.get("stage", "").startswith("model:") for e in ev if e["type"] == "stage"), "re-running setup downloads nothing")
# 4) checksum mismatch is detected
bad = [dict(m) for m in models]; bad[3]["sha256"] = "0" * 64
(install / "models" / "lyrics.bin").unlink()
ev, rc, err = run_setup({"KEYSCRIBE_MODELS_JSON": json.dumps(bad)})
errs = [e for e in ev if e["type"] == "error"]
expect(rc == 1 and errs and "checksum" in errs[0]["message"].lower(), f"checksum mismatch reported: {errs[0]['message'] if errs else ev[-1:]}")
# 5) version fallback when the pinned version is missing
(SERVE / "whl" / "cu128" / "torch" / "index.html").write_text(index([(t_old, t_old_sha)]))
(SERVE / "whl" / "cu128" / "torchaudio" / "index.html").write_text(index([(a_old, a_old_sha)]))
from keyscribe import engine
tf = engine.parse_index((SERVE / "whl/cu128/torch/index.html").read_text(), f"{base}/whl/cu128/torch/")
af = engine.parse_index((SERVE / "whl/cu128/torchaudio/index.html").read_text(), f"{base}/whl/cu128/torchaudio/")
engine.PLATFORM = PLAT
t, a = engine.pick_wheels(tf, af, "cu128")
expect("2.7.1" in t["filename"] and "2.7.1" in a["filename"] and t["url"].endswith(t_old.replace("+", "%2B")), f"falls back to 2.7.1 ({t['url']})")
# real PyTorch index format
real = '<a href="/whl/cu128/torch-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl#sha256=abc">torch-2.8.0+cu128-cp312-cp312-win_amd64.whl</a>'
parsed = engine.parse_index(real, "https://download.pytorch.org/whl/cu128/torch/")
expect(parsed[0]["url"] == "https://download.pytorch.org/whl/cu128/torch-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl" and parsed[0]["sha256"] == "abc", "parses the real PyTorch index format")
# 6) optional accuracy packs: plain files + a zip archive member, checksums, plan resolution
extras = []
for mid, pack in (("beats1", "high"), ("beats2", "high"), ("piano_hft", "high"), ("stems_sw", "high"), ("vocals_mel", "max"), ("piano_aria", "max")):
    data = os.urandom(1_300_000)
    m = {"id": mid, "pack": pack, "name": f"Test {mid}", "file": f"{mid}.bin", "url": "unused", "approx": len(data)}
    if mid == "piano_hft":
        zpath = SERVE / "models" / f"{mid}.bin.zip"
        with zipfile.ZipFile(zpath, "w") as z:
            z.writestr("checkpoint/README.txt", "x")
            z.writestr("checkpoint/MAESTRO-V3/model.pkl", data)
        m["archive"] = {"member": "checkpoint/MAESTRO-V3/model.pkl", "sha256": hashlib.sha256(zpath.read_bytes()).hexdigest(),
                        "size": zpath.stat().st_size}
    else:
        (SERVE / "models" / m["file"]).write_bytes(data)
    m["sha256"] = hashlib.sha256(data).hexdigest(); m["size"] = len(data)
    extras.append(m)
xenv = {"KEYSCRIBE_EXTRA_MODELS_JSON": json.dumps(extras)}

def run_models(pack, extra_env=None):
    e = {**env, **xenv, **(extra_env or {})}
    p = subprocess.run([sys.executable, "-m", "keyscribe.worker", "models", "--pack", pack], env=e,
                       capture_output=True, text=True, cwd=APP)
    return [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")], p.returncode, p.stderr

ev, rc, err = run_models("high")
stages = [e["stage"] for e in ev if e["type"] == "stage"]
expect(rc == 0 and stages == ["model:beats1", "model:beats2", "model:piano_hft", "model:stems_sw"], f"High pack downloads only its 4 models ({stages}) {err[-300:] if rc else ''}")
res = [e for e in ev if e["type"] == "done"][0]["result"]
expect(res["packs"]["high"]["ready"] and not res["packs"]["max"]["ready"], "pack status after High download")
ev, rc, err = run_models("max")
stages = [e["stage"] for e in ev if e["type"] == "stage"]
expect(rc == 0 and stages == ["model:vocals_mel", "model:piano_aria"], f"Maximum pack downloads the rest ({stages}) {err[-300:] if rc else ''}")
hft_file = install / "models" / "piano_hft.bin"
expect(hft_file.exists() and hashlib.sha256(hft_file.read_bytes()).hexdigest() == extras[2]["sha256"], "archive member extracted and verified")
expect(not (install / "models" / "piano_hft.bin.zip").exists(), "downloaded archive removed")
check = subprocess.run([sys.executable, "-c", "from keyscribe import quality, engine; import json; "
                        "print(json.dumps([quality.plan('max'), quality.plan('high'), quality.plan('fast'), engine.status()['packs']]))"],
                       env=dict(env, **xenv), capture_output=True, text=True, cwd=APP)
pmax, phigh, pfast, packs = json.loads(check.stdout.strip().splitlines()[-1])
expect(pmax["vocal_models"] == ["bs", "mel"] and pmax["hft"] and pmax["aria"] and pmax["transkun_views"] == 5
       and len(pmax["beat_models"]) == 3 and not pmax["notes"], f"Maximum plan uses every model: {pmax}")
expect(phigh["vocal_models"] == ["bs"] and phigh["hft"] and phigh["sw"] and not phigh["aria"] and phigh["vocal_overlap"] == 2
       and len(phigh["beat_models"]) == 3 and not phigh["notes"], f"High plan {phigh}")
expect(pfast["transkun_views"] == 1 and pfast["beat_models"] == ["beats"] and pfast["vocal_overlap"] == 2, "Fast plan")
expect(packs["max"]["ready"] and packs["max"]["bytes"] == 0, "packs report ready")
(install / "models" / "piano_aria.bin").unlink()
check = subprocess.run([sys.executable, "-c", "from keyscribe import quality; import json; print(json.dumps(quality.plan('max')))"],
                       env=dict(env, **xenv), capture_output=True, text=True, cwd=APP)
pmax = json.loads(check.stdout.strip().splitlines()[-1])
expect(not pmax["aria"] and pmax["hft"] and any("Aria-AMT" in n for n in pmax["notes"]), f"missing model degrades with a note: {pmax['notes']}")
bad_x = [dict(m) for m in extras]; bad_x[2] = dict(bad_x[2], sha256="0" * 64)   # piano_hft (archive member)
hft_file.unlink()
ev, rc, err = run_models("high", {"KEYSCRIBE_EXTRA_MODELS_JSON": json.dumps(bad_x)})
errs = [e for e in ev if e["type"] == "error"]
expect(rc == 1 and errs and "corrupted" in errs[0]["message"].lower() and not hft_file.exists(), f"bad archive member rejected: {errs[0]['message'] if errs else ''}")
# 7) first-run setup on a GPU also fetches the small High-accuracy models
for mid in ("beats1", "beats2"):
    (install / "models" / f"{mid}.bin").unlink(missing_ok=True)
ev, rc, err = run_setup(xenv)
stages = [e["stage"] for e in ev if e["type"] == "stage"]
expect(rc == 0 and "model:beats1" in stages and "model:beats2" in stages and "model:piano_hft" in stages
       and "model:vocals_mel" not in stages,
       f"setup adds the High models on GPU ({stages})")
srv.shutdown()
print("ALL PASS" if ok else "SOME FAILED")
shutil.rmtree(ROOT, ignore_errors=True)
sys.exit(0 if ok else 1)
