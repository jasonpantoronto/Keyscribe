"""Backend API tests, including a real end-to-end transcription through the worker process."""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DATA = Path(tempfile.mkdtemp(prefix="ks-api-"))
os.environ.update(KEYSCRIBE_DATA=str(DATA), KEYSCRIBE_MODELS=f"{DEV}/models_test", KEYSCRIBE_DEV="1",
                  KEYSCRIBE_ENGINE=str(DATA / "engine"))
EXPORT = DATA / "exports"
sys.path.insert(0, f"{REPO}/app")
from keyscribe import settings  # noqa: E402
from keyscribe.server import App, Server  # noqa: E402

settings.save({"export_dir": str(EXPORT), "device": "cpu"})
app = App()
srv = Server(app).start()
BASE = f"http://127.0.0.1:{srv.port}"
OK = True


def expect(cond, msg):
    global OK
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    OK &= bool(cond)


def req(path, body=None, token=True, headers=None, raw=False):
    h = {"X-KS-Token": app.token} if token else {}
    h.update(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    r = urllib.request.Request(BASE + path, data=data, headers=h, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            content = resp.read()
            return resp.status, (content if raw else json.loads(content or b"null")), dict(resp.headers)
    except urllib.error.HTTPError as e:
        content = e.read()
        try:
            return e.code, json.loads(content), dict(e.headers)
        except ValueError:
            return e.code, content, dict(e.headers)


def wait_job(pid, timeout=1500):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        _, st, _ = req("/api/state")
        jobs = [j for j in st["jobs"] if j["project_id"] == pid]
        if jobs:
            j = jobs[-1]
            if j["stage"] != last:
                last = j["stage"]
                print(f"    … {j['stage_label']} ({j['progress'] * 100:.0f}%)", flush=True)
            if j["status"] in ("done", "error", "cancelled"):
                return j
        time.sleep(1.0)
    return None


# -- security --------------------------------------------------------------------------
code, _, _ = req("/api/state", token=False)
expect(code == 401, "API refuses requests without the token")
code, _, _ = req("/api/state", headers={"Host": "evil.example.com"})
expect(code == 403, "API refuses foreign Host headers (DNS rebinding)")
code, _, _ = req("/static/../keyscribe/server.py", raw=True)
expect(code == 404, "static files cannot escape the web folder")
code, _, _ = req("/media/../../etc/page-1.svg")
expect(code in (400, 404), "media paths are validated")
code, body, _ = req("/", token=False, raw=True)
expect(code == 200 and b"Keyscribe" in body, "UI page is served")

# -- opening files ----------------------------------------------------------------------
txt = DATA / "notes.txt"
txt.write_text("not audio")
code, res, _ = req("/api/open", {"paths": [str(DATA / "missing.mp3"), str(DATA), str(txt),
                                           f"{DEV}/testdata/clips/ballad_12s.mp3"]})
expect(code == 200 and len(res["created"]) == 1 and len(res["errors"]) == 3, f"open: 1 created, 3 errors {res['errors']}")
pid = res["created"][0]

# -- full pipeline ----------------------------------------------------------------------
t0 = time.time()
job = wait_job(pid)
expect(job and job["status"] == "done", f"full transcription finished in {time.time() - t0:.0f}s ({job and job['message']})")
code, proj, _ = req(f"/api/project/{pid}")
a = proj.get("analysis", {})
print("    analysis:", {k: a.get(k) for k in ("key", "bpm", "time_signature", "measures", "notes", "has_vocals", "piano_source")})
expect(proj["status"] == "ready" and proj["pages"] >= 1, "project is ready with pages")
expect(a.get("key") == "G major", f"key detected as G major ({a.get('key')})")
expect(a.get("time_signature") == "4/4", f"4/4 detected ({a.get('time_signature')})")
expect(a.get("bpm") and abs(a["bpm"] - 76) <= 3, f"tempo ≈ 76 ({a.get('bpm')})")
expect(a.get("has_vocals") is False, "no vocals detected in a piano piece")
expect(len(proj["timing"]["measure_times"]) == a["measures"], "measure timing matches the measure count")

code, svg, hdr = req(f"/media/{pid}/page-1.svg?t={app.token}", token=False, raw=True)
expect(code == 200 and svg.startswith(b"<svg") and b"Leipzig" in svg, "page SVG served with embedded music font")
code, chunk, hdr = req(f"/media/{pid}/audio/mix.flac", headers={"Range": "bytes=100-199"}, raw=True)
expect(code == 206 and len(chunk) == 100 and hdr.get("Content-Range", "").startswith("bytes 100-199/"), "audio supports range requests")
code, _, _ = req(f"/media/{pid}/audio/secret.flac")
expect(code == 404, "only known audio stems are served")

# -- adjustments -------------------------------------------------------------------------
v0 = proj["version"]
changes = [
    {"overrides": {"title": "Evening Ballad", "composer": "Test Pianist"}},
    {"overrides": {"transpose": 2}},
    {"overrides": {"key": "A major"}},
    {"overrides": {"time_signature": "3/4"}},
    {"overrides": {"time_signature": None, "tempo_scale": 2}},
    {"overrides": {"tempo_scale": None, "bar_offset": 1}},
    {"overrides": {"bar_offset": None, "bpm": 80}},
    {"options": {"detail": "simple", "chords": False, "pedal": False, "dynamics": False}},
    {"options": {"paper": "a4", "layout": "piano"}},
    {"options": {"detail": "full", "chords": True, "pedal": True, "dynamics": True, "paper": "letter"},
     "overrides": {"transpose": None, "key": None, "bpm": None}},
]
for ch in changes:
    code, res, _ = req(f"/api/project/{pid}/settings", ch)
    expect(code == 200 and "summary" in res, f"settings {json.dumps(ch)[:70]} → re-engraved ({res.get('summary', res)})"[:160])
code, proj2, _ = req(f"/api/project/{pid}")
expect(proj2["version"] == v0 + len(changes), "every change produced a new sheet version")
expect(proj2["overrides"].get("title") == "Evening Ballad", "title override persisted")
code, svg2, _ = req(f"/media/{pid}/page-1.svg?t={app.token}", token=False, raw=True)
expect(b"Evening Ballad" in svg2 and b"Test Pianist" in svg2, "new title and composer appear on the sheet")
code, res, _ = req(f"/api/project/{pid}/settings", {"overrides": {"transpose": 5}})
code, res, _ = req(f"/api/project/{pid}/settings", {"overrides": {"evil": "x"}, "options": {"bogus": 1}})
expect(code == 200, "unknown settings are ignored")

# -- lyrics on a piano piece --------------------------------------------------------------
code, res, _ = req(f"/api/project/{pid}/lyrics", {"text": "hello"})
expect(code == 400 and "No singing" in res.get("error", ""), "lyrics refused when no singing was found")

# -- exports ------------------------------------------------------------------------------
import mido  # noqa: E402
import music21  # noqa: E402
import pymupdf  # noqa: E402

for kind in ("pdf", "musicxml", "midi", "midi_perf", "stems"):
    code, res, _ = req(f"/api/project/{pid}/export", {"kind": kind})
    p = Path(res.get("path", "")) if code == 200 else None
    good = code == 200 and p and p.exists()
    if good and kind == "pdf":
        d = pymupdf.open(str(p))
        good = len(d) >= 1 and d.metadata.get("title") == "Evening Ballad"
        d.close()
    elif good and kind == "musicxml":
        good = len(music21.converter.parse(str(p)).parts) >= 1
    elif good and kind in ("midi", "midi_perf"):
        good = sum(1 for t in mido.MidiFile(str(p)).tracks for m in t if m.type == "note_on") > 10
    elif good and kind == "stems":
        good = len(list(p.glob("*.wav"))) == 3
    expect(good, f"export {kind} → {res.get('name') if code == 200 else res}")
code, res, _ = req(f"/api/project/{pid}/export", {"kind": "exe"})
expect(code == 400, "unknown export type rejected")
custom = DATA / "custom name.pdf"
code, res, _ = req(f"/api/project/{pid}/export", {"kind": "pdf", "dest": str(custom)})
expect(code == 200 and custom.exists(), "save-as destination honoured")

# -- cancel a re-analysis keeps the existing sheet ------------------------------------------
code, res, _ = req(f"/api/project/{pid}/retry", {})
time.sleep(6)
req(f"/api/project/{pid}/cancel", {})
job = wait_job(pid, 60)
code, proj3, _ = req(f"/api/project/{pid}")
expect(job and job["status"] == "cancelled", f"re-analysis cancelled ({job and job['status']})")
expect(proj3["status"] == "ready" and proj3["pages"] >= 1, "cancelling keeps the previous sheet")

# -- settings & delete -----------------------------------------------------------------------
code, res, _ = req("/api/settings", {"theme": "light", "not_a_setting": 1})
expect(code == 200 and res["settings"]["theme"] == "light" and "not_a_setting" not in res["settings"], "settings saved")
code, res, _ = req(f"/api/project/{pid}/delete", {})
code2, _, _ = req(f"/api/project/{pid}")
expect(code == 200 and code2 == 404, "project deleted")
code, res, _ = req("/api/project/..%2F..%2Fetc/delete", {})
expect(code in (400, 404), "invalid project ids rejected")

srv.stop()
shutil.rmtree(DATA, ignore_errors=True)
print("ALL PASS" if OK else "SOME FAILED")
sys.exit(0 if OK else 1)
