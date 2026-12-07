"""UI harness for the accuracy settings: like harness.py, but the optional model packs are
small fake files served slowly from a local mirror, so download progress can be observed."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from devpaths import DEV, REPO, TMP  # noqa: E402,F401
import hashlib
import http.server
import json
import os
import socketserver
import sys
import threading
import time
from pathlib import Path

SRV = Path(f"{TMP}/ks_ui_mirror")
SRV.mkdir(parents=True, exist_ok=True)
extras = []
for mid, pack, size in (("beats1", "high", 3_000_000), ("beats2", "high", 3_000_000), ("vocals_mel", "max", 6_000_000),
                        ("piano_hft", "high", 2_000_000), ("piano_aria", "max", 5_000_000)):
    f = SRV / f"{mid}.bin"
    if not f.exists() or f.stat().st_size != size:
        f.write_bytes(os.urandom(size))
    extras.append({"id": mid, "pack": pack, "name": {"beats1": "Beat & meter · Beat This! (2nd model)",
                                                      "beats2": "Beat & meter · Beat This! (3rd model)",
                                                      "vocals_mel": "Vocal separation · Mel-Band RoFormer",
                                                      "piano_hft": "Piano · hFT-Transformer",
                                                      "piano_aria": "Piano · Aria-AMT"}[mid],
                   "file": f.name, "url": "unused", "approx": size * 100,
                   "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "size": size})


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        f = SRV / self.path.split("/")[-1]
        if not f.exists():
            self.send_error(404)
            return
        data = f.read_bytes()
        start = int(self.headers["Range"].split("=")[1].split("-")[0]) if self.headers.get("Range") else 0
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        for i in range(start, len(data), 100_000):
            self.wfile.write(data[i:i + 100_000])
            time.sleep(0.12)


class TS(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


srv = TS(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ["KEYSCRIBE_MODEL_MIRROR"] = f"http://127.0.0.1:{srv.server_address[1]}"
os.environ["KEYSCRIBE_EXTRA_MODELS_JSON"] = json.dumps(extras)
for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
    os.environ.pop(k, None)
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1"
os.environ.setdefault("KEYSCRIBE_MODELS", f"{TMP}/ks_ui_models_q")
for f in Path(os.environ["KEYSCRIBE_MODELS"]).glob("*.bin"):
    f.unlink()
sys.argv = [sys.argv[0], "ready"]
sys.path.insert(0, str(Path(__file__).parent))
import runpy  # noqa: E402

runpy.run_path(str(Path(__file__).parent / "harness.py"), run_name="__main__")
