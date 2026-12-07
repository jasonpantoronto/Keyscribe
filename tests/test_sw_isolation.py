"""Six-stem piano isolation (BS-RoFormer SW) plumbing, with placeholder weights.

1. A checkpoint in the published layout loads strictly and separates long audio into six
   stereo stems of the right length (multi-chunk overlap-add path).
2. The sanity check rejects nonsense stems (random weights) and a swapped piano stem, and
   accepts a plausible decomposition.
3. Model download falls back to the mirror when the first source is gone.
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import hashlib
import http.server
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, f'{REPO}/app')

import numpy as np
import torch

from keyscribe.audio_io import load_audio
from keyscribe.ml import separation as sep
from keyscribe.ml.bs_roformer import BSRoformer

ok = True


def expect(cond, msg):
    global ok
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    ok &= bool(cond)


tmp = Path(tempfile.mkdtemp(prefix='ks-sw-'))
ck = tmp / 'BS-Rofo-SW-Fixed.ckpt'
torch.manual_seed(0)
torch.save(BSRoformer(**sep.SW_CONFIG).state_dict(), ck)
s = sep.StemSeparator(ck, 'cpu')
audio = load_audio(f'{DEV}/testdata/bench/bleed/maple_leaf.wav')[:, :44100 * 16]
stems = s.separate(audio)
s.close()
expect(list(stems) == sep.SW_SOURCES and all(v.shape == audio.shape for v in stems.values()),
       f'six stereo stems of the input length: {[v.shape for v in stems.values()][:2]}')
good, why = sep.check_stems(audio, stems, None)
expect(not good, f'random weights are rejected: {why}')

# plausible vs swapped decomposition built from the benchmark's known parts
piano = load_audio(f'{DEV}/testdata/bench/clean/maple_leaf.wav')[:, :44100 * 16]
n = min(piano.shape[1], audio.shape[1])
piano, mix = piano[:, :n], audio[:, :n]
scale = float(np.dot(mix.ravel(), piano.ravel()) / np.dot(piano.ravel(), piano.ravel()))
piano = piano * scale
rest = mix - piano
zero = np.zeros_like(mix)
right = {'bass': zero, 'drums': zero, 'other': rest, 'vocals': zero, 'guitar': zero, 'piano': piano}
ref = {'drums': zero, 'bass': zero, 'other': rest * 0.8 + piano * 0.2, 'vocals': zero, 'guitar': zero,
       'piano': piano * 0.7 + rest * 0.3}
good, why = sep.check_stems(mix, right, ref)
expect(good, f'a plausible decomposition is accepted: {why}')
swapped = dict(right, piano=rest, other=piano)
good, why = sep.check_stems(mix, swapped, ref)
expect(not good, f'a wrong piano stem is rejected: {why}')

# download mirror fallback
data = os.urandom(2_000_000)
(tmp / 'srv').mkdir()
(tmp / 'srv' / 'good.bin').write_bytes(data)


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(tmp / 'srv'), **k)

    def log_message(self, *a):
        pass


srv = socketserver.TCPServer(('127.0.0.1', 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
port = srv.server_address[1]
code = f'''
import json, sys
from keyscribe import engine
class R:
    def stage(self, *a): pass
    def progress(self, *a): pass
    def check(self): pass
m = {{"id": "x", "name": "Test", "file": "x.bin", "url": "http://127.0.0.1:{port}/gone.bin",
      "mirrors": ["http://127.0.0.1:{port}/good.bin"], "sha256": "{hashlib.sha256(data).hexdigest()}",
      "size": {len(data)}, "approx": {len(data)}}}
p = engine.fetch_model(m, R())
print(p, p.stat().st_size)
'''
env = {k: v for k, v in os.environ.items() if not k.lower().endswith('_proxy')}
env.update(KEYSCRIBE_MODELS=str(tmp / 'models'), KEYSCRIBE_DATA=str(tmp / 'data'), NO_PROXY='127.0.0.1')
env.pop('KEYSCRIBE_MODEL_MIRROR', None)
r = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, cwd=f'{REPO}/app')
expect(r.returncode == 0 and str(len(data)) in r.stdout, f'falls back to the mirror: {r.stdout.strip()} {r.stderr[-300:]}')
srv.shutdown()
print('ALL PASS' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
