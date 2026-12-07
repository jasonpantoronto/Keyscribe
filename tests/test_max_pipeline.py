"""End-to-end run of the full pipeline at Maximum accuracy on a short clip (CPU).

Real weights: BS-RoFormer, Mel-Band RoFormer (Kim), hFT-Transformer, Transkun.
Placeholder weights: Aria-AMT (random, in the exact published file format), Beat This! (random),
HT-Demucs (random), Whisper (tiny, random). With random weights Aria-AMT must be caught by the
agreement guard and left out of the vote, with a warning.
"""
from devpaths import DEV, REPO, TMP  # noqa: E402,F401  (development data location)
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

MODELS = Path(f'{DEV}/models_max')
MODELS.mkdir(exist_ok=True)
links = {
    'model_bs_roformer_ep_317_sdr_12.9755.ckpt': f'{DEV}/models/model_bs_roformer_ep_317_sdr_12.9755.ckpt',
    '5c90dfd2-34c22ccb.th': f'{DEV}/models/5c90dfd2-34c22ccb.th',
    'beat_this-final0.ckpt': f'{TMP}/beat_this_random.ckpt',
    'beat_this-final1.ckpt': f'{TMP}/beat_this_random.ckpt',
    'beat_this-final2.ckpt': f'{TMP}/beat_this_random.ckpt',
    'whisper-large-v2.pt': f'{DEV}/models/whisper-tiny-random.pt',
    'vocals_mel_band_roformer.ckpt': f'{DEV}/models_extra/melband/vocals_mel_band_roformer.ckpt',
    'hft-transformer-maestro-v3.pkl': f'{DEV}/models_extra/checkpoint/MAESTRO-V3/model_016_003.pkl',
}
for name, target in links.items():
    if not (MODELS / name).exists():
        os.symlink(target, MODELS / name)
DATA = Path(tempfile.mkdtemp(prefix='ks-max-'))
os.environ.update(KEYSCRIBE_DATA=str(DATA), KEYSCRIBE_MODELS=str(MODELS), KEYSCRIBE_DEV='1',
                  KEYSCRIBE_ENGINE=str(DATA / 'engine'))
sys.path.insert(0, f'{REPO}/app')

import numpy as np  # noqa: E402

# the six-stem model is a random placeholder here: describe it without size/checksum
import keyscribe.engine as _eng  # noqa: E402

_extras = [dict(m) for m in _eng.EXTRA_MODELS]
for m in _extras:
    if m['id'] == 'stems_sw':
        m.pop('size', None)
        m.pop('sha256', None)
os.environ['KEYSCRIBE_EXTRA_MODELS_JSON'] = json.dumps(_extras)
import importlib  # noqa: E402

importlib.reload(_eng)
sw_file = MODELS / 'BS-Rofo-SW-Fixed.ckpt'
if not sw_file.exists():
    import torch

    from keyscribe.ml.bs_roformer import BSRoformer
    from keyscribe.ml.separation import SW_CONFIG

    torch.manual_seed(1)
    torch.save(BSRoformer(**SW_CONFIG).state_dict(), sw_file)

aria_file = MODELS / 'aria-amt-piano-medium-double-1.0.safetensors'
if not aria_file.exists():
    import torch
    from safetensors.torch import save_file

    from keyscribe.ml.aria_model import AmtEncoderDecoder, ModelConfig

    torch.manual_seed(0)
    m = AmtEncoderDecoder(ModelConfig())
    save_file({'_orig_mod.' + k: v.contiguous() for k, v in m.state_dict().items()}, str(aria_file),
              metadata={'format': 'pt'})

from keyscribe import engine, library, quality  # noqa: E402
from keyscribe.audio_io import load_audio, save_audio  # noqa: E402
from keyscribe.engrave import read_json  # noqa: E402
from keyscribe.progress import Reporter  # noqa: E402

ok = True


def expect(cond, msg):
    global ok
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    ok &= bool(cond)


st = engine.status()
expect(st['packs']['max']['ready'] and st['packs']['high']['ready'], f"all optional models present: {st['packs']}")

# 12 s of piano with speech on top
piano = load_audio(f'{DEV}/testdata/clips/ballad_12s.wav')
voice = load_audio(f'{DEV}/dl/voice/5703-47212-0000.ogg').mean(0)[:piano.shape[1]]
voice = np.pad(voice, (0, piano.shape[1] - len(voice)))
mix = piano + np.stack([voice, voice]) * 0.8 * np.sqrt(np.mean(piano ** 2)) / np.sqrt(np.mean(voice ** 2))
mix = (mix / np.abs(mix).max() * 0.9).astype(np.float32)
src = DATA / 'clip.wav'
save_audio(src, mix)
proj = library.new_project(str(src), {'quality': 'max', 'layout': 'vocal_piano'}, {'title': 'Max test', 'duration': 12})
pdir = library.project_dir(proj['id'])


class Rec(Reporter):
    def __init__(self):
        super().__init__()
        self.events = []

    def emit(self, ev):
        self.events.append(ev)


rep = Rec()
from keyscribe import pipeline  # noqa: E402

t0 = time.time()
summary = pipeline.run_full(pdir, rep, 'cpu')
print(f'pipeline took {time.time() - t0:.0f}s')
p = read_json(pdir / 'project.json', {})
a = p.get('analysis', {})
q = a.get('quality', {})
print('quality:', q)
warn = [e['message'] for e in rep.events if e['type'] == 'warning']
print('warnings:', warn)
info = {e['key']: e['value'] for e in rep.events if e['type'] == 'info'}
expect(info.get('stage_weights') == quality.STAGE_WEIGHTS['max'], 'stage weights for Maximum sent to the UI')
expect(q.get('preset') == 'max' and 'Mel-Band RoFormer' in q['models'][0], f"both vocal models used: {q.get('models')}")
expect(any('Beat This! ×3' in m for m in q['models']), 'three beat models averaged')
notes = read_json(pdir / 'data' / 'notes.json', {})
expect(notes.get('models', [])[:2] == ['transkun', 'hft'], f"Transkun + hFT voted: {notes.get('models')}")
expect('aria' not in notes.get('models', []) and any('Aria-AMT' in w for w in warn),
       'random-weight Aria-AMT is caught by the agreement guard')
stages = [e['stage'] for e in rep.events if e['type'] == 'stage']
expect(stages[:4] == ['prepare', 'vocals', 'piano', 'transcribe'] and stages[-1] == 'engrave', f'stages {stages}')
src_used = (a.get('piano_source') or {}).get('source')
if src_used == 'accompaniment':
    # a singer with a piano: the six-stem model is not needed (and not run)
    expect(not any('six-stem' in w for w in warn) and 'Piano isolation: HT-Demucs' in q.get('models', []),
           'voice + piano: the six-stem separation is skipped; the accompaniment is transcribed directly')
    expect((pdir / 'data' / 'notes_mix.json').exists() and a.get('mix_check'),
           'voice + piano: the mix was transcribed too, so "Recover muffled notes" can be offered')
else:
    expect(any('six-stem' in w for w in warn) and 'Piano isolation: HT-Demucs' in q.get('models', []),
           'random-weight six-stem model is caught by its sanity check; HT-Demucs isolates the piano')
doc = read_json(pdir / 'score' / 'doc.json', {})
rh = [n['pitch'] for n in doc.get('notes', []) if n['staff'] == 'rh']
lh = [n['pitch'] for n in doc.get('notes', []) if n['staff'] == 'lh']

expect(rh and lh and np.mean(rh) > np.mean(lh) + 7, f'hands split (RH mean pitch {np.mean(rh):.0f}, LH {np.mean(lh):.0f})')
sys.path.insert(0, f'{REPO}/tests')
from bench_piano import score_notes  # noqa: E402

gt = [n for n in json.load(open(f'{DEV}/testdata/gt/meta.json'))['ballad_44']['notes'] if n['start'] < 11.8]
est = [n for n in notes.get('notes', []) if n['start'] < 11.8]
pr, rc, f1, _ = score_notes(gt, est)
expect((pdir / 'score' / 'pages' / 'page-1.svg').exists() and f1 > 0.85,
       f"sheet engraved; piano notes under the speech: P {pr:.3f} R {rc:.3f} F1 {f1:.3f} ({len(est)} vs {len(gt)} true)")
progress = [e['value'] for e in rep.events if e['type'] == 'progress' and e['stage'] == 'transcribe']
expect(all(0 <= v <= 1 for v in progress) and progress == sorted(progress), 'transcription progress is monotonic')
shutil.rmtree(DATA, ignore_errors=True)
print('ALL PASS' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
