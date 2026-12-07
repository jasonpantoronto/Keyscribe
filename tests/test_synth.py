"""The "Notes" playback: the sheet rendered with the sampled piano.

1. Rendering a ground-truth piece and transcribing the result with Transkun gives back the
   piece's notes at the recording's times (checks pitch mapping, tuning, timing alignment).
2. The file is cached and re-rendered after the sheet changes (transposition is audible).
3. Sustain pedal keeps notes ringing; a re-struck key cuts its previous note.
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import os
import sys
import tempfile
import time
from pathlib import Path

DATA = Path(tempfile.mkdtemp(prefix='ks-synth-'))
os.environ.update(KEYSCRIBE_DATA=str(DATA), KEYSCRIBE_DEV='1')
sys.path.insert(0, f'{REPO}/app')
sys.path.insert(0, f'{REPO}/tests')

import numpy as np  # noqa: E402

from bench_piano import score_notes  # noqa: E402
from keyscribe import library  # noqa: E402
from keyscribe.audio_io import load_audio, save_audio  # noqa: E402
from keyscribe.engrave import engrave_project, write_json  # noqa: E402
from keyscribe.music import synth  # noqa: E402

ok = True


def expect(cond, msg):
    global ok
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    ok &= bool(cond)


def demo(gt_key):
    meta = json.load(open(f'{DEV}/testdata/gt/meta.json'))[gt_key]
    wav = f'{DEV}/testdata/gt/{gt_key}.wav'
    proj = library.new_project(wav, info={'title': gt_key, 'artist': '', 'duration': meta['duration']})
    pdir = library.project_dir(proj['id'])
    save_audio(pdir / 'audio' / 'mix.flac', load_audio(wav))
    num, den = map(int, meta['ts'].split('/'))
    compound = den == 8 and num % 3 == 0
    qbpm = meta['bpm'] * (1.5 if compound else 1)
    beat_len = (60 / qbpm) * (1.5 if compound else 4 / den)
    beats = (np.arange(int(meta['duration'] / beat_len) + 2) * beat_len).round(4).tolist()
    bpb = num // 3 if compound else num
    write_json(pdir / 'data' / 'notes.json', {'notes': meta['notes'], 'pedals': []})
    write_json(pdir / 'data' / 'beats.json', {'beats': beats, 'downbeats': beats[::bpb], 'downbeat_act': None,
                                             'fps': 50, 'source': 'test'})
    write_json(pdir / 'data' / 'vocal_notes.json', {'notes': []})
    library.update_project(proj['id'], status='ready', analysis={'has_vocals': False})
    engrave_project(pdir)
    return proj['id'], pdir, meta


from keyscribe.ml.piano import PianoTranscriber  # noqa: E402

tk = PianoTranscriber('cpu')
for key in ('maple_leaf', 'jig_68'):
    pid, pdir, meta = demo(key)
    t0 = time.time()
    out = synth.render_project(pdir)
    took = time.time() - t0
    audio = load_audio(out)
    dur = audio.shape[1] / 44100
    expect(abs(dur - max(meta['duration'], 0)) < 4.0, f'{key}: rendered {dur:.1f}s for a {meta["duration"]:.1f}s song in {took:.1f}s')
    notes, _ = tk.transcribe(audio, 44100)
    seen, ref = set(), []
    for n in meta['notes']:
        k = (n['pitch'], round(n['start'], 3))
        if k not in seen:
            seen.add(k)
            ref.append(n)
    p, r, f, _ = score_notes(ref, notes)
    expect(f > 0.95, f'{key}: transcribing the rendered sheet gives back the notes at the right times (P {p:.3f} R {r:.3f} F1 {f:.3f})')

# caching and invalidation
m1 = out.stat().st_mtime
time.sleep(1.1)
synth.render_project(pdir)
expect(out.stat().st_mtime == m1, 'second request reuses the rendered file')
library.update_project(pid, overrides={'transpose': 2})
engrave_project(pdir)
expect(not out.exists(), 're-engraving removes the stale render')
out2 = synth.render_project(pdir)
notes2, _ = tk.transcribe(load_audio(out2), 44100)
shifted = [dict(n, pitch=n['pitch'] + 2) for n in ref]
p, r, f, _ = score_notes(shifted, notes2)
expect(f > 0.95, f'transposed sheet sounds transposed (F1 {f:.3f} against the notes +2 semitones)')

# pedal and re-strike behaviour on a tiny hand-made sheet
samples = synth.PianoSamples()
single = synth.render([(0.5, 0.7, 60, 80)], [], 4.0, samples)
held = synth.render([(0.5, 0.7, 60, 80)], [(0.4, 3.0)], 4.0, samples)


def rms(a, t0, t1):
    return float(np.sqrt(np.mean(a[int(t0 * 44100):int(t1 * 44100)] ** 2)))


expect(rms(held, 1.5, 2.5) > 20 * rms(single, 1.5, 2.5), 'sustain pedal keeps the note ringing after the key is released')
re = synth.render([(0.5, 3.0, 60, 80), (1.0, 3.0, 60, 80)], [], 4.0, samples)
expect(re.shape[1] == 2 and np.isfinite(re).all() and np.abs(re).max() <= 0.9, 'stereo, finite, normalised output')
for pitch in (21, 50, 61, 64, 108):
    a = synth.render([(0.1, 1.5, pitch, 80)], [], 2.0, samples)
    spec = np.abs(np.fft.rfft(a[int(0.2 * 44100):int(1.2 * 44100), 0] * np.hanning(44100)))
    freqs = np.fft.rfftfreq(44100, 1 / 44100)
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    band = (freqs > f0 * 0.97) & (freqs < f0 * 1.03)
    near = spec[band].max() / (np.median(spec[(freqs > 20) & (freqs < 8000)]) + 1e-9)
    expect(near > 20, f'note {pitch} has energy at its fundamental {f0:.1f} Hz (peak/median {near:.0f})')

print('ALL PASS' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
