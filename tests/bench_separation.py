"""Vocal-removal benchmark: piano pieces mixed with speech at equal loudness.

Measures the vocal SDR of each separation setting and the piano transcription F1 on what is
left after the vocals are removed (the input Keyscribe transcribes).
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

import numpy as np

from bench_piano import score_notes

BENCH = Path(f'{DEV}/testdata/bench')
CACHE = Path(f'{DEV}/bench_cache/sep')
VOICE = [Path(f'{DEV}/dl/voice/5703-47212-0000.ogg'), Path(f'{DEV}/dl/voice/198-209-0000.ogg')]
BS = Path(f'{DEV}/models/model_bs_roformer_ep_317_sdr_12.9755.ckpt')
MEL = Path(f'{DEV}/models_extra/melband/vocals_mel_band_roformer.ckpt')
PIECES = ['maple_leaf', 'jig_68']


def sdr(ref, est):
    return float(10 * np.log10(np.sum(ref ** 2) / max(1e-12, np.sum((ref - est) ** 2))))


def mixture(name):
    from keyscribe.audio_io import load_audio

    piano = load_audio(BENCH / 'clean' / f'{name}.wav')
    voice = np.concatenate([load_audio(v).mean(0) for v in VOICE])
    reps = int(np.ceil(piano.shape[1] / len(voice)))
    voice = np.tile(voice, reps)[:piano.shape[1]]
    voice = np.stack([voice, voice]) * (np.sqrt(np.mean(piano ** 2)) / np.sqrt(np.mean(voice ** 2)))
    mix = piano + voice
    peak = np.abs(mix).max()
    return (mix / peak * 0.9).astype(np.float32), (voice / peak * 0.9).astype(np.float32)


def main():
    from keyscribe.ml.piano import PianoTranscriber
    from keyscribe.ml.separation import VocalSeparator, separate_vocals_ensemble

    CACHE.mkdir(parents=True, exist_ok=True)
    truth = json.load(open(BENCH / 'truth.json'))
    settings = {
        'Fast: BS-RoFormer, overlap 2': [('bs', 2)],
        'High: BS-RoFormer, overlap 4': [('bs', 4)],
        'Max: BS + Mel-Band, overlap 4': [('bs', 4), ('mel', 4)],
    }
    ckpt = {'bs': BS, 'mel': MEL}
    tk = PianoTranscriber('cpu')
    rows = {}
    for label, spec in settings.items():
        res = []
        for name in PIECES:
            mix, voice = mixture(name)
            parts = []
            for k, o in spec:          # cache each model's output; ensembles average them
                out = CACHE / f"{name}-{k}{o}.npy"
                if not out.exists():
                    t0 = time.time()
                    v, _ = separate_vocals_ensemble(mix, [lambda k=k, o=o: VocalSeparator(ckpt[k], 'cpu', kind=k, overlap=o)])
                    np.save(out, v)
                    print(label, name, k, o, f'{time.time() - t0:.0f}s', flush=True)
                parts.append(np.load(out))
            vocals = np.mean(parts, axis=0).astype(np.float32)
            acc = mix - vocals
            notes, _ = tk.transcribe(acc, 44100)
            p, r, f, _ = score_notes(truth[name]['notes'], notes)
            res.append((sdr(voice, vocals), sdr(mix - voice, acc), p, r, f))
        rows[label] = np.mean(res, axis=0)
    print(f"{'setting':34s} {'vocal SDR':>10s} {'piano SDR':>10s} {'P':>6s} {'R':>6s} {'F1':>6s}")
    for label, (vs, ps, p, r, f) in rows.items():
        print(f'{label:34s} {vs:10.2f} {ps:10.2f} {p*100:6.1f} {r*100:6.1f} {f*100:6.1f}')


if __name__ == '__main__':
    main()
