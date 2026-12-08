"""How much does a piano that is off concert pitch hurt the transcription, and does bringing the
recording to concert pitch first (keyscribe/ml/tuning.py) repair it? (docs/ACCURACY.md, "Tuning".)

The clean benchmark pieces are resampled so every pitch moves by some cents (which also changes
the speed a little; the ground truth follows), then transcribed by Transkun as they are, and
again through the tuning correction the pipeline applies.

    python tests/bench_tuning.py [cents ...]      default: 0 15 -30 30 -50 50
    python tests/bench_tuning.py pipeline         a quick check of the pipeline's own function
    python tests/bench_tuning.py dull             the same pieces with the treble filtered away
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import sys
import time
from fractions import Fraction

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, f'{REPO}/app')
from benchutil import one_key_once  # noqa: E402
from bench_resynth import f1  # noqa: E402
from keyscribe.ml import tuning  # noqa: E402
from keyscribe.ml.piano import PianoTranscriber  # noqa: E402

NAMES = ['ballad_44', 'jig_68', 'maple_leaf', 'polonaise_34', 'polonaise2_34', 'polonaise3_34', 'mazurka_34']


def pipeline_check():
    """The same through the pipeline's own function: a short clip 35 cents flat must come out with
    the notes of the tuned clip, at the detuned clip's times."""
    from keyscribe import pipeline, quality
    from keyscribe.progress import Reporter

    a, sr = sf.read(f'{DEV}/testdata/clips/ballad_12s.wav', dtype='float32', always_2d=True)
    assert sr == pipeline.SR, sr
    qp = quality.plan('fast')
    ref, _, _, _ = pipeline.transcribe_piano(a.T.copy(), qp, 'cpu', Reporter(), info=(i0 := {}))
    fr = Fraction(2 ** (-35 / 1200)).limit_denominator(400)
    b = resample_poly(a, fr.denominator, fr.numerator, axis=0).astype(np.float32).T.copy()
    k = fr.denominator / fr.numerator
    est, _, _, _ = pipeline.transcribe_piano(b, qp, 'cpu', Reporter(), info=(i1 := {}))
    want = [dict(n, start=n['start'] * k, end=n['end'] * k) for n in ref]
    p, r, f = f1(want, est)
    ok = (not i0['tuning_corrected'] and i1['tuning_corrected'] and abs(i1['tuning_cents'] - i0['tuning_cents'] + 35) < 3
          and f > 0.97)
    print(f'pipeline: tuned clip {i0}, flat clip {i1}; same notes at the right times: F1 {f * 100:.1f}  '
          + ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


def dull_check():
    """Does a dull recording (a steady loss of treble) hurt the transcriber? It does not."""
    from scipy.signal import butter, sosfilt

    truth = json.load(open(f'{DEV}/testdata/bench/truth.json'))
    tr = PianoTranscriber('cpu')
    conds = {'low-pass 3 kHz': ('low', 3000), 'low-pass 1.5 kHz': ('low', 1500), 'low-pass 800 Hz': ('low', 800),
             'telephone band (300-3400 Hz)': ('band', [300, 3400])}
    for label, (kind, fc) in conds.items():
        f = []
        for name in NAMES:
            a, sr = sf.read(f'{DEV}/testdata/bench/clean/{name}.wav', dtype='float32', always_2d=True)
            b = sosfilt(butter(4, fc, kind, fs=sr, output='sos'), a, axis=0).astype(np.float32)
            notes, _ = tr.transcribe(b.T.copy(), sr)
            f.append(f1(one_key_once(truth[name]['notes']), notes))
        m = np.mean(f, 0) * 100
        print(f'{label:30} P {m[0]:.1f}  R {m[1]:.1f}  F1 {m[2]:.1f}', flush=True)


def main():
    if sys.argv[1:] == ['pipeline']:
        sys.exit(pipeline_check())
    if sys.argv[1:] == ['dull']:
        return dull_check()
    cents_list = [int(a) for a in sys.argv[1:]] or [0, 15, -30, 30, -50, 50]
    truth = json.load(open(f'{DEV}/testdata/bench/truth.json'))
    tr = PianoTranscriber('cpu')
    print(f'{"detuned by":>12} {"as it is: P / R / F1":>26} {"corrected: P / R / F1":>26}   measured')
    for cents in cents_list:
        fr = Fraction(2 ** (cents / 1200)).limit_denominator(400)
        k = fr.denominator / fr.numerator if cents else 1.0
        raw, fixed, est = [], [], []
        t0 = time.time()
        for name in NAMES:
            a, sr = sf.read(f'{DEV}/testdata/bench/clean/{name}.wav', dtype='float32', always_2d=True)
            b = (resample_poly(a, fr.denominator, fr.numerator, axis=0).astype(np.float32) if cents else a).T.copy()
            ref = [dict(n, start=n['start'] * k, end=n['end'] * k) for n in one_key_once(truth[name]['notes'])]
            notes, _ = tr.transcribe(b, sr)
            raw.append(f1(ref, notes))
            c, conf = tuning.estimate_tuning(b, sr)
            est.append(c)
            if conf >= tuning.MIN_CONFIDENCE and abs(c) >= tuning.THRESHOLD:
                b2, kt = tuning.to_concert_pitch(b, sr, c)
                notes, _ = tr.transcribe(b2, sr)
                notes = [dict(n, start=n['start'] * kt, end=n['end'] * kt) for n in notes]
            fixed.append(f1(ref, notes))
        r, x = np.mean(raw, 0) * 100, np.mean(fixed, 0) * 100
        print(f'{cents:+9d} ct {r[0]:10.1f} / {r[1]:5.1f} / {r[2]:5.1f} {x[0]:10.1f} / {x[1]:5.1f} / {x[2]:5.1f}   '
              f'{np.mean(est):+.1f} ct  ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
