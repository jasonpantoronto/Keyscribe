"""Recordings off concert pitch: measuring the tuning and bringing the audio to concert pitch.

    python tests/test_tuning.py
"""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from keyscribe.ml import tuning  # noqa: E402
from keyscribe.ml.evidence import NoteEvidence  # noqa: E402
from keyscribe.music.synth import PianoSamples, render  # noqa: E402

SR = 44100
ok = True


def expect(cond, msg):
    global ok
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    ok = ok and bool(cond)


def detune(audio, cents):
    fr = Fraction(2 ** (cents / 1200)).limit_denominator(400)
    return resample_poly(audio, fr.denominator, fr.numerator, axis=-1).astype(np.float32), fr.denominator / fr.numerator


def main():
    rng = np.random.default_rng(1)
    notes = []
    for i in range(48):                      # a little piece: bass, chords and a melody
        t = 0.3 + i * 0.4
        notes += [(t, t + 0.8, int(rng.choice([36, 41, 43, 48])), 70), (t, t + 0.4, int(rng.choice([55, 57, 59, 60])), 62),
                  (t + 0.2, t + 0.5, int(rng.choice([64, 67, 69, 72, 76])), 78)]
    audio = render(notes, [], 21.0, PianoSamples()).T
    c0, conf0 = tuning.estimate_tuning(audio, SR)
    # (the sampled piano itself sits a few cents under concert pitch: well inside the threshold)
    expect(abs(c0) < tuning.THRESHOLD - 4 and conf0 > 0.5, f'a tuned piano reads as in tune ({c0:+.1f} cents, confidence {conf0:.2f})')
    for cents in (-45, -30, -14, 20, 38):
        b, k = detune(audio, cents)
        c, conf = tuning.estimate_tuning(b, SR)
        expect(abs(c - (cents + c0)) < 2.5 and conf > 0.5, f'{cents:+d} cents is measured as {c:+.1f}')
        fixed, kt = tuning.to_concert_pitch(b, SR, c)
        c2, _ = tuning.estimate_tuning(fixed, SR)
        # the corrected audio is at concert pitch, and the time factor maps it back onto the recording
        expect(abs(c2) < 2.5 and abs(fixed.shape[-1] * kt - b.shape[-1]) < 0.002 * b.shape[-1]
               and abs(kt - 2 ** (-c / 1200)) < 0.002, f'      ...and corrected to {c2:+.1f} cents (time factor {kt:.4f})')
    x, kx = tuning.to_concert_pitch(audio, SR, 0.0)
    expect(x is audio and kx == 1.0, 'no correction leaves the audio untouched')
    quiet = (rng.standard_normal((2, SR * 5)) * 1e-3).astype(np.float32)
    c, conf = tuning.estimate_tuning(quiet, SR)
    expect(conf < tuning.MIN_CONFIDENCE, f'noise has no tuning (confidence {conf:.2f}), so nothing is corrected')
    expect(tuning.estimate_tuning(np.zeros((2, 1000), np.float32), SR) == (0.0, 0.0), 'a clip too short to measure is left alone')

    # the note evidence follows the tuning: on a flat piano the played key still stands out
    b, k = detune(audio, -35)
    t, p = notes[0][0] * k, notes[0][2]
    flat = NoteEvidence(b, SR, cents=-35 + c0).strength(p, t)
    naive = NoteEvidence(b, SR).strength(p, t)
    ref = NoteEvidence(audio, SR).strength(p, notes[0][0])
    expect(flat > 0.6 * ref and flat > naive, f'note evidence on a flat piano: {flat:.2f} knowing the tuning, {naive:.2f} without ({ref:.2f} in tune)')
    print('ALL PASS' if ok else 'SOME FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
