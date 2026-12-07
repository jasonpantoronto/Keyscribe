"""The repeated-bars step, the note evidence and the mix check, on rendered piano audio.

    python tests/test_repeats.py
"""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from keyscribe.ml.evidence import NoteEvidence  # noqa: E402
from keyscribe.ml.fusion import fuse  # noqa: E402
from keyscribe.music.consistency import make_consistent  # noqa: E402
from keyscribe.music.quantize import QNote  # noqa: E402
from keyscribe.music.synth import PianoSamples, render  # noqa: E402

SR = 44100
ok = True


def expect(cond, msg):
    global ok
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    ok = ok and bool(cond)


SPQ = 0.5   # seconds per quarter note (120 BPM)
# one bar of 4/4: bass on 1 and 3, a chord on every beat, a melody note on the off-beats
BAR = [(0, 2, 43), (2, 2, 43), (0, 1, 59), (0, 1, 62), (1, 1, 59), (1, 1, 62), (2, 1, 59), (2, 1, 62),
       (3, 1, 59), (3, 1, 62), (Fraction(1, 2), Fraction(1, 2), 67), (Fraction(5, 2), Fraction(1, 2), 71)]
N_BARS = 8
VARIED = 5          # bar 5 really is different: its last melody note is 72, not 71


def true_notes():
    out = []
    for b in range(N_BARS):
        for on, dur, p in BAR:
            if b == VARIED and p == 71:
                p = 72
            out.append((Fraction(4 * b) + Fraction(on), Fraction(dur), p))
    return out


def audio_of(notes):
    ev = [(float(on) * SPQ + 0.5, float(on + dur) * SPQ + 0.5, p, 70) for on, dur, p in notes]
    return render(ev, [], N_BARS * 4 * SPQ + 1.5, PianoSamples()).T


def qnote(on, dur, p):
    return QNote(on=on, off=on + dur, pitch=p, velocity=70, t_on=float(on) * SPQ + 0.5, t_off=float(on + dur) * SPQ + 0.5)


def main():
    truth = true_notes()
    audio = audio_of(truth)
    ev = NoteEvidence(audio, SR)

    # -- evidence: the played key stands out from its neighbours and the octave below
    t = 0.5 + 1 * SPQ   # beat 2 of bar 1: 59 and 62 struck
    s59, s58, s60, s47 = (ev.strength(p, t) for p in (59, 58, 60, 47))
    expect(s59 > 2 * max(s58, s60, 0.05), f'evidence: played key {s59:.2f} vs neighbours {s58:.2f}/{s60:.2f}')
    expect(s59 > 2 * max(s47, 0.05), f'evidence: played key {s59:.2f} vs the octave below {s47:.2f}')
    held = ev.strength(43, 0.5 + 1 * SPQ)   # the bass is still ringing there, but not struck
    expect(ev.strength(43, 0.5) > 2 * max(held, 0.05), f'evidence: a struck bass note vs the same note ringing on ({held:.2f})')

    # -- the transcription: different mistakes in different repeats
    est = [qnote(on, dur, p) for on, dur, p in truth]
    missed = {(Fraction(4 * 2), 62), (Fraction(4 * 6 + 1), 59)}                 # two misses
    est = [q for q in est if (q.on, q.pitch) not in missed]
    est.append(qnote(Fraction(4 * 3 + 2), Fraction(1), 64))                     # an extra note
    slip = next(q for q in est if q.on == Fraction(4 * 7) + Fraction(5, 2) and q.pitch == 71)
    slip.on, slip.off = slip.on + Fraction(1, 4), slip.off + Fraction(1, 4)     # an onset a 16th late
    slip.t_on += SPQ / 4
    starts = [Fraction(4 * b) for b in range(N_BARS)]
    total = Fraction(4 * N_BARS)
    log = []
    fixed, groups = make_consistent(est, starts, total, lambda x: float(Fraction(x)) * SPQ + 0.5, ev, log=log)
    got = {(q.on, q.pitch) for q in fixed}
    want = {(on, p) for on, _, p in truth}
    expect(groups and max(len(g) for g in groups) >= 6, f'repeats: the bars form a group ({groups})')
    expect(missed <= got, 'repeats: both missed notes are put back')
    expect((Fraction(14), 64) not in got, 'repeats: the extra note is removed')
    expect((Fraction(4 * 7) + Fraction(5, 2), 71) in got, 'repeats: the late note moves onto the beat')
    expect((Fraction(4 * VARIED) + Fraction(5, 2), 72) in got and (Fraction(4 * VARIED) + Fraction(5, 2), 71) not in got,
           'repeats: the bar that really is different keeps its own note')
    expect(got == want, f'repeats: the sheet matches the music ({len(got ^ want)} differences) {log}')

    # without audio evidence nothing is added or removed
    plain, _ = make_consistent([qnote(q.on, q.dur, q.pitch) for q in est], starts, total,
                               lambda x: float(Fraction(x)) * SPQ + 0.5, None)
    expect(len(plain) == len(est), 'repeats: without audio evidence no note is added or removed')

    # -- the mix check: a note the separation lost comes back; the singer does not
    acc = [{'start': float(on) * SPQ + 0.5, 'end': float(on + dur) * SPQ + 0.5, 'pitch': p, 'velocity': 70}
           for on, dur, p in truth if not (on == 8 and p == 62)]
    lost = {'start': 8 * SPQ + 0.5, 'end': 9 * SPQ + 0.5, 'pitch': 62, 'velocity': 66}
    sung = {'start': 2 * SPQ + 0.5, 'end': 3 * SPQ + 0.5, 'pitch': 76, 'velocity': 70}
    overtone = {'start': 4 * SPQ + 0.5, 'end': 5 * SPQ + 0.5, 'pitch': 88, 'velocity': 50}
    mix = [dict(n) for n in acc] + [lost, sung, overtone]
    f0 = np.full(int((N_BARS * 4 * SPQ + 2) / 0.01), np.nan)
    f0[int(1.4 / 0.01):int(3.4 / 0.01)] = 76.1          # she sings E5 for two seconds...
    f0[int(2.5 / 0.01):int(3.4 / 0.01)] = 76.0 - 12     # ...then E4, whose 4th harmonic is E6 (88)
    stats = {}
    out = fuse(acc, mix, f0, NoteEvidence(audio, SR), stats=stats)
    keys = {(round(n['start'], 2), n['pitch']) for n in out}
    expect((round(lost['start'], 2), 62) in keys, f'mix check: the note the separation lost is put back {stats}')
    expect((round(sung['start'], 2), 76) not in keys, 'mix check: the sung note is not taken for the piano')
    expect((round(overtone['start'], 2), 88) not in keys, 'mix check: an overtone of the singer is not taken for the piano')
    expect(len(out) == len(acc) + 1, f'mix check: nothing else changes ({len(out)} vs {len(acc) + 1})')

    # the same through the engraving step, from the files an analysis leaves in a project
    import tempfile

    from keyscribe.audio_io import save_audio
    from keyscribe.engrave import _mix_check
    from keyscribe.store import write_json
    with tempfile.TemporaryDirectory() as d:
        pdir = Path(d)
        save_audio(pdir / 'audio' / 'mix.flac', audio.astype(np.float32))
        save_audio(pdir / 'audio' / 'piano.flac', audio.astype(np.float32))
        write_json(pdir / 'data' / 'notes_mix.json', {'notes': mix})
        np.savez_compressed(pdir / 'data' / 'pitch.npz', f0=f0.astype(np.float32))
        st = {}
        out2 = _mix_check(pdir, acc, st)
        expect(len(out2) == len(acc) + 1 and st.get('mix_restored') == 1,
               f'mix check from the project files: {st}')
        (pdir / 'data' / 'notes_mix.json').unlink()
        expect(_mix_check(pdir, acc, {}) == acc, 'mix check without a mix transcription changes nothing')
    print('ALL PASS' if ok else 'SOME FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
