"""Piano transcription accuracy benchmark.

Step 1 (slow, cached): run each transcriber variant on each condition/piece.
    python tests/bench_piano.py run --variants tk0,tk1,tk2,hft --conds clean,room
Step 2 (fast): score single variants and ensembles from the cache.
    python tests/bench_piano.py score
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

import numpy as np

BENCH = Path(f'{DEV}/testdata/bench')
CACHE = Path(f'{DEV}/bench_cache')
HFT_CKPT = Path(f'{DEV}/models_extra/checkpoint/MAESTRO-V3/model_016_003.pkl')

# Transkun test-time-augmentation views
TK_VIEWS = {
    'tk0': dict(),
    'tk1': dict(shift=2.75, gain=0.7),
    'tk2': dict(shift=5.3, gain=0.5),
    'tk3': dict(shift=1.4, gain=0.8),
    'tk4': dict(shift=4.1, gain=0.6),
}


def pieces():
    return list(json.load(open(BENCH / 'truth.json')).keys())


def run(variants, conds, names):
    from keyscribe.audio_io import load_audio

    models = {}
    for v in variants:
        for c in conds:
            for n in names:
                out = CACHE / v / c / f'{n}.json'
                if out.exists():
                    continue
                if v.startswith('tk') and 'tk' not in models:
                    from keyscribe.ml.piano import PianoTranscriber
                    models['tk'] = PianoTranscriber('cpu')
                if v == 'hft' and 'hft' not in models:
                    from keyscribe.ml.hft import HFTTranscriber
                    models['hft'] = HFTTranscriber(HFT_CKPT, 'cpu')
                audio = load_audio(BENCH / c / f'{n}.wav')
                t0 = time.time()
                if v.startswith('tk'):
                    notes, _ = models['tk'].transcribe(audio, 44100, **TK_VIEWS[v])
                else:
                    notes = models['hft'].transcribe(audio, 44100)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(notes))
                print(v, c, n, len(notes), f'{time.time() - t0:.1f}s', flush=True)


def score_notes(ref, est):
    import mir_eval
    import pretty_midi

    def arr(ns):
        if not ns:
            return np.zeros((0, 2)), np.zeros(0)
        return (np.array([[n['start'], max(n['end'], n['start'] + 0.01)] for n in ns]),
                np.array([pretty_midi.note_number_to_hz(n['pitch']) for n in ns]))

    ri, rp = arr(ref)
    ei, ep = arr(est)
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, offset_ratio=None)
    _, _, f_off, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep)
    return p, r, f, f_off


def load_cache(v, c, n):
    p = CACHE / v / c / f'{n}.json'
    return json.loads(p.read_text()) if p.exists() else None


def score(conds, names, combos):
    from keyscribe.ml.ensemble import vote

    from benchutil import one_key_once

    truth = json.load(open(BENCH / 'truth.json'))
    for t in truth.values():
        t['notes'] = one_key_once(t['notes'])
    rows = []
    for label, spec in combos:
        per = {}
        for c in conds:
            tot = []
            for n in names:
                if 'combine' in spec:
                    from keyscribe.ml.ensemble import combine
                    tks = [load_cache(v, c, n) for v in (('tk0', 'tk1', 'tk2') if spec['combine'] == 'high'
                                                         else ('tk0', 'tk1', 'tk2', 'tk3', 'tk4'))]
                    h = load_cache('hft', c, n)
                    if any(x is None for x in tks + [h]):
                        break
                    est = combine(tks, hft=h, extra_votes=spec['combine'] == 'max')
                    tot.append(score_notes(truth[n]['notes'], est))
                    continue
                srcs = [(load_cache(v, c, n), w) for v, w in spec['sources']]
                if any(s is None for s, _ in srcs):
                    break
                if len(srcs) == 1:
                    est = srcs[0][0]
                else:
                    est = vote([s for s, _ in srcs], weights=[w for _, w in srcs], threshold=spec['thr'],
                               timing=spec.get('timing', 0), offsets=spec.get('offsets'))
                tot.append(score_notes(truth[n]['notes'], est))
            else:
                per[c] = np.mean(tot, axis=0)
        if per:
            rows.append((label, per))
    head = f"{'combo':34s}" + ''.join(f'{c:>22s}' for c in conds)
    print(head)
    print(f"{'':34s}" + ''.join(f'{"P   R   F  F+off":>22s}' for _ in conds))
    for label, per in rows:
        line = f'{label:34s}'
        for c in conds:
            if c in per:
                p, r, f, fo = per[c]
                line += f'   {p*100:4.1f} {r*100:4.1f} {f*100:4.1f} {fo*100:4.1f}'
            else:
                line += f"{'-':>22s}"
        print(line)


COMBOS = [
    ('Transkun (Fast)', dict(sources=[('tk0', 1)])),
    ('Transkun view 1', dict(sources=[('tk1', 1)])),
    ('Transkun view 2', dict(sources=[('tk2', 1)])),
    ('hFT-Transformer', dict(sources=[('hft', 1)])),
    ('R1 TK 2-of-3', dict(sources=[('tk0', 1), ('tk1', 1), ('tk2', 1)], thr=2)),
    ('R1b TK 3-of-3', dict(sources=[('tk0', 1), ('tk1', 1), ('tk2', 1)], thr=3)),
    ('R1c TK any-of-3', dict(sources=[('tk0', 1), ('tk1', 1), ('tk2', 1)], thr=1)),
    ('R2 TK2/3 | TK1+hFT', dict(sources=[('tk0', .5), ('tk1', .5), ('tk2', .5), ('hft', .9)], thr=1.0)),
    ('R3 TK3/3 | TK2+hFT', dict(sources=[('tk0', 1/3), ('tk1', 1/3), ('tk2', 1/3), ('hft', .5)], thr=1.0)),
    ('R4 tk0 & hFT', dict(sources=[('tk0', 1), ('hft', 1)], thr=2)),
    ('R5 tk0 | hFT', dict(sources=[('tk0', 1), ('hft', 1)], thr=1)),
    ('R6 TK2/3 | hFT+TK1 (hft timing)', dict(sources=[('tk0', .5), ('tk1', .5), ('tk2', .5), ('hft', .9)], thr=1.0, timing=3)),
    ('R2o R2 + hFT offsets', dict(sources=[('tk0', .5), ('tk1', .5), ('tk2', .5), ('hft', .9)], thr=1.0, offsets=3)),
    ('R4o tk0 | hFT-confirmed offsets', dict(sources=[('tk0', 1), ('hft', 0.5)], thr=1.0, offsets=1)),
    ('TK 5-of-5', dict(sources=[('tk0', 1), ('tk1', 1), ('tk2', 1), ('tk3', 1), ('tk4', 1)], thr=5)),
    ('TK 4-of-5', dict(sources=[('tk0', 1), ('tk1', 1), ('tk2', 1), ('tk3', 1), ('tk4', 1)], thr=4)),
    ('TK 3-of-5', dict(sources=[('tk0', 1), ('tk1', 1), ('tk2', 1), ('tk3', 1), ('tk4', 1)], thr=3)),
    ('HIGH = TK3/3 + hFT offsets', dict(combine='high')),
    ('MAX w/o Aria = TK5/5 + hFT offsets', dict(combine='max')),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'score'])
    ap.add_argument('--variants', default='tk0,tk1,tk2,hft')
    ap.add_argument('--conds', default='clean,timgm,room,bleed,heavy')
    ap.add_argument('--pieces', default='')
    a = ap.parse_args()
    names = a.pieces.split(',') if a.pieces else pieces()
    conds = a.conds.split(',')
    if a.cmd == 'run':
        run(a.variants.split(','), conds, names)
    else:
        score(conds, names, COMBOS)


if __name__ == '__main__':
    main()
