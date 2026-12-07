"""Left/right hand (staff) separation benchmark.

Ground truth: the staff of every note in the DCML Romantic Piano Corpus (287 movements by
Beethoven, Chopin, Debussy, Dvořák, Grieg, Liszt, Medtner, Schumann, Tchaikovsky; CC BY-NC-SA)
and the hand labels of Keyscribe's own seven test pieces.

    python tests/bench_hands.py [--limit N] [--split test]
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import argparse
import csv
import json
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

import numpy as np

from keyscribe.music.quantize import QNote

CORPUS = Path(f'{DEV}/dl/dcml/romantic_piano_corpus')
GT = Path(f'{DEV}/testdata/gt')


def frac(s: str) -> Fraction:
    return Fraction(s) if s not in ('', 'nan') else None


def load_dcml(path: Path):
    """-> (notes as QNote list, staff labels 'r'/'l', beat_ql)"""
    rows = list(csv.DictReader(open(path, encoding='utf-8'), delimiter='\t'))
    out, open_ties = [], {}
    ts = rows[0]['timesig'] if rows else '4/4'
    for r in rows:
        if r.get('gracenote'):
            continue
        on = frac(r.get('quarterbeats_all_endings') or r.get('quarterbeats') or '')
        dur = frac(r['duration_qb']) if r['duration_qb'] not in ('', 'nan') else None
        if on is None or dur is None or dur <= 0:
            continue
        pitch, staff = int(r['midi']), int(r['staff'])
        key = (pitch, staff, r.get('voice'))
        tied = r.get('tied', '')
        if tied in ('0', '-1'):
            if key in open_ties:
                open_ties[key][1] = on + dur
                if tied == '-1':
                    del open_ties[key]
            continue
        item = [on, on + dur, pitch, staff]
        out.append(item)
        if tied == '1':
            open_ties[key] = item
    num, den = map(int, ts.split('/'))
    beat = Fraction(3, 2) if den == 8 and num % 3 == 0 and num > 3 else Fraction(4, den)
    notes = [QNote(on=a, off=b, pitch=p, velocity=64, t_on=float(a), t_off=float(b)) for a, b, p, s in out]
    labels = ['r' if s == 1 else 'l' for a, b, p, s in out]
    return notes, labels, beat, Fraction(num * 4, den)


def load_gt(name: str):
    meta = json.load(open(GT / 'meta.json'))[name]
    num, den = map(int, meta['ts'].split('/'))
    compound = den == 8 and num % 3 == 0
    qpm = meta['bpm'] * (1.5 if compound else 4 / den)
    spq = 60 / qpm
    notes, labels = [], []
    for n in meta['notes']:
        on = Fraction(round(n['start'] / spq * 12), 12)
        off = Fraction(round(n['end'] / spq * 12), 12)
        notes.append(QNote(on=on, off=max(off, on + Fraction(1, 12)), pitch=n['pitch'], velocity=n['velocity'],
                           t_on=n['start'], t_off=n['end']))
        labels.append('r' if n['hand'] == 'rh' else 'l')
    beat = Fraction(3, 2) if compound else Fraction(4, den)
    return notes, labels, beat, Fraction(num * 4, den)


LIEDER = Path(f'{DEV}/testdata/hands/lieder.json')
_lieder = {}


def load_lieder(key: str):
    if not _lieder:
        _lieder.update(json.load(open(LIEDER)))
    d = _lieder[key]
    notes, labels = [], []
    for on, dur, pitch, staff in d['notes']:
        a, b = Fraction(on), Fraction(on) + Fraction(dur)
        notes.append(QNote(on=a, off=b, pitch=pitch, velocity=64, t_on=float(a), t_off=float(b)))
        labels.append('r' if staff == 0 else 'l')
    return notes, labels, Fraction(1), Fraction(d['bar_ql']).limit_denominator(64)


TEST_COMPOSERS = {'Chaminade,_Cécile', 'Schumann,_Robert', 'Wolf,_Hugo', 'Brahms,_Johannes', 'Burleigh,_Harry_Thacker',
                  'Coleridge-Taylor,_Samuel', 'Mahler,_Gustav', 'Holmès,_Augusta_Mary_Anne', 'Fauré,_Gabriel',
                  'Joplin,_Scott', 'White,_Maude_Valérie', 'Jaëll,_Marie'}


def lieder_keys(limit):
    """Pieces by the held-out composers (never used to fine-tune the network)."""
    keys = sorted(k for k in json.load(open(LIEDER)).keys() if k.split('/')[0] in TEST_COMPOSERS)
    random.Random(3).shuffle(keys)
    return ['lieder:' + k for k in keys[:limit]]


def pieces(split: str, limit: int | None):
    files = sorted(CORPUS.glob('*/notes/*.notes.tsv'))
    rng = random.Random(7)
    rng.shuffle(files)
    n_test = len(files) // 5
    files = files[:n_test] if split == 'test' else files[n_test:] if split == 'train' else files
    return files[:limit] if limit else files


def evaluate(method, files, show=False):
    """method(notes, beat) -> list of 'r'/'l' in the order of ``notes``"""
    per, total_ok, total = [], 0, 0
    worst = []
    t0 = time.time()
    for f in files:
        if isinstance(f, Path):
            notes, labels, beat, bar = load_dcml(f)
        elif f.startswith('lieder:'):
            notes, labels, beat, bar = load_lieder(f[7:])
        else:
            notes, labels, beat, bar = load_gt(f)
        if not notes:
            continue
        pred = method(notes, beat, bar)
        ok = sum(p == l for p, l in zip(pred, labels))
        per.append(ok / len(notes))
        total_ok += ok
        total += len(notes)
        worst.append((ok / len(notes), f.stem if isinstance(f, Path) else f))
    worst.sort()
    if show:
        print('   worst:', ', '.join(f'{n} {a*100:.1f}' for a, n in worst[:5]))
    return total_ok / max(1, total), float(np.mean(per)), time.time() - t0


def current_method(notes, beat, bar):
    from keyscribe.music.arrange import assign_hands

    rh, lh = assign_hands(notes, beat)
    side = {id(q): 'r' for q in rh}
    side.update({id(q): 'l' for q in lh})
    return [side.get(id(q), 'r') for q in notes]


def c4_split(notes, beat, bar):
    return ['r' if q.pitch >= 60 else 'l' for q in notes]


_gnn = {}


def gnn_method(notes, beat, bar):
    from keyscribe.ml.staff_gnn import StaffSeparator

    if 'm' not in _gnn:
        _gnn['m'] = StaffSeparator(Path(f'{DEV}/dl/svsep_src/piano_svsep/pretrained_models/model.ckpt'))
    p = _gnn['m'].probabilities([q.on for q in notes], [q.off - q.on for q in notes], [q.pitch for q in notes], bar)
    return ['l' if x > 0.5 else 'r' for x in p]


FT = Path(f'{REPO}/app/models/staff_gnn.safetensors')


def gnn_probs(which, notes, bar):
    from keyscribe.ml.staff_gnn import StaffSeparator

    if which not in _gnn:
        _gnn[which] = StaffSeparator(FT if which == 'ft' else Path(f'{DEV}/dl/svsep_src/piano_svsep/pretrained_models/model.ckpt'))
    return _gnn[which].probabilities([q.on for q in notes], [q.off - q.on for q in notes], [q.pitch for q in notes], bar)


def ft_method(notes, beat, bar):
    return ['l' if x > 0.5 else 'r' for x in gnn_probs('ft', notes, bar)]


def combined(w, which='m'):
    def m(notes, beat, bar):
        from keyscribe.music.arrange import assign_hands

        p = gnn_probs(which, notes, bar)
        prior = {id(q): float(x) for q, x in zip(notes, p)}
        rh, lh = assign_hands(notes, beat, prior=prior, prior_w=w)
        side = {id(q): 'r' for q in rh}
        side.update({id(q): 'l' for q in lh})
        return [side.get(id(q), 'r') for q in notes]
    return m


METHODS = {'middle C split': c4_split, 'current (beam search)': current_method, 'GNN (piano_svsep)': gnn_method,
           **{f'beam + GNN w={w}': combined(w) for w in (0.5, 1, 2, 4, 8)},
           'GNN fine-tuned': ft_method, **{f'beam + GNN-ft w={w}': combined(w, 'ft') for w in (0.5, 1, 2, 4)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--split', default='test')
    ap.add_argument('--methods', default='')
    ap.add_argument('--lieder', type=int, default=80)
    a = ap.parse_args()
    files = pieces(a.split, a.limit)
    gts = list(json.load(open(GT / 'meta.json')).keys())
    names = a.methods.split(',') if a.methods else list(METHODS)
    lieder = lieder_keys(a.lieder)
    print(f"{'method':32s} {'DCML':>7s} {'Lieder':>7s} {'(piece)':>8s} {'own':>7s} {'time':>6s}")
    for name in names:
        m = METHODS[name]
        acc, mean, t = evaluate(m, files, show=False) if a.limit != 0 else (float('nan'), 0, 0)
        acc3, mean3, t3 = evaluate(m, lieder, show=False)
        acc2, _, _ = evaluate(m, gts)
        print(f'{name:32s} {acc*100:7.2f} {acc3*100:7.2f} {mean3*100:8.2f} {acc2*100:7.2f} {t + t3:5.0f}s', flush=True)


if __name__ == '__main__':
    main()
