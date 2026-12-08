"""Voice + piano benchmark: runs the real models on testdata/vpbench and scores the piano notes.

    python tests/bench_vp.py prepare            # separation, transcriptions, melody (cached)
    python tests/bench_vp.py score [methods]    # note F1 per method (and score-level checks)

Everything expensive is cached in bench_cache/vp/<piece>/, so methods (ways of combining the
cached model outputs) can be compared quickly. See docs/ACCURACY.md.
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(REPO / 'app'))
BENCH = Path(f'{DEV}/testdata/vpbench')
CACHE = Path(f'{DEV}/bench_cache/vp')
MODELS = Path(f'{DEV}/models')
HFT = Path(f'{DEV}/models_extra/checkpoint/MAESTRO-V3/model_016_003.pkl')
SR = 44100
PARTIAL = 0.6


def pieces(only=()):
    names = sorted(p.name for p in BENCH.iterdir() if (p / 'truth.json').exists())
    return [n for n in names if not only or n in only]


def load(path):
    a, sr = sf.read(str(path), dtype='float32', always_2d=True)
    assert sr == SR, sr
    return a.T.copy()


_TRUTH = {}


def truth(name):
    if name not in _TRUTH:
        from benchutil import one_key_once

        t = json.loads((BENCH / name / 'truth.json').read_text())
        t['notes'] = one_key_once(t['notes'])
        _TRUTH[name] = t
    return _TRUTH[name]


def cached(name, key, fn):
    d = CACHE / name
    d.mkdir(parents=True, exist_ok=True)
    p = d / f'{key}.json'
    if p.exists():
        return json.loads(p.read_text())
    t = time.time()
    out = fn()
    p.write_text(json.dumps(out))
    print(f'  {name}/{key}: {time.time() - t:.0f} s', flush=True)
    return out


# ---------------------------------------------------------------- prepare
def prepare(names, views=3):
    """Piece by piece, so the first pieces can be scored while the rest are still running."""
    for name in names:
        prepare_one([name], views)


def prepare_one(names, views=3):
    from keyscribe.ml.separation import VocalSeparator
    from keyscribe.ml.piano import PianoTranscriber
    from keyscribe.quality import TRANSKUN_VIEWS

    for name in names:
        d = CACHE / name
        d.mkdir(parents=True, exist_ok=True)
        if not (d / 'accomp.flac').exists():
            t = time.time()
            sep = VocalSeparator(MODELS / 'model_bs_roformer_ep_317_sdr_12.9755.ckpt', 'cpu', kind='bs', overlap=1)
            mix = load(BENCH / name / 'mix.wav')
            vocals, accomp = sep.separate(mix)
            sep.close()
            sf.write(str(d / 'vocals.flac'), vocals.T, SR)
            sf.write(str(d / 'accomp.flac'), accomp.T, SR)
            print(f'  {name}/separation: {time.time() - t:.0f} s', flush=True)
    tr = PianoTranscriber('cpu')
    for name in names:
        d = CACHE / name
        sigs = {'piano': BENCH / name / 'piano.wav', 'mix': BENCH / name / 'mix.wav', 'accomp': d / 'accomp.flac',
                'partial': None}
        for src, path in sigs.items():
            nv = views if src == 'accomp' else 1
            for v in range(nv):
                key = f'tk_{src}' + (f'_v{v}' if v else '')

                def sig(src=src, path=path):
                    if src == 'partial':   # the voice turned down by 8 dB instead of removed
                        return load(BENCH / name / 'mix.wav') - PARTIAL * load(d / 'vocals.flac')
                    return load(path)
                cached(name, key, lambda: dict(zip(('notes', 'pedals'), tr.transcribe(sig(), SR, **TRANSKUN_VIEWS[v]))))
    tr.close()
    if HFT.exists():
        from keyscribe.ml.hft import HFTTranscriber

        h = HFTTranscriber(HFT, 'cpu')
        for name in names:
            for src in ('accomp', 'mix'):
                path = CACHE / name / 'accomp.flac' if src == 'accomp' else BENCH / name / 'mix.wav'
                cached(name, f'hft_{src}', lambda: h.transcribe(load(path), SR))
        h.close()
    from keyscribe.ml.melody import track_pitch

    for name in names:
        p = CACHE / name / 'pitch.npz'
        if not p.exists():
            t = time.time()
            pitch = track_pitch(load(CACHE / name / 'vocals.flac'), SR, 'cpu')
            np.savez_compressed(p, **{k: np.asarray(v, dtype=np.float32) for k, v in pitch.items()
                                      if isinstance(v, np.ndarray)})
            print(f'  {name}/melody: {time.time() - t:.0f} s', flush=True)


# ---------------------------------------------------------------- scoring
def f1(ref, est, offsets=False, tol=0.05):
    import mir_eval

    if not est:
        return 0.0, 0.0, 0.0
    ri = np.array([[n['start'], max(n['end'], n['start'] + 0.01)] for n in ref])
    rp = np.array([440 * 2 ** ((n['pitch'] - 69) / 12) for n in ref])
    ei = np.array([[n['start'], max(n['end'], n['start'] + 0.01)] for n in est])
    ep = np.array([440 * 2 ** ((n['pitch'] - 69) / 12) for n in est])
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ri, rp, ei, ep, onset_tolerance=tol, offset_ratio=0.2 if offsets else None, offset_min_tolerance=0.05)
    return p, r, f


def get(name, key):
    p = CACHE / name / f'{key}.json'
    return json.loads(p.read_text()) if p.exists() else None


def pitch_track(name):
    with np.load(CACHE / name / 'pitch.npz') as z:
        return {k: z[k].astype(float) for k in z.files}


METHODS = {}


def method(fn):
    METHODS[fn.__name__] = fn
    return fn


@method
def clean(name):
    return get(name, 'tk_piano')['notes']


@method
def fast(name):
    return get(name, 'tk_accomp')['notes']


@method
def partial(name):
    r = get(name, 'tk_partial')
    return r['notes'] if r else []


@method
def mix_only(name):
    return get(name, 'tk_mix')['notes']


@method
def high(name):
    from keyscribe.ml.ensemble import combine

    runs = [r['notes'] for r in (get(name, k) for k in ('tk_accomp', 'tk_accomp_v1', 'tk_accomp_v2')) if r]
    return combine(runs, get(name, 'hft_accomp'), None, pedals=get(name, 'tk_accomp')['pedals'])


_EV = {}


def evidence(name, src):
    from keyscribe.ml.evidence import NoteEvidence

    if (name, src) not in _EV:
        path = {'mix': BENCH / name / 'mix.wav', 'accomp': CACHE / name / 'accomp.flac',
                'piano': BENCH / name / 'piano.wav'}[src]
        _EV[(name, src)] = NoteEvidence(load(path), SR)
    return _EV[(name, src)]


FUSE_PARAMS = {}


@method
def fused(name):
    from keyscribe.ml.fusion import fuse

    return fuse(fast(name), mix_only(name), pitch_track(name)['f0'], evidence(name, 'mix'), FUSE_PARAMS,
                ev_acc=evidence(name, 'accomp'))


@method
def high_nopedal(name):
    """High as in 1.2: note ends from hFT-Transformer even while the pedal is down."""
    from keyscribe.ml.ensemble import combine

    runs = [r['notes'] for r in (get(name, k) for k in ('tk_accomp', 'tk_accomp_v1', 'tk_accomp_v2')) if r]
    return combine(runs, get(name, 'hft_accomp'), None)


@method
def high_fused(name):
    from keyscribe.ml.fusion import fuse

    return fuse(high(name), mix_only(name), pitch_track(name)['f0'], evidence(name, 'mix'), FUSE_PARAMS,
                ev_acc=evidence(name, 'accomp'))


def match(ref, est, tol=0.05):
    from keyscribe.ml.fusion import _match

    pairs, e_only, r_only = _match(est, ref, tol)
    return pairs, e_only, r_only


def analyze(names, m):
    """Why the notes of method ``m`` are wrong: false positives and misses by cause."""
    from collections import Counter

    from keyscribe.ml.fusion import voice_share

    fp_c, fn_c = Counter(), Counter()
    n_fp = n_fn = n_ref = 0
    for name in names:
        ref = truth(name)['notes']
        est = METHODS[m](name)
        f0 = pitch_track(name)['f0']
        mixn = mix_only(name)
        clean_n = clean(name)
        _, fps, fns = match(ref, est)
        n_fp += len(fps)
        n_fn += len(fns)
        n_ref += len(ref)
        for i in fps:
            n = est[i]
            near = [r for r in ref if abs(r['start'] - n['start']) <= 0.05]
            d = {int(n['pitch']) - int(r['pitch']) for r in near}
            if any(abs(r['start'] - n['start']) <= 0.15 and r['pitch'] == n['pitch'] for r in ref):
                c = 'timing (same pitch < 150 ms)'
            elif voice_share(f0, n['start'], n['end'], n['pitch']) >= 0.4:
                c = 'on the voice'
            elif d & {12, 19, 24}:
                c = 'overtone of a played note'
            elif d & {-12}:
                c = 'octave below a played note'
            elif d & {-2, -1, 1, 2}:
                c = 'neighbour of a played note'
            elif any(r['pitch'] == n['pitch'] and r['start'] < n['start'] < r['end'] for r in ref):
                c = 're-strike of a held note'
            else:
                c = 'other'
            fp_c[c] += 1
        mm = {(int(n['pitch']), round(n['start'], 2)) for n in mixn}
        _, _, fn_mix = match(ref, mixn)
        _, _, fn_clean = match(ref, clean_n)
        fn_mix, fn_clean = set(fn_mix), set(fn_clean)
        for j in fns:
            r = ref[j]
            tags = []
            if j in fn_clean:
                tags.append('missed on the clean piano too')
            elif j not in fn_mix:
                tags.append('found in the mix')
            else:
                tags.append('lost to separation and voice')
            fn_c[tags[0]] += 1
        del mm
    print(f'{m}: {n_ref} notes, {n_fp} false, {n_fn} missed')
    print('  false notes:')
    for c, k in fp_c.most_common():
        print(f'    {k:5d}  {c}')
    print('  missed notes:')
    for c, k in fn_c.most_common():
        print(f'    {k:5d}  {c}')


# ---------------------------------------------------------------- sheet level
def sheet_grid(name):
    """The beat grid of the ground truth, so sheets are compared bar for bar."""
    from keyscribe.music.grid import build_grid

    t = truth(name)
    info = {'beats': t['beats'], 'downbeats': t['downbeats'], 'source': 'beat_this'}
    return build_grid(info, t['notes'], t['duration'], {'time_signature': f"{t['ts'][0]}/{t['ts'][1]}"})


def sheet_notes(name, notes, grid, consistency=False, ev_src='accomp', log=None):
    from fractions import Fraction

    from keyscribe.music.arrange import total_length
    from keyscribe.music.consistency import make_consistent
    from keyscribe.music.quantize import quantize_notes

    q = quantize_notes(notes, grid, 'full')
    if not consistency or not q:
        return q
    bq = grid.beat_ql
    total = total_length(grid, max(n.off for n in q))
    pickup = grid.pickup_beats * bq
    starts = ([Fraction(0)] if pickup > 0 else []) + [pickup + k * grid.bar_ql
                                                      for k in range(int((total - pickup) / grid.bar_ql) + 1)
                                                      if pickup + k * grid.bar_ql < total]

    def time_of_ql(x):
        return grid.time_of_beat(float(Fraction(x) / bq) - grid.pickup_beats)

    q, _ = make_consistent(q, starts, total, time_of_ql, evidence(name, ev_src), log=log)
    return q


def bars_of(qnotes, grid):
    from fractions import Fraction

    pickup = grid.pickup_beats * grid.beat_ql
    out = {}
    for n in qnotes:
        b = int((n.on - pickup) // grid.bar_ql) if n.on >= pickup else -1
        out.setdefault(b, set()).add((n.pitch, n.on - pickup - b * grid.bar_ql if b >= 0 else n.on))
    del Fraction
    return out


def sheet_eval(name, notes, consistency=False, ev_src='accomp'):
    grid = sheet_grid(name)
    qt = sheet_notes(name, truth(name)['notes'], grid)
    log = []
    qe = sheet_notes(name, notes, grid, consistency, ev_src, log)
    t = {(n.pitch, n.on) for n in qt}
    e = {(n.pitch, n.on) for n in qe}
    tp = len(t & e)
    p, r = tp / max(1, len(e)), tp / max(1, len(t))
    f = 2 * p * r / max(1e-9, p + r)
    bt, be = bars_of(qt, grid), bars_of(qe, grid)
    groups = {}
    for b, sig in bt.items():
        if b >= 0 and len(sig) >= 3:
            groups.setdefault(frozenset(sig), []).append(b)
    pairs = same = exact = nbars = 0
    for g in groups.values():
        if len(g) < 2:
            continue
        for i, a in enumerate(g):
            nbars += 1
            exact += be.get(a, set()) == bt[a]
            for b in g[i + 1:]:
                pairs += 1
                same += be.get(a, set()) == be.get(b, set())
    return {'f1': f, 'p': p, 'r': r, 'same': same / max(1, pairs), 'exact': exact / max(1, nbars), 'log': log}


def sheet(names, methods):
    print(f'{"piece":<28}' + ''.join(f'{m:>34}' for m in methods))
    print(f'{"":<28}' + ''.join(f'{"F1  bars-same  bars-exact":>34}' for _ in methods))
    agg = {m: [] for m in methods}
    for name in names:
        row = f'{name:<28}'
        for m in methods:
            base, _, cons = m.partition('+')
            r = sheet_eval(name, METHODS[base](name), consistency=cons == 'repeats')
            agg[m].append(r)
            row += f'{r["f1"] * 100:14.1f}{r["same"] * 100:10.0f}{r["exact"] * 100:10.0f}'
        print(row)
    print(f'{"mean":<28}' + ''.join(
        f'{np.mean([r["f1"] for r in agg[m]]) * 100:14.1f}{np.mean([r["same"] for r in agg[m]]) * 100:10.0f}'
        f'{np.mean([r["exact"] for r in agg[m]]) * 100:10.0f}' for m in methods))


def inject(names, seed=0, miss=0.05, extra=0.03, slip=0.03):
    """The repeated-bars check on its own: the true notes with random transcription mistakes
    (a missed note, an extra note a step away, an onset an eighth early or late), each repeat
    getting different ones, as described by users. Real audio evidence from the accompaniment."""
    rng = np.random.default_rng(seed)
    rows = []
    for name in names:
        ref = truth(name)['notes']
        est = []
        for n in ref:
            r = rng.random()
            if r < miss:
                continue
            m = dict(n)
            if r < miss + slip:
                d = rng.choice([-1, 1]) * 60 / truth(name)['bpm'] / 2
                m['start'] += d
                m['end'] += d
            est.append(m)
            if rng.random() < extra:
                est.append(dict(n, pitch=n['pitch'] + int(rng.choice([-2, -1, 1, 2]))))
        a = sheet_eval(name, est, consistency=False)
        b = sheet_eval(name, est, consistency=True)
        rows.append((name, a, b))
        print(f'{name:<34} F1 {a["f1"] * 100:5.1f} -> {b["f1"] * 100:5.1f}   bars-same {a["same"] * 100:3.0f} -> '
              f'{b["same"] * 100:3.0f}   bars-exact {a["exact"] * 100:3.0f} -> {b["exact"] * 100:3.0f}   {b["log"]}')
    print(f'{"mean":<34} F1 {np.mean([a["f1"] for _, a, _ in rows]) * 100:5.1f} -> '
          f'{np.mean([b["f1"] for _, _, b in rows]) * 100:5.1f}   bars-exact '
          f'{np.mean([a["exact"] for _, a, _ in rows]) * 100:3.0f} -> {np.mean([b["exact"] for _, _, b in rows]) * 100:3.0f}')


def score(names, methods):
    rows = {}
    for m in methods:
        res = []
        for name in names:
            est = METHODS[m](name)
            ref = truth(name)['notes']
            res.append((f1(ref, est), f1(ref, est, offsets=True)))
        rows[m] = res
    w = max(len(n) for n in names)
    print(f'{"piece":<{w}} ' + ' '.join(f'{m[:14]:>15}' for m in methods))
    for i, name in enumerate(names):
        print(f'{name:<{w}} ' + ' '.join(f'{rows[m][i][0][2] * 100:6.1f}/{rows[m][i][1][2] * 100:5.1f}  '
                                          for m in methods))
    print(f'{"mean F1 / +off":<{w}} ' + ' '.join(
        f'{np.mean([r[0][2] for r in rows[m]]) * 100:6.1f}/{np.mean([r[1][2] for r in rows[m]]) * 100:5.1f}  '
        for m in methods))
    print(f'{"mean P / R":<{w}} ' + ' '.join(
        f'{np.mean([r[0][0] for r in rows[m]]) * 100:6.1f}/{np.mean([r[0][1] for r in rows[m]]) * 100:5.1f}  '
        for m in methods))
    return rows


def main():
    args = sys.argv[1:]
    cmd = args[0] if args else 'score'
    rest = args[1:]
    only = [a for a in rest if (BENCH / a).exists()]
    names = pieces(only)
    if cmd != 'prepare':
        names = [n for n in names if (CACHE / n / 'pitch.npz').exists()]
    if cmd == 'inject':
        inject(names)
        return
    if cmd == 'sheet':
        ms = [a for a in rest if a.partition('+')[0] in METHODS] or ['fast', 'fast+repeats', 'fused', 'fused+repeats']
        sheet(names, ms)
        return
    if cmd == 'analyze':
        for m in [a for a in rest if a in METHODS] or ['fast']:
            analyze(names, m)
        return
    if cmd == 'prepare':
        views = int(next((a.split('=')[1] for a in rest if a.startswith('--views=')), 3))
        prepare(names, views)
    else:
        ms = [a for a in rest if a in METHODS] or ['clean', 'fast', 'mix_only', 'fused']
        score(names, ms)


if __name__ == '__main__':
    main()
