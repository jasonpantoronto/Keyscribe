"""Would "render the transcription, compare it with the audio, and fix what does not match" make
the transcription better? (docs/ACCURACY.md, "Render and compare".) It would not; this script is the evidence.

The transcription is rendered with Keyscribe's own sampled piano and fitted to the audio: every
note gets a gain, and one equalisation curve for the whole piece absorbs the difference between
the two pianos (KL divergence, multiplicative updates, on a third-of-a-semitone spectrogram).

    python tests/bench_resynth.py loop        the loop's two moves on the Fast transcription:
                                              drop notes the render does not need, add notes where
                                              the audio is left unexplained
    python tests/bench_resynth.py sections    does a low match in a 2-second section point at a mistake?

Uses the cached transcriptions of bench_piano.py and bench_vp.py. The benchmark pianos are FluidR3
and TimGM ("another piano" than the synthesizer's Salamander) and, in half of the voice + piano
songs, Salamander itself: the best case, where the synthesizer is the very piano in the recording.
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, f'{REPO}/app')
from benchutil import one_key_once  # noqa: E402
from keyscribe.music.synth import PianoSamples  # noqa: E402

FS = 22050
NFFT = 4096
HOP = 512
BPS = 3                       # bands per semitone
M_LO, M_HI = 21, 120
_win = np.hanning(NFFT).astype(np.float32)


def filterbank():
    freqs = np.fft.rfftfreq(NFFT, 1 / FS)
    nb = (M_HI - M_LO) * BPS + 1
    fb = np.zeros((nb, len(freqs)), dtype=np.float32)
    with np.errstate(divide='ignore'):
        m = 69 + 12 * np.log2(freqs / 440.0)
    pos = (m - M_LO) * BPS
    for j, p in enumerate(pos):
        if not np.isfinite(p) or p < 0 or p > nb - 1:
            continue
        lo = int(np.floor(p))
        fr = p - lo
        fb[lo, j] += 1 - fr
        if lo + 1 < nb:
            fb[lo + 1, j] += fr
    keep = fb.sum(1) > 0
    return fb[keep], keep


FB, KEEP = filterbank()


def spec(x):
    """[frames, bands] magnitude; frame j covers samples [j*HOP, j*HOP+NFFT)."""
    if len(x) < NFFT:
        x = np.pad(x, (0, NFFT - len(x)))
    n = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    mag = np.abs(np.fft.rfft(x[idx] * _win, axis=1)).astype(np.float32)
    return mag @ FB.T


def load_audio(path):
    import soundfile as sf
    from keyscribe.audio_io import resample

    a, sr = sf.read(str(path), dtype='float32', always_2d=True)
    return resample(a.mean(1), sr, FS)


class Synth:
    """Single notes of the app's sampled piano at FS, mono."""

    def __init__(self, folder=None):
        self.s = PianoSamples(folder)
        self._src = {}

    def src(self, root_i, layer_i):
        k = (root_i, layer_i)
        if k not in self._src:
            from scipy.signal import resample_poly

            a = self.s.get(root_i, layer_i).mean(1)
            self._src[k] = resample_poly(a, 1, 2).astype(np.float32)
        return self._src[k]

    def note(self, pitch, vel, dur, release=0.28):
        root_i, layer_i, gain = self.s.pick(int(pitch), int(vel))
        src = self.src(root_i, layer_i)
        ratio = 2.0 ** ((pitch - self.s.roots[root_i]) / 12.0)
        length = min(dur + release, (len(src) - 2) / FS / ratio)
        n = int(length * FS)
        if n < 16:
            return np.zeros(16, np.float32)
        pos = np.arange(n) * ratio
        i0 = pos.astype(np.int64)
        fr = (pos - i0).astype(np.float32)
        seg = src[i0] * (1 - fr) + src[i0 + 1] * fr
        k = int(dur * FS)
        if k < n:
            seg[k:] *= np.exp(-np.linspace(0, 7, n - k, dtype=np.float32))
        return seg * gain


def sounding_end(n, pedals):
    """When the string stops: the key release, or the pedal release if the pedal is down then."""
    e = n['end']
    for p in pedals or ():
        if p['start'] <= e < p['end']:
            return p['end']
    return e


class Fit:
    """A ~ EQ * sum_i g_i T_i  (KL, multiplicative updates). T_i: the synth's note i at its place."""

    def __init__(self, audio, notes, synth, pedals=None, max_dur=4.0):
        self.A = spec(audio) + 1e-6
        self.nf, self.nb = self.A.shape
        self.notes = notes
        self.T, self.f0 = [], []
        # a re-struck key ends the earlier note
        nxt = {}
        ends = [0.0] * len(notes)
        for i in sorted(range(len(notes)), key=lambda k: -notes[k]['start']):
            n = notes[i]
            e = min(sounding_end(n, pedals), nxt.get(n['pitch'], 1e9))
            ends[i] = max(e, n['start'] + 0.05)
            nxt[n['pitch']] = n['start']
        for i, n in enumerate(notes):
            dur = min(ends[i] - n['start'], max_dur)
            a = synth.note(n['pitch'], n.get('velocity', 64), dur)
            s = int(round(n['start'] * FS))
            f0 = max(0, s // HOP - NFFT // HOP)
            buf = np.zeros(s - f0 * HOP + len(a) + NFFT, np.float32)
            buf[s - f0 * HOP: s - f0 * HOP + len(a)] = a
            t = spec(buf)
            t = t[: max(0, self.nf - f0)]
            self.T.append(t)
            self.f0.append(f0)
        self.g = np.ones(len(notes), np.float32)
        self.eq = np.ones(self.nb, np.float32)
        self.scale()

    def model(self, skip=None):
        M = np.full_like(self.A, 1e-6)
        for i, (t, f0) in enumerate(zip(self.T, self.f0)):
            if i != skip and len(t):
                M[f0:f0 + len(t)] += self.g[i] * t
        return M

    def scale(self):
        M = self.model()
        self.g *= float(self.A.sum() / M.sum())

    def run(self, iters=30, adapt_eq=True, fit_gains=True):
        for it in range(iters):
            M = self.model()
            R = self.A / (M * self.eq)
            if adapt_eq:
                self.eq *= (R * M).sum(0) / (M.sum(0) + 1e-9)
                self.eq = np.maximum(self.eq, 1e-4)
                R = self.A / (M * self.eq)
            if fit_gains:
                for i, (t, f0) in enumerate(zip(self.T, self.f0)):
                    if len(t):
                        te = t * self.eq
                        self.g[i] *= float((R[f0:f0 + len(t)] * te).sum() / (te.sum() + 1e-9))
        return self

    def explained(self, lo=None, hi=None):
        """1 - |A - model| / |A| per frame range (spectral match, 0..1)."""
        M = self.model() * self.eq
        d = np.abs(self.A - M).sum(1)
        a = self.A.sum(1)
        return d, a


def load_bench(cond, name):
    t = json.load(open(f'{DEV}/testdata/bench/truth.json'))[name]
    audio = load_audio(f'{DEV}/testdata/bench/{cond}/{name}.wav')
    views = [json.load(open(f'{DEV}/bench_cache/tk{k}/{cond}/{name}.json')) for k in range(5)]
    hft = json.load(open(f'{DEV}/bench_cache/hft/{cond}/{name}.json'))
    return one_key_once(t['notes']), audio, views, hft, []


def load_vp(name):
    t = json.load(open(f'{DEV}/testdata/vpbench/{name}/truth.json'))
    c = Path(f'{DEV}/bench_cache/vp/{name}')
    audio = load_audio(c / 'accomp.flac')
    tk = json.load(open(c / 'tk_accomp.json'))
    hft = json.load(open(c / 'hft_accomp.json'))
    hft = hft['notes'] if isinstance(hft, dict) else hft
    mix = json.load(open(c / 'tk_mix.json'))['notes']
    return one_key_once(t['notes']), audio, [tk['notes'], mix], hft, tk['pedals']


def label(est, ref, tol=0.05):
    """True/False per est note (greedy one-to-one), and the indices of unmatched ref notes."""
    used = set()
    out = []
    by = {}
    for j, r in enumerate(ref):
        by.setdefault(int(r['pitch']), []).append(j)
    for n in est:
        best = None
        for j in by.get(int(n['pitch']), ()):
            if j in used:
                continue
            d = abs(ref[j]['start'] - n['start'])
            if d <= tol and (best is None or d < best[0]):
                best = (d, j)
        if best:
            used.add(best[1])
        out.append(best is not None)
    return np.array(out), [j for j in range(len(ref)) if j not in used]


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return float('nan')
    return float(np.mean(a[:, None] > b[None, :]) + 0.5 * np.mean(a[:, None] == b[None, :]))


def f1(ref, est):
    lab, miss = label(est, ref)
    tp = int(lab.sum())
    p = tp / max(1, len(est))
    r = tp / max(1, len(ref))
    return p, r, 2 * p * r / max(1e-9, p + r)


# ---------------------------------------------------------------- the loop's two moves
SUB = 4
def templates(synth, eq, dur=0.35):
    T = {}
    for p in range(21, 109):
        for o in range(SUB):
            a = synth.note(p, 70, dur)
            off = o * HOP // SUB
            lead = (NFFT // HOP) * HOP
            buf = np.zeros(lead + off + len(a) + NFFT, np.float32)
            buf[lead + off: lead + off + len(a)] = a
            t = spec(buf) * eq
            T[(p, o)] = t[: 28]
    return T

def study(ref, audio, est, pedals, synth, tag):
    lab, miss = label(est, ref)
    fit = Fit(audio, est, synth, pedals).run(30)
    g = fit.g / np.median(fit.g)
    M = fit.model() * fit.eq
    res = np.maximum(fit.A - M, 0)
    T = templates(synth, fit.eq)
    typ = np.median([fit.g[i] ** 2 * float(((fit.T[i][:28] * fit.eq) ** 2).sum()) for i in range(len(est)) if len(fit.T[i])])
    clusters = []
    for t in sorted(n['start'] for n in est):
        if not clusters or t - clusters[-1] > 0.03:
            clusters.append(t)
    have = {(int(n['pitch']), i) for n in est for i, c in enumerate(clusters) if abs(n['start'] - c) <= 0.05}
    truth_at = {}
    reach = 0
    for j in miss:
        r = ref[j]
        ci = [i for i, c in enumerate(clusters) if abs(r['start'] - c) <= 0.05]
        if ci:
            truth_at[(int(r['pitch']), ci[0])] = True; reach += 1
    lo, hi = min(n['pitch'] for n in est) - 12, max(n['pitch'] for n in est) + 12
    scores, labels = [], []
    for i, c in enumerate(clusters):
        s = int(round(c * FS)); f = s // HOP; o = (s - f * HOP) * SUB // HOP
        f0 = max(0, f - NFFT // HOP)
        seg = res[f0: f0 + 28]
        for p in range(max(21, lo), min(108, hi) + 1):
            if (p, i) in have:
                continue
            t = T[(p, o)][: len(seg)]
            num = float((seg * t).sum()); den = float((t * t).sum()) + 1e-9
            scores.append(num * num / den / typ); labels.append((p, i) in truth_at)
    scores = np.array(scores); labels = np.array(labels)
    return dict(tag=tag, n=len(est), fp=int((~lab).sum()), fn=len(miss), reach=reach, g=g, lab=lab, scores=scores, labels=labels, nref=len(ref))

def report(rs, title):
    g = np.concatenate([r['g'] for r in rs]); lab = np.concatenate([r['lab'] for r in rs])
    sc = np.concatenate([r['scores'] for r in rs]); lb = np.concatenate([r['labels'] for r in rs])
    K = int(lb.sum())
    order = np.argsort(-sc)
    topk = int(lb[order[:K]].sum()) if K else 0
    # threshold that recovers half of the reachable missed notes: how many wrong notes come with them?
    wrong_half = None
    if K:
        th = np.sort(sc[lb])[::-1][max(0, (K + 1) // 2 - 1)]
        wrong_half = int(((sc >= th) & ~lb).sum())
    tp = int(lab.sum()); nref = sum(r['nref'] for r in rs); n = len(lab)
    f_base = 2 * tp / (n + nref)
    def f_after(th_rm):
        keep = g >= th_rm
        return 2 * int((lab & keep).sum()) / (int(keep.sum()) + nref)
    print(f"{title:26} notes {n} false {int((~lab).sum())} missed {sum(r['fn'] for r in rs)} (at a known onset: {K})"
          f" | drop: AUC {auc(g[lab], g[~lab]):.2f}, F1 {f_base*100:.2f} -> {f_after(0.05)*100:.2f} / {f_after(0.15)*100:.2f}"
          f" | add: {len(sc)} candidates, AUC {auc(sc[lb], sc[~lb]):.3f}, of the top {K}: {topk} right; to recover half: {wrong_half} wrong notes added", flush=True)


# ---------------------------------------------------------------- section match
def windows(ref, audio, est, pedals, W=2.0, inject=0.0, seed=0):
    rng = np.random.default_rng(seed)
    if inject:
        e2 = []
        for n in est:
            r = rng.random()
            if r < inject: continue
            e2.append(n)
            if rng.random() < inject * 0.6:
                e2.append(dict(n, pitch=n['pitch'] + int(rng.choice([-2, -1, 1, 2]))))
        est = e2
    lab, miss = label(est, ref)
    fit = Fit(audio, est, Synth(), pedals).run(30)
    d, a = fit.explained()
    fw = int(W * FS / HOP)
    nw = len(d) // fw
    match = np.array([1 - d[i * fw:(i + 1) * fw].sum() / (a[i * fw:(i + 1) * fw].sum() + 1e-9) for i in range(nw)])
    err = np.zeros(nw, int)
    for n, l in zip(est, lab):
        if not l and int(n['start'] / W) < nw: err[int(n['start'] / W)] += 1
    for j in miss:
        if int(ref[j]['start'] / W) < nw: err[int(ref[j]['start'] / W)] += 1
    loud = np.array([a[i * fw:(i + 1) * fw].sum() for i in range(nw)]); ok = loud > 0.05 * np.median(loud)
    return match[ok], err[ok]

NAMES = ['ballad_44', 'jig_68', 'maple_leaf', 'polonaise_34', 'polonaise2_34', 'polonaise3_34', 'mazurka_34']
VP = ['pop_arp_hard', 'pop_alberti_hard', 'lied_das_wandern_hard', 'lied_frühlingslied_hard', 'pop_ballad_hard',
      'lied_o_lass_mich_dein_ged_hard']


def vp_groups():
    g = {'voice+piano, same piano as the synth': [], 'voice+piano, another piano': []}
    for name in VP:
        rend = json.load(open(f'{DEV}/testdata/vpbench/{name}/truth.json'))['renderer']
        g['voice+piano, same piano as the synth' if rend == 'salamander' else 'voice+piano, another piano'].append(name)
    return g


def cmd_loop():
    synth = Synth()
    for cond in ('clean', 'timgm', 'room', 'heavy'):
        rs = []
        for name in NAMES:
            ref, audio, views, hft, pedals = load_bench(cond, name)
            rs.append(study(ref, audio, views[0], pedals, synth, name))
        report(rs, cond)
    for title, names in vp_groups().items():
        rs = []
        for name in names:
            ref, audio, views, hft, pedals = load_vp(name)
            rs.append(study(ref, audio, views[0], pedals, synth, name))
        report(rs, title)


def cmd_sections():
    import numpy as np

    for inject in (0.0, 0.05):
        sets = [(c, [load_bench(c, n) for n in NAMES]) for c in ('clean', 'timgm', 'room', 'heavy')]
        sets += [(t, [load_vp(n) for n in names]) for t, names in vp_groups().items()]
        for title, items in sets:
            M, E = [], []
            for ref, audio, views, hft, pedals in items:
                m, e = windows(ref, audio, views[0], pedals, inject=inject)
                M.append(m)
                E.append(e)
            # the match is ranked within a piece, since its level depends on the piano and the room
            Mz = np.concatenate([(m - m.mean()) / (m.std() + 1e-9) for m in M])
            Ec = np.concatenate(E)
            print(f'mistakes added {inject:.0%}  {title:38} sections {len(Ec):4d}, with a mistake {int((Ec > 0).sum()):4d} | '
                  f'mean match {np.concatenate(M).mean() * 100:3.0f}% | AUC (low match -> mistake) '
                  f'{auc(-Mz[Ec > 0], -Mz[Ec == 0]):.2f}', flush=True)


if __name__ == '__main__':
    {'loop': cmd_loop, 'sections': cmd_sections}[sys.argv[1] if len(sys.argv) > 1 else 'loop']()
