"""Build the voice + piano benchmark (see docs/TESTING.md and docs/ACCURACY.md).

Each piece is a song accompaniment with a sung melody:
  * strophic Lieder from the OpenScore Lieder Corpus (CC0), repeats written out, and
  * pop-style accompaniments whose 4-bar sections repeat exactly, except for planned variations.
The piano is rendered with pedal (Salamander samples or FluidR3), the melody with a small singing
synthesizer, and both are mixed with a little room. Ground truth keeps the key-release note ends,
the hand of every note, the beat grid and which bars are identical in the score.

Writes testdata/vpbench/<name>/{mix,piano,voice}.wav and truth.json.
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(REPO / 'app'))
sys.path.insert(0, str(Path(__file__).parent))
from keyscribe.music.synth import PianoSamples, render  # noqa: E402
from voicesynth import sing, sing_world  # noqa: E402
SPEECH = [Path(f'{DEV}/dl/voice/198-209-0000.ogg'), Path(f'{DEV}/dl/voice/5703-47212-0000.ogg')]

SR = 44100
OUT = Path(f'{DEV}/testdata/vpbench')
LIEDER = Path(f'{DEV}/dl/When-in-Rome/Corpus/OpenScore-LiederCorpus')
SF2 = '/usr/share/sounds/sf2/FluidR3_GM.sf2'
MAX_SECONDS = 62.0

# (file, quarter-note bpm or None for the default of the metre, male voice, renderer)
LIEDER_PIECES = [
    ('Schubert,_Franz/Die_schöne_Müllerin,_D.795/01_Das_Wandern/score.mxl', None, True, 'salamander'),
    ('Hensel,_Fanny_(Mendelssohn)/6_Lieder,_Op.7/2_Erwin/score.mxl', 84, False, 'fluid'),
    ('Kinkel,_Johanna/6_Lieder,_Op.15/2_Du_nah’st!/score.mxl', None, False, 'salamander'),
    ('Mayer,_Emilie/3_Lieder,_Op.7/2_O_lass_mich_dein_gedenken/score.mxl', 72, False, 'fluid'),
    ('Lang,_Josephine/6_Lieder,_Op.13/3_Aus_der_Ferne/score.mxl', 104, False, 'salamander'),
    ('Schubert,_Franz/Die_schöne_Müllerin,_D.795/20_Des_Baches_Wiegenlied/score.mxl', 96, True, 'fluid'),
    ('Reichardt,_Louise/Sechs_Lieder_von_Novalis,_Op.4/2_Frühlingslied/score.mxl', None, False, 'salamander'),
]
DEFAULT_BPM = {(2, 4): 84, (4, 4): 76, (3, 4): 96, (6, 8): 96, (3, 8): 78, (2, 2): 112, (12, 8): 96, (9, 8): 96}


def F(*a):
    return Fraction(*a).limit_denominator(960)


# ---------------------------------------------------------------- score sources
def lieder_score(rel: str, bpm: float | None):
    import music21 as m21

    s = m21.converter.parse(str(LIEDER / rel))
    try:
        s = s.expandRepeats()
    except Exception as exc:  # some scores have repeat structures music21 can't expand
        print('  (repeats not expanded:', exc, ')')
    parts = list(s.parts)
    staves = [p for p in parts if isinstance(p, m21.stream.PartStaff)]
    voice = [p for p in parts if not isinstance(p, m21.stream.PartStaff)][0]
    rh, lh = staves[-2], staves[-1]
    ts = s.recurse().getElementsByClass(m21.meter.TimeSignature).first()
    num, den = (ts.numerator, ts.denominator) if ts else (4, 4)
    bar_ql = F(ts.barDuration.quarterLength) if ts else F(4)
    bpm = float(bpm or DEFAULT_BPM.get((num, den), 84))
    first = rh.getElementsByClass('Measure').first()
    pickup = F(first.paddingLeft) if first is not None else F(0)
    pickup = (bar_ql - pickup) % bar_ql if pickup else F(0)
    notes = []
    for staff, part in (('rh', rh), ('lh', lh)):
        st = part.stripTies()
        for el in st.recurse().notes:
            if el.duration.isGrace or el.quarterLength <= 0:
                continue
            on = F(el.getOffsetInHierarchy(st))
            dur = F(el.quarterLength)
            for p in el.pitches:
                notes.append(dict(on=on, dur=dur, pitch=int(p.midi), staff=staff,
                                  vel=int(el.volume.velocity or 0) or None))
    vocal = []
    st = voice.stripTies()
    for el in st.recurse().notes:
        if el.duration.isGrace or el.quarterLength <= 0 or not hasattr(el, 'pitch'):
            continue
        lyr = el.lyric or ''
        vocal.append(dict(on=F(el.getOffsetInHierarchy(st)), dur=F(el.quarterLength), pitch=int(el.pitch.midi),
                          lyric=lyr))
    return dict(ts=(num, den), bar_ql=bar_ql, bpm=bpm, pickup=pickup, notes=notes, vocal=vocal)


CHORDS = {  # scale degree -> (root offset from tonic, quality)
    'I': (0, 'maj'), 'ii': (2, 'min'), 'iii': (4, 'min'), 'IV': (5, 'maj'), 'V': (7, 'maj'), 'vi': (9, 'min'),
}


def chord_pcs(tonic: int, deg: str):
    r, q = CHORDS[deg]
    third = 4 if q == 'maj' else 3
    return (tonic + r) % 12, [(tonic + r) % 12, (tonic + r + third) % 12, (tonic + r + 7) % 12]


def nearest(pc: int, around: int) -> int:
    best = around - ((around - pc) % 12)
    return best + 12 if around - best > 6 else best


def pop_score(seed: int, style: str):
    """24 bars: A A A' B B B' (4 bars each) with the accompaniment pattern ``style``."""
    rng = np.random.default_rng(seed)
    tonic = int(rng.choice([0, 2, 5, 7, 10, 3]))
    progs = [['I', 'V', 'vi', 'IV'], ['vi', 'IV', 'I', 'V'], ['I', 'vi', 'IV', 'V'], ['I', 'IV', 'vi', 'V']]
    pa, pb = progs[seed % 4], progs[(seed + 1) % 4]
    compound = style == 'sixeight'
    num, den = (6, 8) if compound else (4, 4)
    bar = F(3) if compound else F(4)
    bpm = {'arp': 92, 'block': 100, 'alberti': 88, 'ballad': 72, 'sixeight': 96}[style]
    notes, vocal = [], []

    def add(staff, on, dur, pitch, vel):
        notes.append(dict(on=F(on), dur=F(dur), pitch=int(pitch), staff=staff, vel=int(vel)))

    def bar_pattern(b0, deg, variant=False):
        root, pcs = chord_pcs(tonic, deg)
        r_bass = nearest(root, 43)
        tri = sorted(nearest(pc, 67) for pc in pcs)
        if style == 'arp':
            add('lh', b0, 4, r_bass, 62)
            add('lh', b0, 4, r_bass + 7, 56)
            seq = [tri[0], tri[1], tri[2], tri[0] + 12, tri[2], tri[1], tri[0], tri[1]]
            if variant:
                seq = [tri[0], tri[1], tri[2], tri[0] + 12, tri[1] + 12, tri[2] + 12, tri[0] + 24, tri[2] + 12]
            for i, p in enumerate(seq):
                add('rh', b0 + F(i) / 2, F(1, 2), p, 66 + (6 if i % 2 == 0 else 0))
        elif style == 'block':
            for o in (0, 2):
                add('lh', b0 + o, 1, r_bass, 70)
                add('lh', b0 + o, 1, r_bass - 12, 64)
            add('lh', b0 + F(7, 2), F(1, 2), r_bass + 7, 58)
            hits = [(0, 1), (F(3, 2), 1), (F(5, 2), F(1, 2)), (3, 1)]
            if variant:
                hits = [(0, F(1, 2)), (F(1, 2), F(1, 2)), (1, F(1, 2)), (F(3, 2), F(1, 2)), (2, 2)]
            for o, d in hits:
                for p in tri:
                    add('rh', b0 + o, d, p, 72 if o == 0 else 64)
        elif style == 'alberti':
            lo = [r_bass + 12, r_bass + 19, r_bass + 16, r_bass + 19] * 2
            for i, p in enumerate(lo):
                add('lh', b0 + F(i) / 2, F(1, 2), p, 58)
            if variant:
                for i, p in enumerate([tri[2], tri[1], tri[0], tri[1]]):
                    add('rh', b0 + i, 1, p + 12, 68)
            else:
                for p in tri:
                    add('rh', b0, 2, p, 64)
                    add('rh', b0 + 2, 2, p, 60)
        elif style == 'ballad':
            seq = [r_bass, r_bass + 7, r_bass + 12, r_bass + 16, r_bass + 19, r_bass + 16, r_bass + 12, r_bass + 7]
            for i, p in enumerate(seq):
                add('lh', b0 + F(i) / 2, F(1, 2), p, 56)
            for p in tri:
                add('rh', b0, 4 if not variant else 2, p + 5 if p < 64 else p, 60)
            if variant:
                add('rh', b0 + 2, 1, tri[2] + 12, 66)
                add('rh', b0 + 3, 1, tri[1] + 12, 62)
        elif style == 'sixeight':
            seq = [r_bass, r_bass + 7, r_bass + 12, r_bass + 16, r_bass + 12, r_bass + 7]
            for i, p in enumerate(seq):
                add('lh', b0 + F(i) / 2, F(1, 2), p, 58)
            for o in (0, F(3, 2)):
                for p in tri:
                    add('rh', b0 + o, F(3, 2) if not variant or o == 0 else F(1, 2), p, 64)
            if variant:
                add('rh', b0 + 2, F(1, 2), tri[1], 60)
                add('rh', b0 + F(5, 2), F(1, 2), tri[2], 62)

    def melody(b0, degs, phrase_seed):
        prng = np.random.default_rng(phrase_seed)
        rhythms = [[(0, 1), (1, 1), (2, 2)], [(0, F(3, 2)), (F(3, 2), F(1, 2)), (2, 1), (3, 1)],
                   [(0, 2), (2, 1), (3, 1)], [(F(1, 2), F(1, 2)), (1, 1), (2, F(3, 2)), (F(7, 2), F(1, 2))]]
        if compound:
            rhythms = [[(0, 1), (1, F(1, 2)), (F(3, 2), F(3, 2))], [(0, F(3, 2)), (F(3, 2), 1), (F(5, 2), F(1, 2))]]
        cur = 69 + tonic % 12 - (12 if tonic % 12 > 4 else 0)
        for i, deg in enumerate(degs):
            _, pcs = chord_pcs(tonic, deg)
            for o, d in rhythms[int(prng.integers(len(rhythms)))]:
                cands = [nearest(pc, cur) for pc in pcs] + [cur + s for s in (-2, -1, 1, 2)]
                cands = [c for c in cands if 60 <= c <= 79]
                cur = int(prng.choice(cands)) if cands else cur
                vocal.append(dict(on=F(b0 + i * bar + o), dur=F(d) * F(9, 10), pitch=cur, lyric='la'))

    sections = [('A', pa, False), ('A', pa, False), ('A', pa, True), ('B', pb, False), ('B', pb, False),
                ('B', pb, True)]
    for s_i, (name, prog, var) in enumerate(sections):
        b0 = s_i * 4 * bar
        for i, deg in enumerate(prog):
            bar_pattern(b0 + i * bar, deg, variant=var and i == 3)
        melody(b0, prog, phrase_seed=seed * 10 + (0 if name == 'A' else 1))
    return dict(ts=(num, den), bar_ql=bar, bpm=float(bpm), pickup=F(0), notes=notes, vocal=vocal,
                pedal_every=bar if style != 'block' else None)


# ---------------------------------------------------------------- performance + truth
def perform(score: dict, seed: int, max_seconds: float | None = MAX_SECONDS):
    """Score -> timed notes (with key-release ends), pedals, vocal notes, beats and repeat groups."""
    rng = np.random.default_rng(seed)
    spq = 60.0 / score['bpm']
    bar = score['bar_ql']
    pickup = score['pickup']
    t_off = 0.6  # lead-in silence
    end_ql = max(n['on'] + n['dur'] for n in score['notes'])
    if max_seconds:
        end_ql = min(end_ql, F(max_seconds / spq))
    # cut at a bar line
    n_bars = int((end_ql - pickup) // bar) if end_ql > pickup else 0
    end_ql = pickup + n_bars * bar
    to_t = lambda q: t_off + float(q) * spq  # noqa: E731
    notes = []
    for n in score['notes']:
        if n['on'] >= end_ql:
            continue
        dur = min(n['dur'], end_ql - n['on'])
        start = to_t(n['on']) + rng.normal(0, 0.008)
        hold = float(dur) * spq * (0.9 if dur <= 1 else 0.95)
        end = start + max(0.06, hold - 0.02)
        vel = n.get('vel') or (64 if n['staff'] == 'rh' else 58)
        vel = int(np.clip(vel + rng.normal(0, 5) + (6 if (n['on'] - pickup) % bar == 0 else 0), 25, 115))
        bar_i = int((n['on'] - pickup) // bar) if n['on'] >= pickup else -1
        notes.append(dict(start=round(start, 4), end=round(end, 4), pitch=n['pitch'], velocity=vel,
                          staff=n['staff'], on_ql=str(n['on']), dur_ql=str(dur), bar=bar_i))
    notes.sort(key=lambda n: (n['start'], n['pitch']))
    # sustain pedal: one press per bar (or per given span), changed just after each new harmony
    pedals = []
    every = score.get('pedal_every', bar)
    if every:
        q = pickup if pickup else F(0)
        while q < end_ql:
            a, b = to_t(q) + 0.06, to_t(min(q + every, end_ql)) - 0.02
            if b - a > 0.2:
                pedals.append(dict(start=round(a, 4), end=round(b, 4)))
            q += every
    vocal = []
    for v in score['vocal']:
        if v['on'] >= end_ql:
            continue
        s = to_t(v['on']) + rng.normal(0, 0.015)
        vocal.append(dict(start=round(s, 4), end=round(s + float(min(v['dur'], end_ql - v['on'])) * spq * 0.95, 4),
                          pitch=v['pitch'], lyric=v.get('lyric', '')))
    num, den = score['ts']
    beat_ql = F(3, 2) if den == 8 and num % 3 == 0 else F(4, den)
    beats, downbeats = [], []
    q = F(0)
    while q <= end_ql:
        beats.append(round(to_t(q), 4))
        if q >= pickup and (q - pickup) % bar == 0:
            downbeats.append(round(to_t(q), 4))
        q += beat_ql
    # bars that are identical in the score (pitches, positions, lengths and hands)
    content: dict[int, set] = {}
    for n in score['notes']:
        if n['on'] < pickup or n['on'] >= end_ql:
            continue
        b = int((n['on'] - pickup) // bar)
        content.setdefault(b, set()).add((n['pitch'], n['on'] - pickup - b * bar, n['dur'], n['staff']))
    groups: dict[frozenset, list] = {}
    for b, c in content.items():
        groups.setdefault(frozenset(c), []).append(b)
    repeat_groups = sorted(sorted(g) for g in groups.values() if len(g) > 1)
    duration = to_t(end_ql) + 2.0
    return dict(notes=notes, pedals=pedals, vocal=vocal, beats=beats, downbeats=downbeats, bpm=score['bpm'],
                ts=[num, den], bar_ql=str(bar), beat_ql=str(beat_ql), pickup_ql=str(pickup), t0=t_off,
                n_bars=n_bars, repeat_groups=repeat_groups, duration=round(duration, 3))


def render_fluid(truth: dict, path: Path):
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(program=0)
    for n in truth['notes']:
        inst.notes.append(pretty_midi.Note(n['velocity'], n['pitch'], n['start'], n['end']))
    for p in truth['pedals']:
        inst.control_changes.append(pretty_midi.ControlChange(64, 127, p['start']))
        inst.control_changes.append(pretty_midi.ControlChange(64, 0, p['end']))
    pm.instruments.append(inst)
    with tempfile.TemporaryDirectory() as td:
        mid = Path(td) / 'p.mid'
        wav = Path(td) / 'p.wav'
        pm.write(str(mid))
        subprocess.run(['fluidsynth', '-ni', '-g', '0.7', '-r', str(SR), '-F', str(wav), SF2, str(mid)],
                       check=True, capture_output=True)
        a, _ = sf.read(str(wav), dtype='float32', always_2d=True)
    return a


def room(x: np.ndarray, seed: int, wet: float = 0.12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(0.9 * SR)
    ir = rng.normal(0, 1, n) * np.exp(-np.arange(n) / (0.18 * SR))
    ir[0] = 0
    ir /= np.sqrt(np.sum(ir ** 2))
    from scipy.signal import fftconvolve

    out = np.stack([x[:, c] + wet * fftconvolve(x[:, c], ir)[: len(x)] for c in range(x.shape[1])], axis=1)
    return out.astype(np.float32)


def compress(x: np.ndarray, threshold_db: float = -18.0, ratio: float = 3.0) -> np.ndarray:
    """A plain bus compressor (10 ms attack, 120 ms release), as on most released songs."""
    env = np.abs(x).max(1)
    a, r = np.exp(-1 / (0.010 * SR)), np.exp(-1 / (0.120 * SR))
    from scipy.signal import lfilter

    # peak follower: fast rise, slow fall (approximated with two one-pole filters)
    rise = lfilter([1 - a], [1, -a], env)
    fol = np.maximum(rise, lfilter([1 - r], [1, -r], env))
    db = 20 * np.log10(fol + 1e-9)
    over = np.maximum(0.0, db - threshold_db)
    gain = 10 ** (-over * (1 - 1 / ratio) / 20)
    return (x * gain[:, None]).astype(np.float32)


def mp3_roundtrip(x: np.ndarray, kbps: int = 128) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        w, m = Path(d) / 'a.wav', Path(d) / 'a.mp3'
        sf.write(str(w), x, SR, subtype='PCM_16')
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(w), '-b:a', f'{kbps}k', str(m)], check=True)
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(m), '-ar', str(SR), str(w)], check=True)
        y, _ = sf.read(str(w), dtype='float32', always_2d=True)
    # the encoder adds a little delay at the start: align with the original
    lag = int(np.argmax(np.correlate(y[:SR * 2, 0], x[:SR * 2, 0], 'full')) - (min(len(y), SR * 2) - 1))
    if lag > 0:
        y = y[lag:]
    y = np.pad(y, ((0, max(0, len(x) - len(y))), (0, 0)))[:len(x)]
    return y


def build(name: str, score: dict, seed: int, male: bool, renderer: str, voice_db: float = 2.0,
          max_seconds: float | None = MAX_SECONDS, hard: bool = False):
    """hard: a mix like a released song: the voice 6 dB over the piano with a long reverb of its
    own, bus compression and an MP3 at 128 kbit/s. The separation then leaves the piano muffled."""
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    truth = perform(score, seed, max_seconds)
    n = int(truth['duration'] * SR)
    if renderer == 'fluid':
        piano = render_fluid(truth, d)
    else:
        piano = render([(x['start'], x['end'], x['pitch'], x['velocity']) for x in truth['notes']],
                       [(p['start'], p['end']) for p in truth['pedals']], truth['duration'], PianoSamples())
    piano = np.pad(piano, ((0, max(0, n - len(piano))), (0, 0)))[:n]
    vocal_notes = [dict(v, pitch=v['pitch'] - (12 if male and v['pitch'] > 64 else 0)) for v in truth['vocal']]
    try:
        voice = sing_world(vocal_notes, truth['duration'], SPEECH, seed=seed, male=male)
    except ImportError:
        print('  (pyworld missing: falling back to the additive voice, which separation does not recognise)')
        voice = sing(vocal_notes, truth['duration'], seed=seed, male=male)
    voice = np.stack([voice, voice], axis=1)[:n]
    rp = np.sqrt(np.mean(piano ** 2)) + 1e-9
    rv = np.sqrt(np.mean(voice[np.abs(voice).max(1) > 1e-4] ** 2)) + 1e-9
    voice *= (rp / rv) * 10 ** ((6.0 if hard else voice_db) / 20)
    if hard:
        wet_voice = room(voice, seed + 1, wet=0.45)
        mix = room(piano, seed) + wet_voice
        mix = compress(mix / (np.max(np.abs(mix)) / 0.9))
        mix = mp3_roundtrip(mix / (np.max(np.abs(mix)) / 0.95))
    else:
        mix = room(piano + voice, seed)
    peak = np.max(np.abs(mix)) / 0.9
    for arr, fn in ((mix / peak, 'mix'), (room(piano, seed) / peak, 'piano'), (voice / peak, 'voice')):
        sf.write(str(d / f'{fn}.wav'), arr.astype(np.float32), SR, subtype='PCM_16')
    truth['vocal'] = vocal_notes
    truth['renderer'] = renderer
    (d / 'truth.json').write_text(json.dumps(truth, indent=1))
    print(f'{name}: {len(truth["notes"])} notes, {truth["n_bars"]} bars, {truth["duration"]:.0f} s, '
          f'{len(truth["repeat_groups"])} groups of identical bars', flush=True)


HARD = {'lied_das_wandern', 'lied_frühlingslied', 'pop_arp', 'pop_ballad', 'pop_alberti', 'lied_o_lass_mich_dein_ged'}


def main():
    only = set(sys.argv[1:])
    hard_only = '--hard' in only
    only.discard('--hard')
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (rel, bpm, male, renderer) in enumerate(LIEDER_PIECES):
        name = 'lied_' + rel.split('/')[-2].split('_', 1)[-1].lower().replace(',', '').replace('’', '')[:20]
        if not (only and name not in only) and not hard_only:
            build(name, lieder_score(rel, bpm), 100 + i, male, renderer)
        if name in HARD and (not only or name in only):
            build(name + '_hard', lieder_score(rel, bpm), 100 + i, male, renderer, hard=True)
    for i, style in enumerate(['arp', 'block', 'alberti', 'ballad', 'sixeight']):
        name = f'pop_{style}'
        args = (pop_score(7 + i, style), 200 + i, i % 2 == 1, 'salamander' if i % 2 == 0 else 'fluid')
        if not (only and name not in only) and not hard_only:
            build(name, *args, max_seconds=None)
        if name in HARD and (not only or name in only):
            build(name + '_hard', *args, max_seconds=None, hard=True)


if __name__ == '__main__':
    main()
