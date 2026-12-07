"""Render the ground-truth pieces under harder conditions for the accuracy benchmark.

Conditions (ground truth is always the piano notes only):
  clean    FluidR3 grand piano (the original render)
  timgm    a different, thinner piano sample set (TimGM6mb)
  room     reverb + band-limiting + hiss + 96 kbps MP3 round trip (phone/room recording)
  bleed    piano + quiet strings pad, bass and drums (what is left after imperfect separation)
  heavy    louder bleed (-6 dB) + room processing (live band recording, poor separation)
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

GT = Path(f'{DEV}/testdata/gt')
OUT = Path(f'{DEV}/testdata/bench')
SF_MAIN = '/usr/share/sounds/sf2/FluidR3_GM.sf2'
SF_ALT = '/usr/share/sounds/sf2/TimGM6mb.sf2'
SR = 44100


def render(midi: Path, wav: Path, sf2: str, extra=()):
    subprocess.run(['fluidsynth', '-ni', '-g', '0.8', '-r', str(SR), *extra, '-F', str(wav), sf2, str(midi)],
                   check=True, capture_output=True)


def load(path):
    a, sr = sf.read(str(path), dtype='float32', always_2d=True)
    assert sr == SR
    return a


def bleed_midi(src: Path, dst: Path, seed: int):
    rng = np.random.default_rng(seed)
    pm = pretty_midi.PrettyMIDI(str(src))
    piano_notes = [n for i in pm.instruments for n in i.notes]
    end = pm.get_end_time()
    strings = pretty_midi.Instrument(program=48)
    bass = pretty_midi.Instrument(program=33)
    drums = pretty_midi.Instrument(program=0, is_drum=True)
    # pad and bass follow the piano harmony per half-second window
    t = 0.0
    while t < end:
        win = [n for n in piano_notes if n.start < t + 1.0 and n.end > t]
        if win:
            low = min(n.pitch for n in win)
            bass.notes.append(pretty_midi.Note(70, max(28, low - 12 if low > 40 else low), t, t + 0.95))
            pcs = sorted({n.pitch % 12 for n in win})[:3]
            for pc in pcs:
                strings.notes.append(pretty_midi.Note(45, 60 + pc, t, t + 1.0))
        t += 1.0
    beat = 0.5
    t = 0.0
    k = 0
    while t < end:
        drums.notes.append(pretty_midi.Note(int(rng.integers(55, 70)), 42, t, t + 0.05))  # hi-hat
        if k % 4 == 0:
            drums.notes.append(pretty_midi.Note(80, 36, t, t + 0.1))  # kick
        if k % 4 == 2:
            drums.notes.append(pretty_midi.Note(70, 38, t, t + 0.1))  # snare
        t += beat
        k += 1
    out = pretty_midi.PrettyMIDI()
    out.instruments.extend([strings, bass, drums])
    out.write(str(dst))


def mp3_roundtrip(a: np.ndarray, tmp: Path) -> np.ndarray:
    wav, mp3 = tmp.with_suffix('.in.wav'), tmp.with_suffix('.mp3')
    sf.write(str(wav), a, SR)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(wav), '-b:a', '96k', str(mp3)], check=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(mp3), '-ar', str(SR), '-ac', '2', str(wav)], check=True)
    b = load(wav)
    wav.unlink(); mp3.unlink()
    n = min(len(a), len(b))
    return b[:n]


def heavy(names):
    """Derived from the bleed accompaniment at -6 dB plus the room chain (run after main())."""
    from scipy.signal import butter, sosfilt

    meta = json.load(open(GT / 'meta.json'))
    (OUT / 'heavy').mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(names):
        mid = GT / f'{name}.mid'
        room_piano = OUT / 'heavy' / f'{name}.p.wav'
        render(mid, room_piano, SF_MAIN, ['-R', '1', '-o', 'synth.reverb.room-size=0.8', '-o', 'synth.reverb.level=0.7'])
        piano = load(room_piano); room_piano.unlink()
        bm, bw = OUT / 'heavy' / f'{name}.acc.mid', OUT / 'heavy' / f'{name}.acc.wav'
        bleed_midi(mid, bm, idx + 100)
        render(bm, bw, SF_MAIN, ['-R', '1', '-o', 'synth.reverb.room-size=0.8', '-o', 'synth.reverb.level=0.7'])
        acc = load(bw); bw.unlink(); bm.unlink()
        n = max(len(piano), len(acc))
        mix = np.zeros((n, 2), np.float32)
        mix[:len(piano)] += piano
        p_rms = float(np.sqrt(np.mean(piano ** 2)))
        a_rms = float(np.sqrt(np.mean(acc ** 2))) or 1.0
        mix[:len(acc)] += acc * (p_rms / a_rms) * 10 ** (-6 / 20)
        sos = butter(4, [100, 7000], btype='band', fs=SR, output='sos')
        mix = sosfilt(sos, mix, axis=0).astype(np.float32)
        rng = np.random.default_rng(idx + 7)
        rms = float(np.sqrt(np.mean(mix ** 2)))
        mix = mix + rng.normal(0, rms * 10 ** (-30 / 20), mix.shape).astype(np.float32)
        mix = mix / max(1e-6, np.abs(mix).max()) * 0.8
        sf.write(str(OUT / 'heavy' / f'{name}.wav'), mp3_roundtrip(mix, OUT / 'heavy' / name), SR)
        print(name, 'heavy done', flush=True)


def main():
    from scipy.signal import butter, sosfilt

    meta = json.load(open(GT / 'meta.json'))
    for cond in ('clean', 'timgm', 'room', 'bleed'):
        (OUT / cond).mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(meta):
        mid = GT / f'{name}.mid'
        clean = load(GT / f'{name}.wav')
        sf.write(str(OUT / 'clean' / f'{name}.wav'), clean, SR)
        render(mid, OUT / 'timgm' / f'{name}.wav', SF_ALT)
        # room: big reverb from FluidSynth, then EQ, hiss and lossy encoding
        tmp = OUT / 'room' / f'{name}.tmp.wav'
        render(mid, tmp, SF_MAIN, ['-R', '1', '-o', 'synth.reverb.room-size=0.9', '-o', 'synth.reverb.level=0.9',
                                   '-o', 'synth.reverb.width=1.0', '-o', 'synth.reverb.damp=0.2'])
        a = load(tmp); tmp.unlink()
        sos = butter(4, [120, 6500], btype='band', fs=SR, output='sos')
        a = sosfilt(sos, a, axis=0).astype(np.float32)
        rng = np.random.default_rng(idx)
        rms = float(np.sqrt(np.mean(a ** 2)))
        a = a + rng.normal(0, rms * 10 ** (-28 / 20), a.shape).astype(np.float32)
        a = a / max(1e-6, np.abs(a).max()) * 0.8
        sf.write(str(OUT / 'room' / f'{name}.wav'), mp3_roundtrip(a, OUT / 'room' / name), SR)
        # bleed: accompaniment at roughly -14 dB under the piano
        bm = OUT / 'bleed' / f'{name}.acc.mid'
        bw = OUT / 'bleed' / f'{name}.acc.wav'
        bleed_midi(mid, bm, idx)
        render(bm, bw, SF_MAIN)
        acc = load(bw); bw.unlink(); bm.unlink()
        n = max(len(clean), len(acc))
        mix = np.zeros((n, 2), np.float32)
        mix[:len(clean)] += clean
        p_rms = float(np.sqrt(np.mean(clean ** 2)))
        a_rms = float(np.sqrt(np.mean(acc ** 2))) or 1.0
        mix[:len(acc)] += acc * (p_rms / a_rms) * 10 ** (-14 / 20)
        mix = mix / max(1e-6, np.abs(mix).max()) * 0.9
        sf.write(str(OUT / 'bleed' / f'{name}.wav'), mix, SR)
        print(name, 'done', flush=True)
    json.dump({k: {'notes': v['notes'], 'duration': v.get('duration')} for k, v in meta.items()},
              open(OUT / 'truth.json', 'w'))


if __name__ == '__main__':
    if sys.argv[1:] == ['heavy']:
        heavy(list(json.load(open(OUT / 'truth.json')).keys()))
    else:
        sys.exit(main())
