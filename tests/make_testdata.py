"""Render ground-truth test pieces to audio with FluidSynth (piano soundfont)."""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json, subprocess, sys
from pathlib import Path
import music21 as m21
import pretty_midi

OUT = Path(f'{DEV}/testdata/gt'); OUT.mkdir(parents=True, exist_ok=True)
SF2 = '/usr/share/sounds/sf2/FluidR3_GM.sf2'

def composed_ballad():
    # 4/4, 76 bpm, G major ballad: LH broken chords, RH melody
    s = m21.stream.Score()
    rh, lh = m21.stream.Part(), m21.stream.Part()
    rh.append(m21.tempo.MetronomeMark(number=76)); rh.append(m21.meter.TimeSignature('4/4')); rh.append(m21.key.Key('G'))
    lh.append(m21.meter.TimeSignature('4/4')); lh.append(m21.key.Key('G'))
    prog = [('G2','D3','G3','B3'), ('E2','B2','E3','G3'), ('C3','G3','C4','E4'), ('D3','A3','D4','F#4')]*3
    mel = ['B4 q','A4 q','G4 h', 'G4 e','A4 e','B4 q','E5 h', 'E5 q','D5 q','C5 q.','B4 e', 'A4 h.','r q']*3
    for chord in prog:
        for p in [chord[0], chord[1], chord[2], chord[3], chord[2], chord[1], chord[2], chord[3]]:
            n = m21.note.Note(p, quarterLength=0.5); n.volume.velocity = 60; lh.append(n)
    for tok in mel:
        p, d = tok.split(); ql = {'q':1,'h':2,'e':0.5,'q.':1.5,'h.':3}[d]
        n = m21.note.Rest(quarterLength=ql) if p == 'r' else m21.note.Note(p, quarterLength=ql)
        if p != 'r': n.volume.velocity = 85
        rh.append(n)
    s.insert(0, rh); s.insert(0, lh)
    return s, dict(bpm=76, ts='4/4', key='G major')

def composed_68():
    s = m21.stream.Score(); rh, lh = m21.stream.Part(), m21.stream.Part()
    rh.append(m21.tempo.MetronomeMark(number=60, referent=m21.duration.Duration(1.5)))
    for part in (rh, lh): part.append(m21.meter.TimeSignature('6/8')); part.append(m21.key.Key('F'))
    chords = [('F2','C3','A3'), ('C2','G2','E3'), ('D2','A2','F3'), ('B-1','F2','D3')]*3
    for c in chords:
        for p in (c[0], c[1], c[2], c[1], c[2], c[1]):
            n = m21.note.Note(p, quarterLength=0.5); n.volume.velocity = 60; lh.append(n)
    mel = ['A4 q','B-4 e','C5 q.', 'G4 q.','C5 q.', 'F4 q','A4 e','D5 q.', 'D5 e','C5 e','B-4 e','A4 q.']*3
    for tok in mel:
        p, d = tok.split(); ql = {'q':1,'e':0.5,'q.':1.5}[d]
        n = m21.note.Note(p, quarterLength=ql); n.volume.velocity = 82; rh.append(n)
    s.insert(0, rh); s.insert(0, lh)
    return s, dict(bpm=60, ts='6/8', key='F major')

def corpus(name, measures, bpm):
    s = m21.corpus.parse(name).measures(1, measures)
    for mm in s.recurse().getElementsByClass(m21.tempo.MetronomeMark):
        mm.activeSite.remove(mm)
    s.parts[0].measure(1).insert(0, m21.tempo.MetronomeMark(number=bpm))
    ts = s.recurse().getElementsByClass(m21.meter.TimeSignature).first().ratioString
    k = s.analyze('key')
    return s, dict(bpm=bpm, ts=ts, key=f'{k.tonic.name} {k.mode}')

pieces = {
    'ballad_44': composed_ballad,
    'jig_68': composed_68,
    'maple_leaf': lambda: corpus('joplin/maple_leaf_rag', 16, 92),
    'polonaise_34': lambda: corpus('schumann_clara/polonaise_op1n1', 16, 96),
    'polonaise2_34': lambda: corpus('schumann_clara/polonaise_op1n2', 16, 100),
    'polonaise3_34': lambda: corpus('schumann_clara/polonaise_op1n3', 16, 100),
    'mazurka_34': lambda: corpus('chopin/mazurka06-2', 24, 120),
}
meta = {}
for name, fn in pieces.items():
    s, info = fn()
    mid = OUT / f'{name}.mid'; wav = OUT / f'{name}.wav'
    s.write('midi', fp=str(mid))
    pm = pretty_midi.PrettyMIDI(str(mid))
    for inst in pm.instruments: inst.program = 0; inst.is_drum = False
    pm.write(str(mid))
    subprocess.run(['fluidsynth', '-ni', '-g', '0.8', '-r', '44100', '-F', str(wav), SF2, str(mid)], check=True, capture_output=True)
    notes = [dict(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity, hand=('rh' if k == 0 else 'lh')) for k, i in enumerate(pm.instruments) for n in i.notes]
    info['notes'] = sorted(notes, key=lambda n: (n['start'], n['pitch']))
    info['duration'] = pm.get_end_time()
    meta[name] = info
    print(name, info['ts'], info['key'], info['bpm'], len(notes), round(info['duration'], 1))
json.dump(meta, open(OUT / 'meta.json', 'w'), indent=1)

# short clips for the end-to-end tests: the first 12 s of the ballad, as WAV and as MP3
CLIPS = Path(f'{DEV}/testdata/clips'); CLIPS.mkdir(parents=True, exist_ok=True)
for ext in ('wav', 'mp3'):
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-t', '12', '-i', str(OUT / 'ballad_44.wav'),
                    *(['-b:a', '128k'] if ext == 'mp3' else []), str(CLIPS / f'ballad_12s.{ext}')], check=True)
print('clips written to', CLIPS)
