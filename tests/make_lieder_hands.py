"""Extract the piano notes (with their staff) from the OpenScore Lieder corpus (CC0, via the
When-in-Rome repository) into a JSON test set for the hand-separation benchmark."""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import sys
from fractions import Fraction
from pathlib import Path

import music21 as m21

SRC = Path(f'{DEV}/dl/When-in-Rome/Corpus/OpenScore-LiederCorpus')
OUT = Path(f'{DEV}/testdata/hands/lieder.json')


def piano_staves(score):
    parts = list(score.parts)
    staves = [p for p in parts if isinstance(p, m21.stream.PartStaff)]
    if len(staves) >= 2:
        return staves[-2], staves[-1]
    return None


def main():
    out = {}
    files = sorted(SRC.glob('*/*/*/score.mxl'))
    for i, f in enumerate(files):
        try:
            s = m21.converter.parse(str(f))
            pr = piano_staves(s)
            if not pr:
                continue
            ts = s.recurse().getElementsByClass(m21.meter.TimeSignature).first()
            bar = float(Fraction(ts.barDuration.quarterLength).limit_denominator(64)) if ts else 4.0
            notes = []
            for staff_i, st in enumerate(pr):
                st = st.stripTies()
                for el in st.recurse().notes:
                    if el.duration.isGrace or el.quarterLength <= 0:
                        continue
                    on = Fraction(el.getOffsetInHierarchy(st)).limit_denominator(1000)
                    dur = Fraction(el.quarterLength).limit_denominator(1000)
                    for p in (el.pitches if el.isChord else [el.pitch]):
                        notes.append([str(on), str(dur), int(p.midi), staff_i])
            if len(notes) < 30:
                continue
            key = str(f.relative_to(SRC).parent)
            out[key] = {'bar_ql': bar, 'notes': notes}
        except Exception as exc:
            print('skip', f, exc, file=sys.stderr)
        if i % 50 == 0:
            print(i, len(out), flush=True)
    OUT.write_text(json.dumps(out))
    print('pieces', len(out), 'notes', sum(len(v['notes']) for v in out.values()))


if __name__ == '__main__':
    main()
