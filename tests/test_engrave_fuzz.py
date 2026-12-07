"""Fuzz the engraver with random performances in every meter and validate the MusicXML."""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import random
import re
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction

import numpy as np

sys.path.insert(0, f"{REPO}/app")
from keyscribe.engrave import quantize_vocal  # noqa: E402
from keyscribe.music.arrange import build_spec  # noqa: E402
from keyscribe.music.grid import build_grid  # noqa: E402
from keyscribe.music import score as S  # noqa: E402
from keyscribe.music.musicxml import DIVISIONS, write_musicxml  # noqa: E402
from keyscribe.music.quantize import quantize_notes  # noqa: E402
from keyscribe.music.render import _toolkit  # noqa: E402
from keyscribe.music.theory import estimate_key  # noqa: E402

VALID_TYPES = {"whole", "half", "quarter", "eighth", "16th", "32nd"}
METERS = ["2/4", "3/4", "4/4", "5/4", "6/8", "9/8", "12/8", "2/2", "3/8"]


def random_performance(rng, meter, bpm, n_bars, triplets, vocals):
    num, den = map(int, meter.split("/"))
    compound = den == 8 and num % 3 == 0 and num > 3
    beat_q = 1.5 if compound else 4 / den
    bpb = num // 3 if compound else num
    beat_s = 60.0 / bpm
    n_beats = n_bars * bpb + 2
    beats = np.arange(n_beats) * beat_s + 0.4 + rng.normal(0, 0.01, n_beats)
    notes = []
    sub = 3 if (compound or triplets) else 4
    for b in range(n_beats - 2):
        for k in range(sub):
            if rng.random() < 0.45:
                t = beats[b] + (beats[b + 1] - beats[b]) * k / sub + rng.normal(0, 0.012)
                dur = beat_s * rng.choice([0.25, 0.5, 1, 1.5, 2, 3, 5]) * (1 + rng.normal(0, 0.05))
                chord = rng.integers(1, 5)
                base = int(rng.integers(36, 80))
                for c in range(chord):
                    p = int(np.clip(base + c * rng.integers(3, 8), 21, 108))
                    notes.append(dict(start=float(max(0, t)), end=float(t + max(0.05, dur)), pitch=p,
                                      velocity=int(rng.integers(20, 127))))
    vnotes = []
    if vocals:
        t = beats[0] + rng.random()
        words = ["la", "beau", "ti", "ful", "night", "o", "ver", "and", "a", "gain"]
        while t < beats[-3]:
            d = beat_s * rng.choice([0.5, 1, 1.5, 2, 0.33])
            syl = random.choice(["single", "begin", "middle", "end"])
            vnotes.append(dict(start=float(t), end=float(t + d * 0.9), pitch=int(rng.integers(55, 79)),
                               lyric=random.choice(words) if rng.random() < 0.85 else None, syllabic=syl,
                               extend=bool(rng.random() < 0.1)))
            t += d + (beat_s * rng.choice([0, 0, 0.5, 1]))
    pedals = []
    t = beats[0]
    while t < beats[-2]:
        d = beat_s * rng.choice([0.3, 1, 2, 4])
        pedals.append(dict(start=float(t), end=float(t + d), kind="sustain", value=100))
        t += d + beat_s * rng.choice([0.1, 0.5, 1])
    downbeats = beats[::bpb]
    return notes, vnotes, pedals, dict(beats=beats.tolist(), downbeats=downbeats.tolist(), source="test"), \
        float(beats[-1] + 1)


def check_xml(xml: str, doc):
    """Structural checks of the MusicXML of a score doc: every voice of every staff fills its
    measure exactly, note types are valid, ties start and stop."""
    root = ET.fromstring(xml)
    meas = S.measures(doc)
    problems = []
    if len(set(re.findall(r'<note id="([^"]+)"', xml))) != len(re.findall(r'<note id="', xml)):
        problems.append("duplicate note ids")
    for part in root.findall("part"):
        open_ties = {}
        for mi, m in enumerate(part.findall("measure")):
            expected = meas[mi]["end"] - meas[mi]["start"]
            pos = 0
            sums = {}
            for el in m:
                if el.tag == "backup":
                    pos -= int(el.findtext("duration"))
                elif el.tag == "note":
                    if el.find("grace") is not None:
                        continue
                    d = int(el.findtext("duration"))
                    staff = (el.findtext("staff", "1"), el.findtext("voice", "1"))
                    if el.find("chord") is None:
                        sums[staff] = sums.get(staff, 0) + d
                        pos += d
                    t = el.findtext("type")
                    if el.find("rest") is not None and el.find("rest").get("measure") == "yes":
                        pass
                    elif t not in VALID_TYPES:
                        problems.append(f"measure {m.get('number')}: invalid type {t}")
                    if d <= 0:
                        problems.append(f"measure {m.get('number')}: non-positive duration")
                    # ties
                    p = el.find("pitch")
                    if p is not None:
                        key = (staff, p.findtext("step"), p.findtext("alter"), p.findtext("octave"))
                        types = [x.get("type") for x in el.findall("tie")]
                        if "stop" in types and key not in open_ties:
                            problems.append(f"measure {m.get('number')}: tie stop without start {key}")
                        if "stop" in types:
                            open_ties.pop(key, None)
                        if "start" in types:
                            open_ties[key] = m.get("number")
            for staff, total in sums.items():
                if Fraction(total, DIVISIONS) != expected:
                    problems.append(f"part {part.get('id')} measure {m.get('number')} staff {staff}: "
                                    f"{Fraction(total, DIVISIONS)} != {expected}")
        if open_ties:
            problems.append(f"part {part.get('id')}: {len(open_ties)} unterminated ties")
    return problems


def main(n=60, seed=1):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    failures = 0
    import io
    import os
    for i in range(n):
        meter = METERS[i % len(METERS)]
        bpm = float(rng.uniform(55, 160))
        triplets = bool(rng.random() < 0.3)
        vocals = bool(rng.random() < 0.6)
        notes, vnotes, pedals, beat_info, duration = random_performance(rng, meter, bpm, int(rng.integers(2, 14)),
                                                                         triplets, vocals)
        try:
            detail = "simple" if rng.random() < 0.3 else "full"
            grid = build_grid(beat_info, notes + vnotes, duration, {"time_signature": meter})
            key = estimate_key(notes)
            q = quantize_notes(notes, grid, detail)
            vev = quantize_vocal(vnotes, grid, detail)
            spec = build_spec(title=f"Fuzz {i}", composer="test", grid=grid, key=key, piano=q, pedals=pedals,
                              vocal_events=vev or None, detail=detail)
            doc = S.from_spec(spec, [])
            xml = write_musicxml(doc, layout="piano" if rng.random() < 0.2 else "vocal_piano")
            problems = check_xml(xml, doc)
            # Verovio must accept it without warnings
            r, w = os.pipe()
            saved = os.dup(2)
            os.dup2(w, 2)
            try:
                tk = _toolkit("letter")
                ok = tk.loadData(xml)
                for pg in range(1, tk.getPageCount() + 1):
                    tk.renderToSVG(pg)
            finally:
                os.dup2(saved, 2)
                os.close(w)
            err = os.read(r, 1 << 20).decode(errors="replace")
            os.close(r)
            if not ok:
                problems.append("verovio failed to load")
            for line in err.splitlines():
                if "Warning" in line or "Error" in line:
                    problems.append("verovio: " + line.strip()[:160])
            # music21 parse as an independent validator
            import music21
            s = music21.converter.parseData(xml, format="musicxml")
            if not s.parts:
                problems.append("music21 found no parts")
        except Exception as exc:  # noqa: BLE001
            import traceback
            problems = [f"EXCEPTION {type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"]
        if problems:
            failures += 1
            print(f"[{i}] {meter} bpm={bpm:.0f} trip={triplets} voc={vocals}: {len(problems)} problems")
            for p in problems[:6]:
                print("    ", p)
    print(f"done: {n - failures}/{n} clean")
    return failures


if __name__ == "__main__":
    sys.exit(1 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 60) else 0)
