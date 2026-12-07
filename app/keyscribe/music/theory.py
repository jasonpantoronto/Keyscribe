"""Key estimation, pitch spelling and chord-symbol recognition."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Krumhansl–Kessler and Albrecht–Shanahan key profiles
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
AS_MAJOR = np.array([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081])
AS_MINOR = np.array([0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052])

MAJOR_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: -6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}
MINOR_FIFTHS = {9: 0, 4: 1, 11: 2, 6: 3, 1: 4, 8: 5, 3: -6, 10: -5, 5: -4, 0: -3, 7: -2, 2: -1}
LETTERS = ["F", "C", "G", "D", "A", "E", "B"]
STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass
class Key:
    tonic_pc: int
    mode: str        # 'major' | 'minor'
    fifths: int      # key signature (-7..7)
    confidence: float = 0.0

    @property
    def name(self) -> str:
        tonic = spell_pc(self.tonic_pc, self.fifths, self.mode)
        return f"{tonic.replace('-', '♭').replace('#', '♯')} {self.mode}"

    @property
    def short(self) -> str:
        tonic = spell_pc(self.tonic_pc, self.fifths, self.mode).replace("-", "b")
        return tonic + ("m" if self.mode == "minor" else "")

    def to_dict(self):
        return dict(tonic_pc=self.tonic_pc, mode=self.mode, fifths=self.fifths, confidence=self.confidence)


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum())) or 1.0
    return float((a * b).sum() / d)


def pitch_class_histogram(notes) -> np.ndarray:
    h = np.zeros(12)
    for n in notes:
        dur = max(0.05, min(4.0, n["end"] - n["start"]))
        w = dur * (0.5 + n.get("velocity", 64) / 127.0)
        if n["pitch"] < 52:
            w *= 1.5  # bass notes carry more tonal weight
        h[n["pitch"] % 12] += w
    return h


def estimate_key(notes) -> Key:
    if not notes:
        return Key(0, "major", 0, 0.0)
    h = pitch_class_histogram(notes)
    # the last bass note tends to be the tonic
    tail = sorted(notes, key=lambda n: n["end"])[-12:]
    final_bass = min(tail, key=lambda n: n["pitch"])["pitch"] % 12 if tail else None
    scores = []
    for tonic in range(12):
        for mode, (kk, as_) in (("major", (KK_MAJOR, AS_MAJOR)), ("minor", (KK_MINOR, AS_MINOR))):
            s = _corr(h, np.roll(kk, tonic)) + _corr(h, np.roll(as_, tonic))
            if final_bass is not None and final_bass == tonic:
                s += 0.05
            scores.append((s, tonic, mode))
    scores.sort(reverse=True)
    best = scores[0]
    second = scores[1][0]
    tonic, mode = best[1], best[2]
    fifths = MAJOR_FIFTHS[tonic] if mode == "major" else MINOR_FIFTHS[tonic]
    return Key(tonic, mode, fifths, round(float(best[0] - second), 3))


def key_from_name(name: str) -> Key:
    """Parse 'Eb major' / 'F# minor' / 'Bbm' / 'C'."""
    s = name.strip().replace("♭", "b").replace("♯", "#")
    mode = "major"
    low = s.lower()
    if low.endswith("minor"):
        mode = "minor"
        s = s[: -5].strip()
    elif low.endswith("major"):
        s = s[: -5].strip()
    elif s.endswith("m") and len(s) > 1:
        mode = "minor"
        s = s[:-1]
    step = s[0].upper()
    pc = STEP_PC[step]
    for ch in s[1:]:
        if ch == "#":
            pc += 1
        elif ch in ("b", "-"):
            pc -= 1
    pc %= 12
    fifths_table = MAJOR_FIFTHS if mode == "major" else MINOR_FIFTHS
    fifths = fifths_table[pc]
    # honour an explicit spelling choice for the enharmonic keys
    if "#" in s and fifths < 0:
        fifths += 12
    if ("b" in s[1:] or "-" in s[1:]) and fifths > 0:
        fifths -= 12
    fifths = max(-7, min(7, fifths))
    return Key(pc, mode, fifths, 1.0)


def _lof_name(p: int) -> tuple[str, int]:
    """Line-of-fifths position -> (letter, alter)."""
    letter = LETTERS[(p + 1) % 7]
    alter = (p + 1) // 7
    return letter, alter


def spell(midi: int, fifths: int, mode: str = "major") -> tuple[str, int, int]:
    """Spell a MIDI pitch in a key. Returns (step, alter, octave)."""
    pc = midi % 12
    center = fifths + (3.5 if mode == "minor" else 2.0)
    best = None
    for p in range(-15, 20):
        if (p * 7) % 12 != pc:
            continue
        letter, alter = _lof_name(p)
        if abs(alter) > 1:
            continue
        # diatonic notes of the key signature always win
        diatonic = fifths - 1 <= p <= fifths + 5
        dist = abs(p - center) - (10 if diatonic else 0)
        if (letter + str(alter)) in ("C-1", "F-1", "E1", "B1") and not diatonic:
            dist += 1.5
        if mode == "major" and not diatonic:
            dist += 0.01 * (1 if alter > 0 else 0)  # tie -> flat in major keys
        if best is None or dist < best[0]:
            best = (dist, letter, alter)
    _, letter, alter = best
    octave = (midi - alter) // 12 - 1
    return letter, alter, octave


def spell_pc(pc: int, fifths: int, mode: str = "major") -> str:
    step, alter, _ = spell(60 + pc, fifths, mode)
    return step + ("#" * alter if alter > 0 else "-" * (-alter))


def pretty_name(pc: int, fifths: int, mode: str = "major") -> str:
    return spell_pc(pc, fifths, mode).replace("-", "b")


# ---------------------------------------------------------------------------------------
# chord symbols

# (suffix, musicxml kind, intervals, complexity penalty)
CHORD_TYPES = [
    ("", "major", (0, 4, 7), 0.0),
    ("m", "minor", (0, 3, 7), 0.0),
    ("7", "dominant", (0, 4, 7, 10), 0.035),
    ("maj7", "major-seventh", (0, 4, 7, 11), 0.045),
    ("m7", "minor-seventh", (0, 3, 7, 10), 0.035),
    ("dim", "diminished", (0, 3, 6), 0.07),
    ("sus4", "suspended-fourth", (0, 5, 7), 0.06),
    ("sus2", "suspended-second", (0, 2, 7), 0.07),
    ("aug", "augmented", (0, 4, 8), 0.09),
    ("m7b5", "half-diminished", (0, 3, 6, 10), 0.08),
    ("6", "major-sixth", (0, 4, 7, 9), 0.06),
]
_WEIGHTS = {0: 1.15, 3: 1.0, 4: 1.0, 7: 0.75, 10: 0.8, 11: 0.8, 6: 0.9, 5: 0.9, 2: 0.85, 8: 0.9, 9: 0.8}


@dataclass
class ChordSymbol:
    root_pc: int
    suffix: str
    kind: str
    bass_pc: int | None
    score: float

    def label(self, fifths: int, mode: str) -> str:
        root = pretty_name(self.root_pc, fifths, mode)
        text = root + self.suffix
        if self.bass_pc is not None and self.bass_pc != self.root_pc:
            text += "/" + pretty_name(self.bass_pc, fifths, mode)
        return text

    def to_dict(self):
        return dict(root_pc=self.root_pc, suffix=self.suffix, kind=self.kind, bass_pc=self.bass_pc,
                    score=round(self.score, 3))


def _templates():
    out = []
    for suffix, kind, ivs, pen in CHORD_TYPES:
        for root in range(12):
            v = np.zeros(12)
            for iv in ivs:
                v[(root + iv) % 12] = _WEIGHTS.get(iv, 0.8)
            out.append((root, suffix, kind, ivs, pen, v / np.linalg.norm(v)))
    return out


_TEMPLATES = _templates()


def recognise_chord(chroma: np.ndarray, bass_pc: int | None, key: Key | None = None) -> ChordSymbol | None:
    total = chroma.sum()
    if total <= 1e-6:
        return None
    c = chroma / (np.linalg.norm(chroma) + 1e-9)
    diatonic = None
    if key is not None:
        scale = [0, 2, 4, 5, 7, 9, 11] if key.mode == "major" else [0, 2, 3, 5, 7, 8, 10, 11]
        diatonic = {(key.tonic_pc + s) % 12 for s in scale}
    best = None
    for root, suffix, kind, ivs, pen, v in _TEMPLATES:
        s = float(np.dot(c, v)) - pen
        if bass_pc is not None and bass_pc == root:
            s += 0.07
        if diatonic is not None and all(((root + iv) % 12) in diatonic for iv in ivs):
            s += 0.03
        if best is None or s > best[0]:
            best = (s, root, suffix, kind, ivs)
    s, root, suffix, kind, ivs = best
    if s < 0.55:
        return None
    slash = None
    if bass_pc is not None and bass_pc != root and any((root + iv) % 12 == bass_pc for iv in ivs[1:]):
        slash = bass_pc
    return ChordSymbol(root, suffix, kind, slash, s)
