"""Play the sheet: render the transcribed piano notes with a sampled grand piano.

The notes come from the engraved score (so they include quantisation, transposition and the
pedal marks shown on the sheet) and are placed on the recording's own beat grid, so the rendered
audio lines up with the original song: the bar highlight, seeking and switching between
"Song" and "Notes" all keep their place.

Samples: Salamander Grand Piano V3 (Alexander Holm, CC BY 3.0), four velocity layers, every
minor third (see build/tools/make_piano_samples.py).
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("keyscribe.synth")

SR = 44100
RELEASE = 0.28          # seconds of damper release after a key is let go
REPEAT_DAMP = 0.035     # a re-struck key silences its previous note this quickly
LAYER_EDGES = (45, 75, 100)   # MIDI velocity boundaries between the four sample layers
_lock = threading.Lock()


def samples_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "assets" / "piano"


class PianoSamples:
    def __init__(self, folder: Path | None = None):
        self.folder = Path(folder or samples_dir())
        idx = json.loads((self.folder / "index.json").read_text(encoding="utf-8"))
        self.layers = idx["layers"]
        self.roots = np.array([n["midi"] for n in idx["notes"]])
        self.files = [n["file"] for n in idx["notes"]]
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def get(self, root_i: int, layer_i: int) -> np.ndarray:
        key = (root_i, layer_i)
        if key not in self._cache:
            import soundfile as sf

            a, sr = sf.read(self.folder / f"{self.files[root_i]}v{self.layers[layer_i]}.ogg", dtype="float32",
                            always_2d=True)
            if sr != SR:
                raise ValueError("unexpected sample rate")
            self._cache[key] = a
        return self._cache[key]

    def pick(self, pitch: int, velocity: int) -> tuple[int, int, float]:
        root_i = int(np.argmin(np.abs(self.roots - pitch)))
        layer_i = int(np.searchsorted(LAYER_EDGES, velocity, side="right"))
        # small level adjustment inside a layer so velocities change loudness smoothly
        centers = (30, 60, 88, 114)
        gain = float(np.clip((velocity / centers[layer_i]) ** 0.6, 0.55, 1.35))
        return root_i, layer_i, gain


def _ql_to_time(timing: dict):
    bq = float(timing.get("beat_ql") or 1.0)
    bt = np.asarray(timing.get("beat_times") or [], dtype=float)
    if len(bt) < 2:  # older projects: fall back to measure starts
        mq = np.asarray(timing.get("measure_ql") or [0.0], dtype=float)
        mt = np.asarray(timing.get("measure_times") or [0.0], dtype=float)
        if len(mq) < 2:
            spb = 60.0 / float(timing.get("quarter_bpm") or 100.0)
            return lambda q: np.asarray(q, dtype=float) * spb + (mt[0] if len(mt) else 0.0)
        qs, ts = mq, mt
    else:
        qs, ts = np.arange(len(bt)) * bq, bt

    def f(q):
        q = np.asarray(q, dtype=float)
        t = np.interp(q, qs, ts)
        lo, hi = q < qs[0], q > qs[-1]
        t = np.where(lo, ts[0] + (q - qs[0]) * (ts[1] - ts[0]) / (qs[1] - qs[0]), t)
        t = np.where(hi, ts[-1] + (q - qs[-1]) * (ts[-1] - ts[-2]) / (qs[-1] - qs[-2]), t)
        return t
    return f


def sheet_notes(spec: dict, timing: dict) -> tuple[list[tuple[float, float, int, int]], list[tuple[float, float]]]:
    """Piano notes of the sheet as (start s, end s, pitch, velocity) plus pedal intervals (s)."""
    to_t = _ql_to_time(timing)
    out = []
    for staff, events in (spec.get("staves") or {}).items():
        if staff == "vocal":
            continue
        for ev in events:
            on, off, pitches, vel = float(ev[0]), float(ev[1]), ev[2], int(ev[3] or 70)
            if off <= on:
                continue
            a, b = to_t([on, off])
            for p in pitches:
                out.append((float(a), float(b), int(p), max(1, min(127, vel))))
    pedals = []
    for a, b in spec.get("pedals") or []:
        ta, tb = to_t([float(a), float(b)])
        if tb > ta:
            pedals.append((float(ta), float(tb)))
    out.sort()
    return out, sorted(pedals)


def render(notes, pedals, duration: float, samples: PianoSamples | None = None) -> np.ndarray:
    """Mix the notes into a stereo float32 buffer of at least ``duration`` seconds."""
    samples = samples or PianoSamples()
    end = max([duration] + [n[1] + 3.0 for n in notes])
    out = np.zeros((int(end * SR) + SR, 2), dtype=np.float32)
    ped = np.asarray(pedals, dtype=float).reshape(-1, 2)

    def release_time(t_off: float) -> float:
        """Key released at t_off: the damper falls then, or when the sustain pedal lifts."""
        if len(ped):
            hit = (ped[:, 0] <= t_off) & (ped[:, 1] > t_off)
            if hit.any():
                return float(ped[hit, 1].max())
        return t_off

    # when is each key struck again? (a re-struck string stops ringing)
    nxt: dict[int, float] = {}
    restrike = [np.inf] * len(notes)
    for i in range(len(notes) - 1, -1, -1):
        p = notes[i][2]
        restrike[i] = nxt.get(p, np.inf)
        nxt[p] = notes[i][0]

    for i, (t0, t1, pitch, vel) in enumerate(notes):
        root_i, layer_i, gain = samples.pick(pitch, vel)
        src = samples.get(root_i, layer_i)
        ratio = 2.0 ** ((pitch - samples.roots[root_i]) / 12.0)
        stop = min(release_time(max(t1, t0 + 0.05)), restrike[i])
        fade = REPEAT_DAMP if stop == restrike[i] else RELEASE * (0.6 if pitch > 84 else 1.0)
        length = min(stop + fade - t0, (len(src) - 2) / SR / ratio)
        n = int(length * SR)
        if n <= 8:
            continue
        pos = np.arange(n, dtype=np.float64) * ratio
        i0 = pos.astype(np.int64)
        frac = (pos - i0).astype(np.float32)[:, None]
        seg = src[i0] * (1 - frac) + src[i0 + 1] * frac
        env = np.ones(n, dtype=np.float32)
        k = int((stop - t0) * SR)
        if k < n:
            tail = n - max(k, 0)
            env[max(k, 0):] = np.exp(-np.linspace(0, 7, tail, dtype=np.float32))
        start = int(t0 * SR)
        out[start:start + n] += seg * (env * gain)[:, None]
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0:
        out *= 0.89 / peak
    return out[: int(end * SR)]


def render_project(pdir: Path) -> Path:
    """Render (or reuse) score/notes.flac for a project. Thread-safe."""
    import soundfile as sf

    pdir = Path(pdir)
    score = pdir / "score"
    out = score / "notes.flac"
    with _lock:
        spec_p, timing_p = score / "spec.json", score / "timing.json"
        if out.exists() and out.stat().st_mtime >= max(spec_p.stat().st_mtime, timing_p.stat().st_mtime):
            return out
        spec = json.loads(spec_p.read_text(encoding="utf-8"))
        timing = json.loads(timing_p.read_text(encoding="utf-8"))
        proj = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
        notes, pedals = sheet_notes(spec, timing)
        audio = render(notes, pedals, float(proj.get("duration") or 0))
        tmp = out.with_name("notes.tmp.flac")
        sf.write(tmp, audio, SR, subtype="PCM_16")
        tmp.replace(out)
        log.info("rendered %d notes to %s", len(notes), out)
        return out
