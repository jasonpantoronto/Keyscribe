"""Play the sheet: render the transcribed piano notes with a sampled grand piano.

The notes come from the score doc (so they include quantisation, transposition, the user's edits
and the pedal marks shown on the sheet) and are placed on the recording's own beat grid, so the rendered
audio lines up with the original song: the bar highlight, seeking and switching between
"Song" and "Notes" all keep their place.

Samples: Salamander Grand Piano V3 (Alexander Holm, CC BY 3.0), four of its sixteen velocity
layers, every minor third (see build/tools/make_piano_samples.py).

The playing follows the instrument's own definition (its SFZ file):

* loudness: each layer is recorded at its natural level, and on top of that the instrument
  scales the level with the key velocity (73% velocity tracking). Together a soft note is about
  35 dB below a loud one, as on a real piano. Between the four layers kept here the natural level
  is interpolated, so loudness rises smoothly with velocity while the tone changes in four steps;
* dampers: the top octave and a half (from F#6) has none, so those notes ring on after the key
  is released; below, the damper takes longer to silence a bass string than a treble one;
* the output level is set from the sheet's typical passages (not from its single loudest
  moment), and a limiter catches peaks: a sheet sounds about as loud before and after an
  edit, and its soft passages stay soft.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np

from .score import performed_notes, performed_pedals, q, time_map

log = logging.getLogger("keyscribe.synth")

SR = 44100
REPEAT_DAMP = 0.035     # a re-struck key silences its previous note this quickly
# the velocities at which the four layers kept (4, 8, 11 and 14 of 16) were sampled: the middle of
# their ranges in the instrument's SFZ (37-43, 57-64, 81-88, 105-112)
LAYER_HOME = (40.0, 60.5, 84.5, 108.5)
LAYER_EDGES = (50, 72, 96)    # MIDI velocity boundaries between the layers (half-way between homes)
VELTRACK = 0.73               # the instrument's velocity tracking (amp_veltrack)
UNDAMPED_FROM = 89            # F#6 and above have no dampers
TARGET_DB = -20.0             # level the sheet's typical passages are brought to (RMS, dBFS)
LEVEL_RANGE_DB = (-6.0, 24.0) # how far the automatic level may turn a sheet down / up
CEILING = 0.97


def damper_time(pitch: int) -> float:
    """Seconds a damper takes to silence a string: longer in the bass."""
    return float(np.interp(pitch, [21, 45, 72, 88], [0.42, 0.32, 0.22, 0.14]))


def auto_level(x: np.ndarray) -> np.ndarray:
    """Bring the sheet's typical passages to TARGET_DB. The gain comes from the upper quartile of
    the loudness over 0.4 s windows, so one loud chord (or deleting it) hardly moves it."""
    win = int(0.4 * SR)
    m = x.mean(axis=1) if x.ndim == 2 else x
    k = len(m) // win
    if k < 1:
        return x
    rms = np.sqrt(np.mean(m[: k * win].reshape(k, win) ** 2, axis=1))
    rms = rms[rms > 1e-5]
    if not len(rms):
        return x
    loud = float(np.percentile(rms, 75))
    db = float(np.clip(TARGET_DB - 20 * np.log10(loud + 1e-12), *LEVEL_RANGE_DB))
    return (x * 10.0 ** (db / 20.0)).astype(np.float32)


def limit(x: np.ndarray, ceiling: float = CEILING) -> np.ndarray:
    """A look-ahead peak limiter (5 ms ahead, 250 ms release): untouched below the ceiling."""
    from scipy.ndimage import maximum_filter1d

    peak = np.abs(x).max(axis=1)
    if not len(peak) or float(peak.max()) <= ceiling:
        return x
    look = int(0.005 * SR)
    need = np.minimum(1.0, ceiling / np.maximum(maximum_filter1d(peak, 2 * look + 1), 1e-9))
    # the gain falls at once (it is known 5 ms ahead) and recovers slowly: the reduction at n is
    # the largest earlier reduction, decayed since then, i.e. a running maximum in the log domain
    c = -1.0 / (0.25 * SR)
    with np.errstate(divide="ignore"):
        lr = np.log(1.0 - need)
    n = np.arange(len(need), dtype=np.float64)
    gain = 1.0 - np.exp(np.maximum.accumulate(lr - n * c) + n * c)
    return (x * gain[:, None]).astype(np.float32)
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
        # natural level of every sample (dB), for a smooth loudness curve between the layers
        lv = [n.get("levels") for n in idx["notes"]]
        self.levels = np.array(lv, dtype=float) if all(v is not None for v in lv) else None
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
        """(sample note, layer, gain) for a key struck at a MIDI velocity."""
        velocity = float(min(127, max(1, velocity)))
        root_i = int(np.argmin(np.abs(self.roots - pitch)))
        layer_i = int(np.searchsorted(LAYER_EDGES, velocity, side="right"))
        db = VELTRACK * 40.0 * np.log10(velocity / 127.0)
        if self.levels is not None:
            lv = self.levels[root_i]
            db += float(np.interp(velocity, LAYER_HOME, lv)) - float(lv[layer_i])
        return root_i, layer_i, float(10.0 ** (db / 20.0))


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
        stop = release_time(max(t1, t0 + 0.05))
        if pitch >= UNDAMPED_FROM:
            stop = np.inf                      # no damper: the string rings until it dies away
        stop = min(stop, restrike[i])
        fade = REPEAT_DAMP if stop == restrike[i] else damper_time(pitch)
        length = min(stop + fade - t0, (len(src) - 2) / SR / ratio)
        n = int(length * SR)
        if n <= 8:
            continue
        pos = np.arange(n, dtype=np.float64) * ratio
        i0 = pos.astype(np.int64)
        frac = (pos - i0).astype(np.float32)[:, None]
        seg = src[i0] * (1 - frac) + src[i0 + 1] * frac
        env = np.ones(n, dtype=np.float32)
        k = int((stop - t0) * SR) if np.isfinite(stop) else n
        if k < n:
            tail = n - max(k, 0)
            env[max(k, 0):] = np.exp(-np.linspace(0, 7, tail, dtype=np.float32))
        start = int(t0 * SR)
        n = min(n, len(out) - start)
        if n <= 0:
            continue
        out[start:start + n] += seg[:n] * (env[:n] * gain)[:, None]
    out = out[: int(end * SR)]
    tail = min(len(out), int(0.05 * SR))
    if tail:
        out[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)[:, None]
    return limit(auto_level(out))


def render_project(pdir: Path) -> Path:
    """Render (or reuse) score/notes.flac for a project. Thread-safe."""
    import soundfile as sf

    pdir = Path(pdir)
    score = pdir / "score"
    out = score / "notes.flac"
    with _lock:
        doc_p = score / "doc.json"
        if out.exists() and out.stat().st_mtime >= doc_p.stat().st_mtime:
            return out
        doc = json.loads(doc_p.read_text(encoding="utf-8"))
        proj = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
        notes, pedals = performed_notes(doc), performed_pedals(doc)
        # a sheet written from scratch has no recording: it lasts as long as its bars
        written = float(time_map(doc)(float(q(doc["total"]))))
        audio = render(notes, pedals, max(float(proj.get("duration") or 0), written, 1.0))
        tmp = out.with_name("notes.tmp.flac")
        sf.write(tmp, audio, SR, subtype="PCM_16")
        tmp.replace(out)
        log.info("rendered %d notes to %s", len(notes), out)
        return out
