"""Prepare the compact piano sample set used to play the transcribed notes.

Source: Salamander Grand Piano V3 by Alexander Holm (CC BY 3.0), FLAC edition from
github.com/sfzinstruments/SalamanderGrandPiano. 30 notes (every minor third from A0 to C8) at
four of the sixteen velocity layers, trimmed (longer in the bass), faded out, converted to
44.1 kHz Ogg Vorbis. The natural level of every sample is written to index.json.

    python build/tools/make_piano_samples.py <folder with A0v4.flac ...> app/assets/piano
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

LAYERS = [4, 8, 11, 14]
NAMES = ["A0"] + [f"{n}{o}" for o in range(1, 8) for n in ("C", "D#", "F#", "A")] + ["C8"]
PC = {"C": 0, "D#": 3, "F#": 6, "A": 9}


def midi_of(name: str) -> int:
    n, o = name[:-1], int(name[-1])
    return 12 * (o + 1) + PC[n]


def level_db(a: np.ndarray, sr: int) -> float:
    """Natural level of a sample: RMS of its first half second, in dB (the player keeps loudness
    continuous between velocity layers with it)."""
    return round(float(20 * np.log10(np.sqrt(np.mean(a[: sr // 2] ** 2)) + 1e-9)), 2)


def main(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    index = {"source": "Salamander Grand Piano V3 (Alexander Holm, CC BY 3.0)", "sr": 44100,
             "layers": LAYERS, "notes": []}
    for name in NAMES:
        m = midi_of(name)
        keep = 12.0 if m < 45 else 9.0 if m < 81 else 6.0
        levels = []
        for v in LAYERS:
            a, sr = sf.read(src / f"{name}v{v}.flac", dtype="float32", always_2d=True)
            levels.append(level_db(a, sr))
            a = a[: int(keep * sr)]
            fade = int(min(1.5, keep / 4) * sr)
            a[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None] ** 2
            a = resample_poly(a, 147, 160, axis=0).astype(np.float32)
            out = dst / f"{name.replace('#', 's')}v{v}.ogg"
            with tempfile.TemporaryDirectory() as d:
                wav = Path(d) / "x.wav"
                sf.write(wav, a, 44100, subtype="PCM_16")
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "libvorbis",
                                "-q:a", "6", str(out)], check=True)
        index["notes"].append({"name": name, "midi": m, "file": name.replace("#", "s"), "levels": levels})
    (dst / "index.json").write_text(json.dumps(index, indent=1))
    total = sum(f.stat().st_size for f in dst.glob("*.ogg"))
    print(f"{len(NAMES) * len(LAYERS)} samples, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
