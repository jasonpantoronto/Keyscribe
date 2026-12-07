"""Audio decoding/encoding. Any format FFmpeg understands is accepted."""
from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

import numpy as np

log = logging.getLogger("keyscribe.audio")

SR = 44100

AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".wma", ".aif", ".aiff",
    ".aifc", ".alac", ".ape", ".wv", ".mka", ".webm", ".mp4", ".m4v", ".mov", ".mkv", ".avi",
    ".amr", ".3gp", ".caf", ".dsf", ".mpc", ".tta", ".ac3", ".dts", ".mp2",
}

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class AudioError(Exception):
    pass


def ffmpeg_exe() -> str:
    override = os.environ.get("KEYSCRIBE_FFMPEG")
    if override and Path(override).exists():
        return override
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover
        raise AudioError("FFmpeg is missing from this installation.") from exc


def _run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          creationflags=_NO_WINDOW, **kw)


def probe(path: str | Path) -> dict:
    """Return duration (s) and tags (title/artist/album) without decoding."""
    path = str(path)
    info = {"duration": None, "title": None, "artist": None, "album": None, "has_audio": False}
    try:
        import mutagen

        mf = mutagen.File(path, easy=True)
        if mf is not None:
            if getattr(mf, "info", None) is not None and getattr(mf.info, "length", None):
                info["duration"] = float(mf.info.length)
            tags = mf.tags or {}
            for key in ("title", "artist", "album"):
                try:
                    val = tags.get(key)
                except Exception:
                    val = None
                if val:
                    info[key] = str(val[0] if isinstance(val, (list, tuple)) else val).strip() or None
    except Exception as exc:
        log.debug("mutagen could not read %s: %s", path, exc)
    # FFmpeg header parse gives duration + stream presence for anything mutagen missed
    try:
        res = _run([ffmpeg_exe(), "-hide_banner", "-i", path], timeout=60)
        err = res.stderr.decode("utf-8", "replace")
        info["has_audio"] = "Audio:" in err
        if info["duration"] is None:
            import re

            m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
            if m:
                h, mnt, s = m.groups()
                info["duration"] = int(h) * 3600 + int(mnt) * 60 + float(s)
    except subprocess.TimeoutExpired:
        pass
    return info


def load_audio(path: str | Path, sr: int = SR, mono: bool = False) -> np.ndarray:
    """Decode any audio/video file to float32 [channels, samples] at `sr`."""
    path = str(path)
    if not Path(path).is_file():
        raise AudioError("The file could not be found.")
    channels = 1 if mono else 2
    cmd = [ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path,
           "-vn", "-sn", "-dn", "-map", "0:a:0", "-ac", str(channels), "-ar", str(sr),
           "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    res = _run(cmd)
    if res.returncode != 0 or not res.stdout:
        msg = res.stderr.decode("utf-8", "replace").strip().splitlines()
        detail = msg[-1] if msg else "unknown error"
        raise AudioError(f"This file doesn't contain audio Keyscribe can read ({detail}).")
    data = np.frombuffer(res.stdout, dtype=np.float32)
    usable = (len(data) // channels) * channels
    data = data[:usable].reshape(-1, channels).T.copy()
    if data.shape[1] < sr // 2:
        raise AudioError("The audio is too short (less than half a second).")
    np.nan_to_num(data, copy=False)
    return data


def save_audio(path: str | Path, audio: np.ndarray, sr: int = SR) -> None:
    """Save [C, N] float32 to WAV/FLAC (by extension)."""
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(audio.T if audio.ndim == 2 else audio, -1.0, 1.0)
    fmt = "FLAC" if path.suffix.lower() == ".flac" else "WAV"
    subtype = "PCM_16"
    tmp = path.with_suffix(path.suffix + ".part")
    sf.write(str(tmp), data, sr, format=fmt, subtype=subtype)
    # on Windows the replace fails while the player is reading the old file: retry briefly
    import time

    deadline = time.monotonic() + 10.0
    while True:
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if time.monotonic() > deadline:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.1)


def read_audio(path: str | Path) -> np.ndarray:
    """Read a WAV/FLAC written by save_audio back to [C, N] float32."""
    import soundfile as sf

    data, _ = sf.read(str(path), dtype="float32", always_2d=True)
    return data.T.copy()


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio
    import soxr

    if audio.ndim == 1:
        return soxr.resample(audio, sr_in, sr_out).astype(np.float32)
    return soxr.resample(audio.T, sr_in, sr_out).T.astype(np.float32).copy()


def encode_preview(src_wav: str | Path, dst: str | Path) -> None:
    """Encode an AAC/M4A preview for playback inside the app."""
    cmd = [ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src_wav),
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(dst)]
    res = _run(cmd)
    if res.returncode != 0:
        raise AudioError(res.stderr.decode("utf-8", "replace")[-300:])
