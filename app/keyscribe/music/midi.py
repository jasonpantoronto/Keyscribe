"""MIDI export: the quantized score (matches the sheet) and the raw performance."""
from __future__ import annotations

from pathlib import Path

import mido

TPQ = 480


def _abs_to_track(events, name, program=None, channel=0):
    """events: list of (tick, mido.Message|MetaMessage). Returns a MidiTrack with delta times."""
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=name, time=0))
    if program is not None:
        track.append(mido.Message("program_change", program=program, channel=channel, time=0))
    events = sorted(events, key=lambda e: (e[0], 0 if e[1].type in ("note_off", "control_change") else 1))
    last = 0
    for tick, msg in events:
        msg = msg.copy(time=max(0, int(tick) - last))
        track.append(msg)
        last = max(last, int(tick))
    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def write_score_midi(spec: dict, path: Path) -> None:
    mid = mido.MidiFile(type=1, ticks_per_beat=TPQ)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("track_name", name=spec.get("title") or "Keyscribe", time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(max(10.0, spec["quarter_bpm"])), time=0))
    num, den = spec["ts"]
    meta.append(mido.MetaMessage("time_signature", numerator=num, denominator=den, time=0))
    key = spec.get("key", {})
    try:
        names = {0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#", -1: "F", -2: "Bb", -3: "Eb",
                 -4: "Ab", -5: "Db", -6: "Gb", -7: "Cb"}
        minor = {0: "Am", 1: "Em", 2: "Bm", 3: "F#m", 4: "C#m", 5: "G#m", 6: "D#m", 7: "A#m", -1: "Dm", -2: "Gm",
                 -3: "Cm", -4: "Fm", -5: "Bbm", -6: "Ebm", -7: "Abm"}
        k = (minor if key.get("mode") == "minor" else names)[int(key.get("fifths", 0))]
        meta.append(mido.MetaMessage("key_signature", key=k, time=0))
    except Exception:
        pass
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)
    staves = spec.get("staves", {})
    layout = [("vocal", "Voice", 53, 1), ("rh", "Piano RH", 0, 0), ("lh", "Piano LH", 0, 0)]
    for key_name, name, program, ch in layout:
        evs = staves.get(key_name)
        if not evs:
            continue
        out = []
        for on, off, pitches, vel, lyric, _syl in evs:
            t0, t1 = round(on * TPQ), round(off * TPQ)
            if lyric:
                out.append((t0, mido.MetaMessage("lyrics", text=lyric)))
            for p in pitches:
                out.append((t0, mido.Message("note_on", note=int(p), velocity=int(max(1, min(127, vel))), channel=ch)))
                out.append((max(t0 + 1, t1 - 1), mido.Message("note_off", note=int(p), velocity=0, channel=ch)))
        if key_name == "lh":
            for a, b in spec.get("pedals", []):
                out.append((round(a * TPQ), mido.Message("control_change", control=64, value=127, channel=ch)))
                out.append((round(b * TPQ), mido.Message("control_change", control=64, value=0, channel=ch)))
        mid.tracks.append(_abs_to_track(out, name, program, ch))
    tmp = Path(str(path) + ".part")
    mid.save(str(tmp))
    tmp.replace(path)


def write_performance_midi(notes: list[dict], pedals: list[dict], path: Path) -> None:
    """Raw transcription with the original timing (120 BPM grid, 960 ticks/s)."""
    mid = mido.MidiFile(type=1, ticks_per_beat=TPQ)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)
    tps = TPQ * 2  # ticks per second at 120 BPM
    out = []
    for n in notes:
        t0, t1 = round(n["start"] * tps), round(n["end"] * tps)
        out.append((t0, mido.Message("note_on", note=int(n["pitch"]), velocity=int(n.get("velocity", 64)))))
        out.append((max(t0 + 1, t1), mido.Message("note_off", note=int(n["pitch"]), velocity=0)))
    for p in pedals:
        cc = 64 if p.get("kind", "sustain") == "sustain" else 67
        out.append((round(p["start"] * tps), mido.Message("control_change", control=cc, value=127)))
        out.append((round(p["end"] * tps), mido.Message("control_change", control=cc, value=0)))
    mid.tracks.append(_abs_to_track(out, "Piano (performance)", 0, 0))
    tmp = Path(str(path) + ".part")
    mid.save(str(tmp))
    tmp.replace(path)
