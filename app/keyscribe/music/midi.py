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


KEY_NAMES = {0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#", -1: "F", -2: "Bb", -3: "Eb",
             -4: "Ab", -5: "Db", -6: "Gb", -7: "Cb"}
MINOR_NAMES = {0: "Am", 1: "Em", 2: "Bm", 3: "F#m", 4: "C#m", 5: "G#m", 6: "D#m", 7: "A#m", -1: "Dm", -2: "Gm",
               -3: "Cm", -4: "Fm", -5: "Bbm", -6: "Ebm", -7: "Abm"}


def write_score_midi(doc: dict, path: Path) -> None:
    """The sheet as MIDI: quantized positions at the written tempo, ties merged, one track per staff."""
    from . import score as S

    mid = mido.MidiFile(type=1, ticks_per_beat=TPQ)
    meas = S.measures(doc)
    num, den = (meas[0]["num"], meas[0]["den"]) if meas else (4, 4)
    quarter_bpm = float(doc["tempo"]["bpm"]) * float(S.beat_length(num, den))
    events = [(0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(max(10.0, quarter_bpm)))),
              (0, mido.MetaMessage("time_signature", numerator=num, denominator=den))]
    try:
        k = (MINOR_NAMES if doc["key"].get("mode") == "minor" else KEY_NAMES)[int(doc["key"]["fifths"])]
        events.append((0, mido.MetaMessage("key_signature", key=k)))
    except Exception:
        pass
    prev = (num, den)
    for m in meas[1:]:
        if (m["num"], m["den"]) != prev:
            prev = (m["num"], m["den"])
            events.append((round(float(m["start"]) * TPQ),
                           mido.MetaMessage("time_signature", numerator=m["num"], denominator=m["den"])))
    for c in S.changes_of(doc, "key"):
        try:
            k = (MINOR_NAMES if c.get("mode") == "minor" else KEY_NAMES)[int(c["fifths"])]
            events.append((round(float(S.q(c["at"])) * TPQ), mido.MetaMessage("key_signature", key=k)))
        except Exception:
            pass
    mid.tracks.append(_abs_to_track(events, doc.get("meta", {}).get("title") or "Keyscribe"))
    ties = S.tied_chains(doc)
    tied_to = set(ties.values())
    by_id = {n["id"]: n for n in doc["notes"]}
    # each hand on its own channel: a note both hands hold must not be cut off by the shorter one
    for staff, name, program, ch in (("vocal", "Voice", 53, 1), ("rh", "Piano RH", 0, 0), ("lh", "Piano LH", 0, 2)):
        notes = [n for n in doc["notes"] if n["staff"] == staff and n["id"] not in tied_to]
        if not notes:
            continue
        out = []
        for n in notes:
            on = S.q(n["on"])
            end = S._end(n)
            cur, guard = n, 0
            while cur["id"] in ties and guard < 64:
                cur = by_id[ties[cur["id"]]]
                end = S._end(cur)
                guard += 1
            t0, t1 = round(float(on) * TPQ), round(float(end) * TPQ)
            if n.get("grace"):
                t0, t1 = max(0, t0 - TPQ // 8), t0
            if n.get("lyric") and n["lyric"].get("text"):
                out.append((t0, mido.MetaMessage("lyrics", text=n["lyric"]["text"])))
            vel = int(max(1, min(127, n.get("vel") or 64)))
            out.append((t0, mido.Message("note_on", note=int(n["pitch"]), velocity=vel, channel=ch)))
            out.append((max(t0 + 1, t1 - 1), mido.Message("note_off", note=int(n["pitch"]), velocity=0, channel=ch)))
        if staff in ("rh", "lh"):
            for p in doc.get("pedals", []):
                out.append((round(float(S.q(p["start"])) * TPQ), mido.Message("control_change", control=64, value=127,
                                                                               channel=ch)))
                out.append((round(float(S.q(p["end"])) * TPQ), mido.Message("control_change", control=64, value=0,
                                                                             channel=ch)))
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
