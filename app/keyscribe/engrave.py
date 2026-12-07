"""Build the sheet music from a project's stored analysis (no AI needed: fast re-engraving)."""
from __future__ import annotations

import json
import logging
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np

from .music.arrange import NEvent, build_spec
from .music.grid import Grid, build_grid
from .music.musicxml import write_musicxml
from .music.quantize import quantize_notes, quantize_positions
from .music.render import render_svgs
from .music.theory import MAJOR_FIFTHS, MINOR_FIFTHS, Key, estimate_key, key_from_name

log = logging.getLogger("keyscribe.engrave")


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _transpose_key(key: Key, semis: int) -> Key:
    if not semis % 12:
        return key
    pc = (key.tonic_pc + semis) % 12
    table = MAJOR_FIFTHS if key.mode == "major" else MINOR_FIFTHS
    return Key(pc, key.mode, table[pc], key.confidence)


def quantize_vocal(vnotes: list[dict], grid: Grid, detail: str) -> list[NEvent]:
    """Quantize the (monophonic) sung melody while keeping every syllable."""
    if not vnotes:
        return []
    starts = np.array([n["start"] for n in vnotes])
    ends = np.array([max(n["end"], n["start"] + 0.05) for n in vnotes])
    p_on = np.maximum(np.asarray(grid.beat_pos(starts)) + grid.pickup_beats, 0.0)
    p_off = np.maximum(np.asarray(grid.beat_pos(ends)) + grid.pickup_beats, p_on + 0.05)
    ons, offs, _ = quantize_positions(p_on, p_off, grid, "simple" if detail == "simple" else "full")
    bq = grid.beat_ql
    events: list[NEvent] = []
    for n, a, b in zip(vnotes, ons, offs):
        on, off = a * bq, b * bq
        if events and on <= events[-1].on:
            prev = events[-1]
            # two syllables landed on the same grid point: keep both words on one note
            if n.get("lyric"):
                if prev.lyric:
                    joiner = "" if prev.syllabic in ("begin", "middle") else " "
                    prev.lyric = prev.lyric + joiner + n["lyric"]
                    prev.syllabic = _merge_syllabic(prev.syllabic, n.get("syllabic"))
                else:
                    prev.lyric, prev.syllabic = n["lyric"], n.get("syllabic")
            prev.off = max(prev.off, off)
            continue
        if events and events[-1].off > on:
            events[-1].off = on
        events.append(NEvent(on=on, off=off, pitches=[int(n["pitch"])], velocity=80, lyric=n.get("lyric"),
                             syllabic=n.get("syllabic"), extend=bool(n.get("extend"))))
    events = [e for e in events if e.off > e.on]
    # an extender line only makes sense when the syllable continues over following notes
    for i, e in enumerate(events):
        if e.extend:
            nxt = events[i + 1] if i + 1 < len(events) else None
            e.extend = bool(e.lyric) and nxt is not None and not nxt.lyric
    return events


def _merge_syllabic(a, b):
    starts = a in ("begin", "middle")
    ends = b in ("end", "middle")
    if a in (None, "single", "end"):
        return "begin" if b in ("begin", "middle") else "single" if b in (None, "single", "end") else b
    if starts and ends:
        return "middle" if b == "middle" else "end"
    return a


def engrave_project(project_dir: Path, progress=None) -> dict:
    """(Re)create score.musicxml and SVG pages for a project. Returns the analysis summary."""
    pdir = Path(project_dir)
    proj = read_json(pdir / "project.json", {})
    opts = proj.get("options", {})
    ov = proj.get("overrides", {})
    notes_data = read_json(pdir / "data" / "notes.json", {"notes": [], "pedals": []})
    beats = read_json(pdir / "data" / "beats.json", {})
    vocal = read_json(pdir / "data" / "vocal_notes.json", {"notes": []})
    duration = float(proj.get("duration") or 0)

    notes = notes_data.get("notes", [])
    pedals = notes_data.get("pedals", [])
    vocal_raw = vocal.get("notes", []) if opts.get("vocals", True) else []
    # the key is estimated on the original pitches, then transposed with them
    detected_key = estimate_key(notes + vocal_raw)
    semis = int(ov.get("transpose") or 0)
    if semis:
        notes = [dict(n, pitch=int(min(108, max(21, n["pitch"] + semis)))) for n in notes]
    vnotes = vocal.get("notes", []) if opts.get("vocals", True) else []
    if semis and vnotes:
        vnotes = [dict(n, pitch=n["pitch"] + semis) for n in vnotes]
    if progress:
        progress(0.1)

    beat_info = dict(beats)
    act = beat_info.get("downbeat_act")
    if act is not None:
        beat_info["downbeat_act"] = np.asarray(act, dtype=float)
    scale = float(ov.get("tempo_scale") or 1)
    if scale != 1 and beat_info.get("beats"):
        b = np.asarray(beat_info["beats"], dtype=float)
        if scale == 0.5:
            b = b[::2]
        elif scale == 2:
            b = np.sort(np.concatenate([b, (b[:-1] + b[1:]) / 2]))
        beat_info = dict(beat_info, beats=b.tolist(), downbeats=[], downbeat_act=None)
    grid_overrides = {k: ov.get(k) for k in ("time_signature", "bar_offset") if ov.get(k)}
    all_for_grid = notes + [dict(start=n["start"], end=n["end"], pitch=n["pitch"], velocity=70) for n in vnotes]
    grid = build_grid(beat_info, all_for_grid or notes, duration, grid_overrides)
    if ov.get("bpm"):
        grid.bpm = float(ov["bpm"])

    detail = opts.get("detail", "full")
    if ov.get("key"):
        key = key_from_name(ov["key"])
    else:
        key = _transpose_key(detected_key, semis)
    q = quantize_notes(notes, grid, detail)
    vevents = quantize_vocal(vnotes, grid, detail)
    if progress:
        progress(0.35)

    title = ov.get("title") or proj.get("title") or "Untitled"
    composer = ov.get("composer") if ov.get("composer") is not None else (proj.get("artist") or "")
    spec = build_spec(title=title, composer=composer, grid=grid, key=key, piano=q, pedals=pedals,
                      vocal_events=vevents or None, detail=detail, show_chords=opts.get("chords", True),
                      show_pedal=opts.get("pedal", True), show_dynamics=opts.get("dynamics", True),
                      layout=opts.get("layout", "vocal_piano"))
    score_dir = pdir / "score"
    score_dir.mkdir(parents=True, exist_ok=True)
    xml = write_musicxml(spec, score_dir / "score.musicxml")
    if progress:
        progress(0.55)
    subtitle = ov.get("subtitle") or ""
    header = {"title": title, "subtitle": subtitle, "composer": composer}
    svgs = render_svgs(xml, opts.get("paper", "letter"), header=header)
    pages_dir = score_dir / "pages"
    tmp_dir = score_dir / "pages.new"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    for i, svg in enumerate(svgs, start=1):
        (tmp_dir / f"page-{i}.svg").write_text(svg, encoding="utf-8")
    if pages_dir.exists():
        shutil.rmtree(pages_dir, ignore_errors=True)
    tmp_dir.replace(pages_dir)
    # PDF / MIDI exports become stale
    for stale in ("score.pdf", "score.mid", "notes.flac"):
        (score_dir / stale).unlink(missing_ok=True)
    bq = float(grid.beat_ql)
    n_beats = int(np.ceil(float(spec.total_ql) / bq)) + 2
    timing = {
        "measure_times": [round(t, 3) for t in spec.measure_times],
        "measure_ql": [float(x) for x in spec.measure_starts()],
        "bpm": spec.bpm,
        "quarter_bpm": spec.bpm * float(spec.beat_ql),
        "pickup": float(spec.pickup_ql),
        # audio time of every beat of the sheet (beat k starts at k * beat_ql quarter notes)
        "beat_ql": bq,
        "beat_times": [round(float(t), 4) for t in
                       np.atleast_1d(grid.time_of_beat(np.arange(n_beats, dtype=float) - grid.pickup_beats))],
    }
    write_json(score_dir / "timing.json", timing)
    write_json(score_dir / "spec.json", _spec_summary(spec))
    summary = {
        "key": key.name,
        "key_short": key.short,
        "bpm": round(spec.bpm),
        "beat_unit": "dotted-quarter" if spec.compound else ("quarter" if spec.ts_den == 4 else "eighth" if spec.ts_den == 8 else "half"),
        "time_signature": f"{spec.ts_num}/{spec.ts_den}",
        "measures": len(spec.measure_starts()),
        "pages": len(svgs),
        "notes": len(q),
        "vocal_notes": len(vevents),
        "chords": len(spec.chords),
        "has_vocal_staff": "vocal" in spec.staves,
        "grid_source": grid.source,
    }
    proj = read_json(pdir / "project.json", {})
    proj.setdefault("analysis", {}).update(summary)
    proj["version"] = int(proj.get("version", 0)) + 1
    write_json(pdir / "project.json", proj)
    if progress:
        progress(1.0)
    return summary


def _spec_summary(spec) -> dict:
    def ev(e):
        return [float(e.on), float(e.off), list(e.pitches), e.velocity, e.lyric, e.syllabic]

    return {
        "ts": [spec.ts_num, spec.ts_den], "compound": spec.compound, "bpm": spec.bpm,
        "quarter_bpm": spec.bpm * float(spec.beat_ql), "pickup": float(spec.pickup_ql),
        "total": float(spec.total_ql), "key": spec.key.to_dict(), "title": spec.title, "composer": spec.composer,
        "staves": {k: [ev(e) for e in v] for k, v in spec.staves.items()},
        "pedals": [[float(a), float(b)] for a, b in spec.pedals],
    }
