"""Build the sheet music from a project's stored analysis (no AI needed: fast re-engraving)."""
from __future__ import annotations

import logging
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np

from .music.arrange import NEvent, build_spec
from .music.grid import Grid, build_grid
from .music import score as S
from .music.musicxml import Emitted, write_musicxml
from .music.quantize import quantize_notes, quantize_positions
from .store import read_json, update_json, write_json  # noqa: F401  (re-exported)
from .music.render import render_svgs
from .music.theory import MAJOR_FIFTHS, MINOR_FIFTHS, Key, estimate_key, key_from_name

log = logging.getLogger("keyscribe.engrave")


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


def _mix_check(pdir: Path, notes: list[dict], stats: dict) -> list[dict]:
    """The "Recover muffled notes" option: compare with the transcription of the original mix
    (ml/fusion.py). Needs the files a voice + piano analysis leaves; otherwise changes nothing."""
    data = Path(pdir) / "data"
    mix = read_json(data / "notes_mix.json")
    if not mix or not (data / "pitch.npz").exists():
        return notes
    try:
        from .ml.evidence import from_file
        from .ml.fusion import fuse

        with np.load(data / "pitch.npz") as z:
            f0 = z["f0"].astype(float)
        audio = Path(pdir) / "audio"
        cents = (read_json(Path(pdir) / "project.json", {}).get("analysis") or {}).get("tuning_cents") or 0.0
        out = fuse(notes, mix.get("notes", []), f0, from_file(audio / "mix.flac", cents), stats=stats,
                   ev_acc=from_file(audio / "piano.flac", cents))
        log.info("Mix check: %s", stats)
        return out
    except Exception as exc:
        log.warning("Mix check failed: %s", exc, exc_info=True)
        return notes


def build_auto_doc(pdir: Path, proj: dict, progress=None) -> tuple[dict, dict]:
    """The automatic arrangement of a project's analysis as a score doc (see music/score.py)."""
    opts = proj.get("options", {})
    ov = proj.get("overrides", {})
    notes_data = read_json(pdir / "data" / "notes.json", {"notes": [], "pedals": []})
    beats = read_json(pdir / "data" / "beats.json", {})
    vocal = read_json(pdir / "data" / "vocal_notes.json", {"notes": []})
    duration = float(proj.get("duration") or 0)

    notes = notes_data.get("notes", [])
    pedals = notes_data.get("pedals", [])
    mix_stats: dict = {}
    if opts.get("mix_check") and notes:
        notes = _mix_check(pdir, notes, mix_stats)
    vocal_raw = vocal.get("notes", []) if opts.get("vocals", True) else []
    # the key is estimated on the original pitches, then transposed with them
    detected_key = estimate_key(notes + vocal_raw)
    semis = int(ov.get("transpose") or 0)
    if semis:
        notes = [dict(n, pitch=int(min(108, max(21, n["pitch"] + semis)))) for n in notes]
    vnotes = vocal_raw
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
    detected_bpm = float(grid.bpm)
    if ov.get("bpm"):
        grid.bpm = float(ov["bpm"])

    detail = opts.get("detail", "full")
    if ov.get("key"):
        key = key_from_name(ov["key"])
    else:
        key = _transpose_key(detected_key, semis)
    q = quantize_notes(notes, grid, detail)
    vevents = quantize_vocal(vnotes, grid, detail)
    groups, starts, cons_log = None, None, []
    if opts.get("consistency", True) and q:
        from .ml.evidence import from_file as load_evidence
        from .music.arrange import total_length
        from .music.consistency import make_consistent

        bq_ = grid.beat_ql
        last = max(n.off for n in q)
        total = total_length(grid, last)
        pickup = grid.pickup_beats * bq_
        starts = ([Fraction(0)] if pickup > 0 else []) + [pickup + k * grid.bar_ql
                                                          for k in range(int((total - pickup) / grid.bar_ql) + 1)
                                                          if pickup + k * grid.bar_ql < total]
        ev = load_evidence(pdir / "audio" / "piano.flac", (proj.get("analysis") or {}).get("tuning_cents") or 0.0)

        def time_of_ql(x):
            return grid.time_of_beat(float(Fraction(x) / bq_) - grid.pickup_beats)

        q, groups = make_consistent(q, starts, total, time_of_ql, ev, log=cons_log)
    if progress:
        progress(0.35)

    title = ov.get("title") or proj.get("title") or "Untitled"
    composer = ov.get("composer") if ov.get("composer") is not None else (proj.get("artist") or "")
    spec = build_spec(title=title, composer=composer, grid=grid, key=key, piano=q, pedals=pedals,
                      vocal_events=vevents or None, detail=detail, repeat_groups=groups, repeat_starts=starts)
    bq = float(grid.beat_ql)
    n_beats = int(np.ceil(float(spec.total_ql) / bq)) + 2
    beat_times = np.atleast_1d(grid.time_of_beat(np.arange(n_beats, dtype=float) - grid.pickup_beats))
    doc = S.from_spec(spec, [float(t) for t in beat_times], meta={"subtitle": ov.get("subtitle") or ""})
    doc["tempo"]["auto_bpm"] = round(detected_bpm, 2)
    extra = {"grid_source": grid.source}
    if cons_log:
        extra["repeats"] = cons_log[0]
    if mix_stats:
        extra["mix_recovered"] = mix_stats.get("mix_restored", 0)
    return doc, extra


def render_doc(pdir: Path, doc: dict, opts: dict, progress=None) -> int:
    """Write score.musicxml, the SVG pages and timing.json for a doc. Returns the page count."""
    score_dir = Path(pdir) / "score"
    score_dir.mkdir(parents=True, exist_ok=True)
    emitted = Emitted()
    if not opts.get("vocals", True):
        doc = {**doc, "notes": [n for n in doc["notes"] if n["staff"] != "vocal"]}
    xml = write_musicxml(doc, score_dir / "score.musicxml", layout=opts.get("layout", "vocal_piano"),
                         show_chords=opts.get("chords", True), show_pedal=opts.get("pedal", True),
                         show_dynamics=opts.get("dynamics", True), emitted=emitted)
    if progress:
        progress(0.55)
    meta = doc.get("meta", {})
    header = {"title": meta.get("title") or "Untitled", "subtitle": meta.get("subtitle") or "",
              "composer": meta.get("composer") or "", "left": meta.get("lyricist") or ""}
    svgs = render_svgs(xml, opts.get("paper", "letter"), header=header, emitted=emitted,
                       roomy=bool(doc.get("written")))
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
    # PDF / MIDI exports and the rendered notes become stale
    for stale in ("score.pdf", "score.mid", "notes.flac", "spec.json"):
        (score_dir / stale).unlink(missing_ok=True)
    write_json(score_dir / "timing.json", S.timing_json(doc))
    return len(svgs)


def doc_summary(doc: dict, opts: dict) -> dict:
    meas = S.measures(doc)
    num, den = (meas[0]["num"], meas[0]["den"]) if meas else (4, 4)
    compound = S.is_compound(num, den)
    fifths, mode = int(doc["key"]["fifths"]), doc["key"].get("mode", "major")
    tonic = (MINOR_INV if mode == "minor" else MAJOR_INV).get(fifths, 0)
    key = Key(tonic, mode, fifths)
    piano = [n for n in doc["notes"] if n["staff"] != "vocal"]
    vocal = [n for n in doc["notes"] if n["staff"] == "vocal"]
    return {
        "key": key.name,
        "key_short": key.short,
        "bpm": round(float(doc["tempo"]["bpm"])),
        "beat_unit": "dotted-quarter" if compound else ("quarter" if den == 4 else "eighth" if den == 8 else "half"),
        "time_signature": f"{num}/{den}",
        "measures": len(meas),
        "notes": len(piano),
        "vocal_notes": len(vocal),
        "chords": len(doc.get("chords", [])),
        "voice_staff": bool(vocal) or bool(doc.get("keep_vocal")),
        "has_vocal_staff": (bool(vocal) or bool(doc.get("keep_vocal"))) and opts.get("layout", "vocal_piano") == "vocal_piano"
        and opts.get("vocals", True),
    }


MAJOR_INV = {v: k for k, v in MAJOR_FIFTHS.items()}
MINOR_INV = {v: k for k, v in MINOR_FIFTHS.items()}


def apply_overrides_to_doc(doc: dict, proj: dict) -> None:
    """Title, subtitle and composer always come from the project (the Adjust panel)."""
    ov = proj.get("overrides", {})
    doc["meta"]["title"] = ov.get("title") or proj.get("title") or doc["meta"].get("title") or "Untitled"
    doc["meta"]["composer"] = ov.get("composer") if ov.get("composer") is not None else (proj.get("artist") or "")
    doc["meta"]["subtitle"] = ov.get("subtitle") or ""


def is_edited(pdir: Path, proj: dict | None = None) -> bool:
    proj = proj if proj is not None else read_json(Path(pdir) / "project.json", {})
    return bool(proj.get("edited")) and (Path(pdir) / "score" / "doc.json").exists()


def engrave_project(project_dir: Path, progress=None) -> dict:
    """(Re)create the doc (unless the user edited it), score.musicxml and the SVG pages.
    Returns the analysis summary."""
    pdir = Path(project_dir)
    proj = read_json(pdir / "project.json", {})
    opts = proj.get("options", {})
    extra = {}
    if is_edited(pdir, proj):
        doc = read_json(pdir / "score" / "doc.json")
    else:
        doc, extra = build_auto_doc(pdir, proj, progress)
    apply_overrides_to_doc(doc, proj)
    write_json(pdir / "score" / "doc.json", doc)
    pages = render_doc(pdir, doc, opts, progress)
    summary = {**doc_summary(doc, opts), "pages": pages, **extra}
    def bump(p):
        p.setdefault("analysis", {}).update(summary)
        p["version"] = int(p.get("version", 0)) + 1

    update_json(pdir / "project.json", bump)
    if progress:
        progress(1.0)
    return summary


def refresh_vocal_in_doc(pdir: Path) -> None:
    """New lyrics on an edited sheet: replace only the vocal staff of the doc with a freshly
    arranged one, keeping the user's piano edits."""
    pdir = Path(pdir)
    proj = read_json(pdir / "project.json", {})
    if not is_edited(pdir, proj):
        return
    doc = read_json(pdir / "score" / "doc.json")
    auto, _ = build_auto_doc(pdir, proj)
    doc["notes"] = [n for n in doc["notes"] if n["staff"] != "vocal"]
    for n in auto["notes"]:
        if n["staff"] == "vocal":
            doc["notes"].append({**n, "id": S.new_id(doc, "notes")})
    if any(n["staff"] == "vocal" for n in doc["notes"]) and "vocal" not in doc["staves"]:
        doc["staves"] = ["vocal"] + [s for s in doc["staves"] if s != "vocal"]
    S.normalize(doc)
    write_json(pdir / "score" / "doc.json", doc)
