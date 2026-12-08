"""The full transcription pipeline (runs inside the worker process)."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from . import engine
from .audio_io import SR, load_audio, probe, read_audio, resample, save_audio
from .engrave import engrave_project, read_json, write_json
from .progress import Reporter

log = logging.getLogger("keyscribe.pipeline")

STAGES = [
    ("prepare", "Preparing audio", 0.03),
    ("vocals", "Separating the vocals", 0.22),
    ("piano", "Finding the piano", 0.12),
    ("transcribe", "Transcribing the piano", 0.20),
    ("rhythm", "Detecting tempo & time signature", 0.05),
    ("melody", "Tracing the vocal melody", 0.06),
    ("lyrics", "Reading the lyrics", 0.22),
    ("engrave", "Engraving the sheet music", 0.10),
]


def _update_project(pdir: Path, **fields):
    from .store import update_json

    analysis = fields.pop("analysis", None)

    def change(proj):
        proj.update(fields)
        if analysis:
            proj.setdefault("analysis", {}).update(analysis)

    return update_json(Path(pdir) / "project.json", change)


def _with_device_fallback(fn, device_pref, reporter: Reporter, what: str):
    """Run fn(device_pref); on GPU out-of-memory, retry on the CPU."""
    from .ml.runtime import free_memory, is_oom

    try:
        return fn(device_pref)
    except Exception as exc:
        if is_oom(exc) and device_pref != "cpu":
            free_memory()
            reporter.warn(f"The GPU ran out of memory during {what}; continuing on the CPU (slower).")
            return fn("cpu")
        raise


def run_full(pdir: Path, reporter: Reporter, device_pref: str = "auto") -> dict:
    from .ml.runtime import configure_cpu_threads

    configure_cpu_threads()
    pdir = Path(pdir)
    proj = read_json(pdir / "project.json", {})
    opts = proj.get("options", {})
    audio_dir, data_dir = pdir / "audio", pdir / "data"
    audio_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    timings = {}
    from . import quality

    qp = quality.plan(opts.get("quality"))
    reporter.info("stage_weights", quality.STAGE_WEIGHTS[qp["preset"]])
    reporter.info("quality", {"preset": qp["preset"], "label": quality.LABELS[qp["preset"]]})
    for note in qp["notes"]:
        reporter.warn(note)

    # 1. decode ----------------------------------------------------------------------
    t0 = time.time()
    reporter.stage("prepare", "Preparing audio")
    src = proj.get("source_path")
    mix = load_audio(src, SR)
    duration = mix.shape[1] / SR
    save_audio(audio_dir / "mix.flac", mix)
    _update_project(pdir, duration=round(duration, 2))
    reporter.progress(1.0, force=True)
    timings["prepare"] = time.time() - t0

    # 2. vocals ---------------------------------------------------------------------
    t0 = time.time()
    reporter.stage("vocals", "Separating the vocals")
    from .ml.separation import (PianoIsolator, VocalSeparator, choose_piano_source, rms,
                                separate_vocals_ensemble)

    vocal_ckpt = {"bs": "vocals", "mel": "vocals_mel"}

    def do_vocals(dev):
        factories = [lambda k=k: VocalSeparator(engine.model_path(vocal_ckpt[k]), dev, kind=k,
                                                overlap=qp["vocal_overlap"]) for k in qp["vocal_models"]]
        if len(factories) > 1:
            return separate_vocals_ensemble(mix, factories, progress=reporter.progress)
        sep = factories[0]()
        try:
            return sep.separate(mix, progress=reporter.progress)
        finally:
            sep.close()

    vocals, accomp = _with_device_fallback(do_vocals, device_pref, reporter, "vocal separation")
    vocal_share = (rms(vocals) ** 2) / max(rms(mix) ** 2, 1e-12)
    save_audio(audio_dir / "vocals.flac", vocals)
    save_audio(audio_dir / "accompaniment.flac", accomp)
    timings["vocals"] = time.time() - t0

    # 3. piano isolation --------------------------------------------------------------
    t0 = time.time()
    reporter.stage("piano", "Finding the piano")

    def do_stems(dev):
        iso = PianoIsolator(engine.model_path("stems"), dev, shifts=qp["demucs_shifts"])
        try:
            return iso.separate(accomp, progress=part(0.0, 0.3 if qp.get("sw") else 1.0))
        finally:
            iso.close()

    def do_sw(dev):
        from .ml.separation import StemSeparator

        sep = StemSeparator(engine.model_path("stems_sw"), dev, overlap=qp.get("vocal_overlap", 2))
        try:
            return sep.separate(accomp, progress=part(0.3, 1.0))
        finally:
            sep.close()

    def part(a, b):
        return lambda f: reporter.progress(a + (b - a) * float(f))

    from .progress import Cancelled

    qp["piano_iso"] = None
    try:
        stems = None
        if engine.model_path("stems").is_file():
            stems = _with_device_fallback(do_stems, device_pref, reporter, "piano isolation")
            qp["piano_iso"] = "demucs"
        if stems is None:
            raise FileNotFoundError("piano isolation model")
        piano_sig, decision = choose_piano_source(accomp, stems, opts.get("source_mode", "auto"))
        # the six-stem model only matters when the piano has to be pulled out of a band; for a
        # song with just a singer and a piano the accompaniment already is the piano
        if qp.get("sw") and decision.get("source") == "piano":
            from .ml.separation import check_stems

            try:
                sw = _with_device_fallback(do_sw, device_pref, reporter, "six-stem separation")
                ok, why = check_stems(accomp, sw, stems)
                log.info("BS-RoFormer SW check: %s", why)
                if ok:
                    qp["piano_iso"] = "sw"
                    piano_sig, decision = choose_piano_source(accomp, sw, opts.get("source_mode", "auto"))
                else:
                    reporter.warn("The six-stem separation model gave an implausible result on this song "
                                  f"({why}), so HT-Demucs isolated the piano instead.")
                del sw
            except Cancelled:
                raise
            except Exception as exc:
                log.warning("BS-RoFormer SW failed: %s", exc, exc_info=True)
                reporter.warn("The six-stem separation model could not run, so HT-Demucs isolated the piano.")
        elif qp.get("sw"):
            log.info("Six-stem separation skipped: %s", decision.get("note"))
        del stems
    except Exception as exc:
        if isinstance(exc, Cancelled):
            raise
        log.warning("Piano isolation unavailable (%s); using the whole accompaniment", exc)
        reporter.warn("Piano isolation was skipped; the whole accompaniment was transcribed.")
        piano_sig, decision = accomp, dict(source="accompaniment", piano_share=None,
                                           note="Transcribed the whole accompaniment.")
        qp["piano_iso"] = None
    save_audio(audio_dir / "piano.flac", piano_sig)
    reporter.info("piano_source", decision)
    timings["piano"] = time.time() - t0

    # 4. piano transcription -----------------------------------------------------------
    t0 = time.time()
    reporter.stage("transcribe", "Transcribing the piano")
    # For a singer with a piano, the original mix is transcribed too: it has the piano at full
    # quality, and the "Recover muffled notes" option compares it with the separated track when
    # the sheet is engraved (ml/fusion.py). Not done when the piano was pulled out of a band.
    mix_check = (qp.get("mix_check", True) and decision.get("source") == "accompaniment"
                 and vocal_share > 0.004 and opts.get("vocals", True))
    tune_info: dict = {}
    notes, pedals, used, mix_notes = transcribe_piano(piano_sig, qp, device_pref, reporter,
                                                      mix=mix if mix_check else None, info=tune_info)
    write_json(data_dir / "notes.json", {"notes": notes, "pedals": pedals, "models": used})
    if mix_notes is not None:
        write_json(data_dir / "notes_mix.json", {"notes": mix_notes})
    else:
        (data_dir / "notes_mix.json").unlink(missing_ok=True)
    timings["transcribe"] = time.time() - t0

    # 5. rhythm ---------------------------------------------------------------------
    t0 = time.time()
    reporter.stage("rhythm", "Detecting tempo & time signature")
    from .ml.beats import BeatTracker

    def do_beats(dev):
        ckpts = [engine.model_path(m) for m in qp["beat_models"]]
        bt = BeatTracker([c for c in ckpts if c.is_file()] or None, dev)
        try:
            return bt.track(mix, SR, progress=reporter.progress)
        finally:
            bt.close()

    info = _with_device_fallback(do_beats, device_pref, reporter, "beat tracking")
    beats_json = {
        "beats": [round(float(b), 4) for b in info["beats"]],
        "downbeats": [round(float(b), 4) for b in info["downbeats"]],
        "downbeat_act": None if info.get("downbeat_act") is None else
        [round(float(x), 3) for x in np.asarray(info["downbeat_act"])],
        "fps": info.get("fps", 50),
        "source": info.get("source"),
    }
    write_json(data_dir / "beats.json", beats_json)
    timings["rhythm"] = time.time() - t0

    # 6/7. vocals: melody + lyrics ------------------------------------------------------
    has_vocals = vocal_share > 0.004 and opts.get("vocals", True)
    words, language = [], None
    if has_vocals:
        t0 = time.time()
        reporter.stage("melody", "Tracing the vocal melody")
        from .ml.melody import track_pitch, vocal_activity

        pitch = _with_device_fallback(lambda dev: track_pitch(vocals, SR, dev, progress=reporter.progress),
                                      device_pref, reporter, "melody tracking")
        np.savez_compressed(data_dir / "pitch.npz", f0=pitch["f0"].astype(np.float32),
                            periodicity=pitch["periodicity"].astype(np.float32), rms=pitch["rms"].astype(np.float32))
        activity = vocal_activity(pitch)
        has_vocals = activity > 0.03
        timings["melody"] = time.time() - t0
    if has_vocals:
        t0 = time.time()
        reporter.stage("lyrics", "Reading the lyrics")
        try:
            if not engine.model_path("lyrics").is_file():
                raise FileNotFoundError("lyrics model")
            words, language = _lyrics(pdir, vocals, reporter, device_pref, proj)
        except Exception as exc:
            from .progress import Cancelled

            if isinstance(exc, Cancelled):
                raise
            log.warning("Lyrics failed (%s)", exc, exc_info=True)
            extra = " (the lyrics model needs a repair — see Settings)" if type(exc).__name__ == "ModelLoadError" else ""
            reporter.warn("The lyrics could not be read; the vocal melody was written without words" + extra + ".")
            write_json(data_dir / "words.json", {"words": [], "language": None, "source": None})
        timings["lyrics"] = time.time() - t0
    else:
        write_json(data_dir / "words.json", {"words": [], "language": None, "source": None})
        write_json(data_dir / "vocal_notes.json", {"notes": []})
    if has_vocals:
        build_vocal_notes(pdir)

    qp["beat_models"] = qp["beat_models"][:max(1, info.get("models", 1))]
    if not has_vocals:
        (data_dir / "notes_mix.json").unlink(missing_ok=True)   # nothing to tell apart without a singer
    _update_project(pdir, analysis={
        "has_vocals": bool(has_vocals), "vocal_share": round(float(vocal_share), 4),
        "mix_check": bool(has_vocals and (data_dir / "notes_mix.json").exists()),
        "tuning_cents": tune_info.get("tuning_cents"), "tuning_corrected": bool(tune_info.get("tuning_corrected")),
        "piano_source": decision, "language": language, "beat_source": beats_json["source"],
        "timings": {k: round(v, 1) for k, v in timings.items()},
        "quality": {"preset": qp["preset"], "label": quality.LABELS[qp["preset"]],
                    "models": quality.describe({**qp, "hft": "hft" in used, "aria": "aria" in used})
                    + _tuning_line(tune_info)},
    })

    # 8. engrave ---------------------------------------------------------------------
    reporter.stage("engrave", "Engraving the sheet music")
    summary = engrave_project(pdir, progress=reporter.progress)
    return summary


def _tuning_line(info: dict) -> list[str]:
    """What the Adjust panel says about a recording that was off concert pitch."""
    if not info.get("tuning_corrected"):
        return []
    c = float(info.get("tuning_cents") or 0)
    return [f"Tuning: {abs(c):.0f} cents {'sharp' if c > 0 else 'flat'}, corrected for the transcription"]


def transcribe_piano(sig: np.ndarray, qp: dict, device_pref: str, reporter: Reporter,
                     mix: np.ndarray | None = None, info: dict | None = None):
    """Run the piano transcriber(s) of the accuracy setting and merge them by note voting.

    With ``mix``, Transkun also transcribes the original mix (for ml/fusion.py).
    A recording that is clearly off concert pitch is brought to it first (ml/tuning.py); ``info``
    receives {"tuning_cents", "tuning_corrected"}.
    Returns (notes, pedals, used, mix_notes) where used lists the models that took part."""
    from . import quality
    from .ml.ensemble import agreement, combine
    from .ml.piano import PianoTranscriber
    from .ml.runtime import free_memory, is_oom
    from .progress import Cancelled

    k_time = 1.0
    try:
        from .ml import tuning

        cents, conf = tuning.estimate_tuning(sig, SR)
        corrected = conf >= tuning.MIN_CONFIDENCE and abs(cents) >= tuning.THRESHOLD
        if corrected:
            sig, k_time = tuning.to_concert_pitch(sig, SR, cents)
            if mix is not None:
                mix, _ = tuning.to_concert_pitch(mix, SR, cents)
            log.info("Tuning: %+.0f cents from concert pitch; transcribing at concert pitch", cents)
        if info is not None:
            info.update(tuning_cents=round(float(cents), 1), tuning_corrected=bool(corrected))
    except Exception as exc:
        log.warning("Tuning check failed: %s", exc, exc_info=True)

    def original_time(items):
        """Times measured on the pitch-corrected audio, back on the recording's clock."""
        if k_time != 1.0:
            for n in items or ():
                n["start"], n["end"] = float(n["start"]) * k_time, float(n["end"]) * k_time
        return items

    views = quality.TRANSKUN_VIEWS[:max(1, qp["transkun_views"])]
    cost = {"tk": 1.0, "hft": 0.7, "aria": 3.0}
    plan = (["tk"] * (len(views) + (mix is not None)) + (["hft"] if qp.get("hft") else [])
            + (["aria"] if qp.get("aria") else []))
    total = sum(cost[k] for k in plan)
    done = [0.0]

    def sub(kind):
        base = done[0]
        return lambda f: reporter.progress(min(0.999, (base + cost[kind] * float(f)) / total))

    def run_transkun(dev):
        done[0] = 0.0
        runs, ped, mix_notes = [], [], None
        tr = PianoTranscriber(dev)
        try:
            for i, view in enumerate(views):
                n, p = tr.transcribe(sig, SR, progress=sub("tk"), **view)
                runs.append(n)
                if i == 0:
                    ped = p
                done[0] += cost["tk"]
            if mix is not None:
                mix_notes, _ = tr.transcribe(mix, SR, progress=sub("tk"), **views[0])
                done[0] += cost["tk"]
        finally:
            tr.close()
        return runs, ped, mix_notes

    tk_runs, pedals, mix_notes = _with_device_fallback(run_transkun, device_pref, reporter, "piano transcription")
    used = ["transkun"]
    extra = {}
    for kind, mid, name in (("hft", "piano_hft", "hFT-Transformer"), ("aria", "piano_aria", "Aria-AMT")):
        if not qp.get(kind):
            continue
        model = None
        try:
            if kind == "hft":
                from .ml.hft import HFTTranscriber

                model = HFTTranscriber(engine.model_path(mid), device_pref)
            else:
                from .ml.aria import AriaTranscriber

                model = AriaTranscriber(engine.model_path(mid), device_pref)
            extra[kind] = model.transcribe(sig, SR, progress=sub(kind))
        except Cancelled:
            raise
        except Exception as exc:
            log.warning("%s failed: %s", name, exc, exc_info=not is_oom(exc))
            reporter.warn(f"{name} could not run on this song, so it was left out of the vote."
                          + (" (not enough GPU memory)" if is_oom(exc) else ""))
        finally:
            if model is not None:
                model.close()
            free_memory()
        done[0] += cost[kind]

    reference = tk_runs[0]
    for kind in list(extra):
        if len(reference) >= 20:
            agree = agreement(extra[kind], reference)
            log.info("%s agreement with Transkun: %.3f", kind, agree)
            if agree < 0.4:
                name = {"hft": "hFT-Transformer", "aria": "Aria-AMT"}[kind]
                reporter.warn(f"{name} disagreed strongly with the other models on this song, "
                              "so it was left out of the vote.")
                del extra[kind]
    used += list(extra)
    notes = combine(tk_runs, extra.get("hft"), extra.get("aria"), extra_votes=qp["preset"] == "max", pedals=pedals)
    reporter.progress(1.0, force=True)
    return original_time(notes), original_time(pedals), used, original_time(mix_notes)


def _lyrics(pdir: Path, vocals: np.ndarray, reporter: Reporter, device_pref: str, proj: dict):
    from .ml.lyrics import LyricsEngine, words_to_text

    v16 = resample(vocals.mean(0).astype(np.float32), SR, 16000)
    user_text = (proj.get("lyrics_user") or "").strip()
    language = proj.get("options", {}).get("language") or None

    def run(dev):
        eng = LyricsEngine(engine.model_path("lyrics"), dev)
        try:
            if user_text:
                return eng.align(v16, user_text, language, progress=reporter.progress) + ("user",)
            return eng.transcribe(v16, language, progress=reporter.progress) + ("auto",)
        finally:
            eng.close()

    words, language, source = _with_device_fallback(run, device_pref, reporter, "lyrics")
    write_json(pdir / "data" / "words.json", {"words": words, "language": language, "source": source})
    text = user_text if source == "user" else words_to_text(words)
    _update_project(pdir, lyrics_text=text, analysis={"lyrics_source": source, "language": language})
    return words, language


def build_vocal_notes(pdir: Path) -> int:
    """Combine sung syllables (words.json) with the pitch contour (pitch.npz)."""
    from .ml.lyrics import words_to_syllables
    from .ml.melody import notes_from_syllables, notes_without_lyrics

    data_dir = Path(pdir) / "data"
    pz = data_dir / "pitch.npz"
    if not pz.exists():
        write_json(data_dir / "vocal_notes.json", {"notes": []})
        return 0
    with np.load(pz) as z:
        pitch = {"f0": z["f0"].astype(float), "periodicity": z["periodicity"].astype(float), "rms": z["rms"].astype(float)}
    w = read_json(data_dir / "words.json", {"words": []})
    words = w.get("words", [])
    if words:
        sylls = words_to_syllables(words, w.get("language"), pitch)
        notes = notes_from_syllables(pitch, sylls)
    else:
        notes = notes_without_lyrics(pitch)
    write_json(data_dir / "vocal_notes.json", {"notes": notes})
    return len(notes)


def run_lyrics(pdir: Path, reporter: Reporter, device_pref: str = "auto") -> dict:
    """Re-align (user lyrics) or re-transcribe the lyrics, then re-engrave."""
    pdir = Path(pdir)
    proj = read_json(pdir / "project.json", {})
    reporter.stage("lyrics", "Matching the lyrics to the singing")
    vocals = read_audio(pdir / "audio" / "vocals.flac")
    words, language = _lyrics(pdir, vocals, reporter, device_pref, proj)
    build_vocal_notes(pdir)
    from .engrave import refresh_vocal_in_doc

    refresh_vocal_in_doc(pdir)
    reporter.stage("engrave", "Engraving the sheet music")
    return engrave_project(pdir, progress=reporter.progress)


def source_info(path: str) -> dict:
    return probe(path)
