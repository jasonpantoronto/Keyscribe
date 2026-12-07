"""Accuracy settings: which models and how many passes each stage of the pipeline uses.

Fast     one model per task (the original pipeline).
High     the piano is isolated with BS-RoFormer SW (six stems; checked against HT-Demucs), three
         Beat This! models are averaged, three Transkun passes on shifted views must all agree on
         a note, and note lengths come from hFT-Transformer. Extra download ~890 MB.
Maximum  High with five Transkun passes, plus a second vocal-separation model (Mel-Band RoFormer,
         averaged with BS-RoFormer, denser windows) and the ~110M-parameter Aria-AMT, which
         together with hFT-Transformer can confirm notes that all but one pass found. ~1.4 GB more.
"""
from __future__ import annotations

from . import engine

PRESETS = ("fast", "high", "max")
LABELS = {"fast": "Fast", "high": "High", "max": "Maximum"}

# Transkun test-time views: (time shift in s, peak level). Shifting moves every 16 s segment
# boundary, the level change gives the network a slightly different input.
# High uses the first three, Maximum all five.
TRANSKUN_VIEWS = [dict(shift=0.0, gain=0.9), dict(shift=2.75, gain=0.7), dict(shift=5.3, gain=0.5),
                  dict(shift=1.4, gain=0.8), dict(shift=4.1, gain=0.6)]

# relative time each stage takes, per setting (for the progress bar)
STAGE_WEIGHTS = {
    "fast": {"prepare": .03, "vocals": .22, "piano": .12, "transcribe": .20, "rhythm": .05, "melody": .06,
             "lyrics": .22, "engrave": .10},
    "high": {"prepare": .01, "vocals": .17, "piano": .20, "transcribe": .29, "rhythm": .05, "melody": .04,
             "lyrics": .20, "engrave": .04},
    "max": {"prepare": .01, "vocals": .26, "piano": .14, "transcribe": .41, "rhythm": .03, "melody": .02,
            "lyrics": .11, "engrave": .02},
}


def default_preset(gpu: dict | None) -> str:
    return "high" if gpu and gpu.get("nvidia") else "fast"


def resolve(requested: str | None, gpu: dict | None = None) -> str:
    if requested in PRESETS:
        return requested
    return default_preset(gpu if gpu is not None else engine.engine_info().get("gpu"))


def plan(requested: str | None, gpu: dict | None = None) -> dict:
    """Concrete settings for a run. Missing optional models degrade gracefully (with a note)."""
    preset = resolve(requested, gpu)
    p = {
        "preset": preset,
        "vocal_models": ["bs"],
        "vocal_overlap": 2,
        "demucs_shifts": 1,
        "transkun_views": 1,
        "hft": False,
        "aria": False,
        "beat_models": ["beats"],
        "sw": False,
        "notes": [],
    }
    if preset in ("high", "max"):
        p["demucs_shifts"] = 2
        p["transkun_views"] = 3
        p["beat_models"] += [m for m in ("beats1", "beats2") if engine.model_ready(m)]
    missing = []
    if preset in ("high", "max"):
        if len(p["beat_models"]) < 3:
            missing.append("extra Beat This! models")
        if engine.model_ready("piano_hft"):
            p["hft"] = True
        else:
            missing.append("hFT-Transformer")
        if engine.model_ready("stems_sw"):
            p["sw"] = True
        else:
            missing.append("BS-RoFormer SW")
    if preset == "max":
        p["vocal_overlap"] = 4
        p["demucs_shifts"] = 3
        p["transkun_views"] = 5
        if engine.model_ready("vocals_mel"):
            p["vocal_models"].append("mel")
        else:
            missing.append("Mel-Band RoFormer")
        if engine.model_ready("piano_aria"):
            p["aria"] = True
        else:
            missing.append("Aria-AMT")
    if missing:
        p["notes"].append("Not downloaded yet, so skipped: " + ", ".join(missing) + ".")
    return p


def describe(p: dict) -> list[str]:
    """Human-readable list of what was used (shown under "Analysis" in the app)."""
    vocal = " + ".join({"bs": "BS-RoFormer", "mel": "Mel-Band RoFormer"}[m] for m in p["vocal_models"])
    piano = ["Transkun" + (f" ×{p['transkun_views']}" if p["transkun_views"] > 1 else "")]
    if p.get("hft"):
        piano.append("hFT-Transformer")
    if p.get("aria"):
        piano.append("Aria-AMT")
    beats = "Beat This!" + (f" ×{len(p['beat_models'])}" if len(p["beat_models"]) > 1 else "")
    out = [f"Vocals: {vocal}"]
    iso = p.get("piano_iso")
    if iso:
        out.append("Piano isolation: " + ("BS-RoFormer SW" if iso == "sw" else "HT-Demucs"))
    return out + [f"Piano: {' + '.join(piano)}", f"Beats: {beats}"]
