"""Start the real backend with a demo library for browser-based UI tests."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from devpaths import DEV, REPO, TMP  # noqa: E402,F401  (development data location)
import json, os, shutil, sys, time
from pathlib import Path

DATA = Path(os.environ.get("KEYSCRIBE_DATA", f"{TMP}/ks_ui"))
os.environ["KEYSCRIBE_DATA"] = str(DATA)
os.environ.setdefault("KEYSCRIBE_MODELS", f"{TMP}/ks_ui_models")
os.environ["KEYSCRIBE_DEV"] = "1"
sys.path.insert(0, f"{REPO}/app")

from keyscribe import engine, library, paths  # noqa: E402
from keyscribe.audio_io import load_audio, save_audio  # noqa: E402
from keyscribe.engrave import engrave_project, write_json  # noqa: E402

def ensure_models(ready=True):
    md = Path(os.environ["KEYSCRIBE_MODELS"]); md.mkdir(parents=True, exist_ok=True)
    for m in engine.MODELS:
        f = md / m["file"]
        if ready and not f.exists():
            if m.get("size"):
                os.symlink(f"{DEV}/models/" + m["file"], f) if Path(f"{DEV}/models/" + m["file"]).exists() else None
            else:
                f.write_bytes(b"0" * 2_000_000)
        if not ready and f.exists():
            f.unlink()

def demo_project(name, wav, gt_key, title, artist, with_vocals_from=None):
    meta = json.load(open(f"{DEV}/testdata/gt/meta.json"))[gt_key]
    proj = library.new_project(wav, info={"title": title, "artist": artist, "duration": meta["duration"]})
    pdir = library.project_dir(proj["id"])
    mix = load_audio(wav)
    save_audio(pdir / "audio" / "mix.flac", mix)
    save_audio(pdir / "audio" / "piano.flac", mix)
    num, den = map(int, meta["ts"].split("/")); compound = den == 8 and num % 3 == 0
    qbpm = meta["bpm"] * (1.5 if compound else 1); beat_len = (60 / qbpm) * (1.5 if compound else 4 / den)
    import numpy as np
    beats = (np.arange(int(meta["duration"] / beat_len) + 2) * beat_len).round(4).tolist()
    bpb = num // 3 if compound else num
    write_json(pdir / "data" / "notes.json", {"notes": meta["notes"], "pedals": []})
    write_json(pdir / "data" / "beats.json", {"beats": beats, "downbeats": beats[::bpb], "downbeat_act": None, "fps": 50, "source": "test"})
    write_json(pdir / "data" / "vocal_notes.json", {"notes": []})
    library.update_project(proj["id"], status="ready", analysis={"has_vocals": False})
    engrave_project(pdir)
    return proj["id"]

def build_library():
    if DATA.exists():
        shutil.rmtree(DATA)
    DATA.mkdir(parents=True)
    ids = {}
    ids["maple"] = demo_project("maple", f"{DEV}/testdata/gt/maple_leaf.wav", "maple_leaf", "Maple Leaf Rag", "Scott Joplin")
    ids["ballad"] = demo_project("ballad", f"{DEV}/testdata/gt/ballad_44.wav", "ballad_44", "Evening Ballad", "Keyscribe Demo")
    # vocal project from the pipeline integration test, if present
    src = Path(f"{TMP}/ksdata/library")
    if src.exists():
        for d in src.iterdir():
            if (d / "score" / "pages" / "page-1.svg").exists():
                shutil.copytree(d, paths.library_dir() / d.name)
                library.update_project(d.name, status="ready", edited=False,
                                       analysis={"has_vocals": True, "lyrics_source": "auto", "language": "en"},
                                       lyrics_text="Let's go fishin'\ndown by the river side today\nwe will catch")
                engrave_project(paths.library_dir() / d.name)   # with this version's engraver
                ids["vocal"] = d.name
                break
    return ids

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "ready"
    ensure_models(ready=(mode != "setup"))
    ids = build_library() if mode != "keep" else {}
    from keyscribe.server import App, Server
    app = App()
    srv = Server(app, port=int(os.environ.get("KS_PORT", "8765"))).start()
    json.dump({"url": srv.url, "token": app.token, "ids": ids}, open(f"{TMP}/ks_ui_info.json", "w"))
    print("READY", srv.url, flush=True)
    while True:
        time.sleep(1)
