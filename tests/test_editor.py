"""The sheet editor's backend: edit operations on the score doc, undo / redo, the interplay with the
Adjust panel, and a fuzz of random edits whose MusicXML must stay valid (Verovio + music21).

    python tests/test_editor.py [n_fuzz]
"""
from devpaths import DEV, REPO, TMP  # noqa: E402,F401  (development data location)
import json
import os
import random
import re
import shutil
import sys
from fractions import Fraction

DATA = TMP / "ks_editor_test"
shutil.rmtree(DATA, ignore_errors=True)
os.environ["KEYSCRIBE_DATA"] = str(DATA)
os.environ["KEYSCRIBE_DEV"] = "1"
sys.path.insert(0, f"{REPO}/app")
sys.path.insert(0, str(REPO / "tests"))

from keyscribe import library  # noqa: E402
from keyscribe.engrave import engrave_project, read_json, write_json  # noqa: E402
from keyscribe.music import score as S  # noqa: E402
from keyscribe.music.musicxml import write_musicxml  # noqa: E402
from keyscribe.music.render import _toolkit  # noqa: E402
from keyscribe.server import App  # noqa: E402
from test_engrave_fuzz import check_xml  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""), flush=True)
    if not cond:
        FAILS.append(name)


def demo_project():
    import numpy as np

    from keyscribe.audio_io import load_audio, save_audio

    meta = json.load(open(f"{DEV}/testdata/gt/meta.json"))["ballad_44"]
    wav = f"{DEV}/testdata/gt/ballad_44.wav"
    proj = library.new_project(wav, info={"title": "Evening Ballad", "artist": "Test", "duration": meta["duration"]})
    pdir = library.project_dir(proj["id"])
    mix = load_audio(wav)
    save_audio(pdir / "audio" / "mix.flac", mix)
    beat = 60 / meta["bpm"]
    beats = (np.arange(int(meta["duration"] / beat) + 2) * beat).round(4).tolist()
    write_json(pdir / "data" / "notes.json", {"notes": meta["notes"], "pedals": [
        {"start": 0.1, "end": 2.0, "kind": "sustain", "value": 100}]})
    write_json(pdir / "data" / "beats.json", {"beats": beats, "downbeats": beats[::4], "downbeat_act": None,
                                              "fps": 50, "source": "test"})
    vocal = [{"start": 1.0 + i * 0.7, "end": 1.6 + i * 0.7, "pitch": 67 + (i % 5), "lyric": w, "syllabic": "single"}
             for i, w in enumerate("when the night is deep and long".split())]
    write_json(pdir / "data" / "vocal_notes.json", {"notes": vocal})
    library.update_project(proj["id"], status="ready", analysis={"has_vocals": True})
    engrave_project(pdir)
    return proj["id"], pdir


def svg_text(pdir):
    return "".join(p.read_text() for p in sorted((pdir / "score" / "pages").glob("*.svg")))


def verovio_ok(xml):
    r, w = os.pipe()
    saved = os.dup(2)
    os.dup2(w, 2)
    try:
        tk = _toolkit("letter")
        ok = tk.loadData(xml)
        for pg in range(1, tk.getPageCount() + 1):
            tk.renderToSVG(pg)
    finally:
        os.dup2(saved, 2)
        os.close(w)
    err = os.read(r, 1 << 20).decode(errors="replace")
    os.close(r)
    # (a hairpin that starts and ends on the same rest is dropped by Verovio: harmless, so allowed)
    bad = [ln for ln in err.splitlines() if ("Warning" in ln or "Error" in ln)
           and not ("hairpin" in ln and "is ignored" in ln)]
    return ok and not bad, bad


def voices_ok(doc):
    """Within a voice, chords (same onset) share one length and never overlap."""
    for staff in S.STAVES:
        for v in (1, 2):
            ns = [n for n in doc["notes"] if n["staff"] == staff and n["voice"] == v and not n.get("grace")]
            by_on = {}
            for n in ns:
                by_on.setdefault(S.q(n["on"]), set()).add(S.q(n["dur"]))
            ons = sorted(by_on)
            for a, b in zip(ons, ons[1:]):
                if len(by_on[a]) != 1 or a + next(iter(by_on[a])) > b:
                    return False, (staff, v, a, by_on[a], b)
    return True, None


def main(n_fuzz=40):
    app = App()
    pid, pdir = demo_project()
    doc = read_json(pdir / "score" / "doc.json")
    check("doc written by the engraver", doc and doc["format"] == S.FORMAT and len(doc["notes"]) > 50)
    check("vocal staff with lyrics in the doc", any(n["staff"] == "vocal" and n.get("lyric") for n in doc["notes"]))
    svg = svg_text(pdir)
    ids = set(re.findall(r'id="([^"]+)"', svg))
    check("every note id is in the SVG", all(n["id"] in ids for n in doc["notes"]))
    check("chord symbols keep their ids", doc["chords"] and all(c["id"] in ids for c in doc["chords"]))
    check("pedal marks get ids", any(i.startswith(doc["pedals"][0]["id"] + ":") for i in ids) if doc["pedals"]
          else True)
    check("not edited at first", not app.project(pid)["edited"])

    # --- add / move / delete notes
    rh = [n for n in doc["notes"] if n["staff"] == "rh"]
    first = rh[0]
    r = app.edit(pid, [{"op": "add", "kind": "notes", "item": {"staff": "rh", "on": "0", "dur": "1/2", "pitch": 84}}])
    new_id = r["created"][0]
    doc = app.doc(pid)
    check("add a note", any(n["id"] == new_id and n["pitch"] == 84 for n in doc["notes"]))
    check("project marked edited", app.project(pid)["edited"])
    check("new note drawn", new_id in svg_text(pdir))
    app.edit(pid, [{"op": "update", "id": first["id"], "set": {"pitch": first["pitch"] + 2}}])
    check("move a note up", S.find(app.doc(pid), first["id"])["pitch"] == first["pitch"] + 2)
    app.edit(pid, [{"op": "delete", "ids": [new_id]}])
    check("delete a note", not any(n["id"] == new_id for n in app.doc(pid)["notes"]))
    # undo / redo
    app.undo(pid)
    check("undo brings the note back", any(n["id"] == new_id for n in app.doc(pid)["notes"]))
    app.undo(pid, redo=True)
    check("redo deletes it again", not any(n["id"] == new_id for n in app.doc(pid)["notes"]))

    # --- everything else on a piano sheet
    doc = app.doc(pid)
    rh = [n for n in doc["notes"] if n["staff"] == "rh"]
    a, b = rh[1], rh[4]
    ops = [
        {"op": "update", "id": a["id"], "set": {"artic": ["staccato", "accent"], "orn": "trill", "fing": "3",
                                                "arp": True}},
        {"op": "update", "id": b["id"], "set": {"artic": ["fermata", "tenuto"], "tie": True}},
        {"op": "add", "kind": "slurs", "item": {"from": a["id"], "to": b["id"]}},
        {"op": "add", "kind": "dynamics", "item": {"staff": "lh", "at": "2", "mark": "pp"}},
        {"op": "add", "kind": "hairpins", "item": {"staff": "rh", "start": "1", "end": "6", "type": "dim"}},
        {"op": "add", "kind": "pedals", "item": {"start": "4", "end": "8"}},
        {"op": "add", "kind": "ottavas", "item": {"staff": "rh", "start": "8", "end": "12", "shift": 8}},
        {"op": "add", "kind": "texts", "item": {"staff": "rh", "at": "4", "text": "dolce", "kind": "expression"}},
        {"op": "add", "kind": "texts", "item": {"staff": "rh", "at": "0", "text": "Verse", "kind": "rehearsal"}},
        {"op": "add", "kind": "chords", "item": {"at": "3", "text": "F#m7/C#"}},
        {"op": "add", "kind": "chords", "item": {"at": "5", "text": "N.C."}},
        {"op": "add", "kind": "changes", "item": {"type": "key", "at": "16", "fifths": -3, "mode": "minor"}},
        {"op": "add", "kind": "changes", "item": {"type": "clef", "staff": "lh", "at": "8", "clef": "G2"}},
        {"op": "add", "kind": "changes", "item": {"type": "time", "at": "24", "num": 3, "den": 4}},
        {"op": "add", "kind": "barlines", "item": {"at": "16", "type": "double"}},
        {"op": "add", "kind": "barlines", "item": {"at": "4", "type": "repeat-start"}},
        {"op": "add", "kind": "barlines", "item": {"at": "12", "type": "repeat-end"}},
        {"op": "add", "kind": "endings", "item": {"start": "8", "end": "12", "number": "1"}},
        {"op": "add", "kind": "breaks", "item": {"at": "20", "type": "system"}},
        {"op": "add", "kind": "notes", "item": {"staff": "rh", "on": "2", "dur": "1/8", "pitch": 79, "grace": True}},
        {"op": "add", "kind": "notes", "item": {"staff": "rh", "voice": 2, "on": "0", "dur": "4", "pitch": 60}},
        {"op": "add", "kind": "notes", "item": {"staff": "rh", "on": "6", "dur": "1/3", "pitch": 72}},
        {"op": "add", "kind": "notes", "item": {"staff": "rh", "on": "19/3", "dur": "1/3", "pitch": 74}},
        {"op": "add", "kind": "notes", "item": {"staff": "rh", "on": "20/3", "dur": "1/3", "pitch": 76}},
    ]
    r = app.edit(pid, ops)
    doc = app.doc(pid)
    check("all notation elements added", len(r["created"]) == 22, f"{len(r['created'])} created")
    xml = (pdir / "score" / "score.musicxml").read_text()
    ok, bad = verovio_ok(xml)
    check("Verovio reads the edited score cleanly", ok, "; ".join(bad[:3]))
    probs = check_xml(xml, doc)
    check("every voice fills its measures", not probs, "; ".join(probs[:3]))
    for tag in ("<staccato/>", "<accent/>", "trill-mark", "<fingering>3</fingering>", "<arpeggiate/>", "<fermata",
                "<tenuto/>", '<slur id="', "<pp/>", 'wedge type="diminuendo"', '<pedal type="start"',
                "octave-shift", "dolce", "<rehearsal", "<harmony", "N.C.", "<fifths>-3</fifths>",
                "<beats>3</beats>", "light-light", 'repeat direction="forward"', 'repeat direction="backward"',
                '<ending number="1"', 'new-system="yes"', "<grace", "<voice>2</voice>", "<time-modification>",
                "<sign>G</sign><line>2</line></clef></attributes>"):
        check(f"MusicXML has {tag}", tag in xml)
    svg = svg_text(pdir)
    for kind in ("dynamics", "texts", "chords"):
        check(f"{kind} selectable in the SVG", all(e["id"] in svg for e in doc[kind]))
    check("hairpin and slur ids kept", all(e["id"] in svg for e in doc["hairpins"] + doc["slurs"]))
    ok_v, info = voices_ok(doc)
    check("voices stay consistent", ok_v, str(info))
    import music21

    s21 = music21.converter.parseData(xml, format="musicxml")
    check("music21 reads the edited score", len(s21.parts) >= 2, str(len(s21.parts)))

    # --- overlap rules
    doc = app.doc(pid)
    lh = sorted((n for n in doc["notes"] if n["staff"] == "lh" and n["voice"] == 1), key=lambda n: S.q(n["on"]))
    target = lh[0]
    app.edit(pid, [{"op": "update", "id": target["id"], "set": {"dur": "4"}}])
    doc = app.doc(pid)
    t = S.find(doc, target["id"])
    covered = [n for n in doc["notes"] if n["staff"] == "lh" and n["voice"] == 1 and n["id"] != t["id"]
               and S.q(t["on"]) < S.q(n["on"]) < S.q(t["on"]) + 4]
    check("lengthening a note overwrites what it covers", S.q(t["dur"]) == 4 and not covered)
    chord_mates = [n for n in doc["notes"] if n["staff"] == "lh" and n["voice"] == 1 and n["on"] == t["on"]]
    check("its chord takes the same length", all(S.q(n["dur"]) == 4 for n in chord_mates))
    r = app.edit(pid, [{"op": "add", "kind": "notes", "item": {"staff": "lh", "on": "1", "dur": "1", "pitch": 50}}])
    doc = app.doc(pid)
    check("a note placed inside a long one cuts it", S.q(S.find(doc, target["id"])["dur"]) == 1)
    app.edit(pid, [{"op": "clear", "staff": "lh", "voice": 1, "start": "1", "end": "2"}])
    check("rest entry empties the span", not any(n["staff"] == "lh" and n["voice"] == 1 and
                                                 1 <= S.q(n["on"]) < 2 for n in app.doc(pid)["notes"]))

    # --- bad edits are refused
    for bad_op, what in (({"op": "update", "id": "n999999", "set": {"pitch": 60}}, "unknown id"),
                         ({"op": "add", "kind": "dynamics", "item": {"at": "0", "mark": "loud"}}, "bad dynamic"),
                         ({"op": "add", "kind": "notes", "item": {"staff": "rh", "on": "0", "dur": "0", "pitch": 60}},
                          "zero length"),
                         ({"op": "explode"}, "unknown op")):
        try:
            app.edit(pid, [bad_op])
            check(f"refuses {what}", False)
        except ValueError:
            check(f"refuses {what}", True)

    # --- Adjust panel on an edited sheet
    before = {n["id"]: n["pitch"] for n in app.doc(pid)["notes"]}
    fifths0 = app.doc(pid)["key"]["fifths"]
    app.update_project(pid, {"overrides": {"transpose": 2}})
    doc = app.doc(pid)
    check("transpose keeps the edits and moves every note",
          all(n["pitch"] == min(108 if n["staff"] != "vocal" else 100, before[n["id"]] + 2)
              for n in doc["notes"] if n["id"] in before))
    check("transpose moves the key signature", doc["key"]["fifths"] != fifths0)
    r = app.update_project(pid, {"options": {"detail": "simple"}})
    check("re-quantizing asks before discarding edits", r.get("needs_confirm") == "discard_edits")
    app.update_project(pid, {"title": "x", "overrides": {"title": "New title"}})
    check("title change keeps the edits", app.project(pid)["edited"] and app.doc(pid)["meta"]["title"] == "New title")
    app.update_project(pid, {"overrides": {"time_signature": "3/4"}})
    check("time signature re-bars an edited sheet", app.doc(pid)["time"] == {"num": 3, "den": 4})
    edited_doc = app.doc(pid)
    app.update_project(pid, {"options": {"detail": "simple"}, "discard_edits": True})
    check("discarding edits rebuilds the sheet", not app.project(pid)["edited"])
    app.undo(pid)
    check("…and that is undoable", app.project(pid)["edited"] and
          len(app.doc(pid)["notes"]) == len(edited_doc["notes"]))

    # --- playback and exports follow the edits
    from keyscribe.music.synth import render_project

    out = render_project(pdir)
    check("Notes player renders the edited sheet", out.exists() and out.stat().st_size > 10000)
    res = app.export(pid, "midi", str(DATA / "t.mid"))
    import mido

    mid = mido.MidiFile(res["path"])
    n_on = sum(1 for tr in mid.tracks for m in tr if m.type == "note_on" and m.velocity > 0)
    check("MIDI export has the edited notes", n_on > 50)
    res = app.export(pid, "musicxml", str(DATA / "t.musicxml"))
    check("MusicXML export", os.path.getsize(res["path"]) > 5000)
    app.reset_edits(pid)
    check("reset to the transcription", not app.project(pid)["edited"])

    # an edit that cannot be engraved is undone, so the saved sheet and the pages never disagree
    before = app.doc(pid)
    real = app.engrave
    calls = {"n": 0}

    def failing(p):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("engraver crashed")
        return real(p)
    app.engrave = failing
    victim = next(n for n in before["notes"] if n["staff"] == "rh")
    try:
        app.edit(pid, [{"op": "delete", "ids": [victim["id"]]}])
        check("a failed engraving is reported", False)
    except RuntimeError as exc:
        check("a failed engraving is reported", "undone" in str(exc), str(exc))
    app.engrave = real
    after = app.doc(pid)
    check("…and the sheet is back as it was", after["notes"] == before["notes"] and not app.project(pid)["edited"])

    # --- fuzz: random edit sequences keep the score valid
    rng = random.Random(7)
    failures = 0
    for i in range(n_fuzz):
        doc = app.doc(pid)
        notes = [n for n in doc["notes"] if not n.get("grace")]
        total = S.q(doc["total"])
        ops = []
        for _ in range(rng.randint(1, 6)):
            k = rng.random()
            n = rng.choice(notes)
            if k < 0.25:
                staff = rng.choice(["rh", "lh", "vocal"])
                ops.append({"op": "add", "kind": "notes", "item": {
                    "staff": staff, "voice": rng.choice([1, 1, 2]),
                    "on": S.qs(Fraction(rng.randint(0, int(total * 4) - 1), 4)),
                    "dur": rng.choice(["1/4", "1/2", "1", "3/2", "2", "1/3", "2/3", "3", "4", "1/6"]),
                    "pitch": rng.randint(30, 96), "grace": rng.random() < 0.05}})
            elif k < 0.45:
                ops.append({"op": "update", "id": n["id"], "set": {
                    "on": S.qs(S.q(n["on"]) + Fraction(rng.choice([-2, -1, 1, 2]), rng.choice([1, 2, 3, 4]))),
                    "pitch": n["pitch"] + rng.randint(-5, 5)}})
            elif k < 0.6:
                ops.append({"op": "update", "id": n["id"], "set": {
                    "dur": rng.choice(["1/4", "1/2", "1", "3/4", "3/2", "2", "1/3", "5/2", "4"]),
                    "voice": rng.choice([1, 2]), "tie": rng.random() < 0.3,
                    "artic": rng.sample(list(S.ARTICS), rng.randint(0, 2))}})
            elif k < 0.7:
                ops.append({"op": "delete", "ids": [n["id"]]})
            elif k < 0.75:
                ops.append({"op": "update", "id": n["id"], "set": {"staff": rng.choice(["rh", "lh"])}})
            elif k < 0.8:
                m = rng.choice(notes)
                ops.append({"op": "add", "kind": "slurs", "item": {"from": n["id"], "to": m["id"]}})
            elif k < 0.85:
                a = Fraction(rng.randint(0, int(total) - 1))
                ops.append({"op": "add", "kind": rng.choice(["hairpins", "ottavas"]),
                            "item": {"staff": rng.choice(["rh", "lh"]), "start": S.qs(a),
                                     "end": S.qs(a + rng.randint(1, 6)), "shift": rng.choice([8, -8, 15])}})
            elif k < 0.9:
                at = S.qs(Fraction(rng.randint(0, int(total) - 1)))
                ops.append({"op": "add", "kind": "changes", "item": rng.choice([
                    {"type": "clef", "staff": rng.choice(["rh", "lh"]), "at": at, "clef": rng.choice(S.CLEFS)},
                    {"type": "key", "at": at, "fifths": rng.randint(-6, 6), "mode": "major"},
                    {"type": "time", "at": at, "num": rng.choice([2, 3, 4, 6]), "den": rng.choice([4, 8])}])})
            elif k < 0.95:
                ops.append({"op": "clear", "staff": rng.choice(["rh", "lh"]), "voice": 1,
                            "start": S.qs(Fraction(rng.randint(0, int(total) - 2))),
                            "end": S.qs(Fraction(rng.randint(1, int(total))))})
            else:
                ops.append({"op": "transpose", "semis": rng.randint(-3, 3)})
        try:
            app.edit(pid, ops)
        except ValueError:
            continue  # refusing a nonsensical edit is fine
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  fuzz {i}: {type(exc).__name__}: {exc}")
            continue
        doc = app.doc(pid)
        xml = (pdir / "score" / "score.musicxml").read_text()
        probs = check_xml(xml, doc)
        ok_v, info = voices_ok(doc)
        ok, bad = verovio_ok(xml)
        if probs or not ok_v or not ok:
            if not failures:
                (TMP / "editor_fail_doc.json").write_text(json.dumps(doc))
            failures += 1
            print(f"  fuzz {i}: {probs[:2]} {info} {bad[:2]}")
    check(f"fuzz: {n_fuzz} random edit batches keep the score valid", failures == 0, f"{failures} failures")
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 40))
