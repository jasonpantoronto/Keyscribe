"""Sheets written from scratch: creating one, writing notes, adding / inserting / deleting bars,
playback and exports, and the settings that do not apply to them.

    python tests/test_blank.py
"""
from devpaths import DEV, REPO, TMP  # noqa: E402,F401  (development data location)
import os
import random
import shutil
import sys
from fractions import Fraction

DATA = TMP / "ks_blank_test"
shutil.rmtree(DATA, ignore_errors=True)
os.environ["KEYSCRIBE_DATA"] = str(DATA)
os.environ["KEYSCRIBE_DEV"] = "1"
sys.path.insert(0, f"{REPO}/app")
sys.path.insert(0, str(REPO / "tests"))

from keyscribe import library  # noqa: E402
from keyscribe.music import score as S  # noqa: E402
from keyscribe.music.musicxml import write_musicxml  # noqa: E402
from keyscribe.server import App  # noqa: E402
from test_engrave_fuzz import check_xml  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""), flush=True)
    if not cond:
        FAILS.append(name)


def fails(fn, *a, **k):
    try:
        fn(*a, **k)
    except (ValueError, RuntimeError, S.EditError) as exc:
        return str(exc)
    return None


def note(staff, on, dur, pitch, **kw):
    return {"op": "add", "kind": "notes", "item": {"staff": staff, "on": str(on), "dur": str(dur), "pitch": pitch, **kw}}


def main():
    app = App()
    # ---------------------------------------------------------------- creating
    pid = app.new_blank({"title": "Morning Song", "composer": "J. Pan", "key": "D major", "time_signature": "3/4",
                         "bpm": 96, "bars": 8, "pickup_beats": 1})["created"]
    p = app.project(pid)
    pdir = library.project_dir(pid)
    doc = app.doc(pid)
    check("a new sheet is ready at once, with pages", p["status"] == "ready" and p["pages"] >= 1 and p["blank"])
    check("it has the chosen key, time, tempo and length",
          doc["key"] == {"fifths": 2, "mode": "major"} and doc["time"] == {"num": 3, "den": 4}
          and doc["tempo"]["bpm"] == 96 and len(S.measures(doc)) == 9 and doc["pickup"] == "1", str(doc["total"]))
    a = p["analysis"]
    check("the header shows them", a.get("key") == "D major" and a.get("time_signature") == "3/4" and a.get("measures") == 9, str(a))
    check("only the Notes player is offered (there is no recording)", p["audio"] == ["notes"], str(p["audio"]))
    check("title and composer are on the sheet", "Morning Song" in (pdir / "score" / "score.musicxml").read_text(encoding="utf-8"))
    xml = (pdir / "score" / "score.musicxml").read_text(encoding="utf-8")
    check("an empty sheet is valid MusicXML", not check_xml(xml, doc), str(check_xml(xml, doc))[:200])
    check("the library lists it as a written sheet", any(x["id"] == pid and x["blank"] for x in app.state()["library"]))
    check("bad settings are refused", fails(app.new_blank, {"time_signature": "7/3"}) and fails(app.new_blank, {"key": "Q"})
          and fails(app.new_blank, {"bpm": 5000}))
    pv = app.new_blank({"title": "", "voice": True, "bars": 4})["created"]
    dv = app.doc(pv)
    check("with a voice staff when asked; an empty title becomes Untitled",
          dv["staves"] == ["vocal", "rh", "lh"] and app.project(pv)["title"] == "Untitled")

    # ---------------------------------------------------------------- writing
    r = app.edit(pid, [note("rh", 1, 1, 66), note("rh", 2, 1, 69), note("lh", 1, 3, 50), note("rh", 4, 2, 74),
                       note("rh", Fraction(22), 3, 62)])
    doc = r["doc"]
    check("notes can be written", len(doc["notes"]) == 5 and r["can_undo"])
    t = app.project(pid)["timing"]
    spq = 60 / 96
    check("bars are timed from the tempo", abs(t["measure_times"][1] - 1 * spq) < 1e-3 and abs(t["measure_times"][2] - 4 * spq) < 1e-3,
          str(t["measure_times"][:3]))
    from keyscribe.music.synth import render_project
    import soundfile as sf

    info = sf.info(str(render_project(pdir)))
    check("the Notes player lasts as long as the sheet (plus the last note ringing out)", 25 * spq - 0.5 < info.duration < 25 * spq + 3.5, f"{info.duration:.1f}")

    # ---------------------------------------------------------------- bars
    n0 = len(S.measures(doc))
    doc = app.edit(pid, [{"op": "bars", "action": "insert", "at": n0, "count": 4}])["doc"]
    check("bars are added at the end", len(S.measures(doc)) == n0 + 4)
    before = {n["pitch"]: n["on"] for n in doc["notes"]}
    doc = app.edit(pid, [{"op": "bars", "action": "insert", "at": 2, "count": 1}])["doc"]
    after = {n["pitch"]: n["on"] for n in doc["notes"]}
    check("a bar inserted in the middle moves the later music along",
          after[66] == before[66] and after[50] == before[50] and S.q(after[74]) == S.q(before[74]) + 3
          and S.q(after[62]) == S.q(before[62]) + 3 and len(S.measures(doc)) == n0 + 5, str(after))
    doc = app.edit(pid, [{"op": "add", "kind": "dynamics", "item": {"staff": "rh", "at": "4", "mark": "mf"}},
                         note("rh", 5, 2, 71)])["doc"]
    doc = app.edit(pid, [{"op": "bars", "action": "delete", "at": 2, "count": 1}])["doc"]
    after2 = {n["pitch"]: n["on"] for n in doc["notes"]}
    check("deleting a bar removes what is in it and closes the gap",
          71 not in after2 and not doc["dynamics"] and after2[74] == before[74] and after2[62] == before[62]
          and len(S.measures(doc)) == n0 + 4, str(after2))
    doc = app.undo(pid)["doc"]
    check("…and can be undone", any(n["pitch"] == 71 for n in doc["notes"]) and len(doc["dynamics"]) == 1)
    app.undo(pid, redo=True)
    # a long note that rings into a deleted bar is cut at the bar line
    doc = app.edit(pid, [note("lh", 4, 6, 45)])["doc"]
    doc = app.edit(pid, [{"op": "bars", "action": "delete", "at": 3, "count": 1}])["doc"]
    low = next(n for n in doc["notes"] if n["pitch"] == 45)
    check("a note ringing into a deleted bar ends at the bar line", S.q(low["on"]) + S.q(low["dur"]) == 7, str(low))
    check("the pickup bar cannot be deleted, and one bar always stays",
          fails(app.edit, pid, [{"op": "bars", "action": "delete", "at": 0, "count": 1}])
          and fails(app.edit, pid, [{"op": "bars", "action": "delete", "at": 1, "count": 500}]))
    check("no bar before the pickup", fails(app.edit, pid, [{"op": "bars", "action": "insert", "at": 0, "count": 1}]))
    doc = app.edit(pid, [{"op": "bars", "action": "delete", "at": 5, "count": 500}])["doc"]
    check("deleting to the end keeps the bars before", len(S.measures(doc)) == 5)
    xml = (pdir / "score" / "score.musicxml").read_text(encoding="utf-8")
    check("the sheet is still valid", not check_xml(xml, doc), str(check_xml(xml, doc))[:200])

    # a time signature change, then bars around it
    doc = app.edit(pid, [{"op": "add", "kind": "changes", "item": {"type": "time", "at": "7", "num": 4, "den": 4}}])["doc"]
    ms = S.measures(doc)
    check("a time change takes effect from its bar", (ms[2]["num"], ms[3]["num"]) == (3, 4), str([(m["num"]) for m in ms]))
    n1 = len(ms)
    doc = app.edit(pid, [{"op": "bars", "action": "insert", "at": 3, "count": 2}])["doc"]
    ms = S.measures(doc)
    check("bars inserted before a time change keep the earlier time", [m["num"] for m in ms[:6]] == [3, 3, 3, 3, 3, 4]
          and len(ms) == n1 + 2, str([m["num"] for m in ms]))

    # a new time signature for the whole sheet still leaves whole bars
    d3 = S.blank_doc(bars=4)
    S.apply_ops(d3, [note("rh", 0, 1, 60), {"op": "time", "num": 3, "den": 4}])
    check("changing the time signature keeps a whole number of bars",
          S.measures(d3)[-1]["end"] == S.q(d3["total"]) and len(S.measures(d3)) == 6, d3["total"])

    # ---------------------------------------------------------------- settings
    r = app.update_project(pid, {"overrides": {"bpm": 120, "title": "Evening Song", "key": "F major", "bar_offset": 2},
                                 "options": {"paper": "a4", "detail": "simple", "quality": "max"}, "reprocess": True})
    p = app.project(pid)
    doc = app.doc(pid)
    check("tempo, title, key and paper can be changed", doc["tempo"]["bpm"] == 120 and doc["meta"]["title"] == "Evening Song"
          and doc["key"]["fifths"] == -1 and p["options"]["paper"] == "a4", str(r)[:120])
    check("settings that need a recording are ignored", "needs_confirm" not in r and not r.get("queued")
          and p["options"]["detail"] == "full" and "bar_offset" not in p["overrides"] and p["status"] == "ready")
    check("there is nothing to re-analyse or revert to", fails(app.retry, pid) and fails(app.reset_edits, pid))
    check("the notes survived the settings", len(doc["notes"]) >= 5 and p["edited"])
    for kind in ("pdf", "musicxml", "midi"):
        out = app.export(pid, kind, str(DATA / f"out.{kind if kind != 'midi' else 'mid'}"))
        check(f"export {kind}", os.path.getsize(out["path"]) > 100, str(out))

    # ---------------------------------------------------------------- bars on a sheet that follows a recording
    d2 = S.blank_doc(bars=8)
    d2["timing"]["beat_times"] = [0.5 * i for i in range(33)]
    d2["min_total"] = d2["total"]
    S.apply_ops(d2, [note("rh", 0, 4, 60), note("rh", 20, 4, 64)])
    check("a transcribed sheet refuses a bar in the middle",
          "recording" in (fails(S.apply_ops, d2, [{"op": "bars", "action": "insert", "at": 2}]) or ""))
    S.apply_ops(d2, [{"op": "bars", "action": "insert", "at": 8, "count": 2}])
    check("…but takes bars at the end", len(S.measures(d2)) == 10)
    check("…and only gives back bars past the recording",
          fails(S.apply_ops, d2, [{"op": "bars", "action": "delete", "at": 7, "count": 3}])
          and fails(S.apply_ops, d2, [{"op": "bars", "action": "delete", "at": 3, "count": 1}]))
    S.apply_ops(d2, [{"op": "bars", "action": "delete", "at": 8, "count": 2}])
    check("trailing bars come off again", len(S.measures(d2)) == 8)

    # ---------------------------------------------------------------- fuzz: random writing and bar edits stay valid
    rng = random.Random(4)
    bad = 0
    for trial in range(25):
        num, den = rng.choice([(4, 4), (3, 4), (6, 8), (2, 4), (5, 4), (2, 2), (9, 8)])
        d = S.blank_doc(num=num, den=den, bars=rng.randint(1, 6), pickup_beats=rng.choice([0, 0, 1]),
                        fifths=rng.randint(-5, 5), voice=rng.random() < 0.3)
        for _ in range(12):
            total = S.q(d["total"])
            nm = len(S.measures(d))
            ops = []
            r = rng.random()
            if r < 0.55:
                for _ in range(rng.randint(1, 4)):
                    on = S.snap(Fraction(rng.randint(0, int(total * 4) + 8), 4))
                    ops.append(note(rng.choice(d["staves"]), on, rng.choice(["1/4", "1/2", "1", "3/2", "2", "4", "1/3"]),
                                    rng.randint(40, 84), voice=rng.choice([1, 1, 2])))
            elif r < 0.7:
                ops.append({"op": "add", "kind": rng.choice(["dynamics", "chords"]),
                            "item": {"staff": "rh", "at": str(Fraction(rng.randint(0, int(total)))), "mark": "f", "text": "Am"}})
                ops.append({"op": "add", "kind": "hairpins", "item": {"staff": "rh", "start": str(rng.randint(0, int(total))),
                                                                      "end": str(rng.randint(0, int(total)) + 2), "type": "cresc"}})
            elif r < 0.85:
                ops.append({"op": "bars", "action": "insert", "at": rng.randint(0, nm), "count": rng.randint(1, 3)})
            else:
                ops.append({"op": "bars", "action": "delete", "at": rng.randint(0, nm - 1), "count": rng.randint(1, 2)})
            try:
                S.apply_ops(d, ops)
            except S.EditError:
                continue
        ms = S.measures(d)
        problems = []
        if ms[-1]["end"] != S.q(d["total"]):
            problems.append("total is not a whole number of bars")
        if any(S.q(n["on"]) + S.q(n["dur"]) > S.q(d["total"]) for n in d["notes"]):
            problems.append("a note runs past the end")
        try:
            problems += check_xml(write_musicxml(d), d) or []
        except Exception as exc:  # noqa: BLE001
            problems.append(f"writer: {exc!r}")
        if problems:
            bad += 1
            print("   trial", trial, problems[:2])
    check("25 random sheets with bar edits stay valid", bad == 0, f"{bad} bad")

    print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
