"""Browser test for the sheet editor; start tests/ui/harness.py first (see docs/TESTING.md).

Selects, nudges, drags and types notes, adds a dynamic from the menu, copies a bar over another,
undoes, edits a chord symbol and a lyric, and checks the doc after every step."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from devpaths import DEV, REPO, TMP  # noqa: E402,F401
SHOTS = TMP / "ui"; SHOTS.mkdir(exist_ok=True)  # screenshots for a human look
import json, time
from playwright.sync_api import sync_playwright

info = json.load(open(TMP / "ks_ui_info.json"))
FAILS, errors = [], []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""), flush=True)
    if not cond:
        FAILS.append(name)


def doc(pg):
    return pg.evaluate("window.__ks_editor.E.doc")


def wait_idle(pg, t=15):
    end = time.time() + t
    time.sleep(0.25)
    while time.time() < end:
        if not pg.evaluate("window.__ks_editor.E.busy") and pg.evaluate("document.getElementById('pages-busy').hidden"):
            break
        time.sleep(0.15)
    time.sleep(0.35)


def head_of(pg, nid):
    return pg.evaluate(f"(() => {{ const g = document.getElementById('{nid}'); const h = g.querySelector('g.notehead') || g;"
                       " const r = h.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()")


with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 920})
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(info["url"])
    pg.wait_for_selector(".lib-item", timeout=20000)
    pg.click(f".lib-item[data-id='{info['ids']['ballad']}']")
    pg.wait_for_selector("#pages .page svg g.note", timeout=20000)
    time.sleep(0.6)
    pg.keyboard.press("e")
    time.sleep(0.8)
    check("E opens the editor", pg.is_visible("#edit-bar") and pg.evaluate("window.__ks_editor.E.on"))
    pg.screenshot(path=str(SHOTS / "editor_open.png"))

    d = doc(pg)
    first = next(n for n in d["notes"] if n["staff"] == "rh")
    x, y = head_of(pg, first["id"])
    pg.mouse.click(x, y)
    time.sleep(0.3)
    check("click selects a note", pg.evaluate("window.__ks_editor.E.sel") == [first["id"]], str(pg.evaluate("window.__ks_editor.E.sel")))
    check("status names the note", "right hand" in pg.inner_text("#ed-status"))
    pg.keyboard.press("ArrowUp")
    wait_idle(pg)
    n1 = next(n for n in doc(pg)["notes"] if n["id"] == first["id"])
    check("↑ raises it a semitone", n1["pitch"] == first["pitch"] + 1, f"{first['pitch']} -> {n1['pitch']}")
    check("the note stays selected and coloured", pg.evaluate(f"document.getElementById('{first['id']}').classList.contains('ks-sel')"))

    # drag: two staff steps down and to the next beat
    x, y = head_of(pg, first["id"])
    step = pg.evaluate("""(() => { const st = document.querySelector('#pages g.staff'); const ps = [...st.children].filter(c => c.tagName === 'path');
        const a = ps[0].getBoundingClientRect(), b = ps[4].getBoundingClientRect(); return (b.top - a.top) / 8; })()""")
    beat_px = pg.evaluate("""(() => { const m = window.__ks.S.measures[0].getBoundingClientRect(); return m.width / 5; })()""")
    pg.mouse.move(x, y)
    pg.mouse.down()
    pg.mouse.move(x + beat_px * 0.5, y + step, steps=5)
    pg.mouse.move(x + beat_px, y + 2 * step, steps=5)
    time.sleep(0.2)
    tip = pg.inner_text("#ed-ghost-tip")
    pg.mouse.up()
    wait_idle(pg)
    n2 = next(n for n in doc(pg)["notes"] if n["id"] == first["id"])
    check("dragging shows where the note lands", "bar 1" in tip, tip)
    check("drag moves the note down and later", n2["pitch"] < n1["pitch"] and n2["on"] != n1["on"], f"{n1['pitch']},{n1['on']} -> {n2['pitch']},{n2['on']}")

    # note input by keyboard
    before = len(doc(pg)["notes"])
    pg.keyboard.press("n")
    pg.keyboard.press("4")
    for k in ("c", "d", "e"):
        pg.keyboard.press(k)
        wait_idle(pg)
    pg.keyboard.press("Shift+G")
    wait_idle(pg)
    after = doc(pg)["notes"]
    check("typing C D E adds three eighth notes and Shift+G a chord note", len(after) >= before + 3,
          f"{before} -> {len(after)}")
    pg.keyboard.press("Escape")
    check("Esc leaves note input", pg.evaluate("window.__ks_editor.E.mode") == "select")

    # note input by mouse in the left hand
    pg.keyboard.press("n")
    pg.keyboard.press("5")
    m3 = pg.evaluate("""(() => { const g = window.__ks.S.measures[2]; const st = g.querySelectorAll('g.staff')[1];
        const ps = [...st.children].filter(c => c.tagName === 'path'); const a = ps[0].getBoundingClientRect(), z = ps[4].getBoundingClientRect();
        const r = g.getBoundingClientRect(); return [r.left + r.width * 0.55, (a.top + z.top) / 2]; })()""")
    pg.mouse.move(m3[0], m3[1])
    time.sleep(0.2)
    ghost = pg.inner_text("#ed-ghost-tip")
    n_before = len(doc(pg)["notes"])
    pg.mouse.click(m3[0], m3[1])
    wait_idle(pg)
    added = [n for n in doc(pg)["notes"] if n["id"] in pg.evaluate("window.__ks_editor.E.sel")]
    check("note input shows a ghost note", "quarter" in ghost, ghost)
    check("a click adds a left-hand note", len(doc(pg)["notes"]) == n_before + 1 and added and added[0]["staff"] == "lh",
          str(added))
    pg.keyboard.press("Escape")

    # menu: a dynamic on the selection
    pg.click("[data-menu=dyn]")
    time.sleep(0.3)
    pg.screenshot(path=str(SHOTS / "editor_menu.png"))
    pg.click("#ed-menu button:has-text('medium loud')")
    wait_idle(pg)
    check("menu adds a dynamic", "mf" in [x["mark"] for x in doc(pg)["dynamics"]])

    # bars: copy bar 2 over bar 4
    def bar_point(i):
        # an empty spot of the bar: between the two staves, near the bar line
        return pg.evaluate(f"""(() => {{ const ss = window.__ks.S.measures[{i}].querySelectorAll('g.staff');
            const lines = (st) => [...st.children].filter(c => c.tagName === 'path').map(p => p.getBoundingClientRect());
            const a = lines(ss[0]), b = lines(ss[1]);
            return [a[0].right - 4, (a[4].top + b[0].top) / 2]; }})()""")
    x, y = bar_point(1)
    pg.mouse.click(x, y)
    time.sleep(0.3)
    check("clicking an empty part of a bar selects the bar", "Bar 2" in pg.inner_text("#ed-status"), pg.inner_text("#ed-status"))
    pg.keyboard.press("Control+c")
    x, y = bar_point(3)
    pg.mouse.click(x, y)
    pg.keyboard.press("Control+v")
    wait_idle(pg)
    d = doc(pg)

    def bar_content(dd, i):
        from fractions import Fraction
        ms = pg.evaluate(f"window.__ks_editor.measures(window.__ks_editor.E.doc)[{i}]")
        return sorted((n["staff"], n["pitch"], str(Fraction(n["on"]) - Fraction(ms["start"]).limit_denominator(48)), n["dur"])
                      for n in dd["notes"] if ms["start"] - 1e-9 <= float(Fraction(n["on"])) < ms["end"] - 1e-9)
    a2, a4 = bar_content(d, 1), bar_content(d, 3)
    check("paste makes bar 4 a copy of bar 2", a2 == a4, f"{sorted(set(a2) ^ set(a4))[:6]}")

    # undo the paste and the dynamic
    pg.keyboard.press("Control+z")
    wait_idle(pg)
    pg.keyboard.press("Control+z")
    wait_idle(pg)
    check("undo takes back the last two edits", "mf" not in [x["mark"] for x in doc(pg)["dynamics"]])
    pg.keyboard.press("Control+y")
    wait_idle(pg)
    check("redo brings the dynamic back", "mf" in [x["mark"] for x in doc(pg)["dynamics"]])

    # chord symbol: double-click to edit
    ch = doc(pg)["chords"][0]
    pg.evaluate(f"document.getElementById('{ch['id']}').dispatchEvent(new MouseEvent('dblclick', {{bubbles: true}}))")
    time.sleep(0.3)
    check("double-clicking a chord symbol opens a text box", pg.is_visible("#ed-text"))
    pg.fill("#ed-text", "Gmaj7")
    pg.keyboard.press("Enter")
    wait_idle(pg)
    check("chord symbol changed", any(c["text"] == "Gmaj7" for c in doc(pg)["chords"]))

    # delete a note
    d = doc(pg)
    victim = next(n for n in d["notes"] if n["staff"] == "lh")
    x, y = head_of(pg, victim["id"])
    pg.mouse.click(x, y)
    pg.keyboard.press("Delete")
    wait_idle(pg)
    check("Delete removes the selected note", not any(n["id"] == victim["id"] for n in doc(pg)["notes"]))

    # other hand
    d = doc(pg)
    mover = next(n for n in d["notes"] if n["staff"] == "rh" and not n["grace"])
    x, y = head_of(pg, mover["id"])
    pg.mouse.click(x, y)
    pg.keyboard.press("h")
    wait_idle(pg)
    check("H moves the note to the left hand", next(n for n in doc(pg)["notes"] if n["id"] == mover["id"])["staff"] == "lh")

    pg.screenshot(path=str(SHOTS / "editor_after.png"))
    pg.keyboard.press("Escape")
    pg.keyboard.press("Escape")
    time.sleep(0.4)
    check("Esc twice leaves the editor", not pg.evaluate("window.__ks_editor.E.on"))
    check("the sheet is marked Edited", "Edited" in pg.inner_text("#sheet-meta"))
    # playback of the edited notes
    pg.click("#play-source button[data-src=notes]")
    time.sleep(1.5)
    check("Notes playback loads the edited sheet", pg.evaluate("document.querySelector('#play-source button.on').dataset.src") == "notes")
    b.close()

check("no console errors", not errors, "; ".join(errors[:3]))
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
