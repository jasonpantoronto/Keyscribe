"""Browser test: write a sheet from scratch; start tests/ui/harness.py first (see docs/TESTING.md).

Creates a blank sheet from the dialog, writes notes with the mouse and the keyboard, adds, inserts
and deletes bars, plays it back, and checks what the Adjust panel offers."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from devpaths import DEV, REPO, TMP  # noqa: E402,F401
SHOTS = TMP / "ui"; SHOTS.mkdir(exist_ok=True)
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


def staff_point(pg, bar, staff, frac, line):
    """Client x/y in measure ``bar`` on staff 0/1: ``frac`` of the way across, on staff line ``line``
    (0 = top line, 4 = bottom line; halves are spaces)."""
    return pg.evaluate("""([bi, si, frac, line]) => { const g = window.__ks.S.measures[bi]; const st = g.querySelectorAll('g.staff')[si];
        const ps = [...st.children].filter(c => c.tagName === 'path').map(p => p.getBoundingClientRect());
        const top = ps[0], bot = ps[4];
        return [top.left + top.width * frac, top.top + (bot.top - top.top) * line / 4 + top.height / 2]; }""", [bar, staff, frac, line])


def beat_point(pg, bar, staff, q, line):
    """Client x/y of quarter-note position ``q`` in measure ``bar``, by the editor's own reading of the bar."""
    return pg.evaluate("""([bi, si, q, line]) => { const E = window.__ks_editor; const mg = window.__ks.S.measures[bi];
        const pts = E.anchors(mg, bi); let x = pts[pts.length - 1][1];
        for (let i = 1; i < pts.length; i++) if (q <= pts[i][0]) { const a = pts[i - 1], b = pts[i]; x = a[1] + (q - a[0]) * (b[1] - a[1]) / (b[0] - a[0]); break; }
        const svg = mg.ownerSVGElement, pt = svg.createSVGPoint(); pt.x = x; pt.y = 0;
        const cx = pt.matrixTransform(mg.getScreenCTM()).x;
        const st = mg.querySelectorAll('g.staff')[si];
        const ps = [...st.children].filter(c => c.tagName === 'path').map(p => p.getBoundingClientRect());
        return [cx + 2, ps[0].top + (ps[4].top - ps[0].top) * line / 4 + ps[0].height / 2]; }""", [bar, staff, q, line])


def menu(pg, name, label):
    pg.click(f"[data-menu={name}]")
    pg.click(f"#ed-menu button:has-text('{label}')")
    wait_idle(pg)


with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 920})
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(info["url"])
    pg.wait_for_selector(".lib-item", timeout=20000)
    n_before = pg.locator(".lib-item").count()

    # ---- the dialog
    pg.click("#btn-blank")
    check("the Blank sheet button opens a dialog", pg.is_visible("#new-modal"))
    pg.fill("#n-title", "Lullaby")
    pg.fill("#n-composer", "Jason")
    pg.select_option("#n-key", "G major")
    pg.select_option("#n-ts", "3/4")
    pg.fill("#n-bpm", "90")
    pg.fill("#n-bars", "6")
    pg.screenshot(path=str(SHOTS / "blank_dialog.png"))
    pg.click("#new-create")
    pg.wait_for_selector("#pages .page svg g.measure", timeout=20000)
    time.sleep(1.2)
    check("a new sheet opens, ready to write", pg.is_visible("#edit-bar") and pg.evaluate("window.__ks_editor.E.on"))
    check("it is in the library", pg.locator(".lib-item").count() == n_before + 1 and "Lullaby" in pg.inner_text(".lib-item.active"))
    d = doc(pg)
    check("with the chosen settings", d["key"]["fifths"] == 1 and d["time"] == {"num": 3, "den": 4} and d["tempo"]["bpm"] == 90
          and pg.evaluate("window.__ks.S.measures.length") == 6 and d["meta"]["title"] == "Lullaby", json.dumps(d["time"]))
    meta = pg.inner_text("#sheet-meta")
    check("the header shows key, tempo and bars", "G major" in meta and "90" in meta and "6 bars" in meta, meta)
    check("no Lyrics button and no Song source (there is no recording)", not pg.is_visible("#btn-lyrics")
          and pg.is_disabled("#play-source [data-src=mix]") and not pg.is_disabled("#play-source [data-src=notes]"))

    # ---- write with the mouse: the note tool, quarter notes on beats 1, 2, 3 of bar 1 (G4 = second line from the bottom)
    pg.keyboard.press("n")
    time.sleep(0.2)
    for beat in (0, 1, 2):
        x, y = beat_point(pg, 0, 0, beat + 0.1, 3)
        pg.mouse.move(x, y)
        pg.mouse.click(x, y)
        wait_idle(pg)
    d = doc(pg)
    ons = sorted((n["on"], n["pitch"], n["dur"]) for n in d["notes"])
    check("clicking in an empty bar writes notes on the beats", ons == [("0", 67, "1"), ("1", 67, "1"), ("2", 67, "1")], str(ons))
    # the left hand: a dotted half in bar 1 (G2 = bottom line of the bass staff)
    pg.keyboard.press("6")
    pg.keyboard.press(".")
    x, y = beat_point(pg, 0, 1, 0.1, 4)
    pg.mouse.click(x, y)
    wait_idle(pg)
    d = doc(pg)
    lh = [n for n in d["notes"] if n["staff"] == "lh"]
    check("…and in the left hand", len(lh) == 1 and lh[0]["pitch"] == 43 and lh[0]["dur"] == "3" and lh[0]["on"] == "0", str(lh))

    # ---- write with the keyboard: letters continue after the last note
    pg.keyboard.press(".")
    pg.keyboard.press("5")
    last = max((n for n in d["notes"] if n["staff"] == "rh"), key=lambda n: float(eval(n["on"])))
    pg.keyboard.press("Escape")
    pg.keyboard.press("Escape")
    pg.evaluate(f"(() => {{ const g = document.getElementById('{last['id']}'); const r = (g.querySelector('g.notehead') || g).getBoundingClientRect();"
                " window.__pt = [r.left + r.width / 2, r.top + r.height / 2]; })()")
    pt = pg.evaluate("window.__pt")
    pg.mouse.click(pt[0], pt[1])
    time.sleep(0.2)
    pg.keyboard.press("n")
    for k in "abc":
        pg.keyboard.press(k)
        wait_idle(pg)
    d = doc(pg)
    rh = sorted(((float(eval(n["on"])), n["pitch"]) for n in d["notes"] if n["staff"] == "rh"))
    check("typed letters carry on into the next bar", [x[0] for x in rh] == [0, 1, 2, 3, 4, 5] and [x[1] % 12 for x in rh[3:]] == [9, 11, 0], str(rh))
    pg.screenshot(path=str(SHOTS / "blank_written.png"))

    # ---- bars
    pg.keyboard.press("Escape")
    pg.keyboard.press("Escape")
    menu(pg, "bars", "Add 4 bars at the end")
    check("Add 4 bars at the end", pg.evaluate("window.__ks.S.measures.length") == 10)
    x, y = head = pg.evaluate("(() => { const n = window.__ks_editor.E.doc.notes.find(n => n.on === '3'); const g = document.getElementById(n.id);"
                              " const r = (g.querySelector('g.notehead') || g).getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()")
    pg.mouse.click(x, y)
    time.sleep(0.2)
    menu(pg, "bars", "Insert a bar before this one")
    d = doc(pg)
    rh = sorted(float(eval(n["on"])) for n in d["notes"] if n["staff"] == "rh")
    check("Insert a bar before this one moves the later notes", rh == [0, 1, 2, 6, 7, 8] and pg.evaluate("window.__ks.S.measures.length") == 11, str(rh))
    pg.keyboard.press("Control+z")
    wait_idle(pg)
    check("…and undo takes it back", pg.evaluate("window.__ks.S.measures.length") == 10)
    pg.mouse.click(*pg.evaluate("(() => { const n = window.__ks_editor.E.doc.notes.find(n => n.on === '3'); const g = document.getElementById(n.id);"
                                " const r = (g.querySelector('g.notehead') || g).getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()"))
    time.sleep(0.2)
    menu(pg, "bars", "Delete the selected bars")
    d = doc(pg)
    rh = sorted(float(eval(n["on"])) for n in d["notes"] if n["staff"] == "rh")
    check("Delete the selected bars removes the bar and its notes", rh == [0, 1, 2] and pg.evaluate("window.__ks.S.measures.length") == 9, str(rh))

    # ---- playback and the Adjust panel
    pg.click("#btn-edit")
    time.sleep(0.5)
    pg.click("#btn-play")
    time.sleep(2.5)
    t = pg.evaluate("window.KS.audio.currentTime")
    pg.click("#btn-play")
    check("the sheet plays (Notes)", t > 0.8 and not errors, f"t={t} {errors[:2]}")
    pg.click("#btn-adjust")
    time.sleep(0.4)
    hidden = pg.evaluate("[...document.querySelectorAll('#drawer-adjust .rec-only')].every(e => e.hidden)")
    check("Adjust hides what needs a recording", hidden and not pg.is_visible("#btn-reanalyse") and not pg.is_visible("#btn-revert"))
    pg.fill("#f-bpm", "120")
    pg.keyboard.press("Tab")
    time.sleep(2.5)
    check("the tempo can be changed there", "120" in pg.inner_text("#sheet-meta"), pg.inner_text("#sheet-meta"))
    pg.screenshot(path=str(SHOTS / "blank_adjust.png"))
    check("no script errors", not errors, str(errors[:3]))
    b.close()

print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
