"""Browser test for the Keyscribe UI; start tests/ui/harness.py first (see docs/TESTING.md)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from devpaths import DEV, REPO, TMP  # noqa: E402,F401
SHOTS = TMP / "ui"; SHOTS.mkdir(exist_ok=True)  # screenshots for a human look
import json, time
from playwright.sync_api import sync_playwright
info = json.load(open(f'{TMP}/ks_ui_info.json'))
errors, log = [], []
def L(m): print(m, flush=True)
with sync_playwright() as p:
    b = p.chromium.launch(args=['--autoplay-policy=no-user-gesture-required'])
    pg = b.new_page(viewport={'width': 1400, 'height': 900})
    pg.on('pageerror', lambda e: errors.append(f'pageerror: {e}'))
    pg.on('console', lambda m: errors.append(f'console.{m.type}: {m.text}') if m.type == 'error' else None)
    pg.goto(info['url']); pg.wait_for_selector('.lib-item', timeout=20000)
    # settings: force CPU so the test machine works
    st = pg.evaluate("""t => fetch('/api/settings', {method: 'POST', body: JSON.stringify({device: 'cpu'}),
                         headers: {'X-KS-Token': t, 'Content-Type': 'application/json'}}).then(r => r.status)""", info['token'])
    L(f'settings saved (HTTP {st})')
    # 1) open a song
    pg.evaluate("p => window.__ks.openPaths([p])", str(DEV / "testdata" / "clips" / "ballad_12s.mp3"))
    pg.wait_for_selector('#view-process:not([hidden])', timeout=20000)
    pg.wait_for_function("/Separating|Transcribing/.test(document.querySelector('#proc-status').textContent)", timeout=120000)
    time.sleep(1.5); pg.screenshot(path=f'{SHOTS}/f1_processing.png'); L('processing view OK: ' + pg.inner_text('#proc-status'))
    t0 = time.time()
    pg.wait_for_selector('#view-sheet:not([hidden]) #pages .page svg', timeout=1500000)
    L(f'sheet appeared after {time.time()-t0:.0f}s'); time.sleep(1.0)
    pg.screenshot(path=f'{SHOTS}/f2_sheet.png')
    meta = pg.inner_text('#sheet-meta'); L('meta: ' + meta.replace('\n', ' | '))
    # 2) playback + score following
    pg.click('#btn-play'); time.sleep(3.0)
    t = pg.evaluate("document.querySelector('#play-pos').textContent + ' / ' + document.querySelector('#play-dur').textContent"); hl = pg.evaluate("document.querySelectorAll('rect.measure-hl').length")
    L(f'playing: time={t} highlight rects={hl}')
    pg.screenshot(path=f'{SHOTS}/f3_playing.png')
    pg.click('#btn-play')
    # click the 3rd measure to seek
    n = pg.evaluate("window.__ks.S.measures.length"); times = pg.evaluate("window.__ks.S.times")
    r = pg.evaluate("(() => { const b = window.__ks.S.measures[2].getBoundingClientRect(); return [b.left + b.width / 2, b.top + 4]; })()")
    pg.mouse.click(r[0], r[1]); time.sleep(0.3); pg.click('#btn-play'); time.sleep(0.2)
    ct = pg.evaluate("document.querySelector('#play-pos').textContent + ' / ' + document.querySelector('#play-dur').textContent")
    L(f'measures={n} t[2]={times[2] if len(times)>2 else None} after click time={ct}')
    # 3) adjust: key + chords off + zoom
    pg.click('#btn-adjust'); time.sleep(0.4)
    pg.select_option('#f-key', 'A major')
    pg.wait_for_function("/A major/.test(document.querySelector('#sheet-meta').textContent)", timeout=60000)
    L('key change applied: ' + pg.inner_text('#sheet-meta').replace('\n', ' | '))
    harm_before = pg.evaluate("document.querySelectorAll('#pages g.harm').length")
    pg.click('label.toggle:has(#f-chords)')
    pg.wait_for_function("document.querySelectorAll('#pages g.harm').length === 0", timeout=60000)
    L(f'chords toggled off (before={harm_before})')
    pg.click('#f-transpose button[data-d=\"1\"]'); time.sleep(3)
    pg.screenshot(path=f'{SHOTS}/f4_adjust.png')
    pg.click('#btn-zoom-in'); pg.click('#btn-zoom-in'); L('zoom: ' + pg.inner_text('#zoom-label')); pg.click('#btn-zoom-out'); pg.click('#btn-zoom-out')
    # 4) export pdf via menu
    pg.click('#btn-export'); pg.click('#export-menu button[data-kind=pdf]:not([data-saveas])')
    pg.wait_for_function("/Saved/.test(document.querySelector('#toasts').textContent)", timeout=60000)
    L('export toast: ' + pg.inner_text('#toasts').split('\n')[0])
    # 5) lyrics on the vocal demo project (lyrics model is a dummy file here -> must fail gracefully)
    if 'vocal' in info['ids']:
        pg.click(f".lib-item[data-id='{info['ids']['vocal']}']"); pg.wait_for_selector('#pages .page svg', timeout=20000)
        pg.click('#btn-lyrics'); pg.fill('#lyr-text', "Let's go fishin'\nDown by the river"); pg.click('#btn-lyr-apply')
        pg.wait_for_function("/couldn't be matched|Lyrics updated/.test(document.querySelector('#toasts').textContent)", timeout=300000)
        L('lyrics result toast: ' + pg.inner_text('#toasts').replace('\n', ' | ')[:160])
        still = pg.evaluate("!document.querySelector('#view-sheet').hidden")
        L(f'still on sheet after lyrics failure: {still}')
    # 6) delete the new project
    newid = pg.evaluate("window.__ks.S.state.library[0].id")
    pg.hover(f".lib-item[data-id='{newid}']"); pg.click(f".lib-item[data-id='{newid}'] .lib-del")
    pg.wait_for_selector('#confirm-modal:not([hidden])'); pg.screenshot(path=f'{SHOTS}/f5_confirm.png'); pg.click('#confirm-yes')
    pg.wait_for_function(f"!document.querySelector(\".lib-item[data-id='{newid}']\")", timeout=20000); L('deleted via sidebar')
    # 7) light theme
    pg.click('#btn-settings'); pg.click('#s-theme button[data-v=light]'); time.sleep(0.3); pg.keyboard.press('Escape')
    pg.click(f".lib-item[data-id='{info['ids']['ballad']}']"); pg.wait_for_selector('#pages .page svg'); time.sleep(0.8)
    pg.screenshot(path=f'{SHOTS}/f6_light.png')
    pg.click('#btn-settings'); pg.click('#s-theme button[data-v=dark]'); pg.keyboard.press('Escape')
    b.close()
print('\n'.join(errors) or 'no console errors')
