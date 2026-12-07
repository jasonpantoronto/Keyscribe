"""Browser test for the Keyscribe UI; start tests/ui/quality_harness.py first (see docs/TESTING.md)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from devpaths import DEV, REPO, TMP  # noqa: E402,F401
SHOTS = TMP / "ui"; SHOTS.mkdir(exist_ok=True)  # screenshots for a human look
import json, time
from playwright.sync_api import sync_playwright
info = json.load(open(f'{TMP}/ks_ui_info.json'))
errors = []
def wait_for(pg, js, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pg.evaluate(js): return True
        time.sleep(0.25)
    return False
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={'width': 1320, 'height': 860})
    pg.on('console', lambda m: errors.append(f'console.{m.type}: {m.text}') if m.type in ('error', 'warning') else None)
    pg.on('pageerror', lambda e: errors.append(f'pageerror: {e}'))
    pg.goto(info['url'])
    pg.wait_for_selector('.lib-item', timeout=15000)
    pg.click('#btn-settings'); time.sleep(0.5)
    print('initial seg:', pg.inner_text('#s-quality .on'), '|', pg.inner_text('#s-quality-desc'), '| status hidden:', pg.is_hidden('#s-quality-status'))
    pg.screenshot(path=f'{SHOTS}/q1_settings_fast.png')
    pg.click('#s-quality button[data-v=high]')
    ok = wait_for(pg, "document.querySelector('#s-quality-text') && /Downloading/.test(document.querySelector('#s-quality-text').textContent)", 20)
    print('downloading shown:', ok, '|', pg.inner_text('#s-quality-text'), '| pill:', pg.inner_text('#engine-text'))
    time.sleep(1.5)
    pg.screenshot(path=f'{SHOTS}/q2_settings_downloading.png')
    ok = wait_for(pg, "/installed/.test(document.querySelector('#s-quality-text').textContent)", 60)
    print('installed shown:', ok, '|', pg.inner_text('#s-quality-text'))
    pg.screenshot(path=f'{SHOTS}/q3_settings_high_ready.png')
    pg.click('#s-quality button[data-v=max]'); time.sleep(0.6)
    print('max:', pg.inner_text('#s-quality-desc'), '|', pg.inner_text('#s-quality-text'))
    pg.keyboard.press('Escape'); time.sleep(0.3)
    # sheet: adjust drawer
    pg.click(f".lib-item[data-id='{info['ids']['maple']}']")
    pg.wait_for_selector('#pages .page svg', timeout=15000); time.sleep(0.8)
    pg.click('#btn-adjust'); time.sleep(0.5)
    pg.evaluate("document.querySelector('#drawer-adjust .drawer-body').scrollTop = 10000"); time.sleep(0.3)
    print('drawer seg:', pg.inner_text('#f-quality .on'), '| used:', pg.inner_text('#f-quality-used'))
    pg.screenshot(path=f'{SHOTS}/q4_adjust.png')
    ok = wait_for(pg, "!document.querySelector('#s-quality-text') || /installed/.test(document.querySelector('#s-quality-text').textContent) || !(window.__ks.S.state.jobs.some(j => j.kind==='models' && (j.status==='running'||j.status==='queued')))", 90)
    print('max download finished:', ok, pg.evaluate("JSON.stringify(window.__ks.S.state.engine.packs)"))
    b.close()
print('\n'.join(errors) or 'no console errors')
