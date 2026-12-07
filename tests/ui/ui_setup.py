"""Browser test for the Keyscribe UI; start tests/ui/setup_harness.py first (see docs/TESTING.md)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from devpaths import DEV, REPO, TMP  # noqa: E402,F401
SHOTS = TMP / "ui"; SHOTS.mkdir(exist_ok=True)  # screenshots for a human look
import json, time
from playwright.sync_api import sync_playwright
info = json.load(open(f'{TMP}/ks_ui_setup.json'))
errors = []
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={'width': 1320, 'height': 860})
    pg.on('pageerror', lambda e: errors.append(f'pageerror: {e}'))
    pg.on('console', lambda m: errors.append(f'console.{m.type}: {m.text}') if m.type == 'error' else None)
    pg.goto(info['url'])
    pg.wait_for_selector('#view-setup:not([hidden])', timeout=15000)
    time.sleep(0.6)
    pg.screenshot(path=f'{SHOTS}/s1_setup.png')
    pg.click('#btn-setup-start')
    # wait until model downloads are in progress
    pg.wait_for_function("document.querySelector('#setup-stage') && /Downloading/.test(document.querySelector('#setup-stage').textContent)", timeout=60000)
    time.sleep(2.5)
    pg.screenshot(path=f'{SHOTS}/s2_setup_progress.png')
    pill = pg.inner_text('#engine-text')
    pg.wait_for_selector('#view-home:not([hidden])', timeout=600000)
    time.sleep(0.8)
    pg.screenshot(path=f'{SHOTS}/s3_after_setup.png')
    toasts = pg.inner_text('#toasts')
    b.close()
print('pill during setup:', pill)
print('toasts after:', toasts.replace('\n', ' | ')[:200])
print('\n'.join(errors) or 'no console errors')
