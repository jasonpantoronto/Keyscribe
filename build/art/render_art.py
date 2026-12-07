from playwright.sync_api import sync_playwright
import pathlib
svg = (pathlib.Path(__file__).resolve().parents[2] / 'app' / 'web' / 'logo.svg').read_text()
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(device_scale_factor=1)
    for s in (16, 20, 24, 32, 40, 48, 64, 96, 128, 256, 512):
        pg.set_viewport_size({'width': s, 'height': s})
        pg.set_content(f"<html><body style='margin:0;background:transparent'><div style='width:{s}px;height:{s}px'>{svg.replace('<svg ', f'<svg width=\"{s}\" height=\"{s}\" ', 1)}</div></body></html>")
        pg.screenshot(path=f'logo_{s}.png', omit_background=True)
    # installer wizard art (welcome/finish side panel 164x314 @2x) and header 150x57
    side = f"""<html><body style='margin:0'><div style='width:328px;height:628px;background:linear-gradient(160deg,#20232f 0%,#0e0f15 70%);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:28px;font-family:Segoe UI,Arial,sans-serif'>
      <div style='width:150px;height:150px'>{svg.replace('<svg ', '<svg width="150" height="150" ', 1)}</div>
      <div style='color:#f3e2b3;font-size:40px;font-weight:600;letter-spacing:1px'>Keyscribe</div>
      <div style='color:#9aa0b3;font-size:20px;text-align:center;line-height:1.4'>Piano sheet music<br>from any song</div></div></body></html>"""
    pg.set_viewport_size({'width': 328, 'height': 628}); pg.set_content(side); pg.screenshot(path='wizard_2x.png')
    head = f"""<html><body style='margin:0'><div style='width:300px;height:114px;background:#ffffff;display:flex;align-items:center;justify-content:flex-end;padding-right:16px;box-sizing:border-box'>
      <div style='width:84px;height:84px'>{svg.replace('<svg ', '<svg width="84" height="84" ', 1)}</div></div></body></html>"""
    pg.set_viewport_size({'width': 300, 'height': 114}); pg.set_content(head); pg.screenshot(path='header_2x.png')
    b.close()
