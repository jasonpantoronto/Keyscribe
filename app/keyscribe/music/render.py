"""Engraving: MusicXML -> SVG pages (Verovio) -> PDF (PyMuPDF)."""
from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger("keyscribe.render")

PAPER = {
    "letter": (2159, 2794),  # tenths of a millimetre
    "a4": (2100, 2970),
}


def _toolkit(paper: str = "letter", scale: int = 40, roomy: bool = False):
    """roomy: for a sheet being written: empty bars are wide enough to click notes into, and the
    last line is stretched to the full width like the others."""
    import verovio

    tk = verovio.toolkit(False)
    try:
        import verovio as _v

        res = Path(_v.__file__).resolve().parent / "data"
        if res.is_dir():
            tk.setResourcePath(str(res))
    except Exception:
        pass
    w, h = PAPER.get(paper, PAPER["letter"])
    tk.setOptions({
        "pageWidth": w,
        "pageHeight": h,
        "pageMarginTop": 90,
        "pageMarginBottom": 90,
        "pageMarginLeft": 100,
        "pageMarginRight": 100,
        "scale": scale,
        "adjustPageHeight": False,
        "breaks": "auto",
        "header": "auto",
        "footer": "none",
        "spacingSystem": 14,
        "spacingStaff": 10,
        "lyricSize": 4.2,
        "lyricTopMinMargin": 2,
        "justifyVertically": False,
        "font": "Leipzig",
        "mnumInterval": 0,
        "systemMaxPerPage": 0,
        "svgViewBox": True,
        "svgHtml5": False,
        "svgRemoveXlink": True,
        "svgAdditionalAttribute": ["staff@n", "layer@n"],  # data-n: which staff / voice (for the editor)
        "xmlIdSeed": 1,
    })
    if roomy:
        tk.setOptions({"measureMinWidth": 30, "minLastJustification": 0.25})
    return tk


def _esc(t: str) -> str:
    from xml.sax.saxutils import escape

    return escape(t or "")


def _page_head(header: dict) -> str:
    """MEI page headers. Every element gets an explicit xml:id so the toolkit never
    generates ids that could collide with the ids already present in the score."""
    title = _esc(header.get("title"))
    sub = _esc(header.get("subtitle"))
    comp = _esc(header.get("composer"))
    left = _esc(header.get("left"))
    n = [0]

    def i():
        n[0] += 1
        return f'xml:id="kshead{n[0]}"'

    parts = [f'<pgHead {i()} func="first">']
    center = f'<rend {i()} fontsize="xx-large">{title}</rend>'
    if sub:
        center += f'<lb {i()}/><rend {i()} fontsize="small">{sub}</rend>'
    parts.append(f'<rend {i()} halign="center" valign="top">{center}</rend>')
    if comp:
        parts.append(f'<rend {i()} halign="right" valign="bottom">{comp}</rend>')
    if left:
        parts.append(f'<rend {i()} halign="left" valign="bottom"><rend {i()} fontsize="small" fontstyle="italic">{left}</rend></rend>')
    parts.append("</pgHead>")
    parts.append(f'<pgHead {i()} func="all"><rend {i()} halign="center" valign="top"><rend {i()} fontsize="small">– '
                 'KSPAGENUM –</rend></rend>'
                 f'<rend {i()} halign="right" valign="top"><rend {i()} fontsize="small" fontstyle="italic">{title}</rend></rend>'
                 '</pgHead>')
    return "".join(parts)


MAPPED = {"harm", "dynam", "dir", "reh", "octave", "pedal", "tempo"}
NOTE_ATTACHED = {"fing": "fing", "trill": "orn", "mordent": "orn", "turn": "orn", "arpeg": "arp"}


def id_map(mei: str, emitted) -> dict:
    """Verovio id -> doc id for the elements Verovio renames (chord symbols, dynamics, texts, pedal
    marks, ottavas, the tempo mark; fingerings, ornaments and arpeggios point at their note)."""
    import xml.etree.ElementTree as ET

    if emitted is None:
        return {}
    try:
        root = ET.fromstring(mei)
    except ET.ParseError:
        return {}
    xid = "{http://www.w3.org/XML/1998/namespace}id"
    out = {}
    mi = -1
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "measure":
            mi += 1
            queue = {}
            for cls, eid in emitted.by_measure.get(mi, []):
                queue.setdefault(cls, []).append(eid)
            for child in el:
                ctag = child.tag.rsplit("}", 1)[-1]
                vid = child.get(xid)
                if not vid:
                    continue
                if ctag in MAPPED and queue.get(ctag):
                    out[vid] = queue[ctag].pop(0)
                elif ctag in NOTE_ATTACHED:
                    start = (child.get("startid") or child.get("plist") or "").split()[0:1]
                    if start:
                        note = start[0].lstrip("#").split("~")[0]
                        out[vid] = f"{note}:{NOTE_ATTACHED[ctag]}"
    return out


def render_svgs(musicxml: str, paper: str = "letter", header: dict | None = None, emitted=None,
                roomy: bool = False) -> list[str]:
    """Render every page to an SVG string. With ``emitted`` (from the MusicXML writer) the
    elements Verovio renames get their doc ids back, so the editor can select them."""
    tk = _toolkit(paper, roomy=roomy)  # automatic line breaks also honour the system / page breaks in the score
    if not tk.loadData(musicxml):
        raise RuntimeError("The engraver could not read the generated score.")
    mei = tk.getMEI() if (header or emitted is not None) else ""
    if header:
        m = re.search(r"<scoreDef[^>]*>", mei)
        if m and "<pgHead" not in mei:
            mei2 = mei[: m.end()] + _page_head(header) + mei[m.end():]
            tk = _toolkit(paper, roomy=roomy)
            # a different id seed: ids generated for the header must not repeat ids in the score
            tk.setOptions({"xmlIdSeed": 7919})
            if tk.loadData(mei2):
                mei = mei2
            else:
                tk = _toolkit(paper, roomy=roomy)
                tk.loadData(musicxml)
    mapping = id_map(mei, emitted) if emitted is not None and mei else {}
    pages = tk.getPageCount()
    out = []
    for i in range(1, pages + 1):
        svg = tk.renderToSVG(i)
        if mapping:
            svg = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{mapping.get(m.group(1), m.group(1))}"', svg)
        out.append(_clean_svg(svg).replace("KSPAGENUM", str(i)))
    return out


def _clean_svg(svg: str) -> str:
    # make the page background explicit (white paper) for both the viewer and the PDF
    svg = re.sub(r"<svg([^>]*)>", lambda m: "<svg" + m.group(1) + ">", svg, count=1)
    return svg


def find_browser() -> str | None:
    """Locate Microsoft Edge (always present on Windows 11) or Chrome for PDF printing."""
    import os
    import shutil

    cands = []
    if os.name == "nt":
        for env in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
            base = os.environ.get(env)
            if base:
                cands.append(Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
                cands.append(Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe")
    else:
        for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            p = shutil.which(name)
            if p:
                cands.append(Path(p))
    for c in cands:
        if c.is_file():
            return str(c)
    return None


def print_html(svgs: list[str], paper: str = "letter") -> str:
    size = "8.5in 11in" if paper == "letter" else "210mm 297mm"
    w, h = ("8.5in", "11in") if paper == "letter" else ("210mm", "297mm")
    pages = "".join(f'<div class="page">{svg}</div>' for svg in svgs)
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
            f"@page{{size:{size};margin:0}}html,body{{margin:0;padding:0;background:#fff}}"
            f".page{{width:{w};height:{h};overflow:hidden;break-after:page;page-break-after:always}}"
            ".page:last-child{break-after:auto;page-break-after:auto}"
            ".page svg{width:100%;height:100%;display:block}"
            "</style></head><body>" + pages + "</body></html>")


def svgs_to_pdf_browser(svgs: list[str], path: Path, paper: str = "letter", timeout: float = 90) -> bool:
    import os
    import subprocess
    import tempfile

    browser = find_browser()
    if not browser:
        return False
    with tempfile.TemporaryDirectory(prefix="keyscribe-print-") as tmp:
        html = Path(tmp) / "score.html"
        html.write_text(print_html(svgs, paper), encoding="utf-8")
        out = Path(tmp) / "score.pdf"
        cmd = [browser, "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
               "--disable-extensions", "--disable-sync", "--mute-audio", f"--user-data-dir={Path(tmp) / 'profile'}",
               "--no-pdf-header-footer", "--print-to-pdf-no-header", f"--print-to-pdf={out}", html.as_uri()]
        flags = 0x08000000 if os.name == "nt" else 0
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
                           creationflags=flags)
        except Exception as exc:
            log.warning("Browser PDF printing failed: %s", exc)
            return False
        if not out.is_file() or out.stat().st_size < 1000:
            return False
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copyfile(out, path)
    return True


def _svg_for_mupdf(svg: str) -> str:
    """MuPDF ignores CSS: inline the colours, drop hidden helpers and give sizes."""
    svg = re.sub(r'<style type="text/css">.*?</style>', "", svg, flags=re.S)
    svg = re.sub(r'<g [^>]*class="[^"]*placeholder[^"]*"[^>]*/>', "", svg)
    svg = re.sub(r'<g [^>]*class="[^"]*placeholder[^"]*"[^>]*>.*?</g>', "", svg, flags=re.S)
    svg = svg.replace("currentColor", "black")
    svg = re.sub(r"<(path|rect|polygon|polyline|ellipse)(?![^>]*\sstroke=)", r'<\1 stroke="black"', svg)
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    if m:
        w, h = m.groups()
        svg = svg.replace("<svg viewBox=", f'<svg width="{w}" height="{h}" viewBox=', 1)
        svg = svg.replace('<svg class="definition-scale"', f'<svg width="{w}" height="{h}" class="definition-scale"', 1)
    svg = svg.replace(' href="#', ' xlink:href="#')
    return svg


def svgs_to_pdf(svgs: list[str], path: Path, paper: str = "letter", title: str = "", author: str = "") -> None:
    """Write a PDF. Uses Edge/Chrome for perfect fidelity, MuPDF as a fallback."""
    import pymupdf

    path = Path(path)
    if svgs_to_pdf_browser(svgs, path, paper):
        try:
            doc = pymupdf.open(str(path))
            doc.set_metadata({"title": title, "author": author, "creator": "Keyscribe", "producer": "Keyscribe"})
            tmp = Path(str(path) + ".meta")
            doc.save(str(tmp), garbage=3, deflate=True)
            doc.close()
            tmp.replace(path)
        except Exception as exc:  # metadata is cosmetic
            log.debug("Could not set PDF metadata: %s", exc)
        return
    svgs = [_svg_for_mupdf(s) for s in svgs]

    w_mm, h_mm = (x / 10.0 for x in PAPER.get(paper, PAPER["letter"]))
    pt_w, pt_h = w_mm / 25.4 * 72, h_mm / 25.4 * 72
    out = pymupdf.open()
    for svg in svgs:
        src = pymupdf.open(stream=svg.encode("utf-8"), filetype="svg")
        pdf_bytes = src.convert_to_pdf()
        src.close()
        page_doc = pymupdf.open("pdf", pdf_bytes)
        page = out.new_page(width=pt_w, height=pt_h)
        page.show_pdf_page(page.rect, page_doc, 0, keep_proportion=True)
        page_doc.close()
    out.set_metadata({"title": title, "author": author, "creator": "Keyscribe", "producer": "Keyscribe"})
    tmp = Path(str(path) + ".part")
    out.save(str(tmp), garbage=3, deflate=True)
    out.close()
    tmp.replace(path)


def svg_to_png(svg: str, path: Path, zoom: float = 1.0) -> None:
    """Thumbnail/preview helper."""
    import pymupdf

    src = pymupdf.open(stream=_svg_for_mupdf(svg).encode("utf-8"), filetype="svg")
    pix = src[0].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    pix.save(str(path))
    src.close()
