"""Resumable, verified HTTP downloads."""
from __future__ import annotations

import hashlib
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger("keyscribe.download")

UA = "Keyscribe/1.0 (+desktop app)"
CHUNK = 1 << 20


class DownloadError(Exception):
    pass


def _open(url: str, start: int = 0, timeout: float = 45):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    if start:
        req.add_header("Range", f"bytes={start}-")
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_text(url: str, timeout: float = 45) -> str:
    last = None
    for attempt in range(4):
        try:
            with _open(url, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as exc:  # pragma: no cover - network dependent
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise DownloadError(f"Could not reach {url.split('/')[2]} ({last})")


def download(url: str, dest: Path, *, sha256: str | None = None, sha256_prefix: str | None = None,
             size: int | None = None, progress=None, check=None, retries: int = 6) -> Path:
    """Download url to dest. progress(done_bytes, total_bytes); check() may raise to cancel."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    attempt = 0
    while True:
        if check:
            check()
        have = part.stat().st_size if part.exists() else 0
        try:
            resp = _open(url, start=have)
            code = getattr(resp, "status", 200)
            if have and code != 206:
                # server ignored the range request: start over
                have = 0
                part.unlink(missing_ok=True)
            length = resp.headers.get("Content-Length")
            total = (int(length) + have) if length else (size or 0)
            mode = "ab" if have else "wb"
            done = have
            last_cb = 0.0
            with resp, open(part, mode) as f:
                while True:
                    if check:
                        check()
                    buf = resp.read(CHUNK)
                    if not buf:
                        break
                    f.write(buf)
                    done += len(buf)
                    now = time.monotonic()
                    if progress and now - last_cb > 0.25:
                        progress(done, total)
                        last_cb = now
            if total and done < total:
                raise DownloadError("connection closed early")
            if progress:
                progress(done, total or done)
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.exists():
                # requested range not satisfiable -> file already complete
                break
            attempt += 1
            if attempt > retries or exc.code in (403, 404, 410):
                raise DownloadError(f"Server returned {exc.code} for {Path(url).name}") from exc
            time.sleep(min(30, 2 ** attempt))
        except Exception as exc:
            if exc.__class__.__name__ == "Cancelled":
                raise
            attempt += 1
            if attempt > retries:
                raise DownloadError(f"Download failed: {exc}") from exc
            log.warning("Download interrupted (%s), retrying…", exc)
            time.sleep(min(30, 2 ** attempt))
    if sha256 or sha256_prefix:
        digest = file_sha256(part, check=check)
        if (sha256 and digest != sha256.lower()) or (sha256_prefix and not digest.startswith(sha256_prefix.lower())):
            part.unlink(missing_ok=True)
            raise DownloadError(f"{dest.name} was corrupted during download (checksum mismatch). Please retry.")
    if size and part.stat().st_size != size:
        part.unlink(missing_ok=True)
        raise DownloadError(f"{dest.name} has the wrong size. Please retry.")
    os.replace(part, dest)
    return dest


def file_sha256(path: Path, check=None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            if check:
                check()
            b = f.read(8 * CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
