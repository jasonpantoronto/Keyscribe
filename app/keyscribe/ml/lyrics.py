"""Lyrics: transcription (Whisper large-v2) and alignment of user-supplied lyrics (stable-ts).

Settings follow published findings for sung lyrics: large-v2 outperforms v3/turbo on singing,
`condition_on_previous_text=False` avoids repetition loops, and transcribing vocal-activity
segments of a well-separated vocal stem works best.
"""
from __future__ import annotations

import logging
import re
import unicodedata

import numpy as np

from .runtime import ModelLoadError, free_memory, get_device, is_oom

log = logging.getLogger("keyscribe.lyrics")

SR16 = 16000
CJK_LANGS = {"zh", "ja", "ko", "yue", "th", "lo", "my", "km"}


# ---------------------------------------------------------------------------------------
# vocal activity


def vad_segments(audio16k: np.ndarray, max_len: float = 30.0) -> list[tuple[float, float]]:
    """RMS-based vocal activity on the separated vocal stem."""
    hop = 320  # 20 ms
    n = len(audio16k) // hop
    if n == 0:
        return []
    frames = audio16k[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    peak = np.percentile(db, 99.5)
    thr = max(-48.0, peak - 32.0)
    active = db > thr
    # smooth: close gaps < 1 s, drop blips < 0.25 s
    segs = []
    i = 0
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            segs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for s in segs:
        if merged and (s[0] - merged[-1][1]) * hop / SR16 < 1.0:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    out = []
    for a, b in merged:
        t0, t1 = a * hop / SR16, b * hop / SR16
        if t1 - t0 < 0.25:
            continue
        t0, t1 = max(0.0, t0 - 0.3), min(len(audio16k) / SR16, t1 + 0.3)
        # split windows longer than max_len at the quietest point
        while t1 - t0 > max_len:
            lo = int((t0 + max_len * 0.6) * SR16 / hop)
            hi = int((t0 + max_len) * SR16 / hop)
            cut = lo + int(np.argmin(db[lo:hi])) if hi > lo else hi
            tc = cut * hop / SR16
            out.append((t0, tc))
            t0 = tc
        out.append((t0, t1))
    return out


# ---------------------------------------------------------------------------------------
# text helpers

_SECTION = re.compile(r"^\s*[\[\(\{].{0,40}[\]\)\}]\s*$")
_REPEAT = re.compile(r"\s*[\(\[]?\s*[x×]\s*\d+\s*[\)\]]?\s*$", re.I)


def clean_lyrics_text(text: str) -> str:
    """Remove section labels such as [Chorus] and repeat markers, keep line breaks."""
    lines = []
    for line in (text or "").replace("\r", "").split("\n"):
        line = line.strip()
        if not line or _SECTION.match(line):
            continue
        line = _REPEAT.sub("", line)
        line = re.sub(r"\s+", " ", line)
        if line:
            lines.append(line)
    return "\n".join(lines)


def _split_punct(word: str):
    m = re.match(r"^([^\w']*)(.*?)([^\w']*)$", word, flags=re.UNICODE)
    if not m:
        return "", word, ""
    return m.group(1), m.group(2), m.group(3)


def _is_cjk_char(ch: str) -> bool:
    name = unicodedata.name(ch, "")
    return any(k in name for k in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "THAI"))


def syllabify(word: str, language: str | None) -> list[str]:
    word = word.strip()
    if not word:
        return []
    lead, core, trail = _split_punct(word)
    if not core:
        return [word]
    if any(_is_cjk_char(c) for c in core):
        parts = [c for c in core if not c.isspace()]
    else:
        parts = [core]
        try:
            import pyphen

            code = (language or "en").lower()
            lang = "en_US" if code.startswith("en") else (pyphen.language_fallback(code) or "en_US")
            dic = pyphen.Pyphen(lang=lang, left=1, right=1)
            hy = dic.inserted(core, hyphen="­")
            pieces = [p for p in hy.split("­") if p]
            if pieces:
                parts = pieces
        except Exception:
            pass
        # a syllable needs a vowel; merge vowel-less fragments into neighbours
        merged = []
        for p in parts:
            if merged and not re.search(r"[aeiouyáéíóúàèìòùâêîôûäëïöüåæøœ]", p, re.I):
                merged[-1] += p
            else:
                merged.append(p)
        if len(merged) > 1 and not re.search(r"[aeiouyáéíóúàèìòùâêîôûäëïöüåæøœ]", merged[0], re.I):
            merged[1] = merged[0] + merged[1]
            merged = merged[1:]
        parts = merged
    parts[0] = lead + parts[0]
    parts[-1] = parts[-1] + trail
    return parts


def words_to_syllables(words: list[dict], language: str | None, pitch: dict | None = None) -> list[dict]:
    """Split timed words into timed syllables with MusicXML syllabic flags."""
    out = []
    f0 = pitch["f0"] if pitch else None
    rms = pitch["rms"] if pitch else None
    for w in words:
        text = w["text"].strip()
        if not text:
            continue
        sylls = syllabify(text, language)
        s, e = float(w["start"]), float(max(w["end"], w["start"] + 0.08))
        if len(sylls) == 1:
            out.append(dict(start=s, end=e, text=sylls[0], syllabic="single"))
            continue
        weights = np.array([max(1, len(x)) for x in sylls], dtype=float)
        bounds = s + (e - s) * np.concatenate([[0], np.cumsum(weights) / weights.sum()])
        if f0 is not None:
            bounds = _refine_bounds(bounds, f0, rms)
        for i, syl in enumerate(sylls):
            flag = "begin" if i == 0 else "end" if i == len(sylls) - 1 else "middle"
            out.append(dict(start=float(bounds[i]), end=float(bounds[i + 1]), text=syl, syllabic=flag))
    return out


def _refine_bounds(bounds, f0, rms):
    """Move inner syllable boundaries to the nearest pitch change or energy dip."""
    hop = 0.01
    b = bounds.copy()
    for k in range(1, len(b) - 1):
        span = min(b[k] - b[k - 1], b[k + 1] - b[k]) * 0.45
        lo = max(0, int((b[k] - span) / hop))
        hi = min(len(f0) - 1, int((b[k] + span) / hop))
        if hi - lo < 3:
            continue
        seg = f0[lo:hi]
        r = rms[lo:hi] if rms is not None and len(rms) >= hi else None
        score = np.zeros(hi - lo)
        d = np.abs(np.diff(np.nan_to_num(seg, nan=0.0)))
        d = np.where(np.isnan(seg[1:]) | np.isnan(seg[:-1]), 0.0, d)
        score[1:] += np.clip(d, 0, 3)
        if r is not None and r.max() > 0:
            score += (1.0 - r / r.max()) * 1.5
        center = (b[k] / hop) - lo
        score -= np.abs(np.arange(hi - lo) - center) / max(1.0, (hi - lo)) * 1.0
        b[k] = (lo + int(np.argmax(score))) * hop
    return np.maximum.accumulate(b)


# ---------------------------------------------------------------------------------------


class LyricsEngine:
    def __init__(self, checkpoint, device_pref: str = "auto"):
        import stable_whisper

        self.device = get_device(device_pref)
        try:
            self.model = stable_whisper.load_model(str(checkpoint), device=str(self.device))
        except Exception as exc:
            if is_oom(exc):
                raise
            raise ModelLoadError("The lyrics model is damaged or incomplete.") from exc
        self.fp16 = self.device.type == "cuda"

    def detect_language(self, audio16k: np.ndarray, segments) -> tuple[str, float]:
        import whisper

        if not segments:
            return "en", 0.0
        # use the most vocal-dense 30 s window
        best = max(segments, key=lambda s: s[1] - s[0])
        a, b = int(best[0] * SR16), int(min(best[1], best[0] + 30) * SR16)
        clip = whisper.pad_or_trim(audio16k[a:b].astype(np.float32))
        mel = whisper.log_mel_spectrogram(clip, n_mels=self.model.dims.n_mels).to(self.model.device)
        if self.fp16:
            mel = mel.half()
        _, probs = self.model.detect_language(mel)
        lang = max(probs, key=probs.get)
        return lang, float(probs[lang])

    def _opts(self, language):
        return dict(language=language, condition_on_previous_text=False, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                    compression_ratio_threshold=2.4, logprob_threshold=-1.0, no_speech_threshold=0.5,
                    beam_size=5, best_of=5, fp16=self.fp16, word_timestamps=True, regroup=False,
                    suppress_silence=True, vad=False, verbose=None)

    def transcribe(self, vocals16k: np.ndarray, language: str | None = None, progress=None):
        segments = vad_segments(vocals16k)
        if not segments:
            return [], language or "en"
        if not language:
            language, prob = self.detect_language(vocals16k, segments)
            log.info("Detected lyric language %s (%.2f)", language, prob)
        words = []
        total = sum(b - a for a, b in segments) or 1.0
        done = 0.0
        for a, b in segments:
            clip = vocals16k[int(a * SR16): int(b * SR16)].astype(np.float32)
            if len(clip) < SR16 // 4:
                continue
            try:
                res = self.model.transcribe(clip, **self._opts(language))
            except Exception as exc:
                if is_oom(exc):
                    raise
                log.warning("Lyrics segment %.1f-%.1f failed: %s", a, b, exc)
                continue
            for seg in res.segments:
                if getattr(seg, "avg_logprob", 0) is not None and getattr(seg, "avg_logprob", 0) < -1.3:
                    continue
                if getattr(seg, "no_speech_prob", 0) and seg.no_speech_prob > 0.75:
                    continue
                for w in seg.words or []:
                    text = (w.word or "").strip()
                    if not text:
                        continue
                    words.append(dict(text=text, start=float(w.start) + a, end=float(w.end) + a,
                                      prob=float(getattr(w, "probability", 1.0) or 1.0)))
            done += b - a
            if progress:
                progress(done / total)
        words = _dedupe_loops(words)
        return words, language

    def align(self, vocals16k: np.ndarray, text: str, language: str | None = None, progress=None):
        text = clean_lyrics_text(text)
        if not text.strip():
            return [], language or "en"
        if not language:
            segments = vad_segments(vocals16k)
            language, _ = self.detect_language(vocals16k, segments) if segments else ("en", 0.0)
        if progress:
            progress(0.1)
        res = self.model.align(vocals16k.astype(np.float32), text, language=language, original_split=True,
                               verbose=None, regroup=False)
        if res is None:
            raise RuntimeError("The lyrics could not be matched to the singing.")
        aligned = []
        for seg in res.segments:
            for w in seg.words or []:
                t = (w.word or "").strip()
                if t:
                    aligned.append(dict(text=t, start=float(w.start), end=float(w.end),
                                        prob=float(getattr(w, "probability", 1.0) or 1.0)))
        user_words = [w for line in text.split("\n") for w in line.split() if w.strip()]
        words = reconcile_words(user_words, aligned, len(vocals16k) / SR16)
        if progress:
            progress(1.0)
        return words, language

    def close(self):
        self.model = None
        free_memory()


def _dedupe_loops(words: list[dict]) -> list[dict]:
    """Drop hallucinated repetition loops (the same short phrase repeated rapidly)."""
    out = []
    for w in words:
        if len(out) >= 4:
            last4 = [x["text"].lower().strip(",.!?") for x in out[-4:]]
            t = w["text"].lower().strip(",.!?")
            if all(x == t for x in last4) and w["start"] - out[-4]["start"] < 2.0:
                continue
        if out and w["start"] < out[-1]["start"]:
            w = dict(w, start=out[-1]["end"])
        out.append(w)
    return out


def words_to_text(words: list[dict]) -> str:
    """Readable lyrics text with line breaks at pauses (shown in the lyrics panel)."""
    lines, cur, last_end = [], [], None
    for w in words:
        if last_end is not None and (w["start"] - last_end > 0.9 or len(cur) >= 12):
            lines.append(" ".join(cur))
            cur = []
        cur.append(w["text"])
        last_end = w["end"]
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)


def _norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def reconcile_words(user_words: list[str], aligned: list[dict], duration: float) -> list[dict]:
    """Return exactly the user's words, timed from the aligner output.

    Words the aligner dropped or collapsed get times interpolated between their neighbours.
    """
    import difflib

    n = len(user_words)
    if n == 0:
        return []
    a_norm = [_norm(w["text"]) for w in aligned]
    u_norm = [_norm(w) for w in user_words]
    times: list = [None] * n
    sm = difflib.SequenceMatcher(a=u_norm, b=a_norm, autojunk=False)
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            w = aligned[block.b + k]
            times[block.a + k] = [w["start"], w["end"]]
    # collapsed words (zero length, stacked at one instant) are alignment failures
    for i, t in enumerate(times):
        if t is not None and t[1] - t[0] < 0.02:
            same = sum(1 for x in times if x is not None and abs(x[0] - t[0]) < 1e-3)
            if same > 1:
                times[i] = None
    # monotonic
    last = 0.0
    for i, t in enumerate(times):
        if t is None:
            continue
        if t[0] < last:
            times[i] = None
            continue
        last = t[1]
    # interpolate gaps
    i = 0
    while i < n:
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < n and times[j] is None:
            j += 1
        left = times[i - 1][1] if i > 0 else 0.0
        right = times[j][0] if j < n else min(duration, left + 0.5 * (j - i) + 0.5)
        right = max(right, left + 0.12 * (j - i))
        step = (right - left) / (j - i)
        for k in range(i, j):
            times[k] = [left + step * (k - i), left + step * (k - i + 1) - 0.01]
        i = j
    return [dict(text=w, start=float(t[0]), end=float(max(t[1], t[0] + 0.05)), prob=1.0)
            for w, t in zip(user_words, times)]
