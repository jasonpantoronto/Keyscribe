"""Piano transcription with Aria-AMT (Bradshaw & Colton, EleutherAI, 2025) — the large model in the
Maximum-quality ensemble.

Aria-AMT is a Whisper-style encoder/decoder (~110M parameters) that writes notes as tokens.
Inference follows the reference implementation (github.com/EleutherAI/aria-amt, Apache-2.0):
30 s windows every 10 s; each window is prompted with the notes already found in its first
10 s and decodes greedily until the 20 s mark, with the onset/velocity token refined to the
probability-weighted average of its neighbours. Here the result of every window is stitched in
note space instead of token space, which keeps going cleanly if one window decodes badly.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .runtime import ModelLoadError, free_memory, get_device, is_oom

log = logging.getLogger("keyscribe.aria")

SR = 16000
HOP = 160
WIN_MS = 30000
STRIDE_MS = 10000
STOP_MS = 20000                 # decoding stops at the first onset at/after this point
MAX_LEN = 4096
DEFAULT_VEL = 60
MAX_NOTE_MS = 5000

# ---- vocabulary (must match the published checkpoint exactly) -------------------------------
BOS, EOS, PAD, UNK, DIM = "<S>", "<E>", "<P>", "<U>", "<D>"
VEL_VALUES = [i * 5 for i in range(int(127 / 5) + 1)]        # 0..125
ONSET_VALUES = [i * 10 for i in range(3000 + 1)]             # 0..30000 ms
VOCAB: list = ([BOS, EOS, PAD, UNK, DIM]
               + [("prev", i) for i in range(128)]
               + [("on", i) for i in range(128)]
               + [("off", i) for i in range(128)]
               + [("pedal", 0), ("pedal", 1), ("prev", "pedal")]
               + [("vel", v) for v in VEL_VALUES]
               + [("onset", t) for t in ONSET_VALUES])
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
EOS_ID = TOK2ID[EOS]
PEDAL_OFF_ID = TOK2ID[("pedal", 0)]
FIRST_VEL_ID = TOK2ID[("vel", 0)]
LAST_ONSET_ID = TOK2ID[("onset", 30000)]
STOP_ID = TOK2ID[("onset", STOP_MS)]
assert len(VOCAB) == 3419 and PEDAL_OFF_ID == 389 and FIRST_VEL_ID == 392 and STOP_ID == 2418


def q_onset(ms: float) -> int:
    return int(min(30000, max(0, round(ms / 10.0) * 10)))


def q_vel(v: int) -> int:
    best = min(VEL_VALUES, key=lambda x: (abs(x - v), x))
    return 5 if best == 0 and v != 0 else best


# ---- token <-> note conversion -------------------------------------------------------------
def detokenize(tokens: list, len_ms: int):
    """Tokens of one window (or a concatenation) -> (notes, pedal_msgs, unclosed pitches).

    notes: [pitch, start_ms, end_ms, velocity]; pedal_msgs: [(ms, 0|1)]. Malformed fragments are
    skipped rather than failing the whole window."""
    if EOS in tokens:
        tokens = tokens[:tokens.index(EOS)]
    if PAD in tokens:
        tokens = tokens[:tokens.index(PAD)]
    open_: dict[int, tuple[int, int]] = {}
    notes, pedals = [], []
    i = 0
    while i < len(tokens) and tokens[i] != BOS:
        t = tokens[i]
        if isinstance(t, tuple) and t[0] == "prev":
            if t[1] == "pedal":
                pedals.append((0, 1))
            else:
                open_[int(t[1])] = (0, DEFAULT_VEL)
        i += 1
    i += 1  # skip BOS

    def close(pitch, end):
        start, vel = open_.pop(pitch)
        end = min(end, start + MAX_NOTE_MS)
        if end > start:
            notes.append([pitch, start, end, vel])

    while i < len(tokens):
        t = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if not isinstance(t, tuple) or not isinstance(nxt, tuple) or nxt[0] != "onset":
            i += 1
            continue
        kind, val = t
        ms = int(nxt[1])
        if kind == "on":
            vel_tok = tokens[i + 2] if i + 2 < len(tokens) else None
            if not (isinstance(vel_tok, tuple) and vel_tok[0] == "vel"):
                i += 2
                continue
            if val in open_:            # re-struck before an off: end the earlier note here
                close(val, ms)
            open_[val] = (ms, int(vel_tok[1]))
            i += 3
        elif kind == "off":
            if val in open_:
                close(val, ms)
            i += 2
        elif kind == "pedal":
            pedals.append((ms, int(val)))
            i += 2
        else:
            i += 1
    unclosed = list(open_.keys())
    for p in unclosed:
        close(p, len_ms)
    return notes, pedals, unclosed


def _pedal_intervals(pedals, final_ms):
    out, on = [], None
    for ms, data in sorted(pedals, key=lambda m: m[0]):
        if data == 1 and on is None:
            on = ms
        elif data == 0 and on is not None:
            out.append((on, ms))
            on = None
    if on is not None:
        out.append((on, final_ms))
    return out


def tokenize_window(notes, pedals, start_ms: int, end_ms: int) -> list:
    """Notes/pedals -> prompt tokens covering [start_ms, end_ms) relative to start_ms
    (reference: AmtTokenizer._tokenize_midi_dict with the pedal resolved)."""
    notes = [list(n) for n in notes]
    final_ms = max((n[2] for n in notes), default=0)
    intervals = _pedal_intervals(pedals, final_ms)
    for n in notes:                                      # resolve pedal: extend held notes
        for a, b in intervals:
            if a < n[2] < b:
                n[2] = b
                break
    by_pitch: dict[int, list] = {}
    for n in notes:
        by_pitch.setdefault(n[0], []).append(n)
    kept = []
    for group in by_pitch.values():                      # resolve overlaps
        group.sort(key=lambda n: (n[1], n[2]))
        dedup = []
        for n in group:
            if dedup and dedup[-1][1] == n[1]:
                if n[2] > dedup[-1][2]:
                    dedup[-1][2], dedup[-1][3] = n[2], n[3]
                continue
            dedup.append(n)
        for a, b in zip(dedup, dedup[1:]):
            if a[2] > b[1]:
                a[2] = b[1]
        kept.extend(n for n in dedup if n[2] > n[1])
    kept.sort(key=lambda n: (n[1], n[0]))

    prev, events = [], []
    for pitch, s, e, vel in kept:
        rs, re_ = q_onset(s - start_ms), q_onset(e - start_ms)
        if e <= start_ms or s >= end_ms:
            continue
        if s < start_ms:
            if pitch not in prev:
                prev.append(pitch)
                if e < end_ms:
                    events.append(("off", pitch, re_, None))
        else:
            if rs == re_:
                continue
            events.append(("on", pitch, rs, q_vel(vel)))
            if e < end_ms:
                events.append(("off", pitch, re_, None))
    prev_pedal = False
    for a, b in intervals:
        if b <= start_ms or a >= end_ms:
            continue
        if a < start_ms <= b:
            prev_pedal = True
        else:
            events.append(("pedal", 1, q_onset(a - start_ms), None))
        if not (b <= start_ms or b >= end_ms):
            events.append(("pedal", 0, q_onset(b - start_ms), None))
    order = {"pedal": 0, "off": 1, "on": 2}
    events.sort(key=lambda ev: (ev[2], order[ev[0]]))
    seq = [("prev", p) for p in sorted(prev)] + ([("prev", "pedal")] if prev_pedal else []) + [BOS]
    for kind, val, onset, vel in events:
        seq.append((kind, val))
        seq.append(("onset", onset))
        if kind == "on":
            seq.append(("vel", vel))
    return seq


# ---- audio ---------------------------------------------------------------------------------
class LogMel:
    """512-bin input: 384 mels (n_fft 2048, 30-8000 Hz) + 128 mels (n_fft 800, 30-4000 Hz)."""

    def __init__(self, device):
        import torchaudio

        T = torchaudio.transforms
        self.spec_l = T.Spectrogram(n_fft=2048, hop_length=HOP).to(device)
        self.mel_l = T.MelScale(n_mels=384, sample_rate=SR, n_stft=1025, f_min=30, f_max=8000).to(device)
        self.spec_s = T.Spectrogram(n_fft=800, hop_length=HOP).to(device)
        self.mel_s = T.MelScale(n_mels=128, sample_rate=SR, n_stft=401, f_min=30, f_max=4000).to(device)

    def __call__(self, wav):
        import torch

        mel = torch.cat([self.mel_l(self.spec_l(wav)[..., :-1]), self.mel_s(self.spec_s(wav)[..., :-1])], dim=1)
        log_spec = torch.clamp(mel, min=1e-10).log10()
        top = log_spec.amax(dim=(1, 2), keepdim=True)
        log_spec = torch.maximum(log_spec, top - 8.0)
        return (log_spec + 4.0) / 4.0


def silent_intervals(wav: np.ndarray) -> list[tuple[int, int]]:
    """Stretches of >5 s more than 45 dB below the window's loudest frame (ms, window-relative)."""
    frame, hop = 2048, 512
    if len(wav) < frame:
        return []
    padded = np.pad(wav, frame // 2, mode="constant")
    n = 1 + (len(padded) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    mse = np.mean(padded[idx] ** 2, axis=1)
    ref = float(mse.max())
    if ref <= 0:
        return [(0, int(len(wav) * 1000 / SR))]
    db = 10 * np.log10(np.maximum(mse, 1e-10) / ref)
    non_silent = np.concatenate(([True], db > -45, [True]))
    edges = np.diff(non_silent.astype(int))
    starts, ends = np.where(edges == -1)[0], np.where(edges == 1)[0]
    min_steps = (SR // hop) * 5 + 1
    ms_per_hop = int(hop * 1e3 / SR)
    return [(int(s * ms_per_hop), int((e - 1) * ms_per_hop)) for s, e in zip(starts, ends) if e - s > min_steps]


def _in_silence(ms: float, intervals) -> bool:
    return any(a <= ms <= b for a, b in intervals)


# ---- model ---------------------------------------------------------------------------------
def load_model(path: Path, device):
    import torch

    from .aria_model import AmtEncoderDecoder, ModelConfig

    try:
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    except Exception as exc:
        raise ModelLoadError("The Aria-AMT model is damaged or incomplete.") from exc
    state = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in state.items()}
    model = AmtEncoderDecoder(ModelConfig())
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ModelLoadError("The Aria-AMT model file is not the expected version.") from exc
    model = model.to(device).eval()
    if device.type == "cuda":
        model = model.to(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    return model


class AriaTranscriber:
    def __init__(self, checkpoint: Path, device_pref: str = "auto", model=None):
        self.device = get_device(device_pref)
        self.model = model if model is not None else load_model(Path(checkpoint), self.device)
        self.dtype = next(self.model.parameters()).dtype
        self.logmel = LogMel(self.device)

    # one window: prompt tokens -> new tokens
    def _decode(self, wav16: np.ndarray, prompt: list) -> list:
        import torch

        from .aria_model import IncrementalDecoder

        with torch.inference_mode():
            x = torch.from_numpy(wav16.astype(np.float32))[None].to(self.device)
            mel = self.logmel(x).to(self.dtype)
            xa = self.model.encoder(mel)
            ids = [TOK2ID.get(t, TOK2ID[UNK]) for t in prompt]
            dec = IncrementalDecoder(self.model.decoder, xa, MAX_LEN)
            logits = dec.step(torch.tensor([ids], device=self.device))
            new: list[int] = []
            while len(ids) + len(new) < MAX_LEN - 1:
                nxt = self._pick(logits[0].float())
                if nxt == EOS_ID:
                    new.append(nxt)
                    break
                if nxt >= STOP_ID:          # first event past the 20 s mark: drop its event token, stop
                    if new and isinstance(VOCAB[new[-1]], tuple) and VOCAB[new[-1]][0] in ("on", "off", "pedal"):
                        new.pop()
                    break
                new.append(nxt)
                logits = dec.step(torch.tensor([[nxt]], device=self.device))
            else:
                log.warning("Aria-AMT: window reached the context limit")
        return [VOCAB[i] for i in new]

    @staticmethod
    def _pick(logits) -> int:
        import torch

        logits = logits.clone()
        logits[PEDAL_OFF_ID] *= 1.05
        top = int(torch.argmax(logits))
        if not (FIRST_VEL_ID <= top <= LAST_ONSET_ID):
            return top
        probs = torch.softmax(logits, dim=-1)
        lo, hi = max(FIRST_VEL_ID, top - 2), min(LAST_ONSET_ID, top + 2)
        idx = torch.arange(lo, hi + 1, device=probs.device)
        p = probs[lo:hi + 1]
        return int(torch.round((p * idx).sum() / (p.sum() + 1e-9)))

    def transcribe(self, audio: np.ndarray, sr: int, progress=None, decode_fn=None) -> list[dict]:
        """audio [C, N] at sr -> notes {start, end, pitch, velocity} (seconds).
        decode_fn(wav16, prompt) can replace the network (used by the tests)."""
        from ..audio_io import resample

        mono = audio.mean(0) if audio.ndim == 2 else audio
        wav = resample(mono.astype(np.float32), sr, SR)
        total_ms = int(len(wav) * 1000 / SR)
        if total_ms <= 0 or float(np.max(np.abs(wav))) < 1e-4:
            return []
        decode = decode_fn or self._decode
        n_win = 1 + max(0, int(np.ceil((total_ms - STOP_MS) / STRIDE_MS)))
        win_samples = WIN_MS * SR // 1000
        stream: list = []          # concatenated new tokens with absolute onsets
        silences: list[tuple[int, int]] = []
        prompt = [BOS]
        for k in range(n_win):
            off_ms = k * STRIDE_MS
            seg = wav[off_ms * SR // 1000: off_ms * SR // 1000 + win_samples]
            seg = np.pad(seg, (0, win_samples - len(seg)))
            sil = silent_intervals(seg)
            silences += [(a + off_ms, b + off_ms) for a, b in sil]
            try:
                new = decode(seg, prompt)
            except Exception as exc:
                if is_oom(exc):
                    raise
                log.exception("Aria-AMT: window %d failed", k)
                new = []
            if new and new[-1] == EOS:
                new = new[:-1]
            stream += [("onset", t[1] + off_ms) if isinstance(t, tuple) and t[0] == "onset" else t for t in new]
            # prompt for the next window: this window's 10-20 s, with notes inside silences removed
            notes, pedals, _ = detokenize(prompt + new, WIN_MS)
            notes = [n for n in notes if not _in_silence(n[1], sil)]
            prompt = tokenize_window(notes, pedals, STRIDE_MS, STOP_MS - 1)
            if progress:
                progress(min(0.99, (k + 1) / n_win))
        notes, _, _ = detokenize([BOS] + stream, total_ms + 1000)
        out = []
        for pitch, s, e, vel in notes:
            if _in_silence(s, silences) or s >= total_ms:
                continue
            for a, b in silences:
                if s < a < e:
                    e = a
            out.append({"start": s / 1000.0, "end": max(s + 20, min(e, total_ms)) / 1000.0, "pitch": int(pitch),
                        "velocity": int(max(1, min(127, vel or DEFAULT_VEL)))})
        out.sort(key=lambda n: (n["start"], n["pitch"]))
        if progress:
            progress(1.0)
        return out

    def close(self):
        self.model = None
        free_memory()
