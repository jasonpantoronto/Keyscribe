"""Checks for the Aria-AMT integration that do not need the real weights.

1. Vocabulary/ids match the constants hard-coded in the reference implementation.
2. Window stitching: an "oracle" decoder that emits the ideal tokens for every window must
   reproduce the ground-truth notes through the whole prompt/stitch/detokenize path.
3. The cached incremental decoder gives the same logits as the full forward pass.
4. A checkpoint in the published format (training-model keys, optional _orig_mod. prefix,
   safetensors) loads strictly; a wrong file raises ModelLoadError.
5. End-to-end run with random weights on real audio finishes and returns well-formed notes.
"""
from devpaths import DEV, REPO  # noqa: E402,F401  (development data location)
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

import numpy as np
import torch

from keyscribe.ml import aria
from keyscribe.ml.aria_model import AmtEncoderDecoder, IncrementalDecoder, ModelConfig, count_parameters

GT = Path(f'{DEV}/testdata/gt')


def check_vocab():
    assert aria.TOK2ID[aria.EOS] == 1
    assert aria.TOK2ID[("vel", 0)] == 392 and aria.TOK2ID[("onset", 0)] == 418
    assert aria.TOK2ID[("onset", 20000)] == 2418 and aria.TOK2ID[("onset", 30000)] == 3418
    print('vocab ok', len(aria.VOCAB))


def oracle_for(notes_ms):
    calls = [0]

    def decode(seg, prompt):
        k = calls[0]
        calls[0] += 1
        off = k * aria.STRIDE_MS
        rel = [[p, s - off, e - off, v] for p, s, e, v in notes_ms if e - off > 0 and s - off < aria.WIN_MS]
        full = aria.tokenize_window(rel, [], 0, aria.STOP_MS - 1)
        body = full[full.index(aria.BOS) + 1:]
        lo = 0 if k == 0 else aria.STRIDE_MS
        out, i = [], 0
        while i < len(body):
            kind = body[i][0]
            n = 3 if kind == 'on' else 2
            if body[i + 1][1] >= lo:
                out += body[i:i + n]
            i += n
        return out
    return decode


def check_stitching():
    import mir_eval
    import pretty_midi

    meta = json.load(open(GT / 'meta.json'))
    tr = aria.AriaTranscriber(None, 'cpu', model=AmtEncoderDecoder(ModelConfig()))
    for name in ('ballad_44', 'mazurka_34', 'polonaise2_34'):
        seen, ref = set(), []
        for n in meta[name]['notes']:          # unisons between voices are one key press
            key = (n['pitch'], round(n['start'], 3))
            if key not in seen:
                seen.add(key)
                ref.append(n)
        notes_ms = [[n['pitch'], int(round(n['start'] * 1000)), int(round(n['end'] * 1000)), n['velocity']] for n in ref]
        audio = np.random.default_rng(0).normal(0, 0.1, (2, int(meta[name]['duration'] * 44100) + 44100)).astype(np.float32)
        est = tr.transcribe(audio, 44100, decode_fn=oracle_for(notes_ms))
        ri = np.array([[n['start'], n['end']] for n in ref]); rp = np.array([pretty_midi.note_number_to_hz(n['pitch']) for n in ref])
        ei = np.array([[n['start'], n['end']] for n in est]); ep = np.array([pretty_midi.note_number_to_hz(n['pitch']) for n in est])
        _, _, f_on, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, offset_ratio=None, onset_tolerance=0.011)
        _, _, f_off, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=0.011)
        print(f'stitching {name}: {len(ref)} ref, {len(est)} est, onset F1 {f_on:.4f}, onset+offset F1 {f_off:.4f}')
        assert f_on > 0.999 and f_off > 0.99, name


def random_model(seed=0):
    torch.manual_seed(seed)
    m = AmtEncoderDecoder(ModelConfig())
    with torch.no_grad():
        m.decoder.positional_embedding.normal_(0, 0.02)
    return m.eval()


def check_incremental():
    m = random_model()
    mel = torch.randn(1, 512, 3000)
    toks = torch.randint(0, 3419, (1, 40))
    with torch.inference_mode():
        xa = m.encoder(mel)
        full = m.decoder(toks, xa)
        dec = IncrementalDecoder(m.decoder, xa, 64)
        out = [dec.step(toks[:, :25])]
        for i in range(25, 40):
            out.append(dec.step(toks[:, i:i + 1]))
    ref = torch.cat([full[:, 24:25], full[:, 25:40]], dim=1)[0]
    got = torch.stack([o[0] for o in out])
    err = float((ref - got).abs().max())
    print(f'incremental decoder max |diff| {err:.2e}  (params {count_parameters(m)/1e6:.1f}M)')
    assert err < 1e-3


def check_loading():
    from safetensors.torch import save_file

    from keyscribe.ml.runtime import ModelLoadError

    m = random_model(1)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'piano-medium-double-1.0.safetensors'
        save_file({'_orig_mod.' + k: v.contiguous() for k, v in m.state_dict().items()}, str(p))
        loaded = aria.load_model(p, torch.device('cpu'))
        for (k, a), (_, b) in zip(m.state_dict().items(), loaded.state_dict().items()):
            assert torch.equal(a, b), k
        bad = Path(d) / 'bad.safetensors'
        save_file({'x': torch.zeros(3)}, str(bad))
        try:
            aria.load_model(bad, torch.device('cpu'))
        except ModelLoadError as e:
            print('wrong file rejected:', e)
        else:
            raise AssertionError('wrong file accepted')
        junk = Path(d) / 'junk.safetensors'
        junk.write_bytes(b'not a model')
        try:
            aria.load_model(junk, torch.device('cpu'))
        except ModelLoadError:
            pass
        else:
            raise AssertionError('junk accepted')
    print('checkpoint loading ok')


def check_end_to_end():
    from keyscribe.audio_io import load_audio

    audio = load_audio(GT / 'maple_leaf.wav')[:, :44100 * 24]
    tr = aria.AriaTranscriber(None, 'cpu', model=random_model(2))
    seen = []
    notes = tr.transcribe(audio, 44100, progress=seen.append)
    assert seen and seen[-1] == 1.0
    for n in notes:
        assert 0 <= n['start'] < n['end'] <= 24.01 and 0 <= n['pitch'] < 128 and 1 <= n['velocity'] <= 127
    print(f'end-to-end with random weights: {len(notes)} notes, progress steps {len(seen)}')


if __name__ == '__main__':
    check_vocab()
    check_stitching()
    check_incremental()
    check_loading()
    check_end_to_end()
    print('ALL ARIA CHECKS PASSED')
