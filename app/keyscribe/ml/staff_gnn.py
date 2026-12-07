"""Left/right-hand (staff) assignment with the graph neural network of
"Cluster and Separate: a GNN Approach to Voice and Staff Prediction for Score Engraving"
(Foscarin, Karystinaios, Nakamura & Widmer, ISMIR 2024; github.com/CPJKU/piano_svsep, MIT).

Only the staff-prediction path of the published model is used. It is re-implemented here in
plain PyTorch (no torch_geometric): a heterogeneous GraphSAGE encoder over a note graph with
"onset", "consecutive", "during" and "rest" edges (plus reversed copies), GraphNorm, and a
two-class staff classifier. Parameter names map 1:1 onto the published checkpoint, which was
trained on 811 J-pop piano arrangements and the DCML Romantic Piano Corpus.
"""
from __future__ import annotations

import logging
from fractions import Fraction
from pathlib import Path

import numpy as np

log = logging.getLogger("keyscribe.staffgnn")

EDGE_TYPES = ["onset", "consecutive", "during", "rest", "consecutive_rev", "during_rev", "rest_rev"]
HIDDEN = 256
LAYERS = 3
IN_FEATS = 23


def _ticks(values: list) -> np.ndarray:
    """Integer time units (1/10080 quarter note: exact for every usual tuplet) for quarter-note values."""
    return np.array([int(round(float(Fraction(v)) * 10080)) for v in values], dtype=np.int64)


def build_graph(onset: np.ndarray, duration: np.ndarray):
    """Edges of the note graph from integer onsets/durations (same rules as piano_svsep)."""
    n = len(onset)
    end = onset + duration
    order = np.argsort(onset, kind="stable")
    on_sorted = onset[order]
    edges = {t: [] for t in EDGE_TYPES[:4]}
    by_onset: dict[int, np.ndarray] = {}
    uniq, starts = np.unique(on_sorted, return_index=True)
    bounds = list(starts) + [n]
    for k, u in enumerate(uniq):
        by_onset[int(u)] = order[bounds[k]:bounds[k + 1]]
    # onset: every pair of distinct notes starting together (both directions)
    for idx in by_onset.values():
        if len(idx) > 1:
            a, b = np.meshgrid(idx, idx, indexing="ij")
            m = a != b
            edges["onset"].append(np.stack([a[m], b[m]]))
    for i in range(n):
        # consecutive: j starts exactly when i ends
        j = by_onset.get(int(end[i]))
        if j is not None:
            edges["consecutive"].append(np.stack([np.full(len(j), i), j]))
        # during: j starts while i is sounding
        lo = np.searchsorted(on_sorted, onset[i], side="right")
        hi = np.searchsorted(on_sorted, end[i], side="left")
        if hi > lo:
            j = order[lo:hi]
            edges["during"].append(np.stack([np.full(len(j), i), j]))
    # rest: notes ending where nothing starts connect to the notes of the next onset
    ends_u = np.unique(end)
    onset_set = set(uniq.tolist())
    for et in ends_u[:-1]:
        if int(et) in onset_set:
            continue
        nxt = np.searchsorted(uniq, et, side="right")
        if nxt >= len(uniq):
            continue
        src = np.nonzero(end == et)[0]
        dst = by_onset[int(uniq[nxt])]
        a, b = np.meshgrid(src, dst, indexing="ij")
        edges["rest"].append(np.stack([a.ravel(), b.ravel()]))
    out = {}
    for t, parts in edges.items():
        out[t] = np.concatenate(parts, axis=1) if parts else np.zeros((2, 0), dtype=np.int64)
    for t in ("consecutive", "during", "rest"):
        out[t + "_rev"] = out[t][[1, 0]]
    return out


def features(pitch: np.ndarray, duration_bars: np.ndarray) -> np.ndarray:
    n = len(pitch)
    x = np.zeros((n, IN_FEATS), dtype=np.float32)
    x[:, 0] = 1 - np.tanh(duration_bars)
    x[np.arange(n), 1 + np.remainder(pitch, 12)] = 1
    x[np.arange(n), 13 + np.clip(pitch // 12, 0, 9)] = 1
    return x


def _model_class():
    import torch
    from torch import nn

    class Sage(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin_l = nn.Linear(HIDDEN, HIDDEN)
            self.lin_r = nn.Linear(HIDDEN, HIDDEN, bias=False)

        def forward(self, h, ei):
            n = h.shape[0]
            agg = torch.zeros_like(h)
            if ei.shape[1]:
                agg.index_add_(0, ei[1], h[ei[0]])
                cnt = torch.zeros(n, device=h.device, dtype=h.dtype).index_add_(
                    0, ei[1], torch.ones(ei.shape[1], device=h.device, dtype=h.dtype))
                agg = agg / cnt.clamp(min=1)[:, None]
            return self.lin_l(agg) + self.lin_r(h)

    class StaffGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.first_linear = nn.Sequential(nn.Linear(IN_FEATS, HIDDEN), nn.ReLU(), nn.Dropout(0.0),
                                              nn.LayerNorm(HIDDEN))
            self.convs = nn.ModuleList([nn.ModuleDict({t: Sage() for t in EDGE_TYPES}) for _ in range(LAYERS)])
            self.norm_weight = nn.Parameter(torch.ones(HIDDEN))
            self.norm_bias = nn.Parameter(torch.zeros(HIDDEN))
            self.norm_mean_scale = nn.Parameter(torch.ones(HIDDEN))
            self.staff_clf = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(0.0), nn.LayerNorm(HIDDEN),
                                           nn.Linear(HIDDEN, 2))

        def graph_norm(self, x):
            out = x - x.mean(0, keepdim=True) * self.norm_mean_scale
            var = out.pow(2).mean(0, keepdim=True)
            return self.norm_weight * out / (var + 1e-5).sqrt() + self.norm_bias

        def forward(self, x, edge_index: dict):
            h = self.first_linear(x)
            for li, layer in enumerate(self.convs):
                h = torch.stack([layer[t](h, edge_index[t]) for t in EDGE_TYPES]).mean(0)
                if li < LAYERS - 1:
                    h = self.graph_norm(torch.relu(h))
            return self.staff_clf(h)  # logits; class 0 = upper staff (right hand)

    return StaffGNN


def load(path: Path, device="cpu"):
    """Load the published Lightning checkpoint (tensors only)."""
    import torch
    import torch.nn.functional as F

    from .runtime import ModelLoadError

    model = _model_class()()
    if str(path).endswith(".safetensors"):     # Keyscribe's own (fine-tuned) weights, already in our naming
        try:
            from safetensors.torch import load_file

            model.load_state_dict(load_file(str(path)), strict=True)
        except Exception as exc:
            raise ModelLoadError("The hand-separation model is damaged or incomplete.") from exc
        return model.to(device).eval()
    try:
        with torch.serialization.safe_globals([F.relu]):
            ck = torch.load(str(path), map_location="cpu", weights_only=True)
        sd = ck["state_dict"] if "state_dict" in ck else ck
    except Exception as exc:
        raise ModelLoadError("The hand-separation model is damaged or incomplete.") from exc
    mapped = {}
    for k, v in sd.items():
        if k.startswith("module.encoder.first_linear."):
            mapped["first_linear." + k.split("first_linear.")[1]] = v
        elif k.startswith("module.encoder.conv.conv_layers."):
            rest = k[len("module.encoder.conv.conv_layers."):]
            li, et, lin, p = rest.split(".")
            mapped[f"convs.{li}.{et.split('__')[1]}.{lin}.{p}"] = v
        elif k.startswith("module.encoder.conv.normalize.note."):
            mapped["norm_" + k.rsplit(".", 1)[1]] = v
        elif k.startswith("module.staff_clf."):
            mapped["staff_clf." + k[len("module.staff_clf."):]] = v
    try:
        model.load_state_dict(mapped, strict=True)
    except RuntimeError as exc:
        raise ModelLoadError("The hand-separation model file is not the expected version.") from exc
    return model.to(device).eval()


class StaffSeparator:
    def __init__(self, checkpoint: Path, device: str = "cpu"):
        self.device = device
        self.model = load(checkpoint, device)

    def probabilities(self, on_ql: list, dur_ql: list, pitch: list, bar_ql) -> np.ndarray:
        """P(lower staff / left hand) per note. bar_ql: one value or one per note."""
        import torch

        n = len(pitch)
        if n == 0:
            return np.zeros(0)
        ticks = _ticks(list(on_ql) + list(dur_ql))
        onset, duration = ticks[:n], ticks[n:]
        bars = np.broadcast_to(np.asarray([float(b) for b in np.atleast_1d(bar_ql)], dtype=float), (n,)) \
            if np.ndim(bar_ql) else np.full(n, float(bar_ql))
        x = features(np.asarray(pitch, dtype=np.int64), np.asarray([float(d) for d in dur_ql]) / bars)
        graph = build_graph(onset, duration)
        with torch.inference_mode():
            ei = {t: torch.from_numpy(v.astype(np.int64)).to(self.device) for t, v in graph.items()}
            logits = self.model(torch.from_numpy(x).to(self.device), ei)
            p = torch.sigmoid(logits)
        p = p.float().cpu().numpy()
        # the classifier ends in a sigmoid per class; argmax decides, so compare the two
        return p[:, 1] / np.maximum(p[:, 0] + p[:, 1], 1e-9)


# ---- NumPy inference (used while engraving: no PyTorch needed) ------------------------------
def default_weights() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "staff_gnn.safetensors"


def _layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


class NumpyStaffGNN:
    """Forward pass of the staff network in NumPy (float32)."""

    def __init__(self, path: Path | None = None):
        from safetensors.numpy import load_file

        self.w = {k: v.astype(np.float32) for k, v in load_file(str(path or default_weights())).items()}

    def logits(self, x: np.ndarray, edges: dict) -> np.ndarray:
        w = self.w
        n = len(x)
        h = np.maximum(x @ w["first_linear.0.weight"].T + w["first_linear.0.bias"], 0)
        h = _layer_norm(h, w["first_linear.3.weight"], w["first_linear.3.bias"])
        counts = {}
        for t, ei in edges.items():
            c = np.bincount(ei[1], minlength=n).astype(np.float32) if ei.shape[1] else np.zeros(n, np.float32)
            counts[t] = np.maximum(c, 1)[:, None]
        for li in range(LAYERS):
            acc = np.zeros((n, HIDDEN), np.float32)
            for t in EDGE_TYPES:
                ei = edges[t]
                agg = np.zeros((n, HIDDEN), np.float32)
                if ei.shape[1]:
                    np.add.at(agg, ei[1], h[ei[0]])
                    agg /= counts[t]
                p = f"convs.{li}.{t}."
                acc += agg @ w[p + "lin_l.weight"].T + w[p + "lin_l.bias"] + h @ w[p + "lin_r.weight"].T
            h = acc / len(EDGE_TYPES)
            if li < LAYERS - 1:
                h = np.maximum(h, 0)
                out = h - h.mean(0, keepdims=True) * w["norm_mean_scale"]
                var = (out ** 2).mean(0, keepdims=True)
                h = w["norm_weight"] * out / np.sqrt(var + 1e-5) + w["norm_bias"]
        z = np.maximum(h @ w["staff_clf.0.weight"].T + w["staff_clf.0.bias"], 0)
        z = _layer_norm(z, w["staff_clf.3.weight"], w["staff_clf.3.bias"])
        return z @ w["staff_clf.4.weight"].T + w["staff_clf.4.bias"]

    def p_left(self, on_ql: list, dur_ql: list, pitch: list, bar_ql) -> np.ndarray:
        n = len(pitch)
        if n == 0:
            return np.zeros(0)
        ticks = _ticks(list(on_ql) + list(dur_ql))
        x = features(np.asarray(pitch, dtype=np.int64), np.asarray([float(d) for d in dur_ql]) / float(bar_ql))
        lg = self.logits(x, build_graph(ticks[:n], ticks[n:]))
        p = 1 / (1 + np.exp(-lg))
        return p[:, 1] / np.maximum(p[:, 0] + p[:, 1], 1e-9)


_NP_MODEL: list = []


def hand_prior(notes, bar_ql) -> dict | None:
    """P(left hand) per note (keyed by id) for the beam search, or None if unavailable."""
    try:
        if not _NP_MODEL:
            _NP_MODEL.append(NumpyStaffGNN())
        p = _NP_MODEL[0].p_left([q.on for q in notes], [q.off - q.on for q in notes], [q.pitch for q in notes], bar_ql)
        return {id(q): float(x) for q, x in zip(notes, p)}
    except Exception:
        log.exception("hand-separation network unavailable; using the rule-based split only")
        return None
