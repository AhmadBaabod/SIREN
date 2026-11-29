"""The four traffic-forecasting architectures, extracted unchanged from ``traffic_predictor.ipynb``.

Sections between the "BEGIN/END notebook code" markers are copied verbatim from the notebook cells
36 (LSTM), 44 (T-GCN adjacency), 46 (T-GCN), 52 (T-GCN v2) and 57 (MTGNN) by a script, not retyped;
``tests/test_forecasting.py`` re-checks that they still match the notebook. Do not edit them here:
the saved weights in ``models/*.pt`` only fit these exact layers.

Everything every model expects:  input  (B, 12, 207, 2) = [z-scored speed, time of day]
                                 output (B, 12, 207)    = z-scored speeds for the next 12 steps (5..60 min)
Convert the output back to mph with ``forecasting.scaler`` (``config.SCALER_MEAN/STD``).

NOTE (MTGNN): its graph learner adds small random noise before its top-k choice (``torch.rand_like``) and
does so in eval mode too, exactly as in the original MTGNN code. Predictions therefore change slightly
between calls unless the torch seed is fixed. ``evaluate_models.py`` measures how much.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MODELS_DIR, MODEL_NAMES, N_SENSORS, SEQ_IN, SEQ_OUT

# ============================== BEGIN notebook code (verbatim) ==============================
class LSTMBaseline(nn.Module):
    """One LSTM shared by all sensors; each sensor sees only its own past (no road graph)."""

    def __init__(self, in_dim=2, hidden=64, layers=2, horizon=SEQ_OUT):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):                                  # x: (B, 12, N, 2)
        B, T, N, F = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(B * N, T, F)   # every sensor becomes its own sequence
        out, _ = self.lstm(seq)
        y = self.head(out[:, -1])                          # (B*N, 12) z-scores, all horizons at once
        return y.reshape(B, N, -1).permute(0, 2, 1)        # (B, 12, N)


def tgcn_adjacency(adj):
    """T-GCN's normalised adjacency with self-loops, as in its code: D^-1/2 (A + I)^T D^-1/2, D = row sums."""
    a = torch.tensor(adj, dtype=torch.float32)
    a = a - torch.diag(torch.diag(a)) + torch.eye(len(a))     # the file already has 1 on the diagonal
    d = a.sum(1).pow(-0.5)
    return d[:, None] * a.T * d[None, :]


class TGCN(nn.Module):
    """GRU over time whose gates use a graph convolution over the road graph (T-GCN)."""

    def __init__(self, adj, in_dim=2, hidden=64, horizon=SEQ_OUT):
        super().__init__()
        self.hidden = hidden
        self.register_buffer("L", tgcn_adjacency(adj))
        self.gates = nn.Linear(in_dim + hidden, 2 * hidden)     # reset and update gates
        self.cand = nn.Linear(in_dim + hidden, hidden)          # candidate memory
        self.head = nn.Linear(hidden, horizon)                  # last memory -> all 12 future steps
        for lin, bias in ((self.gates, 1.0), (self.cand, 0.0)):  # T-GCN's initialisation
            nn.init.xavier_uniform_(lin.weight); nn.init.constant_(lin.bias, bias)

    def gconv(self, x, h, lin):
        """Graph convolution A [x, h] W + b: every sensor mixes in its road neighbours."""
        return lin(torch.einsum("vw,bwf->bvf", self.L, torch.cat([x, h], dim=-1)))

    def forward(self, x):                                  # x: (B, 12, N, 2)
        B, T, N, _ = x.shape
        h = x.new_zeros(B, N, self.hidden)
        for t in range(T):
            r, u = torch.sigmoid(self.gconv(x[:, t], h, self.gates)).chunk(2, dim=-1)
            c = torch.tanh(self.gconv(x[:, t], r * h, self.cand))
            h = u * h + (1 - u) * c
        return self.head(h).permute(0, 2, 1)               # (B, 12, N) z-scores


def random_walk(adj):
    """D^-1 A (rows sum to 1); DCRNN's calculate_random_walk_matrix."""
    a = torch.tensor(adj, dtype=torch.float32)
    d = a.sum(1, keepdim=True)
    return torch.where(d > 0, a / d.clamp(min=1e-12), torch.zeros_like(a))


class DiffusionConv(nn.Module):
    """DCRNN graph convolution: for each support P, x, P x, (2 P^2 - I) x, ... (K steps); concatenate; linear."""

    def __init__(self, c_in, c_out, n_supports=2, k=2, bias_init=0.0):
        super().__init__()
        self.k = k
        self.lin = nn.Linear(c_in * (1 + n_supports * k), c_out)
        nn.init.xavier_normal_(self.lin.weight); nn.init.constant_(self.lin.bias, bias_init)

    def forward(self, x, supports):                       # x: (B, N, C)
        out = [x]
        for P in supports:
            x0, x1 = x, torch.einsum("vw,bwc->bvc", P, x)
            out.append(x1)
            for _ in range(2, self.k + 1):                # same recurrence as DCRNN's code
                x0, x1 = x1, 2 * torch.einsum("vw,bwc->bvc", P, x1) - x0
                out.append(x1)
        return self.lin(torch.cat(out, dim=-1))


class DCGRUCell(nn.Module):
    """GRU cell whose gates are diffusion convolutions (DCRNN's DCGRUCell; same update rule as T-GCN)."""

    def __init__(self, c_in, hidden, k=2):
        super().__init__()
        self.gates = DiffusionConv(c_in + hidden, 2 * hidden, k=k, bias_init=1.0)
        self.cand = DiffusionConv(c_in + hidden, hidden, k=k)

    def forward(self, x, h, supports):
        r, u = torch.sigmoid(self.gates(torch.cat([x, h], -1), supports)).chunk(2, dim=-1)
        c = torch.tanh(self.cand(torch.cat([x, r * h], -1), supports))
        return u * h + (1 - u) * c


class TGCNv2(nn.Module):
    """T-GCN v2: 2-layer diffusion-GRU encoder-decoder over the road graph (DCRNN-style)."""

    def __init__(self, adj, in_dim=2, hidden=64, layers=2, k=2, horizon=SEQ_OUT, steps_per_day=288):
        super().__init__()
        self.hidden, self.horizon, self.steps_per_day = hidden, horizon, steps_per_day
        # downstream and upstream random walks, as DCRNN's dual_random_walk (it multiplies by their transposes)
        self.register_buffer("P_fwd", random_walk(adj).T.contiguous())
        self.register_buffer("P_bwd", random_walk(np.asarray(adj).T).T.contiguous())
        self.encoder = nn.ModuleList(DCGRUCell(in_dim if i == 0 else hidden, hidden, k) for i in range(layers))
        self.decoder = nn.ModuleList(DCGRUCell(2 if i == 0 else hidden, hidden, k) for i in range(layers))
        self.out = nn.Linear(hidden, 1)

    def _step(self, cells, x, h, supports):
        for i, cell in enumerate(cells):
            h[i] = cell(x, h[i], supports)
            x = h[i]
        return x

    def forward(self, x):                                  # x: (B, 12, N, 2) = [z-speed, time of day]
        B, T, N, _ = x.shape
        supports = (self.P_fwd, self.P_bwd)
        h = [x.new_zeros(B, N, self.hidden) for _ in self.encoder]
        for t in range(T):
            self._step(self.encoder, x[:, t], h, supports)
        tod, y, outs = x[:, -1, :, 1:], x.new_zeros(B, N, 1), []    # y starts as the GO symbol (0)
        for t in range(self.horizon):
            tod_t = torch.remainder(tod + (t + 1) / self.steps_per_day, 1.0)   # time of day being predicted
            y = self.out(self._step(self.decoder, torch.cat([y, tod_t], -1), h, supports))
            outs.append(y.squeeze(-1))
        return torch.stack(outs, dim=1)                    # (B, 12, N) z-scores


class GraphLearner(nn.Module):
    """Learns a sparse directed graph from sensor embeddings (MTGNN's graph_constructor)."""

    def __init__(self, n, k=20, dim=40, alpha=3.0):
        super().__init__()
        self.emb1, self.emb2 = nn.Embedding(n, dim), nn.Embedding(n, dim)
        self.lin1, self.lin2 = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.k, self.alpha = k, alpha

    def forward(self):
        m1 = torch.tanh(self.alpha * self.lin1(self.emb1.weight))
        m2 = torch.tanh(self.alpha * self.lin2(self.emb2.weight))
        adj = F.relu(torch.tanh(self.alpha * (m1 @ m2.T - m2 @ m1.T)))   # one direction per pair
        _, top = (adj + torch.rand_like(adj) * 0.01).topk(self.k, dim=1)  # small noise breaks ties
        return adj * torch.zeros_like(adj).scatter_(1, top, 1.0)          # keep the k strongest links


class MixProp(nn.Module):
    """Mix-hop propagation: h_k = a*x + (1-a)*A h_(k-1); concatenate h_0..h_depth; 1x1 convolution."""

    def __init__(self, c_in, c_out, depth=2, alpha=0.05):
        super().__init__()
        self.mlp = nn.Conv2d((depth + 1) * c_in, c_out, kernel_size=1)
        self.depth, self.alpha = depth, alpha

    def forward(self, x, adj):                             # x: (B, C, N, T)
        adj = adj + torch.eye(adj.size(0), device=x.device)
        a = adj / adj.sum(1, keepdim=True)
        h, out = x, [x]
        for _ in range(self.depth):
            h = self.alpha * x + (1 - self.alpha) * torch.einsum("ncwl,vw->ncvl", h, a)
            out.append(h)
        return self.mlp(torch.cat(out, dim=1))


class DilatedInception(nn.Module):
    """Time convolutions with kernels 2, 3, 6, 7, cut to the same length and stacked."""

    def __init__(self, c_in, c_out, dilation=1):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(c_in, c_out // 4, (1, k), dilation=(1, dilation))
                                   for k in (2, 3, 6, 7))

    def forward(self, x):
        outs = [conv(x) for conv in self.convs]
        T = outs[-1].size(3)
        return torch.cat([o[..., -T:] for o in outs], dim=1)


class MTGNN(nn.Module):
    def __init__(self, n, in_dim=2, seq_len=SEQ_IN, horizon=SEQ_OUT, layers=3, kernel=7,
                 res_ch=32, conv_ch=32, skip_ch=64, end_ch=128, depth=2, dropout=0.3,
                 k=20, node_dim=40, prop_alpha=0.05, tanh_alpha=3.0):
        super().__init__()
        self.rf = layers * (kernel - 1) + 1               # receptive field: 19 steps
        self.seq_len, self.dropout = seq_len, dropout
        self.graph = GraphLearner(n, k, node_dim, tanh_alpha)
        self.start = nn.Conv2d(in_dim, res_ch, 1)
        self.skip0 = nn.Conv2d(in_dim, skip_ch, (1, self.rf))
        self.filt, self.gate, self.skips, self.gc1, self.gc2, self.norms = (nn.ModuleList() for _ in range(6))
        for j in range(1, layers + 1):
            t_out = self.rf - j * (kernel - 1)            # time steps left after layer j: 13, 7, 1
            self.filt.append(DilatedInception(res_ch, conv_ch))
            self.gate.append(DilatedInception(res_ch, conv_ch))
            self.skips.append(nn.Conv2d(conv_ch, skip_ch, (1, t_out)))
            self.gc1.append(MixProp(conv_ch, res_ch, depth, prop_alpha))
            self.gc2.append(MixProp(conv_ch, res_ch, depth, prop_alpha))
            self.norms.append(nn.LayerNorm((res_ch, n, t_out)))
        self.skipE = nn.Conv2d(res_ch, skip_ch, 1)
        self.end1 = nn.Conv2d(skip_ch, end_ch, 1)
        self.end2 = nn.Conv2d(end_ch, horizon, 1)

    def forward(self, x):                                  # x: (B, 12, N, 2)
        x = x.permute(0, 3, 2, 1)                          # (B, 2, N, 12), MTGNN's layout
        x = F.pad(x, (self.rf - self.seq_len, 0, 0, 0))    # left-pad time to the receptive field
        adj = self.graph()
        skip = self.skip0(F.dropout(x, self.dropout, self.training))
        h = self.start(x)
        for i in range(len(self.filt)):
            residual = h
            h = torch.tanh(self.filt[i](h)) * torch.sigmoid(self.gate[i](h))
            h = F.dropout(h, self.dropout, self.training)
            skip = skip + self.skips[i](h)
            h = self.gc1[i](h, adj) + self.gc2[i](h, adj.T)    # both directions of the learned graph
            h = self.norms[i](h + residual[..., -h.size(3):])
        out = F.relu(self.skipE(h) + skip)
        out = self.end2(F.relu(self.end1(out)))            # (B, 12, N, 1)
        return out.squeeze(-1)                             # (B, 12, N) z-scores


# =============================== END notebook code (verbatim) ===============================


def build_model(name: str, adj: np.ndarray | None = None) -> nn.Module:
    """Create an untrained model with the notebook's default hyper-parameters.

    ``adj`` (the 207x207 road adjacency) is only needed to *build* T-GCN and T-GCN v2. Their graph matrices
    are registered buffers that are stored in the saved weights, so ``load_model`` overwrites them with the
    exact matrices the model was trained with; an identity placeholder is therefore enough for inference.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
    if name == "lstm":
        return LSTMBaseline()
    if name == "mtgnn":
        return MTGNN(N_SENSORS)
    adj = np.eye(N_SENSORS, dtype=np.float32) if adj is None else adj
    return TGCN(adj) if name == "tgcn" else TGCNv2(adj)


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """"auto" -> the GPU if there is one, else the CPU. An explicit "cuda" without a GPU is an error, not a fallback."""
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but no GPU is available; use device='cpu' or 'auto'")
    return dev


def load_model(name: str, adj: np.ndarray | None = None, weights_path: str | Path | None = None,
               device: str | torch.device = "cpu") -> nn.Module:
    """Build a model and load its saved weights, in eval mode, on CPU or GPU.

    ``name``  "mtgnn", "mtgnn.pt", or a path to such a file; the file stem must be one of ``config.MODEL_NAMES``.
              A bare name or file name is looked up in ``models/``.
    ``device``  "cpu", "cuda" or "auto". The weights were written partly from a GPU session, so they are always
              mapped explicitly (``map_location``); this works on a machine without any GPU.
    Loading is strict (a missing or unexpected key raises) and ``weights_only=True`` (plain tensors, no code).
    """
    given = Path(name)
    stem = given.stem if given.suffix == ".pt" else str(name)
    if weights_path is None:
        weights_path = given if (given.suffix == ".pt" and given.parent != Path(".")) else MODELS_DIR / f"{stem}.pt"
    dev = resolve_device(device)
    model = build_model(stem, adj)
    model.load_state_dict(torch.load(weights_path, map_location=dev, weights_only=True), strict=True)
    return model.to(dev).eval()


def count_parameters(model: nn.Module) -> int:
    """Trainable parameters (the notebook's count). Registered buffers such as T-GCN's graph are excluded."""
    return sum(p.numel() for p in model.parameters())
