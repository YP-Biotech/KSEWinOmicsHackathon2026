"""A learned sequence representation: dilated 1D CNN over one-hot bases.

Proposed in ADR-0008. The point is not another estimator over the existing
k-mer matrix -- it is a different *view*. k-mer counts discard position, and
the signal we have not encoded is positional: myotube actives sit in a narrow
618-820 nt band, and nothing in the tabular features says where in a sequence a
motif sits or how far it is from the 3' end.

Binding constraints carried in from earlier decisions:
  * three separate per-cell-type heads (ADR-0005, reaffirmed ADR-0007);
  * the 88 rows missing `hepa` are masked out of the `hepa` head only;
  * nothing here computes a score or a split -- that is `ires.scoring` and
    `ires.validation`.

CPU only, 2 threads. The strided stem and the channel budget are chosen so a
5-fold run finishes in minutes, not hours. If you grow this, re-time it first.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..scoring import CELL_TYPES

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:  # pragma: no cover
    # EXP-007: a silent fallback to a different algorithm cost a reviewer a day.
    raise ModuleNotFoundError(
        "ires.models.neural needs PyTorch, and it is deliberately not in "
        "environment.yml (ADR-0008 -- the banked submission path stays "
        "dependency-free). Install torch to run this model; do not substitute "
        "a gradient booster and report the number as if it were this one."
    ) from exc

BASES = "ACGT"
_BASE_INDEX = {b: i for i, b in enumerate(BASES)}
MAX_LEN = 1024


def one_hot(sequences: list[str], max_len: int = MAX_LEN) -> tuple[np.ndarray, np.ndarray]:
    """(N, 4, max_len) one-hot and (N,) true lengths. N and U both map to all-zeros."""
    x = np.zeros((len(sequences), len(BASES), max_len), dtype=np.float32)
    lengths = np.zeros(len(sequences), dtype=np.float32)
    for row, seq in enumerate(sequences):
        seq = seq.upper().replace("U", "T")
        lengths[row] = len(seq)
        for col, base in enumerate(seq[:max_len]):
            index = _BASE_INDEX.get(base)
            if index is not None:
                x[row, index, col] = 1.0
    return x, lengths


class _Block(nn.Module):
    """Residual dilated conv block. Dilation is how the receptive field reaches
    motif *spacing* without the parameter cost of a wide kernel."""

    def __init__(self, channels_in: int, channels_out: int, kernel: int, dilation: int):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.conv1 = nn.Conv1d(channels_in, channels_out, kernel, padding=pad, dilation=dilation)
        self.norm1 = nn.BatchNorm1d(channels_out)
        self.conv2 = nn.Conv1d(channels_out, channels_out, kernel, padding=pad, dilation=dilation)
        self.norm2 = nn.BatchNorm1d(channels_out)
        self.act = nn.GELU()
        self.skip = (
            nn.Identity() if channels_in == channels_out
            else nn.Conv1d(channels_in, channels_out, 1)
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class IRESCNN(nn.Module):
    """Stem -> three dilated blocks with downsampling -> attention pooling -> 3 heads.

    Length enters explicitly alongside the pooled representation: global pooling
    throws it away, and length is exactly the myotube clue we are chasing.
    """

    def __init__(self, width: int = 48, dropout: float = 0.2, n_cells: int = len(CELL_TYPES)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(len(BASES), width, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(width), nn.GELU(),
        )
        self.block1 = _Block(width, width, kernel=5, dilation=1)
        self.pool1 = nn.MaxPool1d(2)
        self.block2 = _Block(width, width + 16, kernel=5, dilation=2)
        self.pool2 = nn.MaxPool1d(2)
        self.block3 = _Block(width + 16, width + 32, kernel=5, dilation=4)
        feat = width + 32
        self.attn = nn.Conv1d(feat, 1, kernel_size=1)
        self.head = nn.Sequential(
            nn.Linear(feat * 2 + 2, 96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, n_cells)
        )

    def forward(self, x: "torch.Tensor", length: "torch.Tensor") -> "torch.Tensor":
        h = self.block1(self.stem(x))
        h = self.block3(self.pool2(self.block2(self.pool1(h))))
        weights = torch.softmax(self.attn(h), dim=-1)
        pooled = torch.cat([(h * weights).sum(-1), h.mean(-1)], dim=1)
        scaled = length.unsqueeze(1) / MAX_LEN
        return self.head(torch.cat([pooled, scaled, scaled.pow(2)], dim=1))


@dataclass
class CNNConfig:
    width: int = 48
    dropout: float = 0.2
    epochs: int = 40
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-2
    patience: int = 8
    val_fraction: float = 0.15
    seeds: tuple[int, ...] = (0,)
    active_weight: float = 2.0
    """Blocks 2 and 3 are scored on actives only, so weight them up in the loss."""


@dataclass
class _Fitted:
    models: list = field(default_factory=list)
    centres: dict = field(default_factory=dict)
    scales: dict = field(default_factory=dict)


def _standardise(train_frame: pd.DataFrame) -> tuple[dict, dict]:
    """Per-cell centre and scale. The three cell types differ in both by a lot
    (hepa sd ~1.1 against mtubes ~2.7); without this the multi-task loss is
    effectively a single-task loss on whichever head has the widest targets."""
    centres, scales = {}, {}
    for cell in CELL_TYPES:
        values = train_frame[f"log2_{cell}"].to_numpy(dtype=float)
        values = values[~np.isnan(values)]
        centres[cell] = float(values.mean())
        scales[cell] = float(values.std()) or 1.0
    return centres, scales


def _targets(frame: pd.DataFrame, centres: dict, scales: dict) -> tuple[np.ndarray, np.ndarray]:
    n_cells = len(CELL_TYPES)
    y = np.zeros((len(frame), n_cells), dtype=np.float32)
    mask = np.zeros((len(frame), n_cells), dtype=np.float32)
    for index, cell in enumerate(CELL_TYPES):
        raw = frame[f"log2_{cell}"].to_numpy(dtype=float)
        observed = ~np.isnan(raw)           # the 88 missing hepa rows, masked here only
        y[observed, index] = (raw[observed] - centres[cell]) / scales[cell]
        mask[observed, index] = 1.0
    return y, mask


def _weights(frame: pd.DataFrame, active_weight: float) -> np.ndarray:
    w = np.ones((len(frame), len(CELL_TYPES)), dtype=np.float32)
    for index, cell in enumerate(CELL_TYPES):
        raw = frame[f"log2_{cell}"].to_numpy(dtype=float)
        w[(raw > 0) & ~np.isnan(raw), index] = active_weight
    return w


def _fit_one(
    x: np.ndarray, lengths: np.ndarray, y: np.ndarray, mask: np.ndarray, w: np.ndarray,
    groups: np.ndarray, config: CNNConfig, seed: int,
) -> IRESCNN:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Early-stopping split grouped by cluster, for the same reason every other
    # split in this repository is (ADR-0001): near-duplicates leak otherwise.
    unique = np.unique(groups)
    rng.shuffle(unique)
    held = set(unique[: max(1, int(len(unique) * config.val_fraction))])
    is_val = np.array([g in held for g in groups])

    tensors = [torch.from_numpy(a) for a in (x, lengths, y, mask, w)]
    xt, lt, yt, mt, wt = tensors
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)

    model = IRESCNN(width=config.width, dropout=config.dropout)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=config.epochs)

    best_loss, best_state, stale = float("inf"), None, 0
    for _ in range(config.epochs):
        model.train()
        order = rng.permutation(train_idx)
        for start in range(0, len(order), config.batch_size):
            batch = order[start : start + config.batch_size]
            if len(batch) < 2:        # BatchNorm needs more than one row
                continue
            optimiser.zero_grad()
            out = model(xt[batch], lt[batch])
            err = (out - yt[batch]) ** 2 * mt[batch] * wt[batch]
            loss = err.sum() / (mt[batch] * wt[batch]).sum().clamp(min=1.0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        schedule.step()

        model.eval()
        with torch.no_grad():
            out = model(xt[val_idx], lt[val_idx])
            err = (out - yt[val_idx]) ** 2 * mt[val_idx]
            val = float(err.sum() / mt[val_idx].sum().clamp(min=1.0))
        if val < best_loss - 1e-4:
            best_loss, stale = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def fit(train: pd.DataFrame, config: CNNConfig | None = None) -> _Fitted:
    config = config or CNNConfig()
    centres, scales = _standardise(train)
    x, lengths = one_hot(train["sequence"].astype(str).tolist())
    y, mask = _targets(train, centres, scales)
    w = _weights(train, config.active_weight)
    groups = train["cluster"].to_numpy()
    models = [_fit_one(x, lengths, y, mask, w, groups, config, seed) for seed in config.seeds]
    return _Fitted(models=models, centres=centres, scales=scales)


def predict_log2(fitted: _Fitted, sequences: list[str]) -> dict[str, np.ndarray]:
    x, lengths = one_hot(sequences)
    xt, lt = torch.from_numpy(x), torch.from_numpy(lengths)
    with torch.no_grad():
        stacked = np.mean([m(xt, lt).numpy() for m in fitted.models], axis=0)
    return {
        cell: stacked[:, index] * fitted.scales[cell] + fitted.centres[cell]
        for index, cell in enumerate(CELL_TYPES)
    }


def predict_fn(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Standalone CNN, conforming to `ires.validation.PredictFn`.

    Diagnostic only: ADR-0008 adopts this as a feature *view*, and a standalone
    number tells us whether the view carries signal before we wire it anywhere.
    """
    fitted = fit(train)
    log2 = predict_log2(fitted, test["sequence"].astype(str).tolist())
    out = pd.DataFrame({"guid": test["guid"].to_numpy()})
    for cell in CELL_TYPES:
        out[f"rel_{cell}"] = np.clip(np.power(2.0, log2[cell]), 1e-6, None)
    return out
