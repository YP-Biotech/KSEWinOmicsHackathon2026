"""Shared-plus-residual architecture, built to attack block 4 (EXP-008).

Block 4's shortfall is almost entirely one pair: myotubes against T cells, at
ρ(Δlog2) 0.514, where both hepatocyte pairs already reach 0.84-0.89. This model
exists for that number.

**Why the architecture, not the features.** Write a measurement as a shared
activity level plus a cell-specific deviation, `log2_c = s + d_c`. Block 4
scores only the deviations: `Δ_ab = d_a − d_b`, and `s` cancels. Independent
per-cell heads do not get that cancellation. Each predicts `s + d_c` as one
number, so each carries its own error in the shared component, and two
independent errors *add* in the difference rather than cancelling. Predicting
`s` once and sharing it makes that error cancel by construction, and lets the
residual heads fit the quantity block 4 actually reads.

EXP-008 also measured the mis-allocation this predicts: our output is 48.1 %
shared where the measurements carry 29.7 %, so half our capacity sits in a
component block 4 cannot see.

Two deliberate choices:

- **No new raw features.** EXP-009 showed extra columns hurt trees fitted on
  165-240 actives. This reuses the existing feature sets and changes only what
  the heads are asked to predict.
- **A per-cell intercept, then one shared scale.** EXP-008 measured a per-cell
  intercept at +0.14 and free (a constant offset per cell shifts Δlog2 by a
  constant and cannot reorder it), while per-cell *scales* cost 2.41 on block 4,
  as ADR-0004 found. So: intercepts per cell, scale shared.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..features.kmers import build_features, handcrafted, kmer_matrix
from ..features.structure import load_structure_features
from ..scoring import CELL_TYPES, KAPPA
from ..validation import SEED
from .two_stage import knn_loo

try:  # pragma: no cover - exercised wherever lightgbm is installed
    from lightgbm import LGBMRegressor

    HAS_LGBM = True
except ImportError:  # pragma: no cover
    HAS_LGBM = False

#: Shared output scale. Per-cell scales are forbidden by ADR-0004.
GLOBAL_SCALE = 0.25


def _gbm(*, leaves: int = 15, depth: int = 3, trees: int = 300, rate: float = 0.05):
    """One estimator shape for every head, so comparisons stay honest."""
    if HAS_LGBM:
        return LGBMRegressor(
            n_estimators=trees,
            learning_rate=rate,
            num_leaves=leaves,
            max_depth=depth,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_lambda=1.0,
            random_state=SEED,
            verbose=-1,
        )
    warnings.warn(
        "lightgbm is not installed; falling back to HistGradientBoostingRegressor. "
        "Do not treat CV numbers from this fallback as real booster scores.",
        RuntimeWarning,
        stacklevel=2,
    )
    return HistGradientBoostingRegressor(
        max_iter=trees, learning_rate=rate, max_leaf_nodes=leaves,
        max_depth=depth, min_samples_leaf=20, l2_regularization=1.0,
        random_state=SEED,
    )


def shared_and_residual(frame: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Split measurements into a shared level and per-cell deviations.

    `s` is the mean over the cell types a sequence was actually measured in, so
    the 88 rows without a hepatocyte reading still contribute. Their deviations
    are then taken against a two-cell mean rather than a three-cell one, which
    is a mild inconsistency we accept to keep the rows.
    """
    stacked = np.vstack([frame[f"log2_{c}"].to_numpy(dtype=float) for c in CELL_TYPES])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        shared = np.nanmean(stacked, axis=0)
    residual = {c: stacked[i] - shared for i, c in enumerate(CELL_TYPES)}
    return shared, residual


def _features(train_seq: list[str], test_seq: list[str], train: pd.DataFrame,
              test: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    hand_tr, hand_te = handcrafted(train_seq), handcrafted(test_seq)
    kmer_tr, kmer_te = build_features(train_seq, kmax=4), build_features(test_seq, kmax=4)
    k5_tr, k5_te = kmer_matrix(train_seq, 5), kmer_matrix(test_seq, 5)
    struct_tr, struct_te = load_structure_features(train), load_structure_features(test)
    return {
        "hs": (np.hstack([hand_tr, struct_tr]).astype(np.float32),
               np.hstack([hand_te, struct_te]).astype(np.float32)),
        "ks": (np.hstack([kmer_tr, struct_tr]).astype(np.float32),
               np.hstack([kmer_te, struct_te]).astype(np.float32)),
        "k5": (k5_tr, k5_te),
    }


def predict_fn(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    scale: float = GLOBAL_SCALE,
    residual_weight: float = 1.0,
) -> pd.DataFrame:
    """Fit the shared level once and a deviation per cell type; predict ratios.

    `residual_weight` scales the deviations relative to the shared level before
    recombining. It is the one knob: 0 collapses to a cell-blind model that
    scores 0 on block 4, and above 1 exaggerates cell-type differences. Left at
    1 it simply reassembles what was fitted.
    """
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

    seq_tr = train["sequence"].astype(str).str.upper().tolist()
    seq_te = test["sequence"].astype(str).str.upper().tolist()
    groups = train["cluster"].to_numpy() if "cluster" in train.columns else None
    feats = _features(seq_tr, seq_te, train, test)

    shared_true, residual_true = shared_and_residual(train)

    # ---- the shared activity level, fitted once ----
    ok = np.isfinite(shared_true)
    x_tr, x_te = feats["ks"]
    k5_tr, k5_te = feats["k5"]
    kn_tr, sim_tr = knn_loo(k5_tr, np.where(ok, shared_true, np.nan), 5, groups=groups)
    from ..features.kmers import knn_transfer

    kn_te, sim_te = knn_transfer(k5_te, k5_tr[ok], shared_true[ok], 5)

    aug_tr = np.hstack([x_tr, kn_tr[:, None], sim_tr[:, None]]).astype(np.float32)
    aug_te = np.hstack([x_te, kn_te[:, None], sim_te[:, None]]).astype(np.float32)
    shared_model = _gbm(leaves=31, trees=400).fit(aug_tr[ok], shared_true[ok])
    shared_pred_te = shared_model.predict(aug_te)
    shared_pred_tr = shared_model.predict(aug_tr)

    # ---- one deviation head per cell type ----
    hs_tr, hs_te = feats["hs"]
    log2_pred: dict[str, np.ndarray] = {}
    for cell in CELL_TYPES:
        d = residual_true[cell]
        have = np.isfinite(d)
        # Deviations are small and roughly symmetric, so a shallower head.
        head = _gbm(leaves=15, trees=300).fit(
            np.hstack([hs_tr, x_tr]).astype(np.float32)[have], d[have]
        )
        d_te = head.predict(np.hstack([hs_te, x_te]).astype(np.float32))
        d_tr = head.predict(np.hstack([hs_tr, x_tr]).astype(np.float32))

        raw_te = shared_pred_te + residual_weight * d_te
        raw_tr = shared_pred_tr + residual_weight * d_tr

        # Per-cell intercept (free for block 4), then the shared scale.
        centre = float(np.nanmean(raw_tr))
        log2_pred[cell] = KAPPA[cell] + scale * (raw_te - centre)

    out = {"guid": test["guid"].to_numpy()}
    for cell in CELL_TYPES:
        ratio = np.power(2.0, np.clip(np.asarray(log2_pred[cell], float), -10.0, 10.0))
        ratio = np.where(np.isfinite(ratio), ratio, 2.0 ** KAPPA[cell])
        out[f"rel_{cell}"] = np.clip(ratio, 1e-6, None)
    return pd.DataFrame(out)
