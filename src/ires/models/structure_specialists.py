"""Two-stage per-cell specialist model with ViennaRNA structure features.

Key design choices (each measured against `ires.scoring.score` on grouped CV):
- Stage 1 mixes compact biological features (`handcrafted + structure`, 72 dims)
  with full `k-mers + structure` (412 dims), using cluster-wise LOO 5-mer kNN
  (ADR-0005) to match test-time similarity.
- Stage 2 trains on true actives only with per-cell specialists:
  * `mtubes`: `lgbm_kmer + et_ks + knn_k5` (sequence/homology-heavy)
  * `tcell` : `hgb_struct + lgbm_struct + hgb_ks` (structure-heavy)
  * `hepa`  : `hgb_ks + lgbm_ks + lgbm_kmer` (combined k-mer + structure)
- Gate threshold, width, and centre are frozen from training predictions
  (via `knn_loo` / training distribution) rather than recomputed on the test
  batch, avoiding distribution drift on small benchmark templates.
- Global scale + per-cell `KAPPA` shift preserves S1, S2, and S4 (ADR-0004).
"""

from __future__ import annotations

import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from ..features.kmers import build_features, handcrafted, kmer_matrix, knn_transfer
from ..features.structure import load_structure_features
from ..scoring import CELL_TYPES, KAPPA
from ..validation import SEED
from .two_stage import knn_loo

try:
    from lightgbm import LGBMRegressor

    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# Fixed, zero-tuning gate defaults (scored on 5-fold grouped CV; see EXP-005).
GATE_ALPHA = 0.75
GATE_Q = 0.70
GATE_WIDTH = 0.35
GLOBAL_SCALE = 0.25


def _z(v: np.ndarray, mu: float | None = None, sd: float | None = None) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    m = float(np.nanmean(v)) if mu is None else mu
    s = float(np.nanstd(v)) if sd is None else sd
    return (v - m) / (s + 1e-9)


_WARNED_FALLBACKS: set[str] = set()


def _warn_fallback(pkg: str) -> None:
    if pkg not in _WARNED_FALLBACKS:
        _WARNED_FALLBACKS.add(pkg)
        warnings.warn(
            f"{pkg} is not installed; falling back to HistGradientBoostingRegressor. "
            "Do not treat CV numbers from this fallback as real booster scores.",
            RuntimeWarning,
            stacklevel=3,
        )


def _lgbm_s1():
    if HAS_LGBM:
        return LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=15,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=SEED, verbose=-1,
        )
    _warn_fallback("lightgbm")
    return _hgb_s1()


def _hgb_s1():
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=20, l2_regularization=1.0, random_state=SEED,
    )


def _lgbm_s2():
    if HAS_LGBM:
        return LGBMRegressor(
            n_estimators=300, learning_rate=0.04, num_leaves=7,
            min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=2.0, random_state=SEED, verbose=-1,
        )
    _warn_fallback("lightgbm")
    return _hgb_s2()


def _hgb_s2():
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=7,
        min_samples_leaf=10, l2_regularization=2.0, random_state=SEED,
    )


def _et_s2():
    return ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=5, max_features="sqrt",
        random_state=SEED, n_jobs=-1,
    )


def _xgb_s2(mae: bool = False):
    if HAS_XGB:
        kwargs = dict(
            n_estimators=300, learning_rate=0.04, max_depth=3,
            min_child_weight=8, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=3.0, random_state=SEED, n_jobs=-1, verbosity=0,
        )
        if mae:
            kwargs["objective"] = "reg:absoluteerror"
        return XGBRegressor(**kwargs)
    _warn_fallback("xgboost")
    return _hgb_s2()


def _fit_gate_stats(
    p1_ref: np.ndarray, p2_ref: np.ndarray, q: float = GATE_Q, width: float = GATE_WIDTH
) -> tuple[float, float, float]:
    t = float(np.nanquantile(p1_ref, q))
    s = max(float(width * np.nanstd(p1_ref)), 1e-6)
    gate = 1.0 / (1.0 + np.exp(-(p1_ref - t) / s))
    centre = float(np.average(p2_ref, weights=np.clip(gate, 1e-6, None)))
    return t, s, centre


def _apply_gate(
    p1: np.ndarray, p2: np.ndarray, alpha: float, stats: tuple[float, float, float]
) -> np.ndarray:
    t, s, centre = stats
    gate = 1.0 / (1.0 + np.exp(-(p1 - t) / s))
    return p1 + alpha * gate * (p2 - centre)


def predict_fn(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    alpha: float = GATE_ALPHA,
    q: float = GATE_Q,
    width: float = GATE_WIDTH,
    scale: float = GLOBAL_SCALE,
    use_structure: bool = True,
    use_xgb: bool = False,
    cross_cell_w: float = 0.0,
    cells: tuple[str, ...] = CELL_TYPES,
) -> pd.DataFrame:
    """Fit per-cell two-stage structure specialists on `train`, predict `test` ratios."""
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

    seq_tr = train["sequence"].astype(str).str.upper().tolist()
    seq_te = test["sequence"].astype(str).str.upper().tolist()
    groups = train["cluster"].to_numpy() if "cluster" in train.columns else None

    x_hand_tr, x_hand_te = handcrafted(seq_tr), handcrafted(seq_te)
    x_kmer_tr, x_kmer_te = build_features(seq_tr, kmax=4), build_features(seq_te, kmax=4)
    k5_tr, k5_te = kmer_matrix(seq_tr, 5), kmer_matrix(seq_te, 5)

    if use_structure:
        xs_tr = load_structure_features(train)
        xs_te = load_structure_features(test)
        x_hs_tr = np.hstack([x_hand_tr, xs_tr]).astype(np.float32)
        x_hs_te = np.hstack([x_hand_te, xs_te]).astype(np.float32)
        x_ks_tr = np.hstack([x_kmer_tr, xs_tr]).astype(np.float32)
        x_ks_te = np.hstack([x_kmer_te, xs_te]).astype(np.float32)
    else:
        x_hs_tr, x_hs_te = x_kmer_tr, x_kmer_te
        x_ks_tr, x_ks_te = x_kmer_tr, x_kmer_te

    log2_pred: dict[str, np.ndarray] = {}
    tcell_s2_tr: np.ndarray | None = None
    tcell_s2_te: np.ndarray | None = None

    # Fit tcell before mtubes when cross-cell stacking is enabled (main task only).
    use_cc = cross_cell_w > 0.0 and "mtubes" in cells and "tcell" in cells
    order = (
        tuple([c for c in ("tcell", "mtubes", "hepa") if c in cells])
        if use_cc
        else cells
    )

    for cell in order:
        y = train[f"log2_{cell}"].to_numpy(dtype=float)
        ok = ~np.isnan(y)
        act = ok & (y > 0)
        mu_all = float(np.nanmean(y))
        mu2, sd2 = float(y[act].mean()), float(y[act].std())

        # Cluster-wise LOO kNN feature so training matches test similarity (ADR-0005).
        kn_tr, sim_tr = knn_loo(k5_tr, y, k=5, groups=groups)
        f_tr = np.nan_to_num(
            np.column_stack([kn_tr, sim_tr]).astype(np.float32), nan=mu_all
        )
        kn_te, sim_te = knn_transfer(k5_te, k5_tr, y, k=5)
        f_te = np.nan_to_num(
            np.column_stack([kn_te, sim_te]).astype(np.float32), nan=mu_all
        )

        # Stage 1 mix: 0.25 hs_lgbm + 0.25 hs_hgb + 0.50 ks_lgbm
        m1_hs_l = _lgbm_s1().fit(np.hstack([x_hs_tr, f_tr])[ok], y[ok])
        m1_hs_h = _hgb_s1().fit(np.hstack([x_hs_tr, f_tr])[ok], y[ok])
        m1_ks_l = _lgbm_s1().fit(np.hstack([x_ks_tr, f_tr])[ok], y[ok])

        p1_tr = (
            0.25 * m1_hs_l.predict(np.hstack([x_hs_tr, f_tr]))
            + 0.25 * m1_hs_h.predict(np.hstack([x_hs_tr, f_tr]))
            + 0.50 * m1_ks_l.predict(np.hstack([x_ks_tr, f_tr]))
        )
        p1_te = (
            0.25 * m1_hs_l.predict(np.hstack([x_hs_te, f_te]))
            + 0.25 * m1_hs_h.predict(np.hstack([x_hs_te, f_te]))
            + 0.50 * m1_ks_l.predict(np.hstack([x_ks_te, f_te]))
        )

        # Stage 2 per-cell specialists (trained on true actives only).
        specs: list[tuple[np.ndarray, np.ndarray]] = []
        if use_xgb:
            if cell == "mtubes":
                m_a = _lgbm_s2().fit(x_kmer_tr[act], y[act])
                m_b = _et_s2().fit(x_ks_tr[act], y[act])
                m_c = _xgb_s2(mae=False).fit(x_kmer_tr[act], y[act])
                kn2_tr, _ = knn_transfer(k5_tr, k5_tr[act], y[act], k=5)
                kn2_te, _ = knn_transfer(k5_te, k5_tr[act], y[act], k=5)
                specs.append((m_a.predict(x_kmer_tr), m_a.predict(x_kmer_te)))
                specs.append((m_b.predict(x_ks_tr), m_b.predict(x_ks_te)))
                specs.append((m_c.predict(x_kmer_tr), m_c.predict(x_kmer_te)))
                specs.append((
                    np.where(np.isnan(kn2_tr), mu2, kn2_tr),
                    np.where(np.isnan(kn2_te), mu2, kn2_te),
                ))
            elif cell == "tcell":
                m_a = _xgb_s2(mae=False).fit(x_hs_tr[act], y[act])
                m_b = _xgb_s2(mae=True).fit(x_hs_tr[act], y[act])
                m_c = _hgb_s2().fit(x_hs_tr[act], y[act])
                specs.append((m_a.predict(x_hs_tr), m_a.predict(x_hs_te)))
                specs.append((m_b.predict(x_hs_tr), m_b.predict(x_hs_te)))
                specs.append((m_c.predict(x_hs_tr), m_c.predict(x_hs_te)))
            else:
                m_a = _xgb_s2(mae=True).fit(x_ks_tr[act], y[act])
                m_b = _xgb_s2(mae=True).fit(x_kmer_tr[act], y[act])
                m_c = _hgb_s2().fit(x_ks_tr[act], y[act])
                m_d = _lgbm_s2().fit(x_ks_tr[act], y[act])
                specs.append((m_a.predict(x_ks_tr), m_a.predict(x_ks_te)))
                specs.append((m_b.predict(x_kmer_tr), m_b.predict(x_kmer_te)))
                specs.append((m_c.predict(x_ks_tr), m_c.predict(x_ks_te)))
                specs.append((m_d.predict(x_ks_tr), m_d.predict(x_ks_te)))
        elif cell == "mtubes":
            m_a = _lgbm_s2().fit(x_kmer_tr[act], y[act])
            m_b = _et_s2().fit(x_ks_tr[act], y[act])
            kn2_tr, _ = knn_transfer(k5_tr, k5_tr[act], y[act], k=5)
            kn2_te, _ = knn_transfer(k5_te, k5_tr[act], y[act], k=5)
            specs.append((m_a.predict(x_kmer_tr), m_a.predict(x_kmer_te)))
            specs.append((m_b.predict(x_ks_tr), m_b.predict(x_ks_te)))
            specs.append((
                np.where(np.isnan(kn2_tr), mu2, kn2_tr),
                np.where(np.isnan(kn2_te), mu2, kn2_te),
            ))
        elif cell == "tcell":
            m_a = _hgb_s2().fit(x_hs_tr[act], y[act])
            m_b = _lgbm_s2().fit(x_hs_tr[act], y[act])
            m_c = _hgb_s2().fit(x_ks_tr[act], y[act])
            specs.append((m_a.predict(x_hs_tr), m_a.predict(x_hs_te)))
            specs.append((m_b.predict(x_hs_tr), m_b.predict(x_hs_te)))
            specs.append((m_c.predict(x_ks_tr), m_c.predict(x_ks_te)))
        else:
            m_a = _hgb_s2().fit(x_ks_tr[act], y[act])
            m_b = _lgbm_s2().fit(x_ks_tr[act], y[act])
            m_c = _lgbm_s2().fit(x_kmer_tr[act], y[act])
            specs.append((m_a.predict(x_ks_tr), m_a.predict(x_ks_te)))
            specs.append((m_b.predict(x_ks_tr), m_b.predict(x_ks_te)))
            specs.append((m_c.predict(x_kmer_tr), m_c.predict(x_kmer_te)))

        # Freeze z-score stats on training predictions so inference is batch-independent.
        z_tr_parts, z_te_parts = [], []
        for tr_pred, te_pred in specs:
            mu_s, sd_s = float(np.nanmean(tr_pred)), float(np.nanstd(tr_pred))
            z_tr_parts.append(_z(tr_pred, mu_s, sd_s))
            z_te_parts.append(_z(te_pred, mu_s, sd_s))
        z2_tr = np.mean(z_tr_parts, axis=0)
        z2_te = np.mean(z_te_parts, axis=0)

        if use_cc and cell == "tcell":
            tcell_s2_tr, tcell_s2_te = z2_tr, z2_te

        if use_cc and cell == "mtubes":
            # Blend with tcell Stage 2 (mtubes <-> tcell r=0.744; main task only).
            assert tcell_s2_tr is not None and tcell_s2_te is not None
            z2_tr = (1.0 - cross_cell_w) * z2_tr + cross_cell_w * tcell_s2_tr
            z2_te = (1.0 - cross_cell_w) * z2_te + cross_cell_w * tcell_s2_te

        p2_tr = mu2 + z2_tr * sd2
        p2_te = mu2 + z2_te * sd2

        gate_stats = _fit_gate_stats(p1_tr, p2_tr, q=q, width=width)
        blended_tr = _apply_gate(p1_tr, p2_tr, alpha, gate_stats)
        blended_te = _apply_gate(p1_te, p2_te, alpha, gate_stats)

        # Global scale + per-cell shift using training mean (ADR-0004).
        ref_mean = float(np.nanmean(blended_tr))
        log2_pred[cell] = KAPPA[cell] + scale * (blended_te - ref_mean)

    out = {"guid": test["guid"].to_numpy()}
    for cell in cells:
        ratio = np.power(2.0, np.clip(np.asarray(log2_pred[cell], float), -10.0, 10.0))
        ratio = np.where(np.isfinite(ratio), ratio, 2.0 ** KAPPA[cell])
        out[f"rel_{cell}"] = np.clip(ratio, 1e-6, None)
    return pd.DataFrame(out)


#: Same raw-scale Stage 1 + frozen gate, adding XGBoost MSE/MAE Stage 2 specialists (EXP-007).
predict_fn_xgb = partial(predict_fn, use_xgb=True)

#: Main-task only: blends tcell Stage 2 (w=0.25) into mtubes Stage 2 (EXP-009).
#: Never used for the single-cell bonus `specialist_mtubes`.
predict_fn_cc = partial(predict_fn, cross_cell_w=0.25)
