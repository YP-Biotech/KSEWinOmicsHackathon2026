"""Two-stage IRES model. Written by Andris; see ADR-0003 and EXP-002.

stage 1  regressor on ALL rows (+ leave-one-out kNN feature)  -> detection (S1)
stage 2  GBM on ACTIVE rows + kNN among actives               -> magnitude (S2, S3)
blend    final = s1 + alpha_c * gate(s1) * (s2 - centre)

Stage 2's two components are returned separately so the mix weight, alpha, the
gate quantile and the gate width can all be tuned per cell type against the real
75-point composite without refitting anything.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from ..features.kmers import knn_transfer, l2norm

CELLS = ("mtubes", "tcell", "hepa")


def _gbm(stage):
    if stage == 1:
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, random_state=0)
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=7,
        min_samples_leaf=10, l2_regularization=2.0, random_state=0)


def _z(v):
    v = np.asarray(v, float)
    return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)


def knn_loo(K, y, k=5, power=8.0, groups=None):
    """kNN among the same set, excluding self. Builds the training-fold feature.

    `groups` (the `cluster` column) excludes cluster-mates as well as self.
    Without it the training feature is stronger than the one test rows get:
    a near-duplicate inside the training fold can be its own neighbour, while
    a test row never sees its cluster-mates, because the folds are grouped.
    That asymmetry costs accuracy rather than leaking -- the model over-trusts
    a feature that is weaker at test time. Measured in EXP-003.
    """
    S = l2norm(K) @ l2norm(K).T
    np.fill_diagonal(S, -np.inf)
    if groups is not None:
        g = np.asarray(groups)
        S[g[:, None] == g[None, :]] = -np.inf
    order = np.argsort(-S, axis=1)[:, :k]
    out = np.full(len(K), np.nan)
    for i in range(len(K)):
        nb = order[i]; w = np.clip(S[i, nb], 0, None) ** power
        yv = y[nb]; ok = ~np.isnan(yv)
        if ok.sum() and w[ok].sum() > 0:
            out[i] = float(np.sum(w[ok] * yv[ok]) / np.sum(w[ok]))
    return out, S[np.arange(len(K)), order[:, 0]]


class TwoStageCell:
    def __init__(self, k=5):
        self.k = k

    def _aug(self, X, knn, sim):
        f = np.column_stack([knn, sim]).astype(np.float32)
        f = np.nan_to_num(f, nan=float(self.mu_all))
        return np.hstack([X, f])

    def fit(self, X, K, y, groups=None):
        ok = ~np.isnan(y)
        self.mu_all = float(np.nanmean(y))
        kn_tr, sim_tr = knn_loo(K, y, self.k, groups=groups)  # leak-free train feature
        self.m1 = _gbm(1).fit(self._aug(X, kn_tr, sim_tr)[ok], y[ok])
        self.K_all, self.y_all = K, y
        act = ok & (y > 0)
        self.has2 = act.sum() >= 30
        if self.has2:
            self.m2 = _gbm(2).fit(X[act], y[act])
            self.K_act, self.y_act = K[act], y[act]
            self.mu2, self.sd2 = float(y[act].mean()), float(y[act].std())
        return self

    def predict(self, X, K):
        """Returns p1, z_gbm2, z_knn2 (the last two are z-scored stage-2 components)."""
        kn, sim = knn_transfer(K, self.K_all, self.y_all, k=self.k)
        p1 = self.m1.predict(self._aug(X, kn, sim))
        if not self.has2:
            z = np.zeros(len(X))
            return p1, z, z
        zg = _z(self.m2.predict(X))
        kn2, _ = knn_transfer(K, self.K_act, self.y_act, k=self.k)
        kn2 = np.where(np.isnan(kn2), self.mu2, kn2)
        return p1, zg, _z(kn2)

    def stage2(self, zg, zk, knn_weight):
        if not self.has2:
            return np.zeros_like(zg)
        return self.mu2 + ((1 - knn_weight) * zg + knn_weight * zk) * self.sd2


def blend(p1, p2, alpha, q, width):
    if alpha == 0:
        return p1.copy()
    t = np.quantile(p1, q)
    s = max(width * np.std(p1), 1e-6)
    gate = 1.0 / (1.0 + np.exp(-(p1 - t) / s))
    centre = np.average(p2, weights=np.clip(gate, 1e-6, None))
    return p1 + alpha * gate * (p2 - centre)


def calibrate(pred, kappa, scale):
    """Global scale + per-cell shift. Leaves S1, S2 and S4 unchanged."""
    return {c: kappa[c] + scale * (v - np.nanmean(v)) for c, v in pred.items()}


def calibrate_to_benchmark(pred, rho, kappa, r_hi, active_q):
    """Shrinkage-optimal calibration using the PUBLISHED constants.

    For a predictor with within-active rank quality rho, the RMSE-optimal
    prediction is kappa + rho * sd_target * z(p). The published R_hi bounds the
    benchmark actives' sd (R_hi^2 = Var_bench + (mu_bench - kappa)^2), so using
    sd_target = R_hi targets the benchmark's dispersion rather than training's,
    which is 1.10-1.35x wider. active_q[c] = fraction of rows treated as active
    when estimating the predicted spread (use pi_c).
    """
    out, scales = {}, {}
    for c, p in pred.items():
        thr = np.nanquantile(p, 1 - active_q[c])
        sel = p >= thr
        sd_p = float(np.nanstd(p[sel])) or 1.0
        s = float(rho[c]) * r_hi[c] / sd_p
        scales[c] = s
        out[c] = kappa[c] + s * (p - np.nanmean(p[sel]))
    return out, scales


# ---------------------------------------------------------------------------
# Adapter to the repository's PredictFn protocol, so the same model runs under
# `scripts/run_cv.py` and `scripts/predict.py` with nothing rewritten.
# ---------------------------------------------------------------------------

import json
from functools import partial
from pathlib import Path

import pandas as pd

from ..features.kmers import build_features, kmer_matrix
from ..scoring import KAPPA

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "blend_config.json"


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    """Blend parameters tuned per cell type by coordinate ascent (EXP-002).

    These were tuned on out-of-fold predictions over the whole training set, so
    scoring this model with `run_cv.py` is optimistic by about +0.4 points --
    the parameters have seen every fold. EXP-002 measures that bias by nested
    selection; treat 34.4, not 34.8, as the honest number.
    """
    with open(path) as handle:
        return json.load(handle)


def predict_fn(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    exclude_cluster_mates: bool = False,
) -> pd.DataFrame:
    """Fit the two-stage model on `train` and predict `test`.

    Fits from scratch rather than loading a pickle: a checkpoint would have to
    be committed, and the whole fit is about 20 s.

    `exclude_cluster_mates` hides a row's own cluster when building the
    training kNN feature, so it matches what a test row sees. See EXP-003.
    """
    config = load_config()
    seq_train = train["sequence"].astype(str).str.upper().tolist()
    seq_test = test["sequence"].astype(str).str.upper().tolist()

    x_train, k_train = build_features(seq_train, kmax=4), kmer_matrix(seq_train, 5)
    x_test, k_test = build_features(seq_test, kmax=4), kmer_matrix(seq_test, 5)

    log2_pred = {}
    for cell in CELLS:
        params = config["params"][cell]
        model = TwoStageCell().fit(
            x_train,
            k_train,
            train[f"log2_{cell}"].to_numpy(float),
            groups=train["cluster"].to_numpy() if exclude_cluster_mates else None,
        )
        p1, zg, zk = model.predict(x_test, k_test)
        p2 = model.stage2(zg, zk, params["kw"])
        log2_pred[cell] = blend(p1, p2, params["alpha"], params["q"], params["width"])

    # Global scale only. A per-cell scale breaks the monotonicity of the
    # predicted differences and costs more on block 4 than it gains on block 3
    # -- measured twice, see ADR-0004.
    calibrated = calibrate(log2_pred, KAPPA, config["scale"])

    out = {"guid": test["guid"].to_numpy()}
    for cell in CELLS:
        ratio = np.power(2.0, np.asarray(calibrated[cell], float))
        ratio = np.where(np.isfinite(ratio), ratio, 2.0 ** KAPPA[cell])
        out[f"rel_{cell}"] = np.clip(ratio, 1e-6, None)
    return pd.DataFrame(out)


#: Same model, but the training kNN feature hides each row's cluster-mates.
predict_fn_clustered = partial(predict_fn, exclude_cluster_mates=True)
