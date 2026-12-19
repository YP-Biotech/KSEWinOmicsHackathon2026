"""The organizers' scoring function, implemented exactly as published.

Source of truth: `Submission/scoring_leaflet.pdf` and the task description.
Every number any team member reports MUST come from this module, so that
numbers from different people are comparable. Do not write a second
implementation; if you believe something here is wrong, open a decision
record (`docs/decisions/`) and fix it here.

The 75 automatic points:

    block 1  IRES prediction accuracy   21  (7 per cell type)
    block 2  Activity, rank             18  (6 per cell type)
    block 3  Activity, magnitude        15  (5 per cell type)
    block 4  Cell-type discrimination   21

Predictions are RATIOS relative to the PV IRES reference, and must be
finite and strictly positive -- every score is computed on their log2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

CELL_TYPES = ("mtubes", "tcell", "hepa")

PAIRS = (("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa"))

#: Assay floor: 15 % RSD over n=3 replicates, in log2 units.
R_LO = 0.1247

#: Per cell type: `R_hi` is the log2 RMSE of the constant predictor y = kappa,
#: and `kappa` is the mean log2 activity of the training actives. `kappa` is
#: reproducible from `Data/WinOmicsHack_YP_IRES_train.tsv`; `R_hi` is measured
#: on the organizers' benchmark set and cannot be recomputed locally.
R_HI = {"mtubes": 0.4911, "tcell": 0.6976, "hepa": 0.3858}
KAPPA = {"mtubes": 0.8518, "tcell": 1.0658, "hepa": 0.6422}

POINTS = {"accuracy": 7.0, "rank": 6.0, "magnitude": 5.0, "discrimination": 21.0}


class SubmissionError(ValueError):
    """A submission violates the required format."""


@dataclass(frozen=True)
class Score:
    """A scored submission, broken down the way the organizers break it down."""

    per_celltype: pd.DataFrame
    discrimination: float
    per_pair: dict[tuple[str, str], float]
    total: float

    def __str__(self) -> str:
        block = self.per_celltype
        lines = [
            f"total {self.total:6.2f} / 75",
            f"  accuracy      {block['accuracy_pts'].sum():6.2f} / 21",
            f"  rank          {block['rank_pts'].sum():6.2f} / 18",
            f"  magnitude     {block['magnitude_pts'].sum():6.2f} / 15",
            f"  discrimination{self.discrimination:6.2f} / 21",
            "",
            block.to_string(float_format=lambda v: f"{v:.4f}"),
        ]
        return "\n".join(lines)

    def as_row(self) -> dict[str, float]:
        """Flatten to one row, for `docs/results/leaderboard.csv`."""
        row: dict[str, float] = {"total": self.total}
        for cell in self.per_celltype.index:
            for col in ("auprc", "rho", "rmse"):
                row[f"{col}_{cell}"] = float(self.per_celltype.loc[cell, col])
        row["discrimination"] = self.discrimination
        return row


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho, or NaN when it is undefined.

    A predictor with no spread (every sequence the same value) has an
    undefined correlation. That is worth 0 points, not a crash or a warning.
    """
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def _clip01(value: float) -> float:
    """clip(x, 0, 1), with a NaN (undefined metric) scoring zero."""
    if not np.isfinite(value):
        return 0.0
    return float(min(max(value, 0.0), 1.0))


def check_predictions(pred: pd.DataFrame, *, require_all_celltypes: bool = True) -> None:
    """Raise `SubmissionError` unless `pred` is a valid submission frame.

    The organizers reject non-finite and non-positive ratios outright, so this
    runs before scoring and inside `scripts/predict.py` before writing a file.
    """
    if "guid" not in pred.columns:
        raise SubmissionError("missing required column 'guid'")
    if pred["guid"].duplicated().any():
        dupes = pred.loc[pred["guid"].duplicated(), "guid"].unique()[:5]
        raise SubmissionError(f"duplicate guids, e.g. {list(dupes)}")

    columns = [f"rel_{c}" for c in CELL_TYPES] if require_all_celltypes else [
        f"rel_{c}" for c in CELL_TYPES if f"rel_{c}" in pred.columns
    ]
    for column in columns:
        if column not in pred.columns:
            raise SubmissionError(f"missing required column '{column}'")
        values = pd.to_numeric(pred[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            n = int((~np.isfinite(values)).sum())
            raise SubmissionError(
                f"{column}: {n} non-finite value(s); ratios must be finite"
            )
        if (values <= 0).any():
            n = int((values <= 0).sum())
            raise SubmissionError(
                f"{column}: {n} value(s) <= 0; ratios must be strictly positive "
                "(scores are computed on their log2)"
            )


def _aligned(truth: pd.DataFrame, pred: pd.DataFrame, cell: str) -> tuple[np.ndarray, np.ndarray]:
    """True and predicted log2 activity for one cell type, NaNs dropped.

    Sequences the assay did not measure in this cell type are excluded, which
    is why `hepa` is scored on fewer sequences than the other two.
    """
    joined = truth[["guid", f"log2_{cell}"]].merge(
        pred[["guid", f"rel_{cell}"]], on="guid", how="inner"
    )
    joined = joined.dropna(subset=[f"log2_{cell}", f"rel_{cell}"])
    y_true = joined[f"log2_{cell}"].to_numpy(dtype=float)
    y_pred = np.log2(joined[f"rel_{cell}"].to_numpy(dtype=float))
    return y_true, y_pred


def score(truth: pd.DataFrame, pred: pd.DataFrame) -> Score:
    """Score a submission against labelled truth.

    `truth` needs `guid` and `log2_<cell>` columns (the training TSV has them);
    `pred` needs `guid` and `rel_<cell>` columns (the submission format).
    Both are matched on `guid`, so row order does not matter.
    """
    check_predictions(pred)

    rows = []
    ranked: dict[str, np.ndarray] = {}
    for cell in CELL_TYPES:
        y_true, y_pred = _aligned(truth, pred, cell)
        ranked[cell] = y_pred

        is_active = y_true > 0
        pi = float(is_active.mean()) if len(y_true) else np.nan

        # Block 1 -- the submitted activity is the ranking score for the PRC.
        if 0 < is_active.sum() < len(y_true):
            auprc = float(average_precision_score(is_active, y_pred))
            accuracy = POINTS["accuracy"] * _clip01((auprc - pi) / (1 - pi))
        else:
            auprc, accuracy = np.nan, 0.0

        # Blocks 2 and 3 -- among TRUE actives only.
        true_actives = y_true[is_active]
        pred_actives = y_pred[is_active]
        if len(true_actives) > 2:
            rho = _spearman(true_actives, pred_actives)
            rank = POINTS["rank"] * _clip01(rho)
            rmse = float(np.sqrt(np.mean((pred_actives - true_actives) ** 2)))
            span = R_HI[cell] - R_LO
            magnitude = POINTS["magnitude"] * _clip01((R_HI[cell] - rmse) / span)
        else:
            rho, rank, rmse, magnitude = np.nan, 0.0, np.nan, 0.0

        rows.append(
            {
                "cell": cell,
                "n": len(y_true),
                "n_active": int(is_active.sum()),
                "pi": pi,
                "auprc": auprc,
                "accuracy_pts": accuracy,
                "rho": rho,
                "rank_pts": rank,
                "rmse": rmse,
                "magnitude_pts": magnitude,
            }
        )

    per_celltype = pd.DataFrame(rows).set_index("cell")

    # Block 4 -- Spearman of the predicted vs measured difference between cell
    # types. This rewards getting cell-type SPECIFICITY right, not overall
    # activity: a model that ignores cell type scores zero here, whatever it
    # does on blocks 1-3.
    per_pair: dict[tuple[str, str], float] = {}
    for a, b in PAIRS:
        joined = truth[["guid", f"log2_{a}", f"log2_{b}"]].merge(
            pred[["guid", f"rel_{a}", f"rel_{b}"]], on="guid", how="inner"
        ).dropna()
        delta_true = (joined[f"log2_{a}"] - joined[f"log2_{b}"]).to_numpy(dtype=float)
        delta_pred = (
            np.log2(joined[f"rel_{a}"]) - np.log2(joined[f"rel_{b}"])
        ).to_numpy(dtype=float)
        per_pair[(a, b)] = _spearman(delta_true, delta_pred)

    finite = [v for v in per_pair.values() if np.isfinite(v)]
    mean_rho_delta = float(np.mean(finite)) if finite else np.nan
    discrimination = POINTS["discrimination"] * _clip01(mean_rho_delta)

    total = float(
        per_celltype[["accuracy_pts", "rank_pts", "magnitude_pts"]].to_numpy().sum()
        + discrimination
    )
    return Score(
        per_celltype=per_celltype,
        discrimination=discrimination,
        per_pair=per_pair,
        total=total,
    )


def constant_baseline(guids: pd.Series) -> pd.DataFrame:
    """The kappa predictor: every sequence gets the mean activity of actives.

    This is the floor the magnitude block is calibrated against. It scores 0 on
    blocks 1, 2 and 4 (no ranking information at all) and, by construction,
    close to 0 on block 3. Beat it before believing any model.
    """
    return pd.DataFrame(
        {"guid": guids.to_numpy()}
        | {f"rel_{c}": 2.0 ** KAPPA[c] for c in CELL_TYPES}
    )
