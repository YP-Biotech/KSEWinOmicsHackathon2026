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

    @property
    def s1(self) -> float:
        """Block 1, accuracy, out of 21."""
        return float(self.per_celltype["accuracy_pts"].sum())

    @property
    def s2(self) -> float:
        """Block 2, rank among true actives, out of 18."""
        return float(self.per_celltype["rank_pts"].sum())

    @property
    def s3(self) -> float:
        """Block 3, magnitude among true actives, out of 15."""
        return float(self.per_celltype["magnitude_pts"].sum())

    @property
    def s4(self) -> float:
        """Block 4, cell-type discrimination, out of 21."""
        return self.discrimination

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


#: Points per retained block in the bonus task. The brief says the metrics are
#: "the same as for the main task except for Cell-type discrimination (up to 3
#: extra points each)" and caps the bonus at 9. Three retained blocks at 3
#: points each is the only reading that reaches exactly 9, so that is what we
#: assume. The alternative reading -- 3 points per cell type -- cannot be right
#: for a task that names a *single* organizer-specified cell type. Either way
#: the blocks are a positive multiple of the main ones, so model RANKING is
#: identical under both; only the headline number would change.
BONUS_POINTS = 3.0


@dataclass(frozen=True)
class BonusScore:
    """One cell type, blocks 1-3 only, 3 points each. No discrimination block."""

    cell: str
    detail: pd.Series
    accuracy: float
    rank: float
    magnitude: float

    @property
    def total(self) -> float:
        return self.accuracy + self.rank + self.magnitude

    def __str__(self) -> str:
        return (
            f"{self.cell} bonus {self.total:5.2f} / {3 * BONUS_POINTS:.0f}  "
            f"(accuracy {self.accuracy:4.2f}, rank {self.rank:4.2f}, "
            f"magnitude {self.magnitude:4.2f})"
        )


def bonus_score(
    y_cell: np.ndarray,
    yhat_cell: np.ndarray,
    cell: str,
    *,
    r_hi: str | None = None,
) -> BonusScore:
    """Score a single-cell-type specialist.

    Delegates to `score_arrays` rather than recomputing anything -- the other
    two cell types are passed as all-NaN, which zeroes their blocks and the
    discrimination block, and we read back only the row for `cell`. That keeps
    one implementation of every metric, as the contract requires.
    """
    if cell not in CELL_TYPES:
        raise ValueError(f"unknown cell type {cell!r}; expected one of {CELL_TYPES}")

    y_cell = np.asarray(y_cell, dtype=float)
    yhat_cell = np.asarray(yhat_cell, dtype=float)
    if y_cell.shape != yhat_cell.shape:
        raise ValueError(f"shape mismatch: truth {y_cell.shape}, prediction {yhat_cell.shape}")

    blank = np.full(y_cell.shape, np.nan)
    y = {c: (y_cell if c == cell else blank) for c in CELL_TYPES}
    yhat = {c: (yhat_cell if c == cell else blank) for c in CELL_TYPES}

    row = score_arrays(y, yhat, r_hi=r_hi).per_celltype.loc[cell]
    return BonusScore(
        cell=cell,
        detail=row,
        accuracy=float(row["accuracy_pts"]) * BONUS_POINTS / POINTS["accuracy"],
        rank=float(row["rank_pts"]) * BONUS_POINTS / POINTS["rank"],
        magnitude=float(row["magnitude_pts"]) * BONUS_POINTS / POINTS["magnitude"],
    )


def validate_submission(benchmark: pd.DataFrame, submission: pd.DataFrame) -> None:
    """Raise unless `submission` is a valid answer to `benchmark`.

    `check_predictions` says the numbers are legal; this says they answer the
    question asked. Row count, guid set and guid order must all match the
    input, because the organizers join on position or on guid and we do not
    know which. Run it on every file before it leaves the repository.
    """
    check_predictions(submission)

    expected = list(benchmark["guid"].astype(str))
    got = list(submission["guid"].astype(str))
    if len(got) != len(expected):
        raise SubmissionError(
            f"row count changed: benchmark has {len(expected)}, submission has {len(got)}"
        )
    if set(got) != set(expected):
        lost = sorted(set(expected) - set(got))[:5]
        extra = sorted(set(got) - set(expected))[:5]
        raise SubmissionError(f"guid set differs; missing {lost}, unexpected {extra}")
    if got != expected:
        first = next(i for i, (a, b) in enumerate(zip(got, expected)) if a != b)
        raise SubmissionError(
            f"guid order differs from the benchmark, first at row {first}. "
            "Keep the input order -- do not sort or regroup."
        )

    required = ["guid", "sequence", *(f"rel_{c}" for c in CELL_TYPES)]
    if list(submission.columns) != required:
        raise SubmissionError(
            f"columns must be exactly {required}, got {list(submission.columns)}"
        )


def _align(
    truth: pd.DataFrame, pred: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Join truth to predictions on `guid`, once, for all three cell types.

    NaN is kept rather than dropped: the arrays have to stay row-aligned
    across cell types, because block 4 takes differences between them. The
    per-cell-type drop happens inside `score_arrays`, which is why `hepa` ends
    up scored on fewer sequences than the other two.
    """
    columns = [f"log2_{c}" for c in CELL_TYPES]
    joined = truth[["guid", *columns]].merge(
        pred[["guid", *(f"rel_{c}" for c in CELL_TYPES)]], on="guid", how="inner"
    )
    y = {c: joined[f"log2_{c}"].to_numpy(dtype=float) for c in CELL_TYPES}
    yhat = {c: np.log2(joined[f"rel_{c}"].to_numpy(dtype=float)) for c in CELL_TYPES}
    return y, yhat


def score(truth: pd.DataFrame, pred: pd.DataFrame, *, r_hi: str | None = None) -> Score:
    """Score a submission against labelled truth.

    `truth` needs `guid` and `log2_<cell>` columns (the training TSV has them);
    `pred` needs `guid` and `rel_<cell>` columns (the submission format).
    Both are matched on `guid`, so row order does not matter.

    See `score_arrays` for `r_hi`.
    """
    check_predictions(pred)
    y, yhat = _align(truth, pred)
    return score_arrays(y, yhat, r_hi=r_hi)


def score_arrays(
    y: dict[str, np.ndarray],
    yhat: dict[str, np.ndarray],
    *,
    r_hi: str | None = None,
) -> Score:
    """Score from positionally aligned log2 arrays, one per cell type.

    This is the core; `score` is the guid-joining wrapper around it. Use this
    one inside a training loop, where you already hold arrays and a join would
    just cost time. `np.nan` marks a sequence the assay did not measure.

    `r_hi=None` uses the published constants, which is what the organizers
    will do. `r_hi="fold"` recomputes each `R_hi_c` as the constant predictor's
    RMSE on the rows being scored. Block 3 is 0 for every model under the
    published constants on training data -- the benchmark actives are tighter
    than ours -- so the published number cannot guide tuning at all. The
    recomputed one moves, which makes it usable as a tie-breaker. It is a
    diagnostic: never report it as the score.
    """
    if r_hi not in (None, "fold"):
        raise ValueError(f"r_hi must be None or 'fold', got {r_hi!r}")

    rows = []
    for cell in CELL_TYPES:
        y_true = np.asarray(y[cell], dtype=float)
        y_pred = np.asarray(yhat[cell], dtype=float)
        keep = ~np.isnan(y_true) & ~np.isnan(y_pred)
        y_true, y_pred = y_true[keep], y_pred[keep]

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
            ceiling = (
                R_HI[cell]
                if r_hi is None
                else float(np.sqrt(np.mean((true_actives - KAPPA[cell]) ** 2)))
            )
            magnitude = POINTS["magnitude"] * _clip01((ceiling - rmse) / (ceiling - R_LO))
        else:
            rho, rank, rmse, magnitude = np.nan, 0.0, np.nan, 0.0
            ceiling = R_HI[cell]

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
                "r_hi": ceiling,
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
        delta_true = np.asarray(y[a], dtype=float) - np.asarray(y[b], dtype=float)
        delta_pred = np.asarray(yhat[a], dtype=float) - np.asarray(yhat[b], dtype=float)
        keep = ~np.isnan(delta_true) & ~np.isnan(delta_pred)
        per_pair[(a, b)] = _spearman(delta_true[keep], delta_pred[keep])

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
