"""Cross-validation protocol. Settled in ADR-0001; change it only there.

The training set holds 1,686 sequences in 1,522 sequence-identity clusters.
A random split therefore puts near-duplicate sequences on both sides of the
fold boundary, and every model looks better than it is. All splits in this
repository group by `cluster`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .scoring import CELL_TYPES, Score, score

SEED = 20260101
N_SPLITS = 5


def grouped_folds(
    data: pd.DataFrame, *, n_splits: int = N_SPLITS, seed: int = SEED
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield `(train_idx, test_idx)` positional indices, grouped by cluster.

    Shuffled with a fixed seed so every team member gets identical folds.
    """
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    groups = data["cluster"].to_numpy()
    yield from splitter.split(data, groups=groups)


PredictFn = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]
"""Fit on the training fold, predict the held-out fold.

Takes `(train, test)` slices of the training TSV and returns a submission
frame: `guid` plus `rel_mtubes`, `rel_tcell`, `rel_hepa`. It must not look at
any label column of `test`.
"""


def cross_validate(
    data: pd.DataFrame,
    predict_fn: PredictFn,
    *,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
    verbose: bool = True,
) -> tuple[Score, list[Score]]:
    """Score `predict_fn` out-of-fold, the way the organizers would score it.

    Returns the score on the pooled out-of-fold predictions (report this one)
    and the per-fold scores (read these for variance -- a single fold's total
    moves by several points on a set this small).
    """
    label_columns = [f"log2_{c}" for c in CELL_TYPES]
    oof: list[pd.DataFrame] = []
    fold_scores: list[Score] = []

    for fold, (train_idx, test_idx) in enumerate(
        grouped_folds(data, n_splits=n_splits, seed=seed), start=1
    ):
        train = data.iloc[train_idx].reset_index(drop=True)
        test = data.iloc[test_idx].reset_index(drop=True)

        blinded = test.drop(columns=label_columns + [f"rel_{c}" for c in CELL_TYPES]
                            + [f"active_{c}" for c in CELL_TYPES], errors="ignore")
        predictions = predict_fn(train, blinded)

        fold_score = score(test, predictions)
        fold_scores.append(fold_score)
        oof.append(predictions)
        if verbose:
            print(f"fold {fold}/{n_splits}: {fold_score.total:6.2f} / 75")

    pooled = score(data, pd.concat(oof, ignore_index=True))
    if verbose:
        totals = [s.total for s in fold_scores]
        print(f"\nout-of-fold {pooled.total:.2f} / 75 "
              f"(per-fold mean {np.mean(totals):.2f}, sd {np.std(totals):.2f})")
        print(pooled)
    return pooled, fold_scores
