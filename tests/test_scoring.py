"""Guards on the scoring module. Run: pytest

`ires.scoring` decides every comparison this team makes, so it gets tests.
If you change it, these must still pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ires.data import load_train
from ires.scoring import (
    CELL_TYPES,
    KAPPA,
    SubmissionError,
    check_predictions,
    constant_baseline,
    score,
)


@pytest.fixture(scope="module")
def train() -> pd.DataFrame:
    return load_train()


def test_kappa_matches_the_leaflet(train: pd.DataFrame) -> None:
    """kappa_c is the mean log2 of the training actives. Confirms our reading."""
    for cell in CELL_TYPES:
        y = train[f"log2_{cell}"].dropna()
        assert np.isclose(y[y > 0].mean(), KAPPA[cell], atol=1e-4)


def test_perfect_prediction_scores_full_marks(train: pd.DataFrame) -> None:
    """Submitting the truth must score 75/75 -- otherwise the metric is wrong."""
    perfect = pd.DataFrame({"guid": train["guid"]})
    for cell in CELL_TYPES:
        # Fill unmeasured entries with anything positive; they are dropped anyway.
        perfect[f"rel_{cell}"] = train[f"rel_{cell}"].fillna(1.0)
    result = score(train, perfect)
    assert result.total == pytest.approx(75.0, abs=1e-6)


def test_constant_baseline_scores_zero(train: pd.DataFrame) -> None:
    """No ranking information anywhere: AUPRC == pi, no spread, RMSE above R_hi."""
    result = score(train, constant_baseline(train["guid"]))
    assert result.total == pytest.approx(0.0, abs=1e-9)
    assert result.discrimination == 0.0


def test_celltype_blind_prediction_loses_block_four(train: pd.DataFrame) -> None:
    """One number copied across cell types scores 0 of 21 on discrimination.

    This is the trap worth protecting against: such a model can still do well
    on blocks 1-3 and look fine on the total.
    """
    one_number = train["log2_mtubes"].fillna(0.0)
    blind = pd.DataFrame({"guid": train["guid"]})
    for cell in CELL_TYPES:
        blind[f"rel_{cell}"] = 2.0 ** one_number
    result = score(train, blind)
    assert result.discrimination == 0.0
    assert result.per_celltype.loc["mtubes", "accuracy_pts"] > 0


def test_unmeasured_sequences_are_excluded(train: pd.DataFrame) -> None:
    """hepa has 88 fewer measurements, so it is scored on 1,598 not 1,686."""
    result = score(train, constant_baseline(train["guid"]))
    assert result.per_celltype.loc["hepa", "n"] == int(train["log2_hepa"].notna().sum())
    assert result.per_celltype.loc["mtubes", "n"] == len(train)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_invalid_ratios_are_rejected(bad: float) -> None:
    frame = pd.DataFrame({"guid": ["a", "b"]} | {f"rel_{c}": [1.0, 1.0] for c in CELL_TYPES})
    frame.loc[0, "rel_tcell"] = bad
    with pytest.raises(SubmissionError):
        check_predictions(frame)


def test_duplicate_guids_are_rejected() -> None:
    frame = pd.DataFrame({"guid": ["a", "a"]} | {f"rel_{c}": [1.0, 1.0] for c in CELL_TYPES})
    with pytest.raises(SubmissionError):
        check_predictions(frame)


def test_row_order_does_not_matter(train: pd.DataFrame) -> None:
    """Scoring joins on guid, so a shuffled submission scores identically."""
    perfect = pd.DataFrame({"guid": train["guid"]})
    for cell in CELL_TYPES:
        perfect[f"rel_{cell}"] = train[f"rel_{cell}"].fillna(1.0)
    shuffled = perfect.sample(frac=1.0, random_state=0).reset_index(drop=True)
    assert score(train, shuffled).total == pytest.approx(score(train, perfect).total)


def test_score_arrays_matches_the_guid_path(train: pd.DataFrame) -> None:
    """The two entry points must agree -- `score` just joins and delegates."""
    from ires.scoring import score_arrays

    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"guid": train["guid"]})
    y, yhat = {}, {}
    for cell in CELL_TYPES:
        noisy = train[f"log2_{cell}"].to_numpy(float) + rng.normal(0, 1, len(train))
        noisy = np.nan_to_num(noisy, nan=0.0)
        frame[f"rel_{cell}"] = 2.0**noisy
        y[cell] = train[f"log2_{cell}"].to_numpy(float)
        yhat[cell] = noisy
    assert score(train, frame).total == pytest.approx(score_arrays(y, yhat).total)


def test_block_four_survives_a_cell_type_with_missing_rows(train: pd.DataFrame) -> None:
    """hepa has 88 unmeasured rows; the arrays must stay row-aligned anyway.

    Dropping NaN per cell type before taking differences would silently
    misalign the pairs and quietly corrupt block 4.
    """
    perfect = pd.DataFrame({"guid": train["guid"]})
    for cell in CELL_TYPES:
        perfect[f"rel_{cell}"] = train[f"rel_{cell}"].fillna(1.0)
    result = score(train, perfect)
    assert result.discrimination == pytest.approx(21.0)
    for pair, rho in result.per_pair.items():
        assert rho == pytest.approx(1.0), pair


def test_fold_r_hi_is_reachable_where_published_is_not(train: pd.DataFrame) -> None:
    """r_hi='fold' must move where the published constant is pinned at zero.

    Block 3 is 0 for every model under the published R_hi on training data, so
    it cannot guide tuning; the recomputed one can. Diagnostic only.
    """
    # The constant predictor scores 0 under both, by construction: the fold
    # ceiling is defined as exactly that predictor's RMSE.
    kappa_pred = constant_baseline(train["guid"])
    assert score(train, kappa_pred).s3 == 0.0
    assert score(train, kappa_pred, r_hi="fold").s3 == 0.0

    # A predictor that beats the constant one still scores 0 on the published
    # constants, but registers on the fold ceiling. That gap is the whole
    # reason the diagnostic exists.
    rng = np.random.default_rng(1)
    better = pd.DataFrame({"guid": train["guid"]})
    for cell in CELL_TYPES:
        truth = np.nan_to_num(train[f"log2_{cell}"].to_numpy(float), nan=0.0)
        shrunk = KAPPA[cell] + 0.25 * (truth - truth.mean())
        better[f"rel_{cell}"] = 2.0 ** (shrunk + rng.normal(0, 0.05, len(train)))
    assert score(train, better, r_hi="fold").s3 > score(train, better).s3
