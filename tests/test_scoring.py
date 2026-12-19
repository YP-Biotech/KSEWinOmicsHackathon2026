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
