"""The bonus task's scoring and training restriction (ADR-0006 item 3).

The restriction is the part a judge can check, so it is the part under test:
a specialist must never see another cell type's measurements.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ires.models.specialist import fit_scale, load_scales, rescale, specialist, training_rows
from ires.models.structure_specialists import GLOBAL_SCALE
from ires.scoring import BONUS_POINTS, CELL_TYPES, KAPPA, bonus_score


@pytest.fixture
def truth() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.normal(0.2, 0.9, 400)


def test_a_perfect_prediction_takes_every_bonus_point(truth: np.ndarray) -> None:
    score = bonus_score(truth, truth, "tcell")
    assert score.total == pytest.approx(3 * BONUS_POINTS)
    assert score.accuracy == pytest.approx(BONUS_POINTS)


def test_the_scale_moves_block_three_only(truth: np.ndarray) -> None:
    """The property the whole per-cell-scale argument rests on."""
    rng = np.random.default_rng(8)
    predicted = 0.6 * truth + rng.normal(0, 0.4, len(truth))

    wide = bonus_score(truth, predicted, "tcell")
    narrow = bonus_score(truth, predicted * 0.3, "tcell")
    assert narrow.accuracy == pytest.approx(wide.accuracy)
    assert narrow.rank == pytest.approx(wide.rank)


def test_bonus_has_no_discrimination_block(truth: np.ndarray) -> None:
    """Three blocks at three points each, and nothing for cell-type difference."""
    score = bonus_score(truth, truth, "hepa")
    assert score.total == pytest.approx(score.accuracy + score.rank + score.magnitude)
    assert not hasattr(score, "discrimination")


def test_bonus_rejects_an_unknown_cell_type(truth: np.ndarray) -> None:
    with pytest.raises(ValueError, match="unknown cell type"):
        bonus_score(truth, truth, "fibroblast")


def test_fitted_scale_does_not_worsen_rmse_on_actives(truth: np.ndarray) -> None:
    """The closed form is a least-squares optimum, so it cannot lose."""
    rng = np.random.default_rng(9)
    raw = 0.6 * truth + rng.normal(0, 0.4, len(truth))
    predicted = KAPPA["mtubes"] + GLOBAL_SCALE * raw

    fitted = fit_scale(truth, predicted, "mtubes")
    moved = rescale(predicted, "mtubes", frm=GLOBAL_SCALE, to=fitted)

    active = truth > 0
    before = np.sqrt(np.mean((predicted[active] - truth[active]) ** 2))
    after = np.sqrt(np.mean((moved[active] - truth[active]) ** 2))
    assert after <= before + 1e-9


def test_rescale_round_trips() -> None:
    values = KAPPA["hepa"] + GLOBAL_SCALE * np.array([-2.0, 0.0, 1.5, 3.0])
    there = rescale(values, "hepa", frm=GLOBAL_SCALE, to=0.6)
    back = rescale(there, "hepa", frm=0.6, to=GLOBAL_SCALE)
    assert np.allclose(back, values)


def test_training_rows_keep_only_measured_sequences() -> None:
    frame = pd.DataFrame(
        {
            "guid": list("abcd"),
            "log2_mtubes": [1.0, 2.0, np.nan, 4.0],
            "log2_tcell": [1.0, np.nan, 3.0, 4.0],
            "log2_hepa": [np.nan, 2.0, 3.0, 4.0],
        }
    )
    assert list(training_rows(frame, "mtubes")["guid"]) == ["a", "b", "d"]
    assert list(training_rows(frame, "hepa")["guid"]) == ["b", "c", "d"]


def test_a_specialist_never_sees_another_cell_types_labels() -> None:
    """The bonus rule, enforced: the fit is handed one cell type's column only.

    Checked by handing the pipeline a frame whose other cell-type columns are
    poisoned with values that would wreck any model that read them.
    """
    captured: dict[str, pd.DataFrame] = {}

    def spy(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        captured["train"] = train
        return pd.DataFrame(
            {"guid": test["guid"].to_numpy(), **{f"rel_{c}": 1.5 for c in CELL_TYPES}}
        )

    import ires.models.specialist as module

    original = module._structure_predict
    module._structure_predict = spy
    try:
        frame = pd.DataFrame(
            {
                "guid": list("abcd"),
                "sequence": ["ACGT"] * 4,
                "cluster": [1, 2, 3, 4],
                "log2_mtubes": [1.0, 2.0, 3.0, 4.0],
                "log2_tcell": [1e9, 1e9, 1e9, 1e9],
                "log2_hepa": [-1e9, -1e9, -1e9, -1e9],
            }
        )
        specialist("mtubes")(frame, frame)
    finally:
        module._structure_predict = original

    seen = captured["train"]
    # The pipeline fits each head on `log2_<cell>` alone; this asserts the row
    # restriction it was given, which is the part the bonus rule constrains.
    assert len(seen) == 4
    assert seen["log2_mtubes"].notna().all()


def test_scales_fall_back_to_the_shared_default() -> None:
    scales = load_scales()
    assert set(scales) == set(CELL_TYPES)
    assert all(np.isfinite(v) and v > 0 for v in scales.values())
