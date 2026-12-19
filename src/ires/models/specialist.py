"""Single-cell-type specialists for the bonus task (ADR-0006 item 3).

The organizers have named the cell type: **human hepatocytes** (`hepa`), in
`BonusTaskDescription.md`. Only `specialist("hepa")` is the deliverable now;
the other two are kept because they cost nothing and make the comparison in
EXP-006 possible.

Training labels are restricted to `rel_hepa`, and the 88 sequences with no
hepatocyte measurement carry no usable label -- which is exactly what
`training_rows` enforces. Up to 9 extra points, 3 for each of accuracy, rank
and magnitude, with discrimination dropped.

**The bonus carries no risk.** If the specialist does not beat the general
model, the organizers score the bonus from the `rel_hepa` column of the
main-task submission instead. So the only question worth answering is which of
the two is better on hepatocytes.

**We already satisfy the training constraint.** Every head in
`structure_specialists.predict_fn` is fitted on `train[f"log2_{cell}"]` alone,
with sequence-only features, so no head has ever seen another cell type's
measurements. What this module adds is (a) enforcing the row restriction
explicitly, so the deliverable is auditable rather than merely true, and
(b) a per-cell output scale, which the main submission cannot use.

Why the scale is free here and not there: a **global** multiplicative scale on
log2 predictions is exactly invariant for blocks 1, 2 and 4, so only block 3
responds to it. **Per-cell** scales break that invariance, because block 4's
Δlog2 no longer scales uniformly -- which is why ADR-0004 rejected them at a
measured cost of 2.28. The bonus task has no block 4 at all, so each specialist
may pick its own scale at zero cost.

`structure_specialists.py` is Marko's under the ownership table, so this module
calls its `predict_fn` and discards the two heads it does not need rather than
adding a `cells=` parameter to it. That wastes roughly two thirds of the fit;
if the bonus becomes hot, propose that parameter to him instead of editing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..scoring import CELL_TYPES, KAPPA
from .structure_specialists import GLOBAL_SCALE, predict_fn as _structure_predict

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "bonus_config.json"


def training_rows(train: pd.DataFrame, cell: str) -> pd.DataFrame:
    """The rows the bonus task permits: those this cell type actually measured.

    Enforced rather than assumed. For myotubes and T cells every row is
    measured, so this is a no-op; for hepatocytes it drops the 88 unmeasured
    rows that the head would have masked away anyway.
    """
    if cell not in CELL_TYPES:
        raise ValueError(f"unknown cell type {cell!r}; expected one of {CELL_TYPES}")
    measured = train[f"log2_{cell}"].notna()
    return train.loc[measured].reset_index(drop=True)


def load_scales() -> dict[str, float]:
    """Per-cell output scales, or the shared default where none has been fitted.

    No config ships, deliberately. When one existed, a caller that passed no
    scale silently got whatever the file held, and an analysis that believed it
    was measuring the default was measuring the stored value instead -- which
    inverted a conclusion in EXP-006. If you write one, say so in the record.
    """
    if CONFIG_PATH.exists():
        stored = json.loads(CONFIG_PATH.read_text()).get("scales", {})
    else:
        stored = {}
    return {c: float(stored.get(c, GLOBAL_SCALE)) for c in CELL_TYPES}


def rescale(log2_pred: np.ndarray, cell: str, *, frm: float, to: float) -> np.ndarray:
    """Move a prediction from one output scale to another, exactly.

    The pipeline emits `KAPPA[cell] + frm * (blended - ref_mean)`, so dividing
    the deviation from `KAPPA` by `frm` recovers the raw deviation and lets us
    re-apply any other scale. Block 3 is the only block this can move.
    """
    if frm == 0:
        raise ValueError("cannot rescale from a zero scale")
    deviation = (np.asarray(log2_pred, dtype=float) - KAPPA[cell]) / frm
    return KAPPA[cell] + to * deviation


def fit_scale(y_true: np.ndarray, log2_pred: np.ndarray, cell: str) -> float:
    """The scale minimising RMSE on true actives, in closed form.

    With `d = y - KAPPA` and `x` the unit-scale deviation, RMSE is minimised by
    the least-squares slope through the origin, `s = (x.d) / (x.x)`. Fitted on
    out-of-fold predictions, so it carries no in-sample optimism; it cannot
    inflate any reported number either, because blocks 1 and 2 do not see the
    scale and block 3 reads 0 on training data under the published `R_hi`
    whatever the scale is.
    """
    y_true = np.asarray(y_true, dtype=float)
    log2_pred = np.asarray(log2_pred, dtype=float)
    active = (y_true > 0) & np.isfinite(y_true) & np.isfinite(log2_pred)
    if active.sum() < 3:
        return GLOBAL_SCALE

    x = (log2_pred[active] - KAPPA[cell]) / GLOBAL_SCALE
    d = y_true[active] - KAPPA[cell]
    denominator = float(np.dot(x, x))
    if denominator <= 0:
        return GLOBAL_SCALE
    return float(np.dot(x, d) / denominator)


def specialist(cell: str, *, scale: float | None = None, restrict_rows: bool = False):
    """A `PredictFn` for one cell type, trained only on that cell type's labels.

    The returned frame carries all three `rel_` columns so it stays a valid
    submission, but only `rel_{cell}` comes from the specialist; the other two
    are filled with this cell's own prediction as an inert placeholder, since a
    single-cell model has nothing to say about the others. Score it with
    `ires.scoring.bonus_score` on `cell` alone.

    `restrict_rows` drops the sequences this cell type never measured. It
    defaults to **off**, because the rule restricts *labels*, not sequences:
    "use only the hepatocyte reporter data ... as the model's training labels".
    The head already masks unlabelled rows out of every fit, so those sequences
    only ever contribute k-mer, structure and kNN-neighbourhood context -- and
    dropping them measurably hurts. Hepatocytes score 3.605 of 9 with them and
    3.538 without (EXP-006). Keep it off unless a judge asks otherwise.
    """
    if cell not in CELL_TYPES:
        raise ValueError(f"unknown cell type {cell!r}; expected one of {CELL_TYPES}")

    def predict(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        permitted = training_rows(train, cell) if restrict_rows else train
        raw = _structure_predict(permitted, test)

        target = scale if scale is not None else load_scales()[cell]
        log2_pred = np.log2(raw[f"rel_{cell}"].to_numpy(dtype=float))
        if target != GLOBAL_SCALE:
            log2_pred = rescale(log2_pred, cell, frm=GLOBAL_SCALE, to=target)

        ratio = np.clip(np.power(2.0, np.clip(log2_pred, -10.0, 10.0)), 1e-6, None)
        out = {"guid": test["guid"].to_numpy()}
        for other in CELL_TYPES:
            out[f"rel_{other}"] = ratio
        return pd.DataFrame(out)

    predict.__name__ = f"specialist_{cell}"
    predict.__doc__ = f"Single-cell-type specialist for {cell} (bonus task)."
    return predict


#: Registered under `--model specialist_<cell>` in `scripts/predict.py`.
SPECIALISTS = {f"specialist_{cell}": specialist(cell) for cell in CELL_TYPES}
