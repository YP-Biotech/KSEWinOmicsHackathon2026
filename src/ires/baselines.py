"""Reference predictors. Every model gets compared against these, not against 0.

A model that does not clearly beat `length_gc_baseline` out of fold is not
carrying biological signal -- it is carrying sequence-composition signal that
three lines of code already capture.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .scoring import CELL_TYPES, KAPPA
from .validation import SEED


def constant(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Predict kappa_c everywhere. Scores ~0: no ranking information at all."""
    return pd.DataFrame(
        {"guid": test["guid"].to_numpy()}
        | {f"rel_{c}": 2.0 ** KAPPA[c] for c in CELL_TYPES}
    )


def _composition(sequences: pd.Series) -> pd.DataFrame:
    """Length, GC and single-nucleotide frequencies. Deliberately shallow."""
    upper = sequences.str.upper()
    features = {"length": upper.str.len().astype(float)}
    for base in "ACGT":
        features[f"f_{base}"] = upper.str.count(base) / features["length"]
    features["gc"] = features["f_G"] + features["f_C"]
    return pd.DataFrame(features)


def length_gc_baseline(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Gradient boosting on composition only, one model per cell type.

    This is the bar a real model has to clear. It knows nothing about
    structure, ITAFs or taxonomy -- only how long the sequence is and what it
    is made of.
    """
    x_train = _composition(train["sequence"])
    x_test = _composition(test["sequence"])

    predictions = {"guid": test["guid"].to_numpy()}
    for cell in CELL_TYPES:
        target = train[f"log2_{cell}"]
        observed = target.notna()
        model = GradientBoostingRegressor(random_state=SEED)
        model.fit(x_train[observed], target[observed])
        log2_pred = model.predict(x_test)
        # Ratios must be strictly positive and finite; clip the exponent so an
        # extreme prediction cannot produce 0 or inf.
        predictions[f"rel_{cell}"] = 2.0 ** np.clip(log2_pred, -10.0, 10.0)
    return pd.DataFrame(predictions)


BASELINES = {"constant": constant, "length_gc": length_gc_baseline}
