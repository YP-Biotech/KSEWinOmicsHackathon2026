"""Models. Each one exposes a `PredictFn` -- see `ires.validation.PredictFn`.

Register it in `scripts/predict.py:MODELS` so `run_cv.py` can score it and
`predict.py` can submit with it. Same shape for both; nothing gets rewritten
on submission day.
"""

from __future__ import annotations

from .decomposed import predict_fn as decomposed
from .structure_specialists import predict_fn as two_stage_struct
from .structure_specialists import predict_fn_cc as two_stage_struct_cc
from .structure_specialists import predict_fn_xgb as two_stage_struct_xgb
from .two_stage import predict_fn as two_stage
from .two_stage import predict_fn_clustered as two_stage_cw

__all__ = [
    "decomposed",
    "two_stage",
    "two_stage_cw",
    "two_stage_struct",
    "two_stage_struct_xgb",
    "two_stage_struct_cc",
]
