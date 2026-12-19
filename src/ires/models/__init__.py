"""Models. Each one exposes a `PredictFn` -- see `ires.validation.PredictFn`.

Register it in `scripts/predict.py:MODELS` so `run_cv.py` can score it and
`predict.py` can submit with it. Same shape for both; nothing gets rewritten
on submission day.
"""
