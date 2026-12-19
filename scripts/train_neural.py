#!/usr/bin/env python3
"""Score the ADR-0009 CNN out of fold.

    python scripts/train_neural.py --seeds 1

Deliberately does NOT append to the leaderboard. `run_cv.py` owns that, and it
scores models registered in `scripts/predict.py:MODELS`, which is Ivan's file --
see the experiment record. The scoring and splitting path here is the same
`ires.validation.cross_validate` + `ires.scoring.score` every other model uses,
so the number is directly comparable; it just is not official until registered.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.models import neural  # noqa: E402
from ires.validation import cross_validate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--out", default="work/neural_cv.json")
    args = parser.parse_args(argv)

    config = neural.CNNConfig(epochs=args.epochs, seeds=tuple(range(args.seeds)))

    def predict_fn(train, test):
        fitted = neural.fit(train, config)
        log2 = neural.predict_log2(fitted, test["sequence"].astype(str).tolist())
        import numpy as np
        import pandas as pd
        out = pd.DataFrame({"guid": test["guid"].to_numpy()})
        for cell, values in log2.items():
            out[f"rel_{cell}"] = np.clip(np.power(2.0, values), 1e-6, None)
        return out

    started = time.time()
    pooled, folds = cross_validate(load_train(), predict_fn)
    elapsed = time.time() - started

    row = pooled.as_row()
    print(f"\nelapsed {elapsed/60:.1f} min over {len(folds)} folds")
    print(json.dumps({k: round(v, 4) for k, v in row.items()}, indent=2))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"config": {"epochs": args.epochs, "seeds": args.seeds},
         "pooled": {k: round(v, 4) for k, v in row.items()},
         "fold_totals": [round(f.total, 4) for f in folds],
         "elapsed_min": round(elapsed / 60, 2)}, indent=2))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
