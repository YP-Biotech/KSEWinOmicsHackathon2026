#!/usr/bin/env python3
"""Export the exact fold assignment, so outside experiments stay comparable.

Anything trained elsewhere -- a Colab GPU, a laptop, someone's cluster -- has to
use *these* folds or its number cannot be compared with anything in
`docs/results/leaderboard.csv`, and a re-split will leak near-duplicates across
the boundary (1,686 sequences fall into 1,522 identity clusters; ADR-0001).

    python scripts/export_folds.py            # writes work/folds.csv

The file is `guid,fold` and nothing else: no sequences, no measurements, so it
is safe to pass around without redistributing Yuria-Pharm's data.

**The contract for an outside run.** Produce one CSV in exactly this shape:

    guid,oof_log2_mtubes,oof_log2_tcell,oof_log2_hepa

one row per training guid, in the training file's order, holding the prediction
made for that row *while it was held out* -- i.e. train on folds != f, predict
fold f, repeat. log2 of the ratio, not the ratio. Save it as
`work/oof_<name>.csv` and it plugs straight into

    python scripts/analyze_blend.py --base two_stage_struct_xgb --other <name>

which scores it and sweeps a blend against the current model in seconds, with no
refitting. That is the cheapest way to find out whether an idea is worth
anything: bring out-of-fold predictions, not a trained model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.validation import N_SPLITS, SEED, grouped_folds  # noqa: E402


def main() -> int:
    data = load_train()
    fold = np.full(len(data), -1, dtype=int)
    for number, (_, test_idx) in enumerate(grouped_folds(data)):
        fold[test_idx] = number

    assert (fold >= 0).all(), "every row must land in exactly one fold"
    out = pd.DataFrame({"guid": data["guid"].astype(str), "fold": fold})

    path = Path("work") / "folds.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)

    print(f"seed {SEED}, {N_SPLITS} folds, grouped on cluster", file=sys.stderr)
    print(out["fold"].value_counts().sort_index().to_string(), file=sys.stderr)
    print(f"wrote {path}", file=sys.stderr)

    # A cluster appearing in two folds would silently invalidate every
    # comparison downstream, so prove it does not.
    clusters = data["cluster"].to_numpy()
    spread = pd.DataFrame({"cluster": clusters, "fold": fold}).groupby("cluster")["fold"].nunique()
    assert spread.max() == 1, "a cluster is split across folds -- do not use this file"
    print(f"checked: all {len(spread)} clusters sit inside a single fold", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
