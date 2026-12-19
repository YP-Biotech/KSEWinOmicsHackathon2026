#!/usr/bin/env python3
"""Where the remaining points are, per unit of model improvement.

Three questions the per-block totals cannot answer:

1. **Block 4 is 21 points riding on one mean correlation.** Which of the three
   pairs is dragging it, and how much is reachable?
2. **Block 1's leverage differs sharply by cell type**, because the score is
   `7·(AUPRC − π)/(1 − π)` and `π` runs from 0.12 to 0.56. A point of AUPRC is
   not worth the same everywhere.
3. **How much of a predicted log2 is shared across cell types** versus specific
   to one? Only the specific part can score block 4, so if our heads spend
   their capacity on the shared component, block 4 is capacity-starved by
   construction rather than by feature quality.

    python scripts/analyze_headroom.py --model two_stage_struct_xgb

Writes out-of-fold predictions to `work/oof_<model>.csv` so later analyses do
not have to refit.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.scoring import CELL_TYPES, PAIRS, POINTS, _spearman, score_arrays  # noqa: E402
from ires.validation import SEED, grouped_folds  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import MODELS  # noqa: E402


def out_of_fold(data: pd.DataFrame, model: str) -> dict[str, np.ndarray]:
    predict = MODELS[model]
    oof = {c: np.full(len(data), np.nan) for c in CELL_TYPES}
    for number, (train_idx, test_idx) in enumerate(grouped_folds(data), start=1):
        predicted = predict(data.iloc[train_idx], data.iloc[test_idx])
        for cell in CELL_TYPES:
            oof[cell][test_idx] = np.log2(predicted[f"rel_{cell}"].to_numpy(dtype=float))
        print(f"  fold {number}/5 done", file=sys.stderr, flush=True)
    return oof


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="two_stage_struct_xgb", choices=sorted(MODELS))
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)

    data = load_train()
    truth = {c: data[f"log2_{c}"].to_numpy(dtype=float) for c in CELL_TYPES}
    print(f"seed {SEED} | model {args.model} | {len(data)} rows", file=sys.stderr)
    pred = out_of_fold(data, args.model)

    out = pd.DataFrame({"guid": data["guid"]})
    for cell in CELL_TYPES:
        out[f"oof_log2_{cell}"] = pred[cell]
    path = Path("work") / f"oof_{args.model}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)

    score = score_arrays(truth, pred)
    print(f"\n{score}\n", file=sys.stderr)

    # ---- 1. Block 4, pair by pair ----
    print("Block 4 -- which pair drags the mean", file=sys.stderr)
    print(f"  {'pair':<18}{'rho_delta':>11}{'pts if all pairs matched it':>30}", file=sys.stderr)
    for (a, b), rho in score.per_pair.items():
        matched = POINTS["discrimination"] * max(0.0, min(1.0, rho))
        print(f"  {a + '/' + b:<18}{rho:>11.4f}{matched:>30.2f}", file=sys.stderr)
    best = max(score.per_pair.values())
    print(
        f"  mean {np.mean(list(score.per_pair.values())):.4f} -> {score.s4:.2f} / 21. "
        f"If the worst pair reached the best ({best:.4f}): "
        f"{POINTS['discrimination'] * best:.2f} / 21 "
        f"({POINTS['discrimination'] * best - score.s4:+.2f})",
        file=sys.stderr,
    )

    # ---- 2. Block 1 leverage ----
    print("\nBlock 1 -- points per +0.01 of AUPRC, by cell type", file=sys.stderr)
    print(f"  {'cell':<10}{'pi':>8}{'auprc':>9}{'pts':>8}{'pts per +0.01 AUPRC':>22}", file=sys.stderr)
    for cell in CELL_TYPES:
        row = score.per_celltype.loc[cell]
        leverage = POINTS["accuracy"] / (1 - row["pi"]) * 0.01
        print(
            f"  {cell:<10}{row['pi']:>8.4f}{row['auprc']:>9.4f}"
            f"{row['accuracy_pts']:>8.2f}{leverage:>22.4f}",
            file=sys.stderr,
        )

    # ---- 3. Shared vs cell-specific variance ----
    print("\nShared vs cell-specific signal (actives measured in all three cells)",
          file=sys.stderr)
    complete = np.all([np.isfinite(truth[c]) & np.isfinite(pred[c]) for c in CELL_TYPES], axis=0)
    t = np.vstack([truth[c][complete] for c in CELL_TYPES])
    p = np.vstack([pred[c][complete] for c in CELL_TYPES])
    for label, m in (("measured", t), ("predicted", p)):
        shared = m.mean(axis=0)
        specific = m - shared
        total_var = float(np.var(m))
        shared_var = float(np.var(np.tile(shared, (len(CELL_TYPES), 1))))
        print(
            f"  {label:<10} shared {shared_var / total_var:6.1%} | "
            f"cell-specific {1 - shared_var / total_var:6.1%}",
            file=sys.stderr,
        )
    # How well do we track the part that block 4 actually scores?
    t_spec = t - t.mean(axis=0)
    p_spec = p - p.mean(axis=0)
    print(
        f"  rho(specific component), per cell: "
        + ", ".join(
            f"{c} {_spearman(t_spec[i], p_spec[i]):.3f}" for i, c in enumerate(CELL_TYPES)
        ),
        file=sys.stderr,
    )
    print(f"\nwrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
