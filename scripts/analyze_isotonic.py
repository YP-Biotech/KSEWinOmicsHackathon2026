#!/usr/bin/env python3
"""Does a monotone recalibration reopen block 3?

EXP-006 concluded block 3 was closed, but it only ever tested a **linear**
scale. A linear map cannot fix a prediction whose ordering is good and whose
spacing is wrong, and there is a sign that is exactly our situation: for T-cell
actives, optimal linear scaling leaves RMSE at 0.761 against a κ-predictor's
0.768, while Spearman ρ of 0.49 implies roughly 0.67 is reachable. That gap is
Pearson sitting far below Spearman -- outlier-dominated magnitudes on top of a
usable ranking.

This reads the out-of-fold predictions `analyze_headroom.py` saved and asks:

1. How far apart are Pearson and Spearman on true actives?
2. What does an isotonic (rank-preserving, monotone) recalibration do to RMSE,
   fitted honestly inside folds rather than on the rows it scores?
3. What does it cost blocks 1, 2 and 4? Blocks 1 and 2 are within-cell rank
   statistics so a monotone map leaves them untouched by construction -- worth
   asserting rather than assuming. Block 4 is NOT safe: a per-cell monotone map
   changes Δlog2 non-uniformly, which is how ADR-0004's per-cell scales lost
   2.28 points.

    python scripts/analyze_isotonic.py --model two_stage_struct_xgb
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.scoring import CELL_TYPES, KAPPA, R_HI, score_arrays  # noqa: E402
from ires.validation import grouped_folds  # noqa: E402


def _fit_map(x: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    """Monotone map from prediction to measured log2, fitted on actives."""
    return IsotonicRegression(out_of_bounds="clip").fit(x, y)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="two_stage_struct_xgb")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")

    path = Path("work") / f"oof_{args.model}.csv"
    if not path.exists():
        print(f"missing {path}; run scripts/analyze_headroom.py --model {args.model} first",
              file=sys.stderr)
        return 1

    data = load_train()
    oof = pd.read_csv(path)
    assert list(oof["guid"].astype(str)) == list(data["guid"].astype(str)), "row order changed"

    truth = {c: data[f"log2_{c}"].to_numpy(float) for c in CELL_TYPES}
    pred = {c: oof[f"oof_log2_{c}"].to_numpy(float) for c in CELL_TYPES}

    # ---- 1. Pearson against Spearman on true actives ----
    print("On true actives -- is the ordering better than the spacing?", file=sys.stderr)
    print(f"  {'cell':<8}{'spearman':>10}{'pearson':>9}{'rmse':>8}{'R_hi':>8}"
          f"{'rmse implied by pearson':>26}", file=sys.stderr)
    for c in CELL_TYPES:
        keep = np.isfinite(truth[c]) & np.isfinite(pred[c])
        t, p = truth[c][keep], pred[c][keep]
        act = t > 0
        rho = stats.spearmanr(t[act], p[act]).statistic
        r = stats.pearsonr(t[act], p[act]).statistic
        rmse = float(np.sqrt(np.mean((p[act] - t[act]) ** 2)))
        implied = float(t[act].std() * np.sqrt(max(0.0, 1 - r**2)))
        print(f"  {c:<8}{rho:>10.4f}{r:>9.4f}{rmse:>8.4f}{R_HI[c]:>8.4f}{implied:>26.4f}",
              file=sys.stderr)

    # ---- 2. Honest isotonic recalibration, fitted inside folds ----
    print("\nIsotonic recalibration, fitted on the training part of each fold",
          file=sys.stderr)
    recal = {c: np.full(len(data), np.nan) for c in CELL_TYPES}
    for train_idx, test_idx in grouped_folds(data):
        for c in CELL_TYPES:
            t_tr, p_tr = truth[c][train_idx], pred[c][train_idx]
            ok = np.isfinite(t_tr) & np.isfinite(p_tr) & (t_tr > 0)
            if ok.sum() < 30:
                recal[c][test_idx] = pred[c][test_idx]
                continue
            mapping = _fit_map(p_tr[ok], t_tr[ok])
            recal[c][test_idx] = mapping.predict(pred[c][test_idx])

    before, after = score_arrays(truth, pred), score_arrays(truth, recal)
    print(f"  {'block':<18}{'before':>9}{'after':>9}{'delta':>9}", file=sys.stderr)
    for label, b, a in (
        ("1 accuracy", before.s1, after.s1),
        ("2 rank", before.s2, after.s2),
        ("3 magnitude", before.s3, after.s3),
        ("4 discrimination", before.s4, after.s4),
        ("total", before.total, after.total),
    ):
        print(f"  {label:<18}{b:>9.2f}{a:>9.2f}{a - b:>+9.2f}", file=sys.stderr)

    print("\n  RMSE on actives, before -> after:", file=sys.stderr)
    for c in CELL_TYPES:
        keep = np.isfinite(truth[c]) & (truth[c] > 0)
        b = float(np.sqrt(np.nanmean((pred[c][keep] - truth[c][keep]) ** 2)))
        a = float(np.sqrt(np.nanmean((recal[c][keep] - truth[c][keep]) ** 2)))
        print(f"    {c:<8}{b:>8.4f} -> {a:<8.4f} (ceiling {R_HI[c]:.4f}, "
              f"{'BELOW -- scores' if a < R_HI[c] else 'still above'})", file=sys.stderr)

    # ---- 3. Does it really leave the rank blocks alone? ----
    same1 = abs(before.s1 - after.s1) < 1e-9
    same2 = abs(before.s2 - after.s2) < 1e-9
    print(f"\n  blocks 1 and 2 unchanged by the monotone map: {same1 and same2}",
          file=sys.stderr)
    print(f"  block 4 moved by {after.s4 - before.s4:+.2f} "
          "(a per-cell monotone map does not preserve delta-log2)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
