#!/usr/bin/env python3
"""Re-tune the two-stage blend parameters and rewrite `configs/blend_config.json`.

    python scripts/train_two_stage.py              # ~60 s
    python scripts/train_two_stage.py --nested     # also measure the selection bias

Originally by Andris (EXP-002); adapted to this repository's scoring and seeded
folds. You only need this after changing the features or either stage — the
committed config is what `--model two_stage` uses, and it does not need a
checkpoint, since `predict.py` refits from scratch.

NOTE ON HONESTY: coordinate ascent tunes 12 parameters on the out-of-fold
predictions, then the score is read from those same predictions. That is
selection on the evaluation set and it inflates the total by roughly 0.4
points. `--nested` measures it properly: tune on 4/5 of the clusters, score the
held-out 1/5 with those parameters. Report the nested number.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.features.kmers import build_features, kmer_matrix  # noqa: E402
from ires.models.two_stage import CONFIG_PATH, TwoStageCell, blend, calibrate  # noqa: E402
from ires.scoring import CELL_TYPES, KAPPA, Score, score_arrays  # noqa: E402
from ires.validation import N_SPLITS, grouped_folds  # noqa: E402

GRID = {
    "kw": [0.0, 0.25, 0.5, 0.75, 1.0],
    "alpha": [0.0, 0.25, 0.5, 0.75, 1.0, 1.5],
    "q": [0.5, 0.7, 0.8, 0.9],
    "width": [0.25, 0.5, 1.0],
}
STAGE1_ONLY = {c: {"kw": 0.5, "alpha": 0.0, "q": 0.7, "width": 0.5} for c in CELL_TYPES}


def oof_components(data: pd.DataFrame, y: dict, x: np.ndarray, k: np.ndarray) -> tuple:
    """Out-of-fold stage-1 predictions and z-scored stage-2 components.

    Returned separately from the blend so the parameters can be tuned without
    refitting anything.
    """
    n = len(data)
    p1 = {c: np.full(n, np.nan) for c in CELL_TYPES}
    zg = {c: np.full(n, np.nan) for c in CELL_TYPES}
    zk = {c: np.full(n, np.nan) for c in CELL_TYPES}
    meta: dict[str, tuple[float, float]] = {}
    for train_idx, test_idx in grouped_folds(data):
        for cell in CELL_TYPES:
            model = TwoStageCell().fit(x[train_idx], k[train_idx], y[cell][train_idx])
            a, b, c_ = model.predict(x[test_idx], k[test_idx])
            p1[cell][test_idx], zg[cell][test_idx], zk[cell][test_idx] = a, b, c_
            meta[cell] = (model.mu2, model.sd2) if model.has2 else (0.0, 1.0)
    return p1, zg, zk, meta


def assemble(p1: dict, zg: dict, zk: dict, meta: dict, params: dict) -> dict:
    out = {}
    for cell in CELL_TYPES:
        mu, sd = meta[cell]
        p = params[cell]
        stage2 = mu + ((1 - p["kw"]) * zg[cell] + p["kw"] * zk[cell]) * sd
        out[cell] = blend(p1[cell], stage2, p["alpha"], p["q"], p["width"])
    return out


def objective(y: dict, pred: dict) -> float:
    """Published total, with the fold-recomputed block 3 as a tie-breaker.

    Block 3 is 0 for every model under the published constants on training
    data, so it cannot guide the search at all; the recomputed one moves.
    """
    return score_arrays(y, pred).total + score_arrays(y, pred, r_hi="fold").s3


def coordinate_ascent(y: dict, p1: dict, zg: dict, zk: dict, meta: dict, passes: int = 3) -> dict:
    params = {c: dict(STAGE1_ONLY[c]) for c in CELL_TYPES}
    best = objective(y, assemble(p1, zg, zk, meta, params))
    for _ in range(passes):
        improved = False
        for cell in CELL_TYPES:
            for key, values in GRID.items():
                current = params[cell][key]
                for value in values:
                    if value == current:
                        continue
                    params[cell][key] = value
                    candidate = objective(y, assemble(p1, zg, zk, meta, params))
                    if candidate > best + 1e-9:
                        best, current, improved = candidate, value, True
                    params[cell][key] = current
        if not improved:
            break
    return params


def _subset(d: dict, idx: np.ndarray) -> dict:
    return {c: d[c][idx] for c in CELL_TYPES}


def _report(label: str, result: Score) -> None:
    print(f"{label:<24} total={result.total:6.2f}  B1={result.s1:5.2f} "
          f"B2={result.s2:5.2f} B3={result.s3:5.2f} B4={result.s4:5.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nested", action="store_true",
                        help="measure the selection bias in the tuned parameters")
    parser.add_argument("--write", action="store_true",
                        help="overwrite configs/blend_config.json with the tuned parameters")
    args = parser.parse_args(argv)

    data = load_train()
    y = {c: data[f"log2_{c}"].to_numpy(float) for c in CELL_TYPES}
    sequences = data["sequence"].astype(str).str.upper().tolist()

    start = time.time()
    x, k = build_features(sequences, kmax=4), kmer_matrix(sequences, 5)
    p1, zg, zk, meta = oof_components(data, y, x, k)
    print(f"out-of-fold components in {time.time() - start:.1f}s\n")

    _report("stage 1 only", score_arrays(y, assemble(p1, zg, zk, meta, STAGE1_ONLY)))
    params = coordinate_ascent(y, p1, zg, zk, meta)
    tuned = assemble(p1, zg, zk, meta, params)
    _report("two-stage, tuned", score_arrays(y, tuned))
    print("\nper-cell parameters:")
    for cell in CELL_TYPES:
        print(f"  {cell:7s} {params[cell]}")

    if args.nested:
        print("\nnested selection (parameters never see the rows they are scored on):")
        held, base = [], []
        for train_idx, test_idx in grouped_folds(data):
            fold_params = coordinate_ascent(
                _subset(y, train_idx), _subset(p1, train_idx),
                _subset(zg, train_idx), _subset(zk, train_idx), meta,
            )
            args_te = (_subset(p1, test_idx), _subset(zg, test_idx), _subset(zk, test_idx), meta)
            held.append(score_arrays(_subset(y, test_idx), assemble(*args_te, fold_params)).total)
            base.append(score_arrays(_subset(y, test_idx), assemble(*args_te, STAGE1_ONLY)).total)
        print(f"  honest tuned : {np.mean(held):6.2f} +- {np.std(held):.2f}")
        print(f"  stage 1 only : {np.mean(base):6.2f} +- {np.std(base):.2f}")
        print(f"  real gain from stage 2      : {np.mean(held) - np.mean(base):+.2f}")
        print(f"  selection bias in the above : "
              f"{score_arrays(y, tuned).total - np.mean(held):+.2f}")

    if args.write:
        # A global scale changes block 3 only -- blocks 1, 2 and 4 are rank-based
        # and so invariant to it. Per-cell scales are forbidden; see ADR-0004.
        scored = [
            (s, score_arrays(y, calibrate(tuned, KAPPA, s), r_hi="fold").s3)
            for s in np.arange(0.1, 1.55, 0.05)
        ]
        scale = float(max(scored, key=lambda row: row[1])[0])
        CONFIG_PATH.write_text(
            json.dumps({"params": params, "scale": scale, "nfold": N_SPLITS}, indent=2) + "\n"
        )
        print(f"\nwrote {CONFIG_PATH} (global scale {scale:.2f})")
    else:
        print("\n(not written; pass --write to update configs/blend_config.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
