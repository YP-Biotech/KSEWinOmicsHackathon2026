#!/usr/bin/env python3
"""Evidence for ADR-0004: why we calibrate globally and not per cell type.

    python scripts/analyze_calibration.py

Originally `finalize.py` by Andris (EXP-002), adapted to this repository's
scoring. Re-run it before reopening ADR-0004 — the trade-off depends on the
current within-active rho, and flips if that rises past roughly 0.6.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.features.kmers import build_features, kmer_matrix  # noqa: E402
from ires.models.two_stage import calibrate, calibrate_to_benchmark  # noqa: E402
from ires.scoring import CELL_TYPES, KAPPA, R_HI, R_LO, score_arrays  # noqa: E402
from ires.validation import grouped_folds  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_two_stage import assemble, coordinate_ascent, oof_components  # noqa: E402


def main() -> int:
    data = load_train()
    y = {c: data[f"log2_{c}"].to_numpy(float) for c in CELL_TYPES}
    sequences = data["sequence"].astype(str).str.upper().tolist()
    x, k = build_features(sequences, kmax=4), kmer_matrix(sequences, 5)
    p1, zg, zk, meta = oof_components(data, y, x, k)
    pred = assemble(p1, zg, zk, meta, coordinate_ascent(y, p1, zg, zk, meta))

    base = score_arrays(y, pred)
    rho = {c: float(base.per_celltype.loc[c, "rho"]) for c in CELL_TYPES}
    pi = {c: float(base.per_celltype.loc[c, "pi"]) for c in CELL_TYPES}
    print("within-active rho:", {c: round(v, 3) for c, v in rho.items()})

    global_scaled = score_arrays(y, calibrate(pred, KAPPA, 0.2))
    per_cell, scales = calibrate_to_benchmark(pred, rho, KAPPA, R_HI, pi)
    per_cell_scored = score_arrays(y, per_cell)

    print("\n--- ADR-0004: global scale vs per-cell scale ---")
    print(f"  per-cell scales: {({c: round(v, 4) for c, v in scales.items()})}")
    print(f"  global scale 0.20 : B4 {global_scaled.s4:5.2f}  total {global_scaled.total:6.2f}")
    print(f"  per-cell scales   : B4 {per_cell_scored.s4:5.2f}  total "
          f"{per_cell_scored.total:6.2f}")
    print(f"  => per-cell costs {global_scaled.s4 - per_cell_scored.s4:+.2f} on block 4")

    print("\n--- projected block 3 on the benchmark (actives tighter there) ---")
    total = 0.0
    for cell in CELL_TYPES:
        r = rho[cell]
        # Best achievable RMSE for a predictor with within-active rank quality
        # r, assuming the benchmark actives' spread is bounded by R_hi.
        rmse = R_HI[cell] * np.sqrt(max(1 - r**2, 0.0))
        s3 = 5 * min(max((R_HI[cell] - rmse) / (R_HI[cell] - R_LO), 0.0), 1.0)
        total += s3
        print(f"  {cell:7s} rho={r:.3f} -> best rmse ~{rmse:.3f} vs R_hi {R_HI[cell]:.4f}"
              f" -> block 3 ~{s3:.2f}")
    print(f"  projected block 3 ~{total:.2f} / 15 (0.00 is what CV can show)")
    print(f"  projected benchmark total ~"
          f"{global_scaled.s1 + global_scaled.s2 + global_scaled.s4 + total:.1f} / 75")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
