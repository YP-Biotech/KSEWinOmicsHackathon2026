#!/usr/bin/env python3
"""Evidence for ADR-0005: how much of the model is homology, and where it fails.

    python scripts/analyze_homology.py

Two questions, both decision-relevant:

1. **Does performance depend on having a close relative in the training set?**
   The task is metagenomic screening, where most candidates will have no close
   relative. If accuracy collapses in the low-similarity bin, that is the
   headline limitation for the presentation (block 5), and it bounds what any
   homology search can buy.

2. **Which cell types does the kNN component actually carry?** The tuned blend
   leans on it for myotubes (`kw = 0.5`) and not at all elsewhere. If that is
   because myotube actives are near-identical enteroviruses, a real homology
   search (MMseqs2/BLAST) should pay off there and nowhere else.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.features.kmers import build_features, kmer_matrix, knn_transfer, l2norm  # noqa: E402
from ires.models.two_stage import TwoStageCell  # noqa: E402
from ires.scoring import CELL_TYPES, _spearman  # noqa: E402
from ires.validation import grouped_folds  # noqa: E402


def main() -> int:
    data = load_train()
    y = {c: data[f"log2_{c}"].to_numpy(float) for c in CELL_TYPES}
    sequences = data["sequence"].astype(str).str.upper().tolist()
    x, k = build_features(sequences, kmax=4), kmer_matrix(sequences, 5)
    n = len(data)

    nearest = np.full(n, np.nan)
    stage1 = {c: np.full(n, np.nan) for c in CELL_TYPES}
    knn_only = {c: np.full(n, np.nan) for c in CELL_TYPES}
    gbm_only = {c: np.full(n, np.nan) for c in CELL_TYPES}

    for train_idx, test_idx in grouped_folds(data):
        # Top cosine similarity of each held-out row to the training fold.
        sim = l2norm(k[test_idx]) @ l2norm(k[train_idx]).T
        nearest[test_idx] = sim.max(axis=1)
        for cell in CELL_TYPES:
            model = TwoStageCell().fit(x[train_idx], k[train_idx], y[cell][train_idx])
            p1, zg, zk = model.predict(x[test_idx], k[test_idx])
            stage1[cell][test_idx] = p1
            gbm_only[cell][test_idx] = zg
            knn_only[cell][test_idx] = zk
            # kNN among actives only, which is the component the blend uses.
            active = (~np.isnan(y[cell][train_idx])) & (y[cell][train_idx] > 0)
            transferred, _ = knn_transfer(
                k[test_idx], k[train_idx][active], y[cell][train_idx][active]
            )
            knn_only[cell][test_idx] = transferred

    print("Question 1 -- does accuracy need a close relative?\n")
    edges = [0.0, 0.80, 0.90, 0.95, 1.01]
    print(f"{'nearest-neighbour similarity':<30}{'n':>6}", end="")
    for cell in CELL_TYPES:
        print(f"{cell:>12}", end="")
    print("\n" + " " * 30 + f"{'':>6}" + f"{'within-active rho':>36}")
    for low, high in zip(edges[:-1], edges[1:]):
        band = (nearest >= low) & (nearest < high)
        print(f"  {low:.2f} <= sim < {high:<20.2f}{band.sum():>6}", end="")
        for cell in CELL_TYPES:
            sel = band & (~np.isnan(y[cell])) & (y[cell] > 0)
            rho = _spearman(y[cell][sel], stage1[cell][sel]) if sel.sum() > 3 else np.nan
            print(f"{rho:>12.3f}" if np.isfinite(rho) else f"{'n<4':>12}", end="")
        print()

    print("\n  active fraction by similarity band:")
    for low, high in zip(edges[:-1], edges[1:]):
        band = (nearest >= low) & (nearest < high)
        parts = []
        for cell in CELL_TYPES:
            sel = band & ~np.isnan(y[cell])
            parts.append(f"{cell} {np.mean(y[cell][sel] > 0):.3f}" if sel.sum() else f"{cell} -")
        print(f"  {low:.2f}-{high:<5.2f} n={band.sum():<5} " + "  ".join(parts))

    print("\n\nQuestion 2 -- which component carries each cell type?")
    print(f"\n{'cell':<9}{'n actives':>10}{'kNN-among-actives':>20}{'stage-2 GBM':>14}")
    for cell in CELL_TYPES:
        active = (~np.isnan(y[cell])) & (y[cell] > 0)
        rho_knn = _spearman(y[cell][active], knn_only[cell][active])
        rho_gbm = _spearman(y[cell][active], gbm_only[cell][active])
        print(f"{cell:<9}{active.sum():>10}{rho_knn:>20.3f}{rho_gbm:>14.3f}")

    frame = pd.DataFrame({"guid": data["guid"], "nearest_sim": nearest})
    out = Path(__file__).resolve().parents[1] / "work" / "homology_similarity.csv"
    out.parent.mkdir(exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"\nwrote per-sequence nearest-neighbour similarity to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
