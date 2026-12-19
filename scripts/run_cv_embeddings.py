#!/usr/bin/env python3
"""CV the two-stage model with RNA-LM embeddings added to stage 2.

    python scripts/run_cv_embeddings.py --emb work/rna_embeddings_rnafm.npz
    python scripts/run_cv_embeddings.py --random          # negative control

Does not touch the leaderboard: the model is not registered in
`scripts/predict.py:MODELS`, which is Ivan's file. Same cross_validate + score
path as everything else, so the number is comparable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.external.embeddings import load_embeddings, random_control, reduce_dims  # noqa: E402
from ires.features.kmers import build_features, kmer_matrix  # noqa: E402
from ires.models.two_stage import TwoStageCell, blend, load_config  # noqa: E402
from ires.scoring import CELL_TYPES, KAPPA  # noqa: E402
from ires.validation import cross_validate  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb", help="path to rna_embeddings_*.npz")
    ap.add_argument("--random", action="store_true", help="shape-matched noise control")
    ap.add_argument("--blocks", default="mean,max")
    ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--stage1", action="store_true", help="also give them to stage 1")
    args = ap.parse_args(argv)
    if not args.emb and not args.random:
        ap.error("pass --emb PATH or --random")

    data = load_train()
    cfg = load_config()
    seqs = data["sequence"].astype(str).str.upper().tolist()
    X_base, K = build_features(seqs, kmax=4), kmer_matrix(seqs, 5)

    if args.random:
        E = random_control(len(data), 1280)
        label = "random control (1280 dims)"
    else:
        E = load_embeddings(args.emb, data["guid"], blocks=tuple(args.blocks.split(",")))
        label = f"{Path(args.emb).name} blocks={args.blocks} dims={E.shape[1]}"
    print(f"embeddings: {label}\n")

    def predict_fn(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        tr = data.index.get_indexer(data.guid.reset_index().set_index("guid")
                                    .loc[train.guid, "index"])
        te = data.index.get_indexer(data.guid.reset_index().set_index("guid")
                                    .loc[test.guid, "index"])
        e_tr, e_te = reduce_dims(E[tr], E[te], args.pca)
        x_tr2 = np.hstack([X_base[tr], e_tr])
        x_te2 = np.hstack([X_base[te], e_te])
        x_tr1 = x_tr2 if args.stage1 else X_base[tr]
        x_te1 = x_te2 if args.stage1 else X_base[te]

        log2 = {}
        for cell in CELL_TYPES:
            p = cfg["params"][cell]
            # stage 1 on the base features, stage 2 on base + embeddings
            m1 = TwoStageCell().fit(x_tr1, K[tr], train[f"log2_{cell}"].to_numpy(float))
            p1, _, _ = m1.predict(x_te1, K[te])
            m2 = TwoStageCell().fit(x_tr2, K[tr], train[f"log2_{cell}"].to_numpy(float))
            _, zg, zk = m2.predict(x_te2, K[te])
            p2 = m2.stage2(zg, zk, p["kw"])
            v = blend(p1, p2, p["alpha"], p["q"], p["width"])
            log2[cell] = KAPPA[cell] + cfg["scale"] * (v - np.nanmean(v))

        out = pd.DataFrame({"guid": test["guid"].to_numpy()})
        for cell in CELL_TYPES:
            out[f"rel_{cell}"] = np.clip(np.power(2.0, log2[cell]), 1e-6, None)
        return out

    pooled, folds = cross_validate(data, predict_fn)
    print(f"\nper-fold: {[round(f.total, 2) for f in folds]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
