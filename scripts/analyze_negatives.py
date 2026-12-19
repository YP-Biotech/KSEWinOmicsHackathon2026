#!/usr/bin/env python3
"""Evidence for ADR-0002: what our features know beyond composition.

    python scripts/analyze_negatives.py

Two questions.

1. **Can our features tell a real sequence from a dinucleotide-preserving
   shuffle of itself?** The shuffle has identical length, GC and dinucleotide
   frequencies by construction, so any separation is higher-order signal. If
   the answer is no, every feature we have is composition, and an external
   negative set that is not composition-matched would be separated by
   provenance rather than by IRES activity.

2. **Does the MPRA-trained model rank a real sequence above its own shuffle?**
   If not, the model has learned nothing IRES-specific, whatever its score.

The mononucleotide shuffle is included as a positive control: it destroys
dinucleotide bias, so it must be easy to detect. If it is not, the test itself
is broken and question 1's answer means nothing.

Prints aggregates only -- no sequences (see CLAUDE.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.external.negatives import shuffled_control  # noqa: E402
from ires.features.kmers import handcrafted, kmer_matrix  # noqa: E402
from ires.models.two_stage import predict_fn  # noqa: E402
from ires.scoring import CELL_TYPES  # noqa: E402
from ires.validation import SEED, grouped_folds  # noqa: E402

#: Feature groups, so we can see *where* any separation comes from.
#: 1-2mers must score ~0.50 against a dinucleotide shuffle -- that is the
#: calibration check, since the shuffle preserves them exactly.
GROUPS = {
    "1-2mers (must be ~0.50)": lambda s: np.hstack([kmer_matrix(s, 1), kmer_matrix(s, 2)]),
    "3mers": lambda s: kmer_matrix(s, 3),
    "4mers": lambda s: kmer_matrix(s, 4),
    "handcrafted": lambda s: handcrafted(s),
    "all of the above": lambda s: np.hstack(
        [handcrafted(s)] + [kmer_matrix(s, k) for k in range(1, 5)]
    ),
}


def separability(real: list[str], fake: list[str], clusters: np.ndarray) -> dict[str, float]:
    """Out-of-fold AUC for telling `real` from `fake`, per feature group.

    A sequence and its own shuffle always share a fold -- they share a cluster
    id -- so the classifier can never see one while scoring the other.
    """
    frame = pd.DataFrame({"cluster": np.concatenate([clusters, clusters])})
    label = np.concatenate([np.ones(len(real)), np.zeros(len(fake))])
    results = {}
    for name, build in GROUPS.items():
        features = build(real + fake)
        oof = np.full(len(label), np.nan)
        for train_idx, test_idx in grouped_folds(frame):
            model = HistGradientBoostingClassifier(max_iter=200, random_state=SEED)
            model.fit(features[train_idx], label[train_idx])
            oof[test_idx] = model.predict_proba(features[test_idx])[:, 1]
        results[name] = float(roc_auc_score(label, oof))
    return results


def main() -> int:
    data = load_train()
    rng = np.random.default_rng(SEED)
    real = data["sequence"].astype(str).str.upper().tolist()
    clusters = data["cluster"].to_numpy()

    print("Question 1 -- can our features detect a shuffle?\n")
    print(f"{'feature group':<26}{'vs dinucleotide':>18}{'vs mononucleotide':>20}")
    dinuc = shuffled_control(real, rng, "dinucleotide")
    mono = shuffled_control(real, rng, "mononucleotide")
    d_auc = separability(real, dinuc, clusters)
    m_auc = separability(real, mono, clusters)
    for name in GROUPS:
        print(f"  {name:<24}{d_auc[name]:>18.3f}{m_auc[name]:>20.3f}")

    print("\n\nQuestion 2 -- does the model rank a real sequence above its shuffle?\n")
    n = len(data)
    delta = {c: np.full(n, np.nan) for c in CELL_TYPES}
    for train_idx, test_idx in grouped_folds(data):
        train = data.iloc[train_idx]
        held = data.iloc[test_idx]
        paired = pd.DataFrame(
            {
                "guid": np.concatenate([held["guid"], held["guid"] + "__shuf"]),
                "sequence": [real[i] for i in test_idx] + [dinuc[i] for i in test_idx],
                "cluster": np.concatenate([held["cluster"], held["cluster"]]),
            }
        )
        predicted = predict_fn(train, paired).set_index("guid")
        for cell in CELL_TYPES:
            r = np.log2(predicted.loc[held["guid"], f"rel_{cell}"].to_numpy(float))
            s = np.log2(predicted.loc[held["guid"] + "__shuf", f"rel_{cell}"].to_numpy(float))
            delta[cell][test_idx] = r - s

    print(f"{'cell':<9}{'mean log2 real - shuffled':>28}{'% real higher':>16}")
    for cell in CELL_TYPES:
        d = delta[cell][~np.isnan(delta[cell])]
        print(f"{cell:<9}{d.mean():>28.4f}{np.mean(d > 0):>15.1%}")

    print("\n  among sequences that are genuinely active:")
    for cell in CELL_TYPES:
        active = (data[f"log2_{cell}"].to_numpy(float) > 0) & ~np.isnan(delta[cell])
        d = delta[cell][active]
        print(f"  {cell:<9}n={active.sum():<6}mean {d.mean():+.4f}   real higher {np.mean(d > 0):.1%}")

    out = Path(__file__).resolve().parents[1] / "work" / "shuffle_deltas.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame({"guid": data["guid"], **{f"delta_{c}": delta[c] for c in CELL_TYPES}}).to_csv(
        out, index=False
    )
    print(f"\nwrote per-sequence deltas to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
