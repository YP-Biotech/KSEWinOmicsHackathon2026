#!/usr/bin/env python3
"""Can two models be blended without the trade EXP-007 found?

EXP-007 established a hard constraint: one submitted number per sequence and
cell type serves all four blocks, so you cannot optimise block-1 ranking apart
from block-4 magnitudes. A dedicated classifier reached the best accuracy we
have seen and gave back 4.4 on discrimination.

That rules out *swapping* the detector. It does not rule out a small blend. If
one model ranks better for detection and another carries better magnitudes,

    final = base + weight · (rank(other) − ½) · spread(base)

nudges the ordering while leaving the magnitudes nearly intact. Whether the
curve is favourable near zero is an empirical question, and with out-of-fold
predictions cached for both models it costs seconds to answer rather than a
refit per point.

    python scripts/analyze_blend.py --base two_stage_struct_xgb --other decomposed
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.scoring import CELL_TYPES, score_arrays  # noqa: E402


def _load(model: str, data: pd.DataFrame) -> dict[str, np.ndarray]:
    path = Path("work") / f"oof_{model}.csv"
    if not path.exists():
        raise SystemExit(
            f"missing {path}; run scripts/analyze_headroom.py --model {model} first"
        )
    frame = pd.read_csv(path)
    if list(frame["guid"].astype(str)) != list(data["guid"].astype(str)):
        raise SystemExit(f"{path} is not in the training file's row order")
    return {c: frame[f"oof_log2_{c}"].to_numpy(float) for c in CELL_TYPES}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="two_stage_struct_xgb")
    parser.add_argument("--other", default="decomposed")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")

    data = load_train()
    truth = {c: data[f"log2_{c}"].to_numpy(float) for c in CELL_TYPES}
    base, other = _load(args.base, data), _load(args.other, data)

    # Rank-normalise the other model per cell type, so the blend weight means
    # the same thing everywhere regardless of each model's output scale.
    ranked = {}
    for c in CELL_TYPES:
        v = other[c]
        ok = np.isfinite(v)
        r = np.full(len(v), 0.5)
        r[ok] = (stats.rankdata(v[ok]) - 0.5) / ok.sum()
        ranked[c] = r
    spread = {c: float(np.nanstd(base[c])) for c in CELL_TYPES}

    print(f"base  {args.base}\nother {args.other}\n", file=sys.stderr)
    print(f"{'weight':>7}{'B1':>7}{'B2':>7}{'B3':>7}{'B4':>7}{'total':>8}{'vs base':>9}",
          file=sys.stderr)

    reference = score_arrays(truth, base)
    best = (0.0, reference.total)
    for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0):
        blended = {c: base[c] + w * (ranked[c] - 0.5) * spread[c] for c in CELL_TYPES}
        s = score_arrays(truth, blended)
        flag = "  <-- best" if s.total > best[1] else ""
        if s.total > best[1]:
            best = (w, s.total)
        print(f"{w:>7.2f}{s.s1:>7.2f}{s.s2:>7.2f}{s.s3:>7.2f}{s.s4:>7.2f}"
              f"{s.total:>8.2f}{s.total - reference.total:>+9.2f}{flag}", file=sys.stderr)

    print(f"\nbest weight {best[0]:.2f} -> {best[1]:.2f} "
          f"({best[1] - reference.total:+.2f} against {args.base} alone)", file=sys.stderr)

    if best[0] > 0:
        blended = {c: base[c] + best[0] * (ranked[c] - 0.5) * spread[c] for c in CELL_TYPES}
        s = score_arrays(truth, blended)
        print("\nper-pair ρ(Δlog2) at the best weight:", file=sys.stderr)
        for (a, b), rho in s.per_pair.items():
            was = reference.per_pair[(a, b)]
            print(f"  {a + '/' + b:<16}{was:>8.4f} -> {rho:<8.4f} ({rho - was:+.4f})",
                  file=sys.stderr)
        print("\nNote: this weight was chosen on the same out-of-fold predictions the",
              file=sys.stderr)
        print("score is read from. One parameter, so the bias is small, but it is not",
              file=sys.stderr)
        print("zero -- confirm with a nested sweep before putting it in the status table.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
