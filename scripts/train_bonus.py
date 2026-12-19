#!/usr/bin/env python3
"""Measure the single-cell-type specialists and fit their output scales.

The bonus task (ADR-0006 item 3, up to 9 points) asks for a model trained on
one organizer-specified cell type only, scored on blocks 1-3 with the
discrimination block dropped. We do not know which cell type they will name, so
this measures all three.

    python scripts/train_bonus.py              # measure, report, do not write
    python scripts/train_bonus.py --write      # also write configs/bonus_config.json

The scale is fitted on out-of-fold predictions, which is honest here in a way
it would not normally be: blocks 1 and 2 are invariant to it, and block 3 reads
0 on training data under the published R_hi at any scale. So no number this
script reports can be inflated by the fit. See `ires.models.specialist`.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.models.specialist import (  # noqa: E402
    CONFIG_PATH,
    fit_scale,
    rescale,
    specialist,
    training_rows,
)
from ires.models.structure_specialists import GLOBAL_SCALE  # noqa: E402
from ires.scoring import BONUS_POINTS, CELL_TYPES, KAPPA, bonus_score  # noqa: E402
from ires.validation import SEED, grouped_folds  # noqa: E402


def out_of_fold(data: pd.DataFrame, cell: str, *, verbose: bool = True) -> np.ndarray:
    """Out-of-fold log2 predictions for one cell type, at the default scale."""
    predict = specialist(cell)
    oof = np.full(len(data), np.nan)

    for number, (train_idx, test_idx) in enumerate(grouped_folds(data), start=1):
        train, test = data.iloc[train_idx], data.iloc[test_idx]
        predicted = predict(train, test)
        oof[test_idx] = np.log2(predicted[f"rel_{cell}"].to_numpy(dtype=float))
        if verbose:
            print(f"  {cell} fold {number}/5 done", file=sys.stderr, flush=True)
    return oof


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write configs/bonus_config.json")
    parser.add_argument("--cell", choices=CELL_TYPES, help="measure one cell type only")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=UserWarning)
    data = load_train()
    cells = [args.cell] if args.cell else list(CELL_TYPES)
    print(f"seed {SEED} | {len(data)} rows | cells {cells}", file=sys.stderr)

    scales: dict[str, float] = {}
    report: list[dict[str, object]] = []

    for cell in cells:
        permitted = training_rows(data, cell)
        print(
            f"\n{cell}: {len(permitted)} permitted training rows "
            f"({len(data) - len(permitted)} unmeasured, excluded)",
            file=sys.stderr,
        )
        oof = out_of_fold(data, cell)
        truth = data[f"log2_{cell}"].to_numpy(dtype=float)

        at_default = bonus_score(truth, oof, cell)
        fitted = fit_scale(truth, oof, cell)
        at_fitted = bonus_score(truth, rescale(oof, cell, frm=GLOBAL_SCALE, to=fitted), cell)
        scales[cell] = fitted

        print(f"  default scale {GLOBAL_SCALE:.3f}: {at_default}", file=sys.stderr)
        print(f"  fitted  scale {fitted:.3f}: {at_fitted}", file=sys.stderr)

        active = truth > 0
        rmse_default = float(
            np.sqrt(np.nanmean((oof[active] - truth[active]) ** 2))
        )
        rescaled = rescale(oof, cell, frm=GLOBAL_SCALE, to=fitted)
        rmse_fitted = float(np.sqrt(np.nanmean((rescaled[active] - truth[active]) ** 2)))
        print(
            f"  RMSE on actives {rmse_default:.4f} -> {rmse_fitted:.4f} "
            f"(R_hi {at_default.detail['r_hi']:.4f}, kappa {KAPPA[cell]:.4f})",
            file=sys.stderr,
        )

        report.append(
            {
                "cell": cell,
                "n_permitted": len(permitted),
                "auprc": float(at_default.detail["auprc"]),
                "rho": float(at_default.detail["rho"]),
                "accuracy": at_fitted.accuracy,
                "rank": at_fitted.rank,
                "magnitude": at_fitted.magnitude,
                "bonus_total": at_fitted.total,
                "rmse_default": rmse_default,
                "rmse_fitted": rmse_fitted,
                "scale": fitted,
            }
        )

    frame = pd.DataFrame(report).set_index("cell")
    print("\n" + frame.to_string(float_format=lambda v: f"{v:.4f}"), file=sys.stderr)
    print(
        f"\nbonus if they name the best cell: {frame['bonus_total'].max():.2f} "
        f"/ {3 * BONUS_POINTS:.0f}; worst: {frame['bonus_total'].min():.2f}; "
        f"mean {frame['bonus_total'].mean():.2f}",
        file=sys.stderr,
    )

    if args.write:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
        existing.setdefault("scales", {}).update(scales)
        existing["seed"] = SEED
        existing["note"] = (
            "Per-cell output scales for the bonus task, fitted in closed form on "
            "out-of-fold actives. Free here because the bonus has no block 4; "
            "per-cell scales cost 2.28 on block 4 in the main task (ADR-0004)."
        )
        CONFIG_PATH.write_text(json.dumps(existing, indent=2) + "\n")
        print(f"wrote {CONFIG_PATH}", file=sys.stderr)
    else:
        print("\n(no --write, so configs/bonus_config.json is unchanged)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
