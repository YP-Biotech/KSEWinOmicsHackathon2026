"""Shared code for the IRES screening pipeline.

Import from here rather than copying functions between notebooks:

    from ires.data import load_train
    from ires.scoring import score, constant_baseline
    from ires.validation import cross_validate, SEED
"""

from __future__ import annotations

__all__ = ["data", "scoring", "validation"]
