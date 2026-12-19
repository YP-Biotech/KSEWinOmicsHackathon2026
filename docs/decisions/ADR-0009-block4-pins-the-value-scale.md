# ADR-0009 — Block 4 pins the value scale; reparameterisation is closed

- **Status:** proposed
- **Date:** 2026-12-19
- **Owner:** Andris
- **Affects:** anything that post-processes predictions; generalises ADR-0004

## Context

ADR-0004 established that a per-cell-type scale costs block 4 more than it gains on block 3. Four
further attempts have since hit the same wall from different directions, and EXP-009 shows they are
one phenomenon rather than four coincidences.

One submitted number per sequence per cell type serves blocks 1, 2 and 4. Blocks 1 and 2 read only
its **ordering within a cell type**; block 4 reads the **difference between cell types**, so it is
the only block sensitive to the relative scale of the three columns. Any per-cell-type
transformation that helps the first two therefore perturbs Δlog2 non-uniformly and is charged to
block 4.

Measured exchange rates, every one negative:

| Transformation | Gain | Block 4 cost | Net |
|---|---|---|---|
| Oracle per-cell affine (ADR-0004) | ≤ 0.6 | −4.59 | **−4.0** |
| Shrinkage-optimal per-cell scale (ADR-0004) | ≤ 1.0 | −2.28 | **−1.3** |
| Dedicated block-1 classifier (`cb_clf_hs`) | +0.18 | −4.4 | **−4.2** |
| Rank-space blending (EXP-009) | +0.33 | −1.28 | **−0.94** |

## Options

| Option | For | Against |
|---|---|---|
| A. Keep trying reparameterisations case by case | each looks cheap in isolation | four measured losses; every new attempt also adds selection bias to a pool already carrying −0.19 |
| B. Close the family by decision, and spend remaining effort on new information | stops the team re-deriving the same loss | risks closing a variant that would have worked |

## Decision

**Option B.** The following are closed and do not need re-measuring:

- per-cell-type affine calibration, shrinkage or rank mapping of the submitted values;
- per-cell-type model routing (oracle ceiling +0.273 on the test fold — EXP-009);
- a separate classifier for block 1 reconciled into the submitted number;
- any further gate reparameterisation of the existing stage-1/stage-2 components.

A **single global** scale with per-cell *shifts* stays the one permitted post-processing, exactly
as ADR-0004 specifies: shifts cancel inside a cell-type pair, so block 4 does not see them.

To reopen any of the above, show a measurement where block 4 does **not** pay for the gain.

## Consequences

- The score now moves only with new information: pretrained RNA-LM embeddings, or domain-level
  structure features. Both are named in EXP-009.
- This is also a presentation result, and a strong one: the scoring function couples the blocks
  through one number, we measured the coupling four independent ways, and it bounds what any model
  of this shape can reach. That is a limitation we can demonstrate rather than concede.
- Risk accepted: a cleverer reconciliation may exist and this discourages looking for it. The
  reopening condition above is deliberately cheap to satisfy.

## How we will know if this was wrong

If anyone produces a reparameterisation whose block-4 score is flat or up while block 1 or 2 rises,
this record is wrong and should be superseded immediately. Four attempts have not.
