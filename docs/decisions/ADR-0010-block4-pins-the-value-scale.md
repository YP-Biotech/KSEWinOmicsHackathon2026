# ADR-0010 — Block 4 pins the value scale; reparameterisation is closed

- **Status:** accepted
- **Date:** 2026-12-19
- **Owner:** Andris
- **Affects:** anything that post-processes predictions; generalises ADR-0004

## Context

ADR-0004 established that a per-cell-type scale costs block 4 more than it gains on block 3. Four
further attempts have since hit the same wall from different directions, and EXP-012 shows they are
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
| Rank-space blending (EXP-012) | +0.33 | −1.28 | **−0.94** |

## Independent confirmation from the main line

Arrived at from the other direction while this branch was being written.
[EXP-010](../experiments/EXP-010-decomposed-architecture.md) built the decomposed architecture,
measured it at **33.11 against 35.72**, and found the same wall: *"it is missing information, and
no reorganisation of sequence-only features will supply it."* Its rank-blend rescue tops out at
**+0.16**, inside a fold sd of ~1.0 and chosen on the same out-of-fold predictions — the same
shape of result as the rank-space blend below.

[EXP-008](../experiments/EXP-008-headroom.md) adds the accounting this record lacked: block 4's
shortfall is almost entirely the myotube/T-cell pair, worth **+2.89**, and a point of hepatocyte
AUPRC is worth twice a point of myotube AUPRC because of the `1/(1 - π)` factor. Two routes, one
conclusion, which is why this is proposed as a closed family rather than another negative result.

## Options

| Option | For | Against |
|---|---|---|
| A. Keep trying reparameterisations case by case | each looks cheap in isolation | four measured losses; every new attempt also adds selection bias to a pool already carrying −0.19 |
| B. Close the family by decision, and spend remaining effort on new information | stops the team re-deriving the same loss | risks closing a variant that would have worked |

## Decision

**Option B.** The following are closed and do not need re-measuring:

- per-cell-type affine calibration, shrinkage or rank mapping of the submitted values;
- per-cell-type model routing (oracle ceiling +0.273 on the test fold — EXP-012);
- a separate classifier for block 1 reconciled into the submitted number;
- any further gate reparameterisation of the existing stage-1/stage-2 components.

A **single global** scale with per-cell *shifts* stays the one permitted post-processing, exactly
as ADR-0004 specifies: shifts cancel inside a cell-type pair, so block 4 does not see them.

To reopen any of the above, show a measurement where block 4 does **not** pay for the gain.

## Consequences

- The score now moves only with new information. Three candidates, not two: pretrained RNA-LM
  embeddings (**now closed** — EXP-013 refuted them), domain-level structure features (Marko's),
  and **ITAF expression interactions** ([ADR-0008](ADR-0008-itaf-expression-features.md), written
  on main while this branch was open). The third is the one this record's logic most directly
  points to: a feature of the form motif count x that factor's expression in a cell type differs
  per cell type for the same sequence by construction, and is therefore the only proposed family
  that adds information block 4 can read, rather than redistributing what we already have.
- This is also a presentation result, and a strong one: the scoring function couples the blocks
  through one number, we measured the coupling four independent ways, and it bounds what any model
  of this shape can reach. That is a limitation we can demonstrate rather than concede.
- Risk accepted: a cleverer reconciliation may exist and this discourages looking for it. The
  reopening condition above is deliberately cheap to satisfy.

## How we will know if this was wrong

If anyone produces a reparameterisation whose block-4 score is flat or up while block 1 or 2 rises,
this record is wrong and should be superseded immediately. Four attempts have not.

## Review (Ivan, 2026-12-19)

**Accepted.** This is the strongest record on the branch, and it arrived at the same wall I hit from
the other side on the same day — EXP-010 built the decomposed architecture to attack block 4 and
lost 2.6 points, concluding it is missing information rather than a modelling failure. Two routes,
one conclusion, measured independently, is worth considerably more than either alone.

One scope note, which does not change the decision. The exchange-rate table mixes measurements from
different harnesses: the rank-space blend row comes from the `two_stage` pipeline at a 34.17
baseline, while ADR-0004's rows were measured on the tuned configuration. The *direction* is
identical in all four and the argument rests on sign, not magnitude, so the conclusion stands —
but anyone quoting the specific numbers in the presentation should quote them against their own
baselines, not as one table.

The reopening condition is the right one and is deliberately cheap. I have not met it.
