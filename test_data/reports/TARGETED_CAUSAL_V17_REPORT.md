# Targeted Causal v17 — Microstructure Features Variant

Goal (research loop): ≥80% OOS coverage AND ≥70% OOS DA simultaneously.

## Result (test window, post-2026-09-01)

| Metric | v17 | v16 | Target |
|--------|-----|-----|--------|
| Conditional DA | 66.13% | 66.19% | ≥70% FAIL |
| Coverage | **85.45%** | 81.27% | ≥80% PASS |
| Unfiltered DA | 66.00% | 65.70% | — |

New causal features added (all strictly pre-decision):
0.5s/1s tick windows, last-tick volume surprise, big-trade concentration,
inter-arrival CV/mean, last-3-tick signed volume, tick-return autocorrelation,
Amihud-style price impact (30s return per signed volume).

Unfiltered DA improved +0.3pt (65.70→66.00) but selective DA at ~85%
coverage is unchanged — the ranking, not the feature count, is the
bottleneck.

## Feasibility analysis (why the joint target is unreachable here)

Coverage ≥80% forces covering ≥92.5% of matchable decisions, i.e. ~89% of
directional rows. Required math: with overall directional accuracy ~66%,
the excluded bottom ~11% would need ~17% accuracy to lift the covered set
to 70%. Observed bottom-decile accuracy by meta-confidence rank is
**57.6%** (top decile 80.6%) — the ranking is real but far too weak.

Flat outcomes (33% of rows) are DA-excluded but coverage-counted; covering
them preferentially cannot help because coverage is already near the
matchability cap (86.5%) — there is no budget left to be selective.

## Evidence audit

`V17_EVIDENCE_AUDIT.md`: 95% CI [63.84%, 68.45%]; execution-cost sim
negative-net under stated assumptions.

## Status

v15 (70.02% / 56.19%) remains the canonical ≥70% result. The joint
80%/70% target is documented as infeasible on this dataset with causal
tick+5m-bar features at 1s horizon.
