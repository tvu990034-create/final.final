# Targeted Causal v16 — High-Coverage Variant

Goal: maintain ≥70% conditional DA while raising coverage to ≥80%.

## Result (test window, post-2026-09-01)

| Metric | v16 | Target | Verdict |
|--------|-----|--------|---------|
| Conditional DA | **66.19%** (1,065/1,609 directional) | ≥70% | FAIL |
| Coverage | **81.27%** (2,391/2,942 eligible) | ≥80% | PASS |
| Unfiltered DA | 65.70% | — | reference |

Selected strategy: `rmeta_0.940` — keep top-94% of matched decisions by
meta-confidence rank (validation-only rule: max val DA among
val-coverage ≥ 0.74; val DA 59.61% / val cov 74.89%).

## Why 70% DA @ 80% coverage is not reachable here

- The unfiltered model ceiling is ~65.7% DA; at ~81% coverage the
  abstention filter adds only ~0.5 pt (66.19% vs 65.70%).
- The validation frontier is flat: best val DA at coverage ≥0.74 is
  ~59.6% across all ~1,500 evaluated strategies — there is no hidden
  operating point.
- Coverage is capped by tick-match availability: 2,544/2,942 eligible
  decisions are matchable (86.5% max); 81.27% is already near the cap.
- v15 remains the canonical ≥70% result (70.02% / 56.19%). The two
  targets are mutually exclusive on this dataset — documented frontier:

| Variant | DA % | Coverage % |
|---------|------|------------|
| v15 | 70.02 | 56.19 |
| v16 | 66.19 | 81.27 |

## Evidence audit

`V16_EVIDENCE_AUDIT.md`: 95% CI (date-cluster bootstrap) =
[63.84%, 68.61%]; baselines majority 53.48% / random 50%.
Execution-cost simulation remains negative-net under stated assumptions.

## Methodology compliance

Identical causal pipeline to v15 (same features, splits, 10 s embargo,
per-fold OOF scalers, val-only selection). Only the strategy grid
(rank fractions extended to f=0.995) and the selection rule changed.
Test window untouched until artifact freeze; threshold-free rank mask
applied once.
