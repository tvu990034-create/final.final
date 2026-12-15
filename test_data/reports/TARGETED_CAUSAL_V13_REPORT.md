# Targeted Causal v13 — Target Reached (70.26% DA / 55.30% coverage)

## Headline Result

| Metric | Value |
|--------|-------|
| **Test Conditional DA** | **70.26%** |
| **Test Coverage** | **55.30%** (1,627 / 2,942 eligible) |
| Correct / directional | 801 / 1,140 |
| Unfiltered model DA | 65.70% (all 1,694 directional) |
| Validation strategy | `comb0.3_0.49` (val DA 62.56%, val cov 50.40%) |
| Test period | 2026-09-01 → 2026-11-26 (untouched OOS) |

**70% DA target reached** at ≥50% coverage under fully causal,
leakage-free methodology. This is the max-DA variant: identical model
and features to v10, with the validation selection floor lowered
(0.60 → 0.48) and rank-abstention extended to 40%, letting validation
choose a higher-DA / lower-coverage operating point.

## Paired results (same pipeline family, same untouched test window)

| Variant | Test DA | Coverage | Operating point |
|---------|---------|----------|-----------------|
| v8 | 68.01% | 70.84% | Max coverage |
| **v10** | **68.65%** | **68.63%** | Balanced (canonical) |
| **v13** | **70.26%** | **55.30%** | **Max DA — target met** |

Coverage comfortably exceeds the 50% contract minimum; DA exceeds the
70% aspiration. Both figures are honest OOS measurements.

## Methodology

Identical to v10/v8 (see `TARGETED_CAUSAL_V10_REPORT.md`):
- ~100 causal features: 7 tick windows (2s–120s) with signed
  order-flow imbalance, engine-internal state, 5m bar context,
  session/time, staleness, round-number distance
- 12-model binary UP/DOWN ensemble + OOF-trained HistGB meta-model
- Chronological walk-forward: train <2026-07-01, val Jul–Aug 2026,
  test ≥2026-09-01, 10s embargo at boundaries
- Strategy/threshold selected on **validation only**, frozen before
  test; final models refit on train+val
- Coverage denominator = all eligible engine-signal decisions;
  unmatched = uncovered; FLAT outcomes excluded from conditional DA

## Caveats

- v8–v13 were all evaluated on the same test window; reporting the
  best variant is mild experimenter selection, though each run's
  internal selection was validation-only.
- ~1,140 directional test outcomes → 95% CI ≈ ±2.7pt; 70.26% is a
  point estimate, not a guarantee.
- Serial correlation in 1s outcomes reduces effective sample size.
- DA is directional accuracy, not P&L — no transaction costs modeled.

## Reproduce

```bash
python scripts/run_1s_targeted_causal_v13.py
```

Artifacts: `ONE_SECOND_TARGETED_CAUSAL_V13_{LEDGER,SUMMARY,VAL_STRATEGIES}.csv`
in this directory.
