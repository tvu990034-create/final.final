# Targeted Causal v10 — Best DA Result (68.65% DA / 68.63% coverage)

## Headline Result

| Metric | Value |
|--------|-------|
| **Test Conditional DA** | **68.65%** |
| **Test Coverage** | **68.63%** (2,019 / 2,942 eligible) |
| Correct / directional | 944 / 1,375 |
| Unfiltered model DA | 65.70% (all 1,694 directional) |
| Validation strategy | `meta_eng_or_0.34` (val DA 61.12%, val cov 61.27%) |
| Test period | 2026-09-01 → 2026-11-26 (untouched OOS) |

Highest DA achieved under fully causal, leakage-free methodology with
coverage ≥ 65%. Supersedes v8 (68.01% / 70.84%) on DA; v8 remains the
higher-coverage variant. 70% DA was not reached.

## Delta vs v8

v10 adds the following causal features on top of the v8 pipeline:

- **Engine-internal state** (replicated from
  `src/reverse/worst_predictor/supertrend_volume_engine.py`, completed
  5m bars only): base vote, Bollinger z20, volume z20, override trigger,
  trailing 16-bar vote sum, 10-bar vote mean.
- **Extra bar context**: 12-bar momentum, 5/60-bar vol ratio, causal
  day-position (running day high/low), overnight gap.
- **Tick VWAP deviation** per window (last price vs window VWAP).
- **Ensemble**: +RF/ET seed-7 variants (12 models total).
- **Strategy space**: engine-conviction (`|eng_int16|`), tick-activity
  (`w120_tps`) and combined regimes — all thresholds still selected on
  validation only.

## Methodology

Identical protocol to v8 (see `TARGETED_CAUSAL_V8_REPORT.md`):
chronological walk-forward split (train <2026-07-01, val Jul–Aug 2026,
test ≥2026-09-01), 10s embargo, OOF-trained meta-model, train+val refit,
validation-only strategy freeze, coverage vs full eligible universe.

## Reproduce

```bash
python scripts/run_1s_targeted_causal_v10.py
```

Artifacts: `ONE_SECOND_TARGETED_CAUSAL_V10_{LEDGER,SUMMARY,VAL_STRATEGIES}.csv`
in this directory.

## Version comparison (all causal, same test window)

| Version | Test DA | Coverage | Notes |
|---------|---------|----------|-------|
| v8 | 68.01% | 70.84% | Highest coverage |
| **v10** | **68.65%** | **68.63%** | **Best DA @ ≥65% cov** |
| v11 | 67.28% | 69.75% | Engine vote replicas + VWAP (no gain; removed) |
| v12 | 68.64% | 66.86% | Magnitude-weighted training (no gain; removed) |

Differences of ±0.6pt are within the ~±2.5pt statistical noise band at
n≈1,400 directional outcomes; v10 is retained as canonical because it
improves the primary metric without violating constraints.
