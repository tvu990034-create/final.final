# Horizon Sweep — v15 pipeline at 5s → 15m labels

**Date**: 2026-12-16/17 · **Script**: `scripts/run_horizon_v15.py` (v15 + `HORIZON_S` env)
**Question**: does the 1s directional edge survive longer horizons?

## Method

Identical to canonical v15 (70.02% DA / 56.19% cov): same engine decisions,
same causal multi-window features, same validation-only strategy search,
same test window (post-2026-09-01). Only the label horizon changes:
`match_one_second_price(..., horizon_ns=HORIZON_S * 1e9)`. Embargo scales
to `max(10s, horizon + 10s)` so label windows cannot leak across splits.
`LONG_FEATURES=1` adds horizon-scaled windows (H/4, H/2, H, 2H) and extends
causal lookback to 2×H.

## Results (test period, val-selected strategy)

| Horizon | DA % | Coverage % | Unfiltered DA % | Variant |
|---------|------|-----------|-----------------|---------|
| **1s (canonical v15)** | **70.02** | **56.19** | ~66 | baseline |
| 5s | 64.92 | 58.26 | 60.89 | base |
| 15s | 59.51 | 49.12 | 57.62 | base |
| 30s | 52.44 | 46.30 | 52.07 | base |
| 60s | 53.92 | 47.11 | 52.10 | base |
| 60s | 53.92 | 47.11 | 52.10 | +LONG_FEATURES (identical) |
| 300s (5m) | 53.91 | 53.33 | 52.64 | base |
| 300s (5m) | **55.27** | 47.65 | 53.19 | +LONG_FEATURES |
| 900s (15m) | 53.56 | 45.34 | 52.32 | base |
| 900s (15m) | — | — | — | +LONG_FEATURES **OOM/crash** (30-min lookback × 44k decisions exceeded RAM; ~12h runtime) |

Artifacts: `test_data/reports/HORIZON{5,15,30,60,300,900}_*` and
`HORIZON{60,300}LF_*` (ledger / val strategies / summary CSVs).

## Findings

1. **Monotone DA decay with horizon**: 70.0 → 64.9 → 59.5 → ~53 by 30s.
   The engine's edge is a sub-5s microstructure phenomenon; by 30s the
   unfiltered model is at chance (52.1%).
2. **Coverage does not rescue DA**: even at ~53% coverage the selective
   filter cannot lift DA meaningfully — the ranking has no signal to
   exploit at long horizons.
3. **LONG_FEATURES helps only marginally**: +1.4pt DA at 300s but −5.7pt
   coverage; identical at 60s; infeasible at 900s (resource limit).
   Feature timescale matching is not the bottleneck — there is no
   learnable signal at these horizons on tick+5m-bar data.
4. **Conclusion**: 1s is the only horizon where this pipeline produces a
   usable directional edge. Longer-horizon VN30F prediction needs
   different information (e.g., order-book imbalance, cross-asset
   leads) — not more of the same features.

## Reproduce

```bash
HORIZON_S=300 python scripts/run_horizon_v15.py            # base
HORIZON_S=300 LONG_FEATURES=1 python scripts/run_horizon_v15.py  # LF
```

Each run ~8–15 min (900s+LF much longer / OOM on 16GB-class machines).
