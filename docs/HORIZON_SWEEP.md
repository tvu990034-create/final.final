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
| 300s (5m) | 54.11 | 50.03 | 53.95 | +LONG_FEATURES+REGIME |
| 900s (15m) | **56.03** | 45.34 | 52.91 | +LONG_FEATURES+REGIME |
| 5s | 64.31 | 56.08 | 61.72 | +REGIME |
| 15s | 59.98 | 48.23 | 57.27 | +REGIME |
| 30s | 54.58 | 47.31 | 53.36 | +REGIME |
| 60s | 53.47 | 45.00 | 52.56 | +REGIME |

Artifacts: `test_data/reports/HORIZON{5,15,30,60,300,900}_*`,
`HORIZON{60,300}LF_*`, `HORIZON{5,15,30,60}RG_*`,
`HORIZON{300,900}LFRG_*` (ledger / val strategies / summary CSVs).

## Best result per horizon (all variants)

| Horizon | Best DA % | Best coverage % | Variant |
|---------|-----------|-----------------|---------|
| 1s | 70.02 | 56.19 | v15 canonical |
| 5s | 64.92 | 58.26 | base |
| 15s | 59.98 | 48.23 | +REGIME |
| 30s | 54.58 | 47.31 | +REGIME |
| 60s | 53.92 | 47.11 | base/+LF |
| 300s | 55.27 | 47.65 | +LF |
| 900s | 56.03 | 45.34 | +LF+REGIME |

## Round 3: predicted-move-size gating (PMAG)

Added a magnitude head (HGB regressor: causal features -> predicted |move|
in bps, refit on all pre-test data) and 90 move-gated strategies
(`pmag<q>_<t>`, `pmagdir<q>_<t>`: confidence threshold AND predicted move
>= q bps) to the validation strategy search. Rerun of all 7 modes:

**No pmag strategy won on validation at any horizon** — every mode
re-selected its previous best strategy with identical test DA/coverage.
Predicted move size does not separate directionally-predictable rows
ex-ante, consistent with the deadband post-hoc analysis (DA rises with
|move| only at 1-15s on tiny samples, and is flat ~55% at >=300s).

No configuration approaches the 1s result; the gap is ~14pt at best.

## Round 4-5: per-horizon customized approaches

Different horizons were given different methods:

- **15s/30s/60s**: added 1-minute bar context features resampled from
  ticks (`BAR1M=1`, prefix `m1_`: ret/range/momentum/vol/pos/day_pos/
  gap/tick-intensity at 1m granularity — between tick windows and 5m bars)
- **300s/900s**: dedicated bar-level pipeline `scripts/run_mode_bars.py`
  — every 5m bar is a sample (~5.6x more training rows than
  engine-signal decisions), close-to-close labels over k=1/3 bars, pure
  bar features, no tick matching

Results vs incumbent champions:

| Mode | Customized DA/cov | Champion DA/cov | Verdict |
|------|-------------------|-----------------|---------|
| 15s (+M1) | 59.58 / 49.69 | 59.98 / 48.23 | wash |
| 30s (+M1) | 52.59 / 46.30 | 54.58 / 47.31 | worse |
| 60s (+M1) | 52.88 / 45.00 | 53.92 / 47.11 | worse |
| 300s (bars) | 52.87 / 49.00 | 55.27 / 47.65 | worse |
| 900s (bars) | 51.41 / 100.0 | 56.03 / 45.34 | worse |

Bar-level models with 5.6x more data still lose to tick microstructure
features — tick-level information carries real signal even at 5-15m
horizons. The champion configuration per mode is unchanged.

## Final 3-mode configuration (2026-12-17)

Scope reduced to 3 modes, each a dedicated script:

| Mode | Script | Config | Test DA / Coverage |
|------|--------|--------|--------------------|
| 1s | `scripts/run_mode_1s.py` | v15 default | 70.02% / 56.19% |
| 1min | `scripts/run_mode_60s.py` | VAL_DA_MIN=68, VAL_COV_MIN=0.05 | 61.36% / 4.59% |
| 10min | `scripts/run_mode_600s.py` | +LONG_FEATURES+REGIME, VAL_DA_MIN=68, VAL_COV_MIN=0.05 | 55.03% / 5.10% |

Notes:
- 60s: pmag move-size gating (`pmagdir4.0_0.60`) is the winning
  strategy; val frontier caps ~66% DA at ~3% coverage, so 70% DA is
  unreachable at any usable coverage on this data.
- 600s: `ret_0.60` (recent-move gated) won on validation; LF+RG
  features. First run of this horizon.
- Bug fixed during this round: `pmagag` strategy parsing — `"ag" in
  head` matched the "ag" inside "pmag", misrouting all pmag* masks to
  the agree-branch (produced a spurious 50%/0.14% result before fix).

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
4. **LONG_FEATURES + REGIME features** (Kaufman efficiency ratio
   bar_er3/6/12 + vol-of-vol, `REGIME_FEATURES=1`): best long-horizon
   results are 56.03% DA (900s) and 55.27% DA (300s) — still ~14pt below
   the 1s canonical and far below usable. Regime gating does not create
   signal that isn't there.
5. **Conclusion**: 1s is the only horizon where this pipeline produces a
   usable directional edge. Longer-horizon VN30F prediction needs
   different information (e.g., order-book imbalance, cross-asset
   leads) — not more of the same features. Prior art agrees: the
   vnindex 5m audit found no individual-equation edge (best WR+ ~49%)
   and attributed its ~60% ML result to overfitting.

## Reproduce

```bash
HORIZON_S=300 python scripts/run_horizon_v15.py            # base
HORIZON_S=300 LONG_FEATURES=1 python scripts/run_horizon_v15.py  # LF
```

Each run ~8–15 min (900s+LF much longer / OOM on 16GB-class machines).
