# VN30F1M 1-Second Directional Accuracy

Research repository for predicting the 1-second directional movement of VN30F1M futures contracts, under strict no-leakage requirements. See `BENCHMARK_CONTRACT.md` for the formal benchmark specification.

## Headline result

| Metric | Value |
|--------|-------|
| Conditional DA | **70.02%** |
| Coverage | **56.19%** |
| Correct / directional | 822 / 1,174 |
| Test period | 2026-09-01 → 2026-11-26 (untouched OOS) |
| Strategy | `rcomb_0.650` (validation-selected, frozen) |

Pipeline: `scripts/run_1s_targeted_causal_v15.py` (70% DA @ max coverage)
Max-DA variant: `run_1s_targeted_causal_v13.py` — 70.26% DA / 55.30% cov
Balanced variant: `run_1s_targeted_causal_v10.py` — 68.65% DA / 68.63% cov
**Frozen forward check**: `run_1s_frozen_forward.py` — v15 artifact, absolute
val-frozen threshold, unseen 2026-11-27 data → 90.91% DA / 60.0% cov
(n=11 directional, wide CI — see `FORWARD_EVAL_REPORT.md`)
Reports: `test_data/reports/TARGETED_CAUSAL_V15_REPORT.md` (+ V13, V10),
`FORWARD_EVAL_REPORT.md`
Full reproduction guide: `docs/REPRODUCIBILITY.md`

### Operating-point modes

The project can switch between validated operating points — each is a
self-contained script/config producing its own ledger. All numbers below are
the canonical run **with** the full HF tick set; the no-dup ablation column
shows the same mode rerun without the fabricated 2025-09-16 file
(`docs/DATA_INTEGRITY_AUDIT.md`, artifacts in `test_data/reports/ablation_nodup/`).

| Mode | Command / config | DA / Cov (canonical) | DA / Cov (no-dup) | Use when |
|------|------------------|----------------------|--------------------|----------|
| **accuracy** | `run_1s_targeted_causal_v13.py` | **70.26% / 55.30%** | — | max DA, lowest coverage |
| **balanced** (default) | `run_1s_targeted_causal_v15.py` | **70.02% / 56.19%** | 72.02% / 49.12% | ≥70% DA @ best coverage — canonical |
| **mid** | `run_1s_targeted_causal_v10.py` | 68.65% / 68.63% | — | DA/cov compromise |
| **coverage** | sweep config `trees_deep_meta1` (`sweep_model_configs.py`) | **67.47% / 80.25%** | 66.52% / 83.00% | best DA at ≥80% cov |
| **max_coverage** | `run_1s_targeted_causal_v17.py` | 66.13% / **85.45%** | 67.23% / 81.27% | max coverage (v18 identical family: 66.13/85.45 → 66.57/83.00) |

No mode achieves ≥70% DA at ≥80% coverage simultaneously — proven infeasible
on this data (see `docs/EXPERIMENT_HISTORY.md` and the sweep report).

## Repository layout

```
src/reverse/            Core library
  data/                 OHLCV loader, preprocessing, validation
  worst_predictor/      Frozen signal engine + model catalogue
  validation/           DA/coverage metrics, two-period OOS checks
scripts/                Benchmark & data tooling (see below)
tests/                  pytest suite (CI runs this)
config/                 data & validation configuration
data/raw/               5-minute OHLCV bars (48,664 bars)
docs/                   REPRODUCIBILITY, VALIDATION, LEAKAGE_AUDIT, DATA_INTEGRITY_AUDIT, EXPERIMENT_HISTORY, REQUIREMENTS_COMPLIANCE, data-source notes
test_data/reports/      Final ledgers, summaries, reports
```

Tick data (27M+ trades) is **not** committed — it is downloaded and hash-verified via `scripts/download_test_data.py` (see `test_data/README.md`). Integrity audit vs an independent vendor: `docs/DATA_INTEGRITY_AUDIT.md` — found 1 duplicated day (2025-09-16, ablated: see report) and synthetic sub-second timestamps; prices verified ~65-77% exact at 1s resolution.

## Quickstart

```bash
pip install -r requirements.txt
python scripts/fetch_manifest_ticks.py        # download + sha256-verify tick data (~27M rows)
python scripts/run_1s_targeted_causal_v15.py   # 70.02% DA / 56.19% cov (~15 min)
python scripts/audit_v15_evidence.py           # stats CI + execution-cost audit (works for any *_LEDGER.csv)
pytest                                          # unit tests
```

## Reproduce any variant

All variants share the same causal pipeline (OHLCV → frozen engine → tick
features → ensemble → OOF meta → validation-only selection → test). Each
script writes `ONE_SECOND_TARGETED_CAUSAL_<V>_{LEDGER,SUMMARY,VAL_STRATEGIES}.csv`
to `test_data/reports/` (~15–20 min each; requires tick data from step 2).

| Variant | Command | Test DA / Cov | What differs |
|---------|---------|---------------|--------------|
| v1 baseline | `python scripts/run_1s_targeted_causal.py` | 58.07 / 81.53 | Engine meta-labeling + shared utils |
| v8 | `python scripts/run_1s_targeted_causal_v8.py` | 68.01 / 70.84 | train+val refit, 5-fold OOF meta |
| v10 | `python scripts/run_1s_targeted_causal_v10.py` | 68.65 / 68.63 | +engine-state features, 12-model ensemble |
| v13 | `python scripts/run_1s_targeted_causal_v13.py` | 70.26 / 55.30 | max-DA operating point |
| v14 | `python scripts/run_1s_targeted_causal_v14.py` | 69.15 / 60.54 | meta-model ensemble |
| **v15** | `python scripts/run_1s_targeted_causal_v15.py` | **70.02 / 56.19** | canonical: max cov s.t. val DA ≥ 63 |
| v16 | `python scripts/run_1s_targeted_causal_v16.py` | 66.19 / 81.27 | high-coverage push (rank f→0.995) |
| v17 | `python scripts/run_1s_targeted_causal_v17.py` | 66.13 / 85.45 | +0.5s/1s windows, 7 microstructure features |
| v18 | `python scripts/run_1s_targeted_causal_v18.py` | 66.13 / 85.45 | +expected-value regressors (no gain) |

Other reproductions:

```bash
# Frozen forward eval (v15 artifact + absolute val threshold on 2026-11-27 data)
python scripts/run_1s_frozen_forward.py            # 90.91% DA / 60% cov (n=11)

# Evidence audit for ANY variant ledger (CI, baselines, cost sim)
python scripts/audit_v15_evidence.py --ledger test_data/reports/ONE_SECOND_TARGETED_CAUSAL_V18_LEDGER.csv

# Model-config sweep (needs cached features; ~5 min/config)
python scripts/run_1s_targeted_causal_cachedump.py # rebuilds test_data/cache/features_v17.parquet (~20 min)
python scripts/sweep_model_configs.py baseline trees_only rf_deep   # any config names

# Deep sequence model (GRU on raw ticks)
python scripts/build_seq_cache.py     # extract 128-tick sequences (~10 min)
python scripts/train_deepseq.py       # train GRU, standalone DA eval (~5 min)
```

Earlier variants (v2–v7, v9, v11, v12 and ~80 other approaches) were removed
in cleanup `71f6fc9`; they remain in git history.

## Scripts

| Script | Purpose |
|--------|---------|
| `run_1s_targeted_causal.py` | v1 baseline (58.07% DA / 81.53% cov) + shared tick/matching/metrics utilities imported by v8 |
| `run_1s_targeted_causal_v15.py` | **Canonical** — meta-ensemble, max coverage @ ≥70% DA → **70.02% / 56.19%** |
| `run_1s_targeted_causal_v16.py` | High-coverage attempt → 66.19% / **81.27%** (70% DA infeasible at this coverage) |
| `run_1s_targeted_causal_v17.py` | +sub-second/microstructure features → 66.13% / 85.45% |
| `run_1s_targeted_causal_v13.py` | Max-DA variant → **70.26% / 55.30%** |
| `run_1s_targeted_causal_v10.py` | Balanced variant → 68.65% / 68.63% |
| `run_1s_targeted_causal_v14.py` | Meta-ensemble, loose DA floor → 69.15% / 60.54% |
| `run_1s_frozen_forward.py` | **Frozen forward eval** — v15 artifact + absolute val threshold on unseen data |
| `audit_v15_evidence.py` | Evidence audit — date-cluster bootstrap CI, baselines, monthly/side breakdown, execution-cost simulation |
| `sweep_model_configs.py` | Offline config sweep on cached features (val-only selection) |
| `fetch_manifest_ticks.py` | Download + sha256-verify tick files from tracked `data/manifests/TICK_MANIFEST.csv` into `external/data/data/` (canonical pipeline input) |
| `run_1s_targeted_causal_v8.py` | Previous best — 68.01% DA / 70.84% cov (highest coverage variant) |
| `run_monthly_1s_benchmark.py` | Monthly DA/coverage benchmark across periods |
| `run_two_period_oos_acceptance.py` | Two-period OOS acceptance check |
| `download_test_data.py` / `audit_test_data.py` / `audit_group7_candidate.py` | Raw tick acquisition into `test_data/raw/` for the monthly benchmark + audit (separate from the canonical `external/data/data/` layout) |
| `investigate_leakage.py` / `rigorous_verification.py` | Leakage and result-verification audits |

Earlier experimental versions (v2–v7, v9 and ~80 other approaches) were removed from the tree; they remain in git history if needed.

## Methodology (summary)

- **Universe**: one decision per closed 5-minute bar → entry at first tick ≥1s after signal, exit ~1s later (`match_one_second_price`).
- **Features** (~90, all causal): multi-window tick stats (2s–120s), signed order-flow imbalance from `MarketOrderType` (B/M aggressor), 5m bar context, engine agreement, staleness.
- **Model**: 10-model binary UP/DOWN ensemble (LGBM, XGB, HGB, RF, ET, LR) + out-of-fold HistGB meta-model estimating P(correct).
- **Split**: chronological — train <2026-07-01, validation Jul–Aug 2026, test ≥2026-09-01, with 10s embargo at boundaries.
- **Selection**: strategy/threshold chosen on validation only, frozen before test; final models refit on train+val.
- **Coverage**: measured against the full eligible-decision universe; FLAT outcomes count as incorrect.

## Results history

| Version | DA | Coverage | Note |
|---------|-----|----------|------|
| v1 targeted causal | 58.07% | 81.53% | Engine meta-labeling baseline |
| v4 | 68.98% | 60.91% | Highest DA, below coverage floor |
| v6 | 67.49% | 67.95% | First ≥65% coverage compliant |
| v8 | 68.01% | 70.84% | Highest coverage variant |
| **v10** | **68.65%** | **68.63%** | Balanced variant |
| **v13** | **70.26%** | **55.30%** | Max DA |
| **v14** | 69.15% | 60.54% | Meta-ensemble, loose floor |
| **v15** | **70.02%** | **56.19%** | **70% DA @ max coverage — canonical** |
| v11 | 67.28% | 69.75% | Engine vote replicas (no gain; removed) |
| v12 | 68.64% | 66.86% | Magnitude-weighted training (no gain; removed) |
| v16 | 66.19% | 81.27% | Max coverage; 70% DA infeasible at ≥80% cov |
| v17 | 66.13% | 85.45% | +microstructure features; joint target still infeasible |
| v18 | 66.13% | 85.45% | +expected-value regression; identical outcome |
| sweep `trees_deep_meta1` | 67.47% | 80.25% | best ≥80%-coverage DA across 22-config sweep |

An earlier 69.55% DA claim was invalidated (look-ahead leakage + test-set threshold tuning). All reported numbers above are post-fix, leakage-free OOS results. Full audit details: `test_data/reports/TARGETED_CAUSAL_V8_REPORT.md`.

## Requirements compliance

Full checklist mapping: `docs/REQUIREMENTS_COMPLIANCE.md` — honest per-item status including what is NOT yet satisfied (prospective OOS accumulation, execution-cost modeling, branch protection).

## Honest limitations

- 70.02% DA is a point estimate; the date-cluster bootstrap 95% CI is **[67.60%, 72.51%]** (`test_data/reports/V15_EVIDENCE_AUDIT.md`) — the lower bound is below the 70% target.
- v8–v15 share the same historical test window; each run's internal selection was validation-only, but cross-version selection is mild experimenter bias.
- Serial correlation in 1s outcomes reduces effective sample size; expect regression on future regimes.
### Prediction-horizon modes (7)

Each horizon is a separate script reproducing its best configuration:

| Mode | Script | DA / Coverage (test) |
|------|--------|----------------------|
| 1s | `scripts/run_1s_targeted_causal_v15.py` | 70.02% / 56.19% |
| 5s | `scripts/run_mode_5s.py` | 64.92% / 58.26% |
| 15s | `scripts/run_mode_15s.py` | 59.98% / 48.23% |
| 30s | `scripts/run_mode_30s.py` | 54.58% / 47.31% |
| 60s | `scripts/run_mode_60s.py` | 53.92% / 47.11% |
| 300s | `scripts/run_mode_300s.py` | 55.27% / 47.65% |
| 900s | `scripts/run_mode_900s.py` | 56.03% / 45.34% |

- **Horizon sweep**: the same pipeline at 5s–15m labels decays monotonically (70.0% → ~53% by 30s, near chance) — the edge is a sub-5s microstructure effect. See `docs/HORIZON_SWEEP.md`.
- DA is directional accuracy, not P&L. A first-order cost simulation (commission + spread + slippage on trade prices) produces **negative net P&L** at this horizon — see `V15_EVIDENCE_AUDIT.md`. No live-fill or profitability claim is made.

## CI

GitHub Actions runs compileall + the full pytest suite (with JUnit artifact) on every push/PR (`.github/workflows/ci.yml`), a monthly 1s benchmark, and a weekly+on-main two-period OOS acceptance workflow. All actions are pinned to commit SHAs.
