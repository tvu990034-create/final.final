# Frozen Forward Evaluation — v15 artifact on unseen data

Response to independent audit findings. This run freezes **everything**
(model, meta-model, scalers, threshold) and evaluates once on data that
post-dates the committed benchmark window.

## What was frozen

| Component | Frozen value |
|-----------|--------------|
| Direction ensemble | 12 models trained on directional rows, train+val (<2026-09-01) |
| Meta ensemble | HGB+RF+ET trained on train+val OOF stack |
| Scalers | fit on train+val only; **OOF fold scalers now fit per-fold** (audit fix) |
| Threshold | `tau = 0.433732` = quantile(0.325) of the **validation-period** `0.5·meta_conf + 0.5·conf_dir` score — an absolute constant, never recomputed on test/forward data |
| Strategy | `rcomb_0.650` → `score >= tau` (no quantile on scored frame) |

## Forward window

- Data: `data/raw/VN30F1M_5m_test.csv` rows after the primary file's
  last bar close → **2026-11-27, 02:00–04:20 UTC** (29 five-minute bars,
  morning session; the only market data newer than the benchmark).
- Tick files: `VN30F2612_20261126/20261127.csv.gz` (present in archive).
- **Nothing was retrained on this period.**

## Result

| Metric | Value |
|--------|-------|
| Eligible decisions | 30 |
| Matched decisions | 29 |
| Covered (score ≥ τ) | 18 (60.0%) |
| Directional outcomes | 11 |
| **Conditional DA** | **90.91%** (10/11 correct) |
| Unfiltered model DA | 88.24% (15/17) |

## Honest interpretation

- **This is a real untouched forward check** — the strongest evidence
  the repo can currently offer — but **n = 11 directional outcomes is
  far too small for statistical significance** (95% CI ≈ 59–100%).
- The point estimate is consistent with the 70% claim, not proof of it.
- The forward window is ~1 trading session; regime coverage is nil.
- To accumulate real forward evidence, the pipeline should be run
  prospectively as new bars/ticks arrive (the repo now supports this:
  append newer bars to `VN30F1M_5m_test.csv` and newer ticks to
  `external/data/data/`).

## Audit fixes implemented in this script

1. **Absolute threshold**: rank-fraction strategies previously computed
   `score.quantile(1−f)` on whatever frame they were applied to —
   including test. Here τ is a scalar frozen on validation only.
2. **OOF scaler leakage**: `StandardScaler` was fit once on all of
   `Xtr_d`/`Xall_d` and applied inside CV folds (mild in-sample
   preprocessing). Now fit per-fold on fold-train rows only.
3. **Data acquisition**: `scripts/fetch_manifest_ticks.py` downloads
   every file in `MANIFEST.csv` from `source_url` into the exact
   `external/data/data/<year>/` layout the pipeline expects, with
   sha256 verification.

## Reproduce

```bash
python scripts/fetch_manifest_ticks.py   # if tick data absent
python scripts/run_1s_frozen_forward.py  # ~15 min
```

Artifacts: `ONE_SECOND_FROZEN_FORWARD_{LEDGER,SUMMARY,VAL_STRATEGIES}.csv`.
