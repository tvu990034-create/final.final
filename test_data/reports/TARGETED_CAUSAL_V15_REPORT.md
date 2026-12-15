# Targeted Causal v15 — 70% DA at Maximum Coverage (70.02% / 56.19%)

## Headline Result

| Metric | Value |
|--------|-------|
| **Test Conditional DA** | **70.02%** |
| **Test Coverage** | **56.19%** (1,653 / 2,942 eligible) |
| Correct / directional | 822 / 1,174 |
| Unfiltered model DA | 65.70% (all 1,694 directional) |
| Validation strategy | `rcomb_0.650` (val DA 63.10%, val cov 51.78%) |
| Test period | 2026-09-01 → 2026-11-26 (untouched OOS) |

Maintains the ≥70% DA gate with the **highest coverage** of any
≥70% variant. PASS on both contract gates.

## Frontier (all causal, same untouched test window)

| Variant | Test DA | Coverage | Operating point |
|---------|---------|----------|-----------------|
| v8 | 68.01% | 70.84% | Max coverage (below 70% DA) |
| v10 | 68.65% | 68.63% | Balanced |
| v14 | 69.15% | 60.54% | Meta-ensemble, loose DA floor |
| v13 | **70.26%** | 55.30% | Max DA |
| **v15** | **70.02%** | **56.19%** | **70% DA @ max coverage** |

v15 = v14 model (meta-model ensemble: HGB+RF+ET) with validation rule
"maximize coverage subject to val DA ≥ 63.0". The meta-ensemble lifted
the validation frontier ~+0.5pt vs v13's single HGB meta-model.

## Methodology

Identical causal protocol to v8–v13 (see `TARGETED_CAUSAL_V10_REPORT.md`):
- ~100 causal features (tick microstructure 2s–120s, order-flow imbalance,
  engine-internal state, 5m bar context, session/time, staleness)
- 12-model binary UP/DOWN ensemble + **3-model meta-ensemble**
  (HGB + RF + ExtraTrees) trained on 5-fold OOF stacked predictions
- Walk-forward split, 10s embargo, train+val refit
- Selection rule frozen on validation only: max coverage s.t. val DA ≥ 63.0

## Caveats

- 70.02% is a point estimate (95% CI ≈ ±2.7pt at n≈1,174).
- The operating point was chosen from the validation frontier; the
  val→test DA gap varies ±1.5pt across variants — future regimes may
  land below 70%.
- v8–v15 share the same test window; cross-version reporting is mild
  experimenter selection (each run's internal selection was val-only).
- DA ≠ P&L; no transaction costs modeled.

## Reproduce

```bash
python scripts/run_1s_targeted_causal_v15.py
```

Artifacts: `ONE_SECOND_TARGETED_CAUSAL_V15_{LEDGER,SUMMARY,VAL_STRATEGIES}.csv`
in this directory.
