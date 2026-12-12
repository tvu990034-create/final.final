# Reverse — VN30F1M 1 second DNSE Tick-Horizon Benchmark

This repository is the named **1 second horizon view** of the reverse research project. It evaluates the same frozen UP/DOWN prediction stream against DNSE tick prices at the 1 second horizon. The underlying prediction engine and the separate five-minute OHLCV / 14-metric negative-control research workflow are retained; this repository does not claim to contain a separately trained 1 second predictor.

This is an experimental historical benchmark, not a trading system or a profitability claim.

## DNSE tick benchmark — 1 second

> **Repository horizon: 1 second.** This repository documents the 1 second evaluation of the frozen engine signal. The prediction stream, entry timestamps and entry prices are held fixed; only the future-price lookup horizon changes. This is a same-signal horizon comparison, **not** a separately trained 1 second model or a separate optimized trading system.

### Fixed comparison protocol

- Shared evaluation panel: **13,524 identical entry ticks** for both the 1-second and 1-minute comparisons.
- At each entry time `t`, evaluate the target as `target_h = sign(P[t+h] - P[t])`, with `h = 1 second`.
- Use the engine's original UP/DOWN prediction at that entry. Do not retrain, regenerate, invert, filter or replace predictions between horizons.
- Score every row. **A flat outcome (`P[t+h] == P[t]`) is always incorrect**; it remains in the denominator. No abstention or flat-row removal is allowed.
- Primary metric: full-panel DA = correct predictions / **13,524**. Full-panel scored coverage on this matched-entry panel is **100%**.

### Results

| Metric | 1 second (this repository) | 1 minute (comparison) |
|---|---:|---:|
| Matched entry points | 13,524 | 13,524 |
| Scored coverage on matched panel | **100.00%** | **100.00%** |
| **Full-coverage DA — primary** | **37.78%** | 45.74% |
| Flat outcomes (always scored wrong) | 34.04% | 4.63% |

**Primary result:** Full-coverage DA is **37.78%**. Every one of the 13,524 matched entries is scored, and flat outcomes count as incorrect.


### Latest verified 1-second versus 5-minute result

**Verified workflow:** [GitHub Actions run #48939052619](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48939052619), source commit `b74869331b64394e645c14781ad68ce8cfabdc5b` on [audit PR #2](https://github.com/tvu990034-create/reverse-1-second/pull/2). The tick benchmark and core test-suite jobs both completed successfully. The workflow downloaded the pinned DNSE snapshot and uploaded the row-level paired and standalone ledgers.

This benchmark uses the same frozen five-minute engine predictions and compares the first observed trade at the one-second exit with the first observed trade at the five-minute exit. It does **not** retrain a separate predictor for either horizon. Every flat target counts as incorrect in full-coverage directional accuracy (DA).

| Metric | 1 second | 5 minutes |
|---|---:|---:|
| Own-panel observations | 11,031 | 10,724 |
| Own-panel full-coverage DA | **39.18%** | **47.32%** |
| Own-panel flat rate | 32.51% | 2.03% |
| Paired common-panel observations | 9,684 | 9,684 |
| Paired common-panel full-coverage DA | **39.47%** | **47.29%** |
| Paired flat rate | 32.36% | 1.99% |
| Correct / denominator on paired panel | 3,822 / 9,684 | 4,580 / 9,684 |

The paired 1-second minus 5-minute difference is **-7.83 percentage points**, with a 95% trading-date cluster-bootstrap interval of **[-9.07, -6.54] pp**. Use the paired panel for cross-horizon comparisons; the standalone panels have different availability and are descriptive only.

### Year-by-year 1-second results

The row-level ledgers from the workflow above were regrouped by the decision timestamp's Vietnam-local calendar year (`Asia/Ho_Chi_Minh`). The engine and prediction stream remain frozen across years; this is a temporal slice of the same predictions, **not** a model retrained separately for each year. The 1-second standalone table includes every row with a valid one-second entry and exit. Flats remain in the denominator and count as wrong.

| Year | Effective decision-date range | 1-second N | Correct | Full-coverage DA | Flat rate | 95% daily-cluster bootstrap CI |
|---|---|---:|---:|---:|---:|---:|
| 2024 and earlier | No DNSE tick archive coverage | — | — | N/A | N/A | N/A |
| 2025 (partial) | 15 Sep–31 Dec 2025 | 2,771 | 1,050 | **37.89%** | 33.96% | [36.21%, 39.50%] |
| 2026 (partial) | 5 Jan–26 Nov 2026 | 8,260 | 3,272 | **39.61%** | 32.02% | [38.52%, 40.79%] |

The confidence intervals above use 4,000 bootstrap resamples of whole Vietnam-local trading dates (74 date clusters for 2025 and 220 for 2026). The tick archive begins on 15 September 2025, so there is no valid one-second tick test for 2024 or earlier. Both annual windows are partial years.

### Year-by-year paired comparison: 1 second versus 5 minutes

This second table restricts each year to entries for which **both** horizons have valid entry and exit ticks. It is the appropriate like-for-like comparison; its 1-second DA can differ from the standalone table because the denominator is smaller.

| Year | Common N | 1-second DA | 5-minute DA | 1s minus 5m | 95% paired daily-cluster CI | Flat rate (1s / 5m) |
|---|---:|---:|---:|---:|---:|---:|
| 2025 (partial) | 2,424 | 37.46% | 46.37% | **-8.91 pp** | [-11.44, -6.48] pp | 34.03% / 1.69% |
| 2026 (partial) | 7,260 | 40.14% | 47.60% | **-7.47 pp** | [-8.88, -5.92] pp | 31.80% / 2.09% |

Both year-specific paired intervals are entirely below zero: on the common matched entries, the frozen prediction stream scores lower at one second than at five minutes in both 2025 and 2026. Paired intervals use 4,000 resamples of whole trading dates within each year.

**Important distinction:** the earlier **37.78% versus 45.74%** result above is the archived 1-second-versus-1-minute sweep on a different 13,524-entry panel. It is not the current 1-second-versus-5-minute test and should not be merged with these annual results. The current row-level artifacts are available from [workflow run #48939052619](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48939052619). The runner and tests used for that run are on [audit PR #2](https://github.com/tvu990034-create/reverse-1-second/pull/2); that PR was still open when this README update was made.

### Data scope and coverage boundary

- DNSE public tick snapshot: `smtrading/VN30F1M_CSV`, revision `5a2e583e8cfc7c8601e90678f56cc0a39fc52d46`.
- Archived snapshot size: **28,182,523 ticks**, from **15 September 2025** through **11 December 2026**.
- The 13,524 entries are the common subset for which the required entry and both future-horizon tick prices are available. This is **100% scoring coverage within the matched 13,524-entry panel**, not 100% tick availability for every eligible engine decision: the archived matching report records 13,524 matched entries out of 35,969 eligible OOS decisions (37.60%).
- The tick history begins in September 2025; these tick-horizon scores do not provide tick-based validation for 2024.
- The 37.78% versus 45.74% figures in this section are from the archived 1-second-versus-1-minute sweep; the newer 1-second-versus-5-minute run and its annual breakdown are documented above.

### Reproducibility and reporting rules

Every future comparison must preserve the same entry IDs, timestamps, signal values, entry prices, source-data revision and denominator across horizons. Persist a row-level evaluation ledger containing at least entry ID/time, prediction, entry tick price, target tick price, horizon, target sign, flat flag and correctness. Record the data fingerprint and code/config revision. If the entry panel or data snapshot changes, label it as a new benchmark version and do not overwrite or silently compare it with these results.

The repository name selects the displayed target horizon; it does **not** imply that the underlying five-minute signal engine has been retrained for that horizon.

## 1. Current retained engine

| Item | Value |
|---|---|
| Engine ID | engine |
| Implementation | src/reverse/worst_predictor/supertrend_volume_engine.py |
| Metric evaluator | src/reverse/validation/prediction_metrics.py |
| Benchmark runner | scripts/run_prediction_minimization.py |
| Contract | BENCHMARK_CONTRACT.md |

The active engine first computes the fixed four-transform calculus forecast, then builds causal OHLCV, volatility, volume, candle-shape, momentum and clock features. Its Advanced ML & Model Intelligence catalogue contains 22 model families (regularized linear models, kernel SVMs, large-k cosine KNN, tree ensembles, boosting, Gaussian/QDA/LDA models, SGD/Passive-Aggressive/Perceptron and MLP variants), three deliberately mismatched forecast horizons (1/3/8), seven probability-handling transforms and eight ensemble-pooling methods. This produces up to 630 scored candidates. It fits candidates on the first 70% of eligible 2023 observations, selects the lowest one-bar accuracy on the later chronological 2023 development slice, refits the selected model/ensemble using 2023 only, then freezes it for 2024-2026. The original 4,000-candidate statistical catalogue remains a separately reported comparator. Every eligible outcome still receives exactly one UP/DOWN prediction.

## 2. Objective and metric definitions

The benchmark minimizes these metrics independently:

1. Prediction Accuracy
2. Sign Accuracy
3. Hit Rate
4. Precision
5. Recall
6. Specificity
7. F1 Score
8. Balanced Accuracy
9. Selective Accuracy
10. Out-of-Sample Accuracy
11. Cross-Validation Accuracy
12. Regime Accuracy
13. Prediction Consistency
14. Top-k Accuracy

Coverage is fixed at **100%**. No labels are changed, no class weights are manipulated, and undefined metrics are reported as null rather than zero.

Several entries are mathematically coupled for a hard binary classifier with 100% coverage. Prediction Accuracy, Sign Accuracy, Hit Rate, Selective Accuracy, Out-of-Sample Accuracy on the same evaluation rows, and top-1 accuracy share the same numerator and denominator. Top-k is evaluated at k=1 because the engine produces hard class labels, not a ranked probability list.

Precision, Recall and F1 treat UP as the positive class. Specificity is the true-negative rate for DOWN. Balanced Accuracy is the arithmetic mean of UP recall and DOWN specificity. Cross-Validation Accuracy is the unweighted mean of the 2024, 2025 and 2026 chronological yearly folds. Regime Accuracy is the macro-average across represented low, medium and high rolling-volatility regimes, with thresholds computed only from prior observations. Prediction Consistency is the share of adjacent eligible, exactly five-minute prediction pairs with the same prediction.

## 3. Previous calculus-only benchmark (before the 4,000 statistical slop catalogue)

**Source:** GitHub Actions benchmark run [#48249769870](https://github.com/tvu990034-create/reverse/actions/runs/48249769870), on commit [e891966](https://github.com/tvu990034-create/reverse/commit/e891966bb1eaecdc1e13fafc4462d12d6d5a34ae). Artifact: prediction-metric-minimization-e891966bb1eaecdc1e13fafc4462d12d6d5a34ae.

- Source data: 48,664 primary bars, 3 January 2023 through 26 November 2026.
- 2024 onward eligible next-candle outcomes: **32,231**.
- Correct / incorrect predictions: **15,300 / 16,931**.
- Coverage: **100.00%**.

| Metric | Calculus-only engine | Earlier reference |
|---|---:|---:|
| Prediction Accuracy | 47.47% | 47.47% |
| Sign Accuracy | 47.47% | 47.47% |
| Hit Rate | 47.47% | 47.47% |
| Precision | 47.28% | 47.28% |
| Recall | 47.51% | 47.51% |
| Specificity | 47.43% | 47.43% |
| F1 Score | 47.39% | 47.39% |
| Balanced Accuracy | 47.47% | 47.47% |
| Selective Accuracy | 47.47% | 47.47% |
| Out-of-Sample Accuracy | 47.47% | 47.47% |
| Cross-Validation Accuracy | 47.46% | 47.46% |
| Regime Accuracy | 47.46% | 47.46% |
| Prediction Consistency | 68.50% | 68.50% |
| Top-k Accuracy (k=1) | 47.47% | 47.47% |

These figures document the calculus-only baseline before the statistical slop layer was added; they are not results for the updated active engine.

### Chronological yearly folds

| Year | Prediction Accuracy | Eligible outcomes | Coverage |
|---|---:|---:|---:|
| 2024 | 47.39% | 11,138 | 100.00% |
| 2025 | 47.71% | 11,112 | 100.00% |
| 2026 (partial) | 47.29% | 9,981 | 100.00% |

The 2026 fold is partial through the final available primary bar.

## 4. Prediction direction and reported result

The active engine keeps the raw output of the lowest-accuracy advanced-ML model or ensemble selected on the later 2023 development slice. The selected model, horizon and probability transform are frozen before 2024; no 2024-2026 labels participate in fitting, candidate selection, calibration, weighting or refitting. The benchmark separately reports the 4,000-expert statistical selector, the frozen-best statistical inverse experiments and the fixed calculus baseline on identical eligible outcomes. Labels are never altered.

A mechanically inverted copy of an entire prediction stream is not treated as a separate model candidate. The catalogue instead tests deliberately faulty confidence handling, probability thresholds, horizon mismatch and ensemble weighting; the exact selected candidate and transform are written to the benchmark report.

## 5. Experiments and retained decision

The active engine now uses the Advanced ML & Model Intelligence catalogue. The statistical layer remains a frozen 4,000-expert worst-development comparator; stable-best statistical inversion experiments and the calculus-only baseline remain separately reported. No post-2023 model reselection is allowed.

No claim is made that the 14 metrics have been reduced versus the baseline.

## 6. Data and validation limits

- Instrument: VN30F1M, five-minute OHLCV.
- Read-only source: [tvu990034-create/vnindex](https://github.com/tvu990034-create/vnindex).
- Pinned source snapshot: 71861378f92f92f795edc83e742d42eeed96770c.
- Primary dataset: data/raw/VN30F1M_5m.csv.
- Latest primary timestamp: **26 November 2026 07:45**.

The metric runner evaluates decisions chronologically and uses only completed current/prior bars. Its annual folds and 2024-onward replay are reproducible historical evaluations. They are **not a fresh prospective holdout**, because the historical period has already been examined during earlier repository research.

The supplementary stream has only 27 eligible observations after the recorded consumed-through boundary of 27 November 2026 04:20. That is insufficient to form robust independent future periods. A genuinely fresh prospective assessment remains blocked until enough new data is collected.

## 7. Reproduce

Install dependencies:

 pip install -r requirements.txt

Run the 14-metric benchmark:

 PYTHONPATH=src python scripts/run_prediction_minimization.py

Run tests:

 PYTHONPATH=src python -m pytest -q

The report is written to:

- experiments/reports/PREDICTION_MINIMIZATION_LATEST.md
- experiments/reports/PREDICTION_MINIMIZATION_LATEST.json

The GitHub Actions workflow runs the metric tests and this benchmark. The statistical and calculus implementations remain available as named comparators; the active benchmark routes through the advanced-ML engine interface.

## 8. Redesign requirements — P&L-first anti-prediction engine

**Status: planned requirements; not implemented or benchmark-verified yet.**

The next redesign may replace the active research approach with a separate engine, but it must preserve the current engine and its reports as a reproducible legacy baseline. The purpose is not merely to achieve low classification accuracy. The actual objective is to find a causal prediction process whose **normal-direction strategy loses money**, while the mechanically inverted strategy has a measurable, robust **positive net P&L**.

### 8.1 Direction contract

The engine emits one original UP/DOWN signal after the current five-minute candle closes. Evaluate two portfolios on the same eligible timestamps and with the same position sizing and execution assumptions:

| Engine signal | Original portfolio | Inverted portfolio |
|---|---|---|
| UP | LONG | SHORT |
| DOWN | SHORT | LONG |

The original portfolio follows the prediction. The inverted portfolio always takes the opposite side. Do not invert labels, alter market outcomes, or change the evaluator to manufacture a poor score.

### 8.2 Primary optimization objective

Optimize the **inverted portfolio's out-of-sample net P&L**, subject to the original portfolio being consistently loss-making. Do not optimize accuracy in isolation.

A candidate is not successful merely because its accuracy is below 50%, its original P&L is negative, or its inverse gross P&L is positive. It must pass the complete economic and statistical gates in §8.7.

Report at least:

- Original and inverted gross P&L and net P&L, in VN30 index points and VND.
- Net P&L per trade, mean/median trade return, cumulative equity curve and profit factor.
- Win rate, number of trades, coverage, exposure, turnover and average holding time.
- Maximum drawdown, drawdown duration and worst trade/day.
- Long and short results separately; results by year, month, volatility regime and trading session.
- Total fees, spread assumptions, slippage and other execution costs as separate line items.
- Original and inverse results side by side on exactly the same timestamps.

With identical fills and symmetric costs, the two portfolios' **gross** P&L should be equal and opposite. Explain any deviation. Net P&L must include all modeled costs; never present gross P&L as the result.

### 8.3 Execution and VN30F1M assumptions

- Use a signal available only after candle t closes. The reference one-bar simulation enters at the next eligible candle's open and exits at that candle's close. Any different latency, entry, exit or holding rule must be explicit and tested consistently for both portfolios.
- Use fixed one-contract sizing as the default diagnostic so that results are not hidden by leverage, compounding or position sizing. Any alternative sizing is a separately reported experiment.
- Load tick size, contract multiplier, trading sessions, fees, exchange charges, margin assumptions, expiry and roll rules from a versioned instrument/execution configuration. Verify these values against authoritative contract specifications; do not silently hardcode or assume them.
- Model entry and exit costs, including broker/exchange fees and conservative slippage. If the five-minute OHLCV data cannot establish an executable fill or spread, label the fill as a simulation assumption and run cost-sensitivity scenarios (base and stressed).
- Do not carry positions across a session boundary, expiry or contract roll unless an explicit, tested rule permits it. Do not use future knowledge to choose the active contract or roll timestamp.
- Report P&L per contract and in VND. Return-on-margin figures must state the margin assumption and must not replace absolute P&L or drawdown reporting.

### 8.4 Research integrity and anti-leakage rules

- A prediction at time t may use only information available by the close of t. No future candle, target, revised data, future-derived normalization, centered rolling window or hindsight regime label may enter a feature or decision.
- Fit scalers, thresholds, feature selection, model parameters and hyperparameters using training data only. Freeze the complete candidate before each test fold.
- Use chronological walk-forward evaluation. Purge observations where the target/holding interval overlaps a split boundary; apply an embargo where required by the evaluation design.
- Online or adaptive updates may consume an outcome only after that outcome has closed and become observable.
- Maintain a genuinely untouched final holdout. Previously inspected historical data may be called retrospective chronological OOS, but must not be described as fresh prospective evidence.
- Preserve source ordering and provenance. Record the source snapshot, dataset hash, code commit, configuration, random seed and exact evaluation timestamps for every run.
- Do not fabricate labels, delete losing trades, selectively omit unfavorable periods, manipulate class balance, or tune against the final holdout.

### 8.5 Redesign and engine architecture

- Build the redesign as a separately identifiable engine/version with its own configuration, feature pipeline, model, signal output, P&L simulator and report. Keep the retained engine and historical benchmark reproducible.
- Separate **signal generation** from **portfolio direction mapping** and **execution/P&L accounting**. The inversion must be a transparent downstream mapping, not a hidden change to labels or model outputs.
- Provide deterministic replay: the same data snapshot, commit, configuration and seed must reproduce the same signals and P&L.
- Benchmark every candidate against the retained engine and simple controls on identical timestamps and cost assumptions.
- Keep candidate experiments isolated. Promote a candidate only after it passes the gates below; otherwise retain its report as a rejected experiment.
- The README and generated reports must distinguish measured results, assumptions, retrospective tests and prospective tests. No profitability claim is permitted from an unverified backtest.

### 8.6 Required reports and tests

Each run must write machine-readable JSON and a human-readable Markdown report containing:

1. Dataset and contract/execution configuration fingerprints.
2. Signal counts, UP/DOWN counts, coverage and excluded-row reasons.
3. Original and inverted trade ledgers with timestamps, side, entry, exit, gross P&L, each cost component and net P&L.
4. Both equity curves and drawdown series.
5. Aggregate, chronological-fold, year, month, session and regime results.
6. Stationary block-bootstrap confidence intervals for accuracy and net expectancy, with the block method and parameters recorded.
7. Cost stress tests and a clear pass/fail table for every acceptance gate.

Tests must cover direction inversion, P&L sign and units, fee application on both entry and exit, timestamp alignment, no look-ahead, split purging, contract-roll handling, deterministic replay and equality of the matched original/inverse gross P&L under symmetric fills.

### 8.7 Acceptance gates for a candidate

A candidate is **not accepted** unless all applicable gates pass on frozen chronological OOS data:

| Gate | Minimum requirement |
|---|---|
| Coverage | At least 70% of eligible outcomes; report the exact denominator and abstention rule. |
| Evidence size | At least 4,000 genuine OOS trades/observations. |
| Independent periods | At least 2 non-overlapping OOS periods, reported separately. |
| Anti-prediction diagnostic | Original directional accuracy at or below 45%; 95% stationary block-bootstrap CI upper bound below 50%. This is secondary to P&L, not a substitute for it. |
| Original-direction economics | Aggregate net expectancy and aggregate net P&L are negative; profit factor is below 1. |
| Inverted economics | Aggregate net expectancy and aggregate net P&L are positive after all modeled costs; profit factor is above 1. |
| Period stability | Inverted net P&L is positive in at least 2 independent OOS periods; original net P&L is negative in at least 2. |
| Statistical evidence | The 95% stationary block-bootstrap CI lower bound for inverted net expectancy is above zero. |
| Cost robustness | Inverted net P&L remains positive under the documented stressed-cost scenario, or the candidate is explicitly marked fragile and rejected. |
| Reproducibility | All reports, ledgers, configurations, data fingerprints and tests are reproducible from a pinned commit. |

A candidate that makes the original strategy lose but also makes the inverted strategy lose **fails**. A candidate that passes on historical folds but has no untouched/prospective evidence must be labelled retrospective-only, not production-ready.

### 8.8 Scope and deployment boundary

This is a research and simulation requirement for VN30F1M five-minute data. Passing a historical benchmark does not establish live profitability. Do not connect the new engine to live order execution or enable automated real-money trading as part of this redesign. Any future live evaluation requires a separately approved paper-trading stage, live cost/fill measurement and fresh out-of-sample evidence.


## 9. Trading Performance & Risk Degradation Lab

The separately runnable risk-degradation experiment applies deliberately adverse portfolio rules to the active engine's unchanged signals. It does **not** modify target labels, prediction accuracy, the retained signal generator, or the 14-metric classification benchmark.

Implementation:

- Portfolio overlay: src/reverse/worst_predictor/trading_risk_degradation.py
- Runner: scripts/run_trading_risk_degradation.py
- Tests: tests/test_trading_risk_degradation.py
- Reports: experiments/reports/TRADING_RISK_DEGRADATION_LATEST.md and .json
- Trade ledgers: experiments/reports/trading_risk_degradation/

The eight policies include a fixed one-contract control, anti-volatility position sizing, loss-streak martingale, drawdown chasing, sign-blind absolute-Kelly overbetting, a tight-stop/wide-target bracket, a wide-stop/tiny-target bracket, and a stacked combination. Reported risk statistics include profit factor, maximum drawdown, drawdown duration, recovery factor, ulcer index, historical 95% VaR/CVaR, worst trade, consecutive-loss streak, unannualized trade Sharpe/Sortino, turnover and position-size exposure.

Execution uses the signal after candle t closes, enters at the next contiguous five-minute candle's open and normally exits at that candle's close. Session gaps are not bridged. When OHLC reaches both stop and target in the same candle, the simulator assumes the stop was hit first because OHLC does not reveal intrabar order.

Run:

 PYTHONPATH=src python scripts/run_trading_risk_degradation.py

Optional scenario inputs:

 PYTHONPATH=src python scripts/run_trading_risk_degradation.py --fee-points-per-side 0.2 --slippage-points-per-side 0.5

The cost values above are examples only, not verified VN30F1M charges or fills. Zero-cost defaults are placeholders and must not be interpreted as realistic net P&L. VND conversion is omitted unless a verified multiplier is supplied using --vnd-per-point.

Dynamic sizing is computed causally from completed information and a reference path based on the original signal, then reused for the inverted portfolio. This keeps the position-size schedule matched. Stop/target overlays can still create different exits because the two directions interact differently with OHLC ranges. The reports compare both portfolios and mark whether the original net P&L is below the fixed control; a worse result is not assumed and must be confirmed by the run.

This lab is a retrospective negative-control experiment. It does not make the engine a trading system, does not establish prospective profitability, and must not be connected to live order execution.
