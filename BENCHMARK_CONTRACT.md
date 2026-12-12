# VN30F1M 1-Second Directional Accuracy Benchmark Contract

## Sole objective

This repository reports **1-second Directional Accuracy (DA)** for VN30F1M. Five-minute DA, one-minute DA, cross-horizon DA comparisons and general-purpose 14-metric minimization are outside the active benchmark scope.

The engine may consume completed five-minute OHLCV bars to generate its decision signal. That is input cadence, not the scored target horizon. The only scored target is the one-second tick-price direction.

## Decision universe and label

- A decision is emitted after a source OHLCV bar closes.
- Exactly one hard UP (+1) or DOWN (-1) prediction is emitted for every predeclared eligible OOS decision.
- Entry reference: first observed trade strictly after decision availability, subject to a fixed maximum lookup delay.
- Exit reference: first observed trade at or after actual entry tick time plus one second, subject to the same fixed maximum lookup delay.
- Target: sign(exit trade price − entry trade price).
- FLAT targets are counted incorrect and stay in the scored denominator.
- A decision with no valid entry or one-second exit remains **uncovered**; it is never silently removed from the full-universe denominator.

## Coverage — hard acceptance gate

`coverage = valid one-second scored decisions / all predeclared eligible decisions`

Required acceptance coverage is **exactly 100.00%**. A result with lower coverage may report DA on its matched subset for diagnosis, but must be labelled incomplete and cannot be called a 100%-coverage benchmark.

Missing archive dates, unavailable entry/exit trades, invalid timestamps, stale matches and contract identity ambiguity count as uncovered. Do not interpolate trades, fabricate prices, forward-fill, remove difficult rows or relabel missing rows as flat.

If a verified source only covers a subset of time, a separate restricted evaluation universe must be explicitly declared before inspecting the score. Such a result must not be described as full-history coverage.

## Required monthly and annual reporting

For every calendar month and year in the predeclared evaluation period, report:
- eligible decisions;
- valid one-second scored observations;
- uncovered observations;
- full-universe coverage;
- correct, incorrect and flat counts;
- DA on the matched subset (or N/A when no rows can be scored);
- confidence interval using whole Vietnam-local trading-date clusters;
- source revision, model/source commit and report artifact links.

A month with zero tick matches is DA = N/A and coverage = 0%, not 0% DA.

## Reproducibility and integrity

- Preserve raw source order and same-timestamp trade order.
- Validate monotonic timestamps and reject invalid/nonpositive prices.
- Localize naive timestamps only using an explicitly documented source timezone.
- Normalize datetime precision before nanosecond arithmetic.
- Use only information available at decision time to generate predictions.
- Fit/select engine settings only on the declared training period; do not use OOS targets to change predictions.
- Keep flat outcomes in the denominator and mark them incorrect.
- Compare reruns against prior row-level reference ledgers on identical entry IDs, predictions, targets, flat/correct flags, prices and timestamps.
- Historical results already inspected are retrospective, not a fresh prospective holdout.
- Trade-price DA is not executable fill accuracy or profitability; it does not model spread, queue priority, order routing latency or fees.

## Current verified status (12 December 2026)

The latest verified rerun reports 35,969 eligible OOS decisions, 11,031 valid one-second matches, 24,938 uncovered decisions, 30.67% full-universe coverage and 39.18% matched-subset DA. The 100% coverage acceptance gate is not met. See [monthly and yearly report](test_data/reports/ONE_SECOND_DA_MONTHLY_2024_2026.md) and [Actions run #48981785788](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48981785788).
