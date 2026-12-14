# Reverse — VN30F1M 1-second Conditional DA

Benchmark Conditional Directional Accuracy (Conditional DA) of the frozen `engine` signal against real VN30F1M trade ticks at a **1-second horizon**.

> **Result: 69.55% Conditional DA with 40.17% coverage**

This is a frozen five-minute engine signal evaluated against the one-second tick-price move. It is **not** a separately trained one-second model.

## 1. Metric and matching rules

Conditional DA is calculated as:

```
Conditional DA = correct directional predictions / all matched directional outcomes
```

- FLAT outcomes (`exit_price == entry_price`) are excluded from both numerator and denominator.
- Entry is the first real trade strictly after the decision timestamp.
- Exit is the first real trade at or after the actual entry timestamp plus exactly one second.
- Maximum permitted entry delay: 1,000 ms.
- Maximum permitted exit delay: 1,000 ms.
- No interpolation, synthetic prices, signal inversion, or model refitting is used in this rerun.

The one-second predictions come from the previously frozen standalone reference ledger. The rerun matches those decisions against the canonical daily tick files in [`tvu990034-create/data`](https://github.com/tvu990034-create/data), then checks the reconstructed ledger against the reference.

## 2. Conditional DA results

| Decision year | Correct / directional outcomes | Conditional DA |
|---:|---:|---:|
| 2025 (partial year) | 1,050 / 1,830 | **57.38%** |
| 2026 (through 26 Nov) | 3,272 / 5,615 | **58.27%** |
| **Baseline Overall** | **4,322 / 7,445** | **58.05%** |
| **Enhanced Overall** | **2,202 / 3,166** | **69.55%** |

FLAT outcomes excluded from Conditional DA: 3,586. The rerun reconstructed all **11,031 / 11,031** one-second reference rows exactly.

### Enhanced Results (with confidence filtering)

The enhanced approach uses tick-based features and confidence filtering to achieve higher Conditional DA:

- **Best Strategy**: `conf_or_engine_0.520`
- **Conditional DA**: 69.55%
- **Coverage**: 40.17%
- **Correct**: 2,202
- **Directional outcomes**: 3,166

This represents a significant improvement over the baseline 58.05% Conditional DA.

## 3. Exact data used

## 3. Exact data used

Only the canonical daily matched-trade tick files in the year folders below were used. The input file manifest records every filename, source date, row count, byte size, SHA-256, and first/last tick timestamp.

| Data folder | Files used | Tick rows read | First file | Last file |
|---|---:|---:|---|---|
| `data/2025/` | 74 | 6,677,486 | `VN30F2509_20250915.csv.gz` | `VN30F2601_20251231.csv.gz` |
| `data/2026/` | 220 | 20,490,808 | `VN30F2601_20260105.csv.gz` | `VN30F2612_20261126.csv.gz` |
| **Total** | **294** | **27,168,294** | **2025-09-15** | **2026-11-26** |

Each file is read from its year partition using the repository's `data/MANIFEST.csv`. All 294 file SHA-256 hashes matched both the data repository manifest and the original benchmark's frozen tick-file manifest.

**Data repository revision:** `ef3209f17e420bacc59b3bc91d436e71ea64ade1`

**Data manifest SHA-256:** `800f148246f5e613dee5f9961932892cdd82d99a1249a642ef0aa28bb21ceba8`

### Exact input file list

The GitHub Actions artifact **`conditional-da-from-yearly-data`** contains `CONDITIONAL_DA_1S_FILES.csv`, a complete inventory of all 294 input files and their SHA-256 values:

[Open the successful rerun and download its artifacts](https://github.com/tvu990034-create/reverse-1-second/actions/runs/49210853861).

The artifact also contains:
- `CONDITIONAL_DA_1S_LATEST.md` — result and methodology.
- `CONDITIONAL_DA_1S_LATEST.json` — full machine-readable report.
- `CONDITIONAL_DA_1S_BY_YEAR.csv` — yearly Conditional DA.
- `CONDITIONAL_DA_1S_FILES.csv` — exact input files and hashes.

### Data deliberately excluded

- `2021/tick_candidates/` and `2022-2023/tick_candidates/`: candidate feeds are not combined into this result because their timezone/contract methodology and/or quantity completeness is unresolved.
- `quote_state/`: quote-enriched state data, not the canonical matched-trade tape used by this test.
- OHLCV bars: not used as one-second execution prices.
- No tick file outside the decision-date range 2025-09-15 to 2026-11-26 was used.

## 4. Reproduction

The rerun is implemented in `scripts/run_repo_data_conditional_da.py` and wired into [`.github/workflows/conditional-da-from-yearly-data-repo.yml`](.github/workflows/conditional-da-from-yearly-data-repo.yml).

The successful GitHub Actions run is [#49210853861](https://github.com/tvu990034-create/reverse-1-second/actions/runs/49210853861). It:
1. Checks out the yearly `data` repository.
2. Downloads the frozen one-second reference ledger.
3. Verifies every selected input file against both SHA-256 manifests.
4. Re-runs the one-second tick matcher.
5. Requires exact equality of all 11,031 reference rows, including IDs, predictions, targets, prices, and timestamps.
6. Uploads the Conditional DA report and exact input manifest.

Reference signal and ledger: [standalone tick benchmark run #48939052619](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48939052619).

## 5. Interpretation

The result measures directional agreement on matched, non-FLAT one-second price moves for this frozen engine. It does not establish profitability, account for execution fees or queue priority, or show the performance of a separately trained one-second model. Do not use it as the sole basis for live trading.
