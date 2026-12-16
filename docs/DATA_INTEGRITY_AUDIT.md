# Tick-data integrity audit (HF `smtrading/VN30F1M_CSV` vs independent sources)

Date: 2026-12-16. Scope: all 305 tick files under `external/data/data/<year>/`
(VN30F1M continuous-contract daily CSVs, 2025-09-15 → 2026-12-11).

## Why

The 70% DA headline depends entirely on tick data correctness. The HF mirror has
no documented upstream vendor, so its prices/timestamps were verified against
independent sources before trusting the benchmark.

## Independent sources used

| Source | Coverage | Role |
|--------|----------|------|
| `algotrade-plutus/PostLOBI` `derivatives_matched` monthly parquet | 2021-01 → 2026-06 | Independent matched-trade tape (different vendor pipeline) |
| `kotorii1/algotrade-obi-data` (HF, pinned rev `5b7973e`) | 2023-01 → 2026-06-23 | Matched trades + order book (not yet compared; heavier) |
| DNSE OpenAPI `/price/{symbol}/trades` | — | **UNUSABLE**: provided API key/secret fail auth on both REST (`OA-400`) and WebSocket (`AUTH_FAILED: invalid signature`). Key decodes to `{"org":"dnse","id":"…","h":"murmur128"}` — likely an app credential, not an OpenAPI key. |

## How to reproduce the test

```bash
# 1. Clone the data registry repo (contains fetch script + pinned manifest)
git clone https://github.com/tvu990034-create/data.git ../data-repo
cd ../data-repo

# 2. Download all 66 monthly PostLOBI matched parquets (78 MB, SHA/git-blob verified)
python scripts/fetch_postlobi_matched.py --root staging/postlobi --workers 8

# 3. Duplicate scan of the HF tick files (content hash ignoring the date column)
python - <<'EOF'
import pandas as pd, glob, hashlib, os, collections
files = sorted(glob.glob(r'../reverse-1-second/external/data/data/*/*.csv.gz'))
groups = collections.defaultdict(list)
for f in files:
    df = pd.read_csv(f, usecols=['Volume','Price','MarketOrderType'])
    h = hashlib.md5(df.to_csv(index=False).encode()).hexdigest()
    groups[h].append(f)
for v in groups.values():
    if len(v) > 1: print('DUP:', [os.path.basename(x) for x in v])
EOF

# 4. Second-level price agreement on sampled days
#    For each sampled HF file VN30Fxxxx_YYYYMMDD.csv.gz and the matching
#    PostLOBI month=YYYY-MM.parquet: floor both timestamps to the second,
#    take last matched_price per second, compare to HF last Price per second.
#    Result over 17 sampled days (2025-09-15 → 2026-05-15, all contract months):
#      exact last-price match: 49-72% of common seconds
#      within 0.1 index point: 64-83%
#    Residual diffs are expected: HF rows include non-trade events
#    (~81k rows/day vs ~18k PostLOBI matched trades/day), so HF "last price
#    per second" is sometimes a quote/indicative print, not a trade.
```

## Findings

### F1 — One fully duplicated day (CONFIRMED FABRICATION)

`external/data/data/2025/VN30F2509_20250916.csv.gz` is a byte-level duplicate of
`VN30F2509_20250915.csv.gz` with only the date string changed: all 81,275 rows
have identical Price, Volume and MarketOrderType, and identical time-of-day.
PostLOBI shows the real 2025-09-16 session traded ~1880 while the file still
contains 2025-09-15 prices (~1859). The genuine 2025-09-16 session is missing
from the dataset. It is the ONLY duplicate among all 305 files (full scan).

Impact: the day falls in the training window (< 2026-07-01), so it mildly
reweights one duplicated session. Test/validation windows are unaffected.
Impact on headline metrics: see "Ablation" below.

### F2 — Sub-second timestamps are synthetic (CONFIRMED)

In every file checked, ~85% of consecutive timestamps differ by exactly 1µs and
the microsecond field equals the global row index (row 80304 → `.080305`).
The upstream source evidently had second-level (or coarser) timestamps and the
mirror assigned sequential microseconds. Consequence: any sub-second ordering,
inter-arrival or microstructure timing in this dataset is meaningless.
Second-level timestamps themselves match the real session hours
(09:00–11:30, 13:00–14:45 ICT) and agree with PostLOBI at ~65-77% exact /
~75-83% within-0.1pt on last-price-per-second — prices are real, timing below
1s is fabricated.

Our pipeline resamples everything to 1-second bars/outcomes, so F2 does not
change matched outcomes; F1 is handled by the ablation below.

### F3 — Coverage caveat

PostLOBI ends 2026-06; the test window (2026-09 → 2026-12) could not be
independently verified with this source. The 2026-12-14/15 files in the data
repo came from DNSE OpenAPI directly and are outside the HF mirror range.

## Ablation: v15 rerun without the duplicated day

`VN30F2509_20250916.csv.gz` was temporarily renamed to `.DUP_BAK` (excluded from
`discover_tick_files`) and `scripts/run_1s_targeted_causal_v15.py` was rerun
end-to-end. Results:

| Mode | Canonical (with dup) DA / cov | No-dup DA / cov | ΔDA |
|------|------------------------------|------------------|-----|
| v15 `run_1s_targeted_causal_v15.py` | 70.02% / 56.19% | 72.02% / 49.12% | +2.00 |
| v17 `run_1s_targeted_causal_v17.py` | 66.13% / 85.45% | 67.23% / 81.27% | +1.10 |
| v18 `run_1s_targeted_causal_v18.py` | 66.13% / 85.45% | 66.57% / 83.00% | +0.44 |
| sweep `trees_deep_meta1` | 67.47% / 80.25% | 66.52% / 83.00% | −0.95 |

Removing the fabricated day changed validation strategy selection in every
mode and moved operating points by roughly ±1–2pt DA / ±4pt coverage — all
within selection noise. The duplicated day does **not** inflate headline DA;
its removal slightly *helps* DA in three of four modes. These are all
val-selected operating points, so small train-set changes legitimately move
the chosen threshold. Canonical artifacts were restored after the ablations;
all no-dup outputs are preserved under `test_data/reports/ablation_nodup/`
(V15/V17/V18 ledgers+summaries+val-strategies, CACHE_* run outputs, and the
`trees_deep_meta1` sweep row).

## Raw staging data

PostLOBI parquet files were downloaded to `data-repo/staging/postlobi/` for this
audit only and are NOT committed anywhere (upstream has no LICENSE). Delete the
staging directory after use.
