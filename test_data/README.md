# Test data — VN30F1M 1-second DA

Raw market files are downloaded here for audit and benchmark experiments. They are excluded from Git because they are large; CI stores them as workflow artifacts.

## Sources

1. **DNSE public tick archive** — smtrading/VN30F1M_CSV, pinned at revision 5a2e583e8cfc7c8601e90678f56cc0a39fc52d46. The Hub reports 28,570,664 rows and first visible trade on 2025-09-15. Primary source for current 2025–2026 tick benchmark.
2. **Group7 historical tick candidate** — algotrade-education/Group7 publishes a Google Drive CSV. Its README says tick data came from a private SQL database and was used for 2021–2023. Treat as third-party/unverified until dates, contract identity, completeness and timestamp semantics are audited.
3. **DNSE authenticated history API** — official historical-trade endpoint documented at https://developers.dnse.com.vn/docs/dnse/get-history-trades/. After rotating the exposed key pair, credentials may be stored only as GitHub Actions secrets named DNSE_API_KEY and DNSE_API_SECRET. Never put them in code, logs, arguments or artifacts.

## Download and audit

    python -m pip install -r requirements-data.txt
    python scripts/download_test_data.py
    python scripts/audit_test_data.py

Outputs:
- raw/huggingface_dnse/: pinned public DNSE CSV.GZ files
- raw/group7_candidate/group7_vn30f1m_ticks.csv: third-party historical candidate
- download_manifest.json: source revisions, file sizes and SHA-256 hashes
- audit_report.json: columns, row counts, timestamp ranges and parse failures

## Admission rules

- Keep original source files unchanged.
- Preserve contract symbols and source row order.
- Verify timezone and actual contract expiry/roll boundaries before merging.
- Do not infer aggressor side from undocumented values.
- Do not interpolate trades, fabricate one-second prices or silently remove missing intervals.
- A source is not accepted merely because it downloads successfully.
- 100% coverage is only reportable after the eligible evaluation universe is predeclared and every eligible decision has auditable entry and one-second exit reference prices. Coverage on a matched subset is not full-universe coverage.

## References

- DNSE historical trades: https://developers.dnse.com.vn/docs/dnse/get-history-trades/
- DNSE authentication: https://developers.dnse.com.vn/docs/guide/faq/
- Group7 source notes: https://github.com/algotrade-education/Group7
- DNSE public archive: https://huggingface.co/datasets/smtrading/VN30F1M_CSV


## Verified acquisition and monthly coverage audit (12 December 2026)

The completed GitHub Actions acquisition run downloaded:
- **DNSE public archive:** 305 daily compressed files, 28,570,664 trade rows, 2025-09-15 through 2026-12-11.
- **Group7 historical candidate:** 2,147,855 rows, 2021-01-15 through 2023-12-20, 36 contract symbols.

The Group7 file passed basic timestamp/price parsing and has zero duplicate (timestamp, contract) keys, but it is **not accepted** for canonical 1-second DA:
- source timezone and contract roll rule are undocumented;
- 97,705 quantity values are missing (4.55%);
- the current engine consumes OHLCV volume, and the 2023 period was used for model development/selection.

Final benchmark artifacts (ledgers, summaries, reports) live in `reports/`. The canonical result is `TARGETED_CAUSAL_V8_REPORT.md` — see the main README for details.
