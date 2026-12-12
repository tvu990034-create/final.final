#!/usr/bin/env python3
from __future__ import annotations
import csv, gzip, hashlib, json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "test_data" / "raw"
OUT = ROOT / "test_data" / "audit_report.json"
TIME_KEYS = ("datetime", "timestamp", "time", "tradedatetime", "tradetime")
PRICE_KEYS = ("price", "matchprice", "matchedprice", "lastprice")
VOLUME_KEYS = ("volume", "qty", "quantity", "matchqtty", "matchedquantity")
SYMBOL_KEYS = ("symbol", "contract", "ticker", "securitycode")

def parse_time(value):
    value = (value or "").strip()
    if not value: return None
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                "%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S",
                "%Y%m%d %H:%M:%S", "%Y%m%d%H%M%S"):
        try: return datetime.strptime(value, fmt).isoformat()
        except ValueError: pass
    try: return datetime.fromisoformat(value.replace("Z", "+00:00")).isoformat()
    except ValueError: return None

def choose(headers, candidates):
    norm = {h.lower().replace("_", "").replace("-", ""): h for h in headers}
    for candidate in candidates:
        key = candidate.replace("_", "").replace("-", "")
        if key in norm: return norm[key]
    return None

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()

def inspect(path):
    opener = gzip.open if path.suffix == ".gz" else open
    count = bad = 0
    first = last = None
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        time_col, price_col = choose(columns, TIME_KEYS), choose(columns, PRICE_KEYS)
        volume_col, symbol_col = choose(columns, VOLUME_KEYS), choose(columns, SYMBOL_KEYS)
        for row in reader:
            count += 1
            stamp = parse_time(row.get(time_col, "")) if time_col else None
            if stamp is None: bad += 1
            else:
                first = stamp if first is None or stamp < first else first
                last = stamp if last is None or stamp > last else last
    return {
        "path": str(path.relative_to(ROOT)), "rows": count, "columns": columns,
        "time_column": time_col, "price_column": price_col,
        "volume_column": volume_col, "symbol_column": symbol_col,
        "unparseable_timestamp_rows": bad, "first_timestamp": first,
        "last_timestamp": last, "has_minimum_tick_fields": bool(time_col and price_col and volume_col),
        "sha256": sha256(path), "bytes": path.stat().st_size,
    }

def main():
    files = sorted(p for p in RAW.rglob("*") if p.is_file() and p.suffix in {".csv", ".gz"})
    if not files: raise SystemExit("No downloaded CSV/CSV.GZ files found in test_data/raw")
    report = {"timezone_assumption": "not inferred; verify source timezone",
              "synthetic_prices_created": False, "files": [inspect(p) for p in files]}
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Audited {len(files)} files")
    for x in report["files"]:
        print(f"{x['path']}: rows={x['rows']:,}, range={x['first_timestamp']}..{x['last_timestamp']}, "
              f"bad_timestamps={x['unparseable_timestamp_rows']:,}, tick_fields={x['has_minimum_tick_fields']}")

if __name__ == "__main__":
    main()
