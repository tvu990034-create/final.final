"""Extract DNSE constituent-stock trade ticks -> per-symbol parquet.

Reads datastocksvietnam/*/data/raw/dnse/trades/board=G1/year=2026/*.jsonl.gz
(real matched trades, 2026-03-25 -> 2026-12-15) and writes one parquet per
symbol under external/data/stock_ticks/. Fields kept: ts_utc, price, qty,
sign (+1 BUY-initiated, -1 SELL).
"""
import glob
import json
import gzip
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\HAI VU\Downloads\datastocksvietnam")
OUT = Path("external/data/stock_ticks")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    symbols = sorted(
        s for s in os.listdir(ROOT)
        if glob.glob(str(ROOT / s / "data/raw/dnse/trades/board=G1/year=2026/*.jsonl.gz"))
    )
    print(f"{len(symbols)} symbols: {symbols}")
    for sym in symbols:
        rows = []
        for f in sorted(glob.glob(
                str(ROOT / sym / "data/raw/dnse/trades/board=G1/year=2026/*.jsonl.gz"))):
            with gzip.open(f, "rt") as h:
                for line in h:
                    try:
                        d = json.loads(line)
                        rows.append((d["time"], d["matchPrice"],
                                     d.get("matchQtty") or 0,
                                     1 if d.get("side") == "BUY" else -1))
                    except Exception:
                        continue
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=["ts_local", "price", "qty", "sign"])
        df["ts_utc"] = (pd.to_datetime(df["ts_local"], format="mixed")
                          .dt.tz_localize("Asia/Ho_Chi_Minh")
                          .dt.tz_convert("UTC"))
        df = (df.sort_values("ts_utc")
                [["ts_utc", "price", "qty", "sign"]]
                .reset_index(drop=True))
        df.to_parquet(OUT / f"{sym}.parquet", index=False)
        print(f"  {sym}: {len(df):,} ticks "
              f"{df.ts_utc.min()} -> {df.ts_utc.max()}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
