"""Extract front-contract VN30F matched ticks from the AlgoTrade OBI archive.

Reads merged/derivatives_matched/month=*.parquet, keeps VN30F* rows, picks
the dominant contract per trading day (front month by activity), and writes
one csv.gz per day under external/data/obi_ticks/YYYY/ in the canonical
column layout (DateTime, Volume, Price) so read_tick_files can consume it
after 1s forward-fill upsampling.

Only dates BEFORE the canonical HF-mirror tick coverage (2025-09-15) are
emitted, so the two tapes never overlap.
"""
import glob
import re
import sys
from pathlib import Path

import pandas as pd

ARCHIVE = Path(
    r"C:\Users\HAI VU\Downloads\data-repo\data\external"
    r"\algotrade-obi-data\unpacked\merged\derivatives_matched"
)
OUT = Path("external/data/obi_ticks")
CUTOFF = pd.Timestamp("2025-09-15")  # canonical tick coverage starts here


def main() -> None:
    files = sorted(ARCHIVE.glob("month=*.parquet"))
    if not files:
        sys.exit(f"no parquet files under {ARCHIVE}")
    print(f"{len(files)} monthly files")

    all_rows = []
    for f in files:
        df = pd.read_parquet(f)
        df = df[df["tickersymbol"].str.startswith("VN30F", na=False)]
        if len(df):
            all_rows.append(df)
        print(f"  {f.name}: {len(df):,} VN30F rows", flush=True)
    df = pd.concat(all_rows, ignore_index=True)
    df["ts"] = pd.to_datetime(df["datetime"])
    df["date"] = df["ts"].dt.date
    df = df[df["ts"] < CUTOFF]
    print(f"total VN30F rows before cutoff: {len(df):,}")

    # front contract per day = most active symbol
    front = (df.groupby(["date", "tickersymbol"]).size()
               .reset_index(name="n")
               .sort_values("n", ascending=False)
               .drop_duplicates("date")
               [["date", "tickersymbol"]])
    df = df.merge(front, on=["date", "tickersymbol"], how="inner")
    print(f"front-contract rows: {len(df):,}  days: {df.date.nunique()}")

    OUT.mkdir(parents=True, exist_ok=True)
    written = 0
    for (day, _), g in df.groupby(["date", "tickersymbol"]):
        y = str(day.year)
        d = OUT / y
        d.mkdir(parents=True, exist_ok=True)
        out = pd.DataFrame({
            "DateTime": g["ts"].dt.strftime("%Y-%m-%d %H:%M:%S.%f"),
            "Volume": g["matched_volume"],
            "Price": g["matched_price"],
        }).sort_values("DateTime")
        out.to_csv(d / f"VN30F1M_OBI_{day.strftime('%Y%m%d')}.csv.gz",
                   index=False, compression="gzip")
        written += 1
        if written % 50 == 0:
            print(f"  wrote {written} days", flush=True)
    print(f"done: {written} daily files under {OUT}")


if __name__ == "__main__":
    main()
