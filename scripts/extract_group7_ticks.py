"""Extract 2021-2022 VN30F group7 candidate ticks into obi_ticks format.

The data-repo tick_candidates/group7 monthly files are the same AlgoTrade
matched-trade source as the OBI archive, but cover 2021-2022 — two years
before the OBI tape starts (2023-01). They were rejected by the canonical
tick filter (tick_candidates path), so this script converts them into the
canonical obi_ticks daily layout (DateTime, Volume, Price) where the
OBI_TICKS aux loader picks them up automatically.

Front contract per day = symbol with most rows (same heuristic as
extract_obi_ticks.py). 2023 group7 is skipped: it duplicates the OBI tape.
"""
import sys
from pathlib import Path

import pandas as pd

SRC = Path(
    r"C:\Users\HAI VU\Downloads\data-repo\data"
)
YEARS = ("2021", "2022")
OUT = Path("external/data/obi_ticks")


def main() -> None:
    frames = []
    for year in YEARS:
        for f in sorted((SRC / year / "tick_candidates" / "group7").glob("*.csv.gz")):
            df = pd.read_csv(f)
            df["ts"] = pd.to_datetime(df["datetime"])
            frames.append(df[["ts", "tickersymbol", "price"]])
            print(f"  {f.name}: {len(df):,}", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = df["ts"].dt.date
    print(f"total rows: {len(df):,}  days: {df.date.nunique()}")

    front = (df.groupby(["date", "tickersymbol"]).size()
               .reset_index(name="n")
               .sort_values("n", ascending=False)
               .drop_duplicates("date")
               [["date", "tickersymbol"]])
    df = df.merge(front, on=["date", "tickersymbol"], how="inner")
    print(f"front-contract rows: {len(df):,}")

    written = 0
    for (day, _), g in df.groupby(["date", "tickersymbol"]):
        d = OUT / str(day.year)
        d.mkdir(parents=True, exist_ok=True)
        out = pd.DataFrame({
            "DateTime": g["ts"].dt.strftime("%Y-%m-%d %H:%M:%S.%f"),
            "Volume": pd.NA,
            "Price": g["price"],
        }).sort_values("DateTime")
        out.to_csv(d / f"VN30F1M_GROUP7_{day.strftime('%Y%m%d')}.csv.gz",
                   index=False, compression="gzip")
        written += 1
        if written % 50 == 0:
            print(f"  wrote {written} days", flush=True)
    print(f"done: {written} daily files under {OUT}")


if __name__ == "__main__":
    sys.exit(main())
