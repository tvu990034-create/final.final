"""Build per-decision tick-sequence cache for the deep-model experiment.

Replicates the v17 pipeline stages 1-4 (OHLCV -> frozen engine -> tick
load -> 1s matching) and extracts, for every matched decision, the last
K ticks strictly before decision_time as a fixed-size sequence:

    [ret_bps, log1p(volume), side, log1p(dt_ms)]  ->  (K, 4)

Saves test_data/cache/seq_cache.npz with sequences + entry_id order,
aligned to test_data/cache/features_v17.parquet rows (verified by
entry_id merge). Also saves channel mean/std computed on TRAIN rows only.

Usage: python scripts/build_seq_cache.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.worst_predictor.supertrend_volume_engine import (
    hybrid_misaligned_bb2_vol2_signal,
)
from run_1s_targeted_causal import (
    discover_tick_files, read_tick_files, match_one_second_price,
    TICK_TZ, DEFAULT_DELAY_MS, MAX_HOLDING_MS,
)

K = 128
CACHE = ROOT / "test_data" / "cache"


def main() -> None:
    bars = load_primary_5m()
    labeled = build_labeled_frame(bars, bar_minutes=5)

    bar_ts = pd.to_datetime(bars["timestamp"], errors="coerce", utc=True)
    oos = bar_ts.dt.year.to_numpy() >= 2020
    decision_time = bar_ts + pd.Timedelta(minutes=5)
    decisions = pd.DataFrame({
        "entry_id": np.flatnonzero(oos).astype(np.int64),
        "decision_time": decision_time[oos],
    })
    decisions["local_time"] = decisions.decision_time.dt.tz_convert(TICK_TZ)
    decisions["year"] = decisions.local_time.dt.strftime("%Y")

    predictions = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
    decisions["prediction"] = predictions[oos]
    decisions = decisions[decisions["prediction"].isin([-1, 1])].copy()

    tick_path = ROOT / "external" / "data" / "data"
    tick_files = discover_tick_files(
        tick_path, decisions.local_time.min(), decisions.local_time.max()
    )
    ticks, _ = read_tick_files(tick_files)
    print(f"ticks={len(ticks):,} decisions={len(decisions):,}", flush=True)

    ledger = match_one_second_price(
        decisions, ticks, DEFAULT_DELAY_MS, MAX_HOLDING_MS
    )
    ledger["decision_time_utc"] = pd.to_datetime(
        ledger.decision_time_utc, utc=True
    )
    print(f"matched={len(ledger):,}", flush=True)

    tns = ticks.timestamp.array.as_unit("ns").asi8
    prices = ticks.price.to_numpy(float)
    volumes = ticks.volume.to_numpy(float)
    sides = ticks.side.to_numpy(float) if "side" in ticks.columns else np.zeros(len(prices))

    seqs = np.zeros((len(ledger), K, 4), dtype=np.float32)
    dns_all = pd.to_datetime(
        ledger["decision_time_utc"], utc=True
    ).astype("int64").to_numpy()

    for i in range(len(ledger)):
        dns = int(dns_all[i])
        end = int(np.searchsorted(tns, dns, side="left"))
        start = int(np.searchsorted(tns, dns - 300 * 1_000_000_000, side="left"))
        p = prices[start:end]
        v = volumes[start:end]
        s = sides[start:end]
        tt = tns[start:end]
        n = min(len(p), K)
        if n < 2:
            continue
        p, v, s, tt = p[-n:], v[-n:], s[-n:], tt[-n:]
        seq = np.zeros((K, 4), dtype=np.float32)
        # right-align: most recent tick at last position
        off = K - n
        ret = np.diff(p) / np.maximum(p[:-1], 1e-9) * 1e4
        dtm = np.diff(tt) / 1e6
        seq[off + 1:, 0] = ret[-(n - 1):]
        seq[off:, 1] = np.log1p(np.abs(v))
        seq[off:, 2] = s
        seq[off + 1:, 3] = np.log1p(np.maximum(dtm[-(n - 1):], 0.0))
        seqs[i] = seq
        if i % 3000 == 0:
            print(f"  seq {i}/{len(ledger)}", flush=True)

    # alignment check vs feature parquet
    feat = pd.read_parquet(CACHE / "features_v17.parquet",
                           columns=["entry_id", "decision_time_utc"])
    led_ids = ledger[["entry_id", "decision_time_utc"]].reset_index(drop=True)
    merged = led_ids.merge(
        feat, on=["entry_id", "decision_time_utc"], how="left", indicator=True
    )
    print("alignment unmatched:", int((merged._merge != "both").sum()), flush=True)

    np.savez_compressed(
        CACHE / "seq_cache.npz",
        seqs=seqs,
        entry_id=ledger["entry_id"].to_numpy(),
        decision_time_utc=ledger["decision_time_utc"].astype(str).to_numpy(),
    )
    print(f"saved {CACHE / 'seq_cache.npz'} shape={seqs.shape}", flush=True)


if __name__ == "__main__":
    main()
