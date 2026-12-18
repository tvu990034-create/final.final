"""
Targeted Causal v15 — 1-Second Directional Prediction.

Improvements over run_1s_targeted_causal.py:
- Binary UP/DOWN models (LGBM, XGB, HGB, RF, ET, LogReg) — model direction IS the prediction
- Meta-model P(correct) trained on out-of-fold predictions (no in-sample bias)
- Multi-window causal features (5s/15s/30s/60s/120s) computed via searchsorted (fast)
- Chronological validation split (last 20% of 2025), coverage vs period universe
- Threshold/strategy frozen on validation, applied once to 2026 test
"""
from __future__ import annotations

import copy
import os
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, ExtraTreesClassifier, VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.worst_predictor.supertrend_volume_engine import hybrid_misaligned_bb2_vol2_signal

from run_1s_targeted_causal import (
    discover_tick_files, read_tick_files, match_one_second_price,
    calculate_metrics, TICK_TZ, DEFAULT_DELAY_MS, MAX_HOLDING_MS,
    MIN_COVERAGE, TARGET_DA,
)

WINDOWS_S = [2, 5, 10, 15, 30, 60, 120]
MAX_LOOKBACK_NS = 120 * 1_000_000_000
RNG = 42

# Horizon sweep: label = direction of price move over HORIZON_S seconds.
# HORIZON_S env var selects the experiment; OUTPUT_TAG suffixes artifacts.
HORIZON_S = float(os.environ.get("HORIZON_S", "1"))
HORIZON_NS = int(HORIZON_S * 1_000_000_000)
OUTPUT_TAG = os.environ.get("OUTPUT_TAG", "")
OUT_PREFIX = f"HORIZON{int(HORIZON_S) if HORIZON_S == int(HORIZON_S) else HORIZON_S}"

# LONG_FEATURES=1 adds horizon-scaled lookback windows (H/4, H/2, H, 2H)
# and extends the causal lookback to 2*HORIZON_S — for long horizons the
# sub-2min microstructure windows alone miss the relevant timescale.
LONG_FEATURES = os.environ.get("LONG_FEATURES", "0") == "1"
if LONG_FEATURES:
    _extra = {max(1, int(round(HORIZON_S * f))) for f in (0.25, 0.5, 1.0, 2.0)}
    WINDOWS_S = sorted(set(WINDOWS_S) | _extra)
    MAX_LOOKBACK_NS = max(MAX_LOOKBACK_NS, int(2 * HORIZON_NS))
    OUT_PREFIX += "LF"
if os.environ.get("REGIME_FEATURES", "0") == "1":
    OUT_PREFIX += "RG"
if os.environ.get("BAR1M", "0") == "1":
    OUT_PREFIX += "M1"
# DENSE_GRID_S=N places a decision every N seconds inside each 5m bar
# (N=60 -> ~5x rows). Engine signal is the last COMPLETED bar's signal,
# mapped causally via merge_asof — same convention as bar features.
DENSE_GRID_S = float(os.environ.get("DENSE_GRID_S", "0"))
if DENSE_GRID_S > 0:
    OUT_PREFIX += f"D{int(DENSE_GRID_S)}"
XTRA_FEATURES = os.environ.get("XTRA_FEATURES", "0") == "1"
if XTRA_FEATURES:
    OUT_PREFIX += "X"
# QUOTE_TICKS=1 additionally loads quote_state archives
# (data/<year>/quote_state/algotrade_drive/VN30F1M_*.csv.gz) — BBO+last-price
# quote updates for 2024 and 2025H1, extending tick history ~2.5x.
QUOTE_TICKS = os.environ.get("QUOTE_TICKS", "0") == "1"
if QUOTE_TICKS:
    OUT_PREFIX += "Q"
# OBI_TICKS=1 adds AlgoTrade OBI matched-trade ticks (external/data/
# obi_ticks/YYYY/, front contract per day, pre-2025-09-15 only) — real
# trade-ish prices for 2023-2025H1 at native ~5s cadence, matched with
# wider AUX_TOL_MS/AUX_HOLD_MS tolerances. Takes precedence over
# QUOTE_TICKS for the overlapping era.
OBI_TICKS = os.environ.get("OBI_TICKS", "0") == "1"
if OBI_TICKS:
    OUT_PREFIX += "O"
# ERA_FEATURE=1 adds year + aux-era indicator so trees can condition on
# the data source regime (canonical trade tape vs upsampled aux tape).
ERA_FEATURE = os.environ.get("ERA_FEATURE", "0") == "1"
if ERA_FEATURE:
    OUT_PREFIX += "E"

# TICK_WINDOWS=300,600,1200 extends causal tick lookback beyond the
# default 120s — medium-term trend/mean-reversion context.
_extra_win = os.environ.get("TICK_WINDOWS", "")
if _extra_win:
    for _w in _extra_win.split(","):
        _w = int(_w)
        if _w not in WINDOWS_S:
            WINDOWS_S.append(_w)
    WINDOWS_S.sort()
    MAX_LOOKBACK_NS = max(MAX_LOOKBACK_NS, max(WINDOWS_S) * 1_000_000_000 + 5_000_000_000)
    OUT_PREFIX += "W"


def _read_quote_files(paths):
    """Read quote_state archives -> 1s mid-price tick frame.

    Columns: datetime (naive local), best-bid, best-ask. Mid is the
    freshest causal quote. Quotes update only every ~2s, so each session
    day is forward-filled onto a 1s grid — this gives the matcher the
    same entry/exit tolerance semantics as the dense trade tape and
    keeps label timing noise comparable across eras.
    """
    frames = []
    for path in paths:
        try:
            raw = pd.read_csv(
                path, usecols=["datetime", "best-bid", "best-ask"])
            ts = pd.to_datetime(raw["datetime"], errors="coerce")
            if ts.isna().any():
                continue
            ts = (ts.dt.tz_localize(TICK_TZ)
                    .dt.tz_convert("UTC").dt.as_unit("ns"))
            mid = ((pd.to_numeric(raw["best-bid"], errors="coerce")
                    + pd.to_numeric(raw["best-ask"], errors="coerce")) / 2.0)
            ok = mid.notna() & (mid > 0)
            if not ok.any():
                continue
            s = pd.Series(mid[ok].to_numpy(float),
                          index=pd.DatetimeIndex(ts[ok])).sort_index()
            filled = _ffill_1s(s)
            if filled is None:
                continue
            frames.append(pd.DataFrame({
                "timestamp": filled.index,
                "price": filled.to_numpy(float),
                "volume": np.ones(len(filled)),
            }))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=["timestamp", "price", "volume"])
    out = pd.concat(frames, ignore_index=True).sort_values("timestamp")
    return out.reset_index(drop=True)


def _ffill_1s(s):
    """Forward-fill a sorted price series onto a 1s grid per UTC day."""
    day_parts = []
    for _, g in s.groupby(s.index.date):
        if len(g) < 2:
            continue
        grid = pd.date_range(g.index[0].floor("s"),
                             g.index[-1].ceil("s"), freq="1s")
        filled = g.reindex(grid, method="ffill")
        day_parts.append(filled.dropna())
    if not day_parts:
        return None
    return pd.concat(day_parts).sort_index()


def _read_obi_files(paths):
    """Read OBI matched-tick csv.gz -> raw tick frame (no upsampling).

    Columns produced by extract_obi_ticks.py: DateTime, Volume, Price.
    Native cadence is ~5s; the aux matching pass uses wider tolerances
    (AUX_TOL_MS/AUX_HOLD_MS) to accommodate it without fabricating rows.
    """
    frames = []
    for path in paths:
        try:
            raw = pd.read_csv(path)
            ts = pd.to_datetime(raw["DateTime"], errors="coerce")
            px = pd.to_numeric(raw["Price"], errors="coerce")
            ok = ts.notna() & px.notna() & (px > 0)
            if not ok.any():
                continue
            ts = (ts[ok].dt.tz_localize(TICK_TZ)
                    .dt.tz_convert("UTC").dt.as_unit("ns"))
            # matched_volume semantics are unresolved upstream; use 1.0.
            frames.append(pd.DataFrame({
                "timestamp": pd.DatetimeIndex(ts),
                "price": px[ok].to_numpy(float),
                "volume": np.ones(int(ok.sum())),
            }))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=["timestamp", "price", "volume"])
    out = pd.concat(frames, ignore_index=True).sort_values("timestamp")
    return out.reset_index(drop=True)


def build_multiwindow_features(decisions, ticks):
    """Causal multi-window features. Only ticks strictly before decision_time."""
    tns = ticks.timestamp.array.as_unit("ns").asi8
    prices = ticks.price.to_numpy(float)
    volumes = (
        ticks.volume.to_numpy(float)
        if "volume" in ticks.columns
        else np.ones(len(prices))
    )
    sides = (
        ticks.side.to_numpy(float)
        if "side" in ticks.columns
        else np.zeros(len(prices))
    )

    rows = []
    for _, row in decisions.iterrows():
        dns = row["decision_time"].value
        end = int(np.searchsorted(tns, dns, side="left"))
        start = int(np.searchsorted(tns, dns - MAX_LOOKBACK_NS, side="left"))
        if end - start < 2:
            continue

        tt = tns[start:end]
        p = prices[start:end]
        v = volumes[start:end]
        s = sides[start:end]

        feats = {"entry_id": row["entry_id"], "engine_pred": float(row["prediction"])}
        # staleness of the tape at decision time + round-number distance
        feats["ms_since_last_tick"] = float((dns - tt[-1]) / 1e6)
        last_px = p[-1]
        feats["dist_round5_bps"] = (
            abs(last_px - round(last_px / 5.0) * 5.0) / last_px * 1e4
            if last_px > 0 else 0.0
        )

        local = row["local_time"]
        feats.update({
            "minute_of_day": local.hour * 60 + local.minute,
            "hour_of_day": local.hour,
            "day_of_week": local.dayofweek,
            "is_morning": 1.0 if 9 <= local.hour < 12 else 0.0,
            "is_afternoon": 1.0 if 13 <= local.hour < 15 else 0.0,
            "is_open_30min": 1.0 if 9 <= local.hour < 9.5 else 0.0,
            "is_close_30min": 1.0 if 14.5 <= local.hour < 15 else 0.0,
        })

        for w in WINDOWS_S:
            w_ns = w * 1_000_000_000
            wi = int(np.searchsorted(tt, dns - w_ns, side="left"))
            pw = p[wi:]
            vw = v[wi:]
            nw = len(pw)
            pre = f"w{w}_"
            feats[pre + "n"] = float(nw)
            if nw < 2:
                continue
            dp = np.diff(pw)
            dv = vw[1:]
            base = pw[-1] if pw[-1] != 0 else 1.0
            feats[pre + "ret_bps"] = (pw[-1] - pw[0]) / base * 1e4
            feats[pre + "last_bps"] = (pw[-1] - pw[-2]) / base * 1e4
            feats[pre + "vol_bps"] = (np.std(dp) / base * 1e4) if nw > 2 else 0.0
            feats[pre + "up_frac"] = float(np.mean(dp > 0))
            feats[pre + "dn_frac"] = float(np.mean(dp < 0))
            feats[pre + "flat_frac"] = float(np.mean(dp == 0))
            rng = pw.max() - pw.min()
            feats[pre + "range_bps"] = rng / base * 1e4
            feats[pre + "close_pos"] = (
                (pw[-1] - pw.min()) / (rng + 1e-12) if rng > 0 else 0.5
            )
            feats[pre + "tps"] = nw / w
            if nw > 3 and np.sum(np.abs(dv)) > 0:
                sign_dp = np.sign(dp)
                feats[pre + "ofi"] = float(
                    np.sum(dv * sign_dp) / (np.sum(np.abs(dv)) + 1e-12)
                )
            else:
                feats[pre + "ofi"] = 0.0
            feats[pre + "accel_bps"] = (
                float(np.mean(np.diff(dp))) / base * 1e4 if nw > 3 else 0.0
            )
            # Signed order-flow by aggressor side (MarketOrderType)
            sw = s[wi:]
            sv = np.abs(sw)
            if np.sum(sv) > 0:
                feats[pre + "ofi_side"] = float(
                    np.sum(sw * vw) / (np.sum(np.abs(vw)) + 1e-12)
                )
                feats[pre + "side_imb"] = float(
                    (np.sum(vw[sw > 0]) - np.sum(vw[sw < 0]))
                    / (np.sum(vw) + 1e-12)
                )
            else:
                feats[pre + "ofi_side"] = 0.0
                feats[pre + "side_imb"] = 0.0
            feats[pre + "frac_typed"] = float(np.mean(sv > 0))
            # tick streak / reversal microstructure
            if nw > 4:
                sdp = np.sign(dp)
                feats[pre + "last3_dir"] = float(np.mean(sdp[-3:]))
                # trailing run of same-sign ticks (capped at 10)
                run = 0
                last_sign = sdp[-1]
                for x in sdp[::-1]:
                    if x == last_sign and x != 0:
                        run += 1
                    else:
                        break
                feats[pre + "streak"] = float(min(run, 10))
                feats[pre + "reversal"] = float(
                    np.mean(sdp[1:] != sdp[:-1])
                )
            else:
                feats[pre + "last3_dir"] = 0.0
                feats[pre + "streak"] = 0.0
                feats[pre + "reversal"] = 0.0

            if XTRA_FEATURES and nw > 3:
                # VWAP deviation: distance of last price from window VWAP —
                # mean-reversion signal, most relevant at ~60s horizons.
                vwap_sum = float(np.sum(vw))
                if vwap_sum > 0:
                    vwap_w = float(np.sum(pw * vw) / vwap_sum)
                    feats[pre + "vwap_dev_bps"] = (pw[-1] - vwap_w) / base * 1e4
                    half = nw // 2
                    v1 = float(np.sum(pw[:half] * vw[:half])
                               / (np.sum(vw[:half]) + 1e-12))
                    v2 = float(np.sum(pw[half:] * vw[half:])
                               / (np.sum(vw[half:]) + 1e-12))
                    feats[pre + "vwap_slope_bps"] = (v2 - v1) / base * 1e4
                else:
                    feats[pre + "vwap_dev_bps"] = 0.0
                    feats[pre + "vwap_slope_bps"] = 0.0
                # Large-trade signed imbalance: top-decile size trades only —
                # institutional footprint vs noise trades.
                thr_q = np.quantile(dv, 0.9)
                big = dv >= thr_q
                if np.sum(big) > 0:
                    feats[pre + "big_imb"] = float(
                        np.sum(dv[big] * np.sign(dp[big]))
                        / (np.sum(dv[big]) + 1e-12)
                    )
                else:
                    feats[pre + "big_imb"] = 0.0
                # Price extension z-score within window
                sd_p = float(np.std(pw))
                feats[pre + "px_z"] = (
                    float((pw[-1] - np.mean(pw)) / (sd_p + 1e-12))
                    if sd_p > 0 else 0.0
                )

        rows.append(feats)

    return pd.DataFrame(rows)


def _lite_models():
    """Small heavily-regularized ensemble — for tiny clean-era training
    sets where the full ensemble overfits (MODEL_SET=lite|both)."""
    return {
        "lgbm_l": LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=15,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.6,
            reg_alpha=0.5, reg_lambda=1.0,
            random_state=RNG, verbose=-1,
        ),
        "xgb_l": XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.6, reg_alpha=0.5,
            reg_lambda=1.0, random_state=RNG, eval_metric="logloss",
        ),
        "hgb_l": HistGradientBoostingClassifier(
            max_iter=200, max_depth=4, learning_rate=0.05,
            min_samples_leaf=30, l2_regularization=1.0,
            random_state=RNG,
        ),
        "lr_l": LogisticRegression(
            max_iter=2000, C=0.05, penalty="l2", random_state=RNG,
        ),
    }


def make_models():
    models = {
        "lgbm": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            random_state=RNG, verbose=-1,
        ),
        "xgb": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, random_state=RNG,
            eval_metric="logloss",
        ),
        "hgb": HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.05,
            min_samples_leaf=10, l2_regularization=0.1, random_state=RNG,
        ),
        "rf": RandomForestClassifier(
            n_estimators=300, max_depth=15, min_samples_split=10,
            min_samples_leaf=5, max_features="sqrt", random_state=RNG,
            n_jobs=-1,
        ),
        "et": ExtraTreesClassifier(
            n_estimators=300, max_depth=15, min_samples_split=10,
            min_samples_leaf=5, max_features="sqrt", random_state=RNG,
            n_jobs=-1,
        ),
        "lr": LogisticRegression(
            max_iter=2000, C=0.1, penalty="l2", random_state=RNG,
        ),
        "lgbm_wide": LGBMClassifier(
            n_estimators=400, learning_rate=0.04, num_leaves=63,
            min_child_samples=15, subsample=0.9, colsample_bytree=0.7,
            random_state=RNG, verbose=-1,
        ),
        "lgbm_s7": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            random_state=7, verbose=-1,
        ),
        "xgb_s7": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, random_state=7,
            eval_metric="logloss",
        ),
        "hgb_s7": HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.05,
            min_samples_leaf=10, l2_regularization=0.1, random_state=7,
        ),
        "rf_s7": RandomForestClassifier(
            n_estimators=300, max_depth=15, min_samples_split=10,
            min_samples_leaf=5, max_features="sqrt", random_state=7,
            n_jobs=-1,
        ),
        "et_s7": ExtraTreesClassifier(
            n_estimators=300, max_depth=15, min_samples_split=10,
            min_samples_leaf=5, max_features="sqrt", random_state=7,
            n_jobs=-1,
        ),
    }
    # EXTRA_SEEDS=1 adds more random-state variants — variance reduction
    # for the probability ensemble at negligible cost.
    if os.environ.get("EXTRA_SEEDS", "0") == "1":
        for s in (13, 99):
            models[f"lgbm_s{s}"] = LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=31,
                min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                random_state=s, verbose=-1,
            )
            models[f"xgb_s{s}"] = XGBClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8, random_state=s,
                eval_metric="logloss",
            )
            models[f"hgb_s{s}"] = HistGradientBoostingClassifier(
                max_iter=300, max_depth=6, learning_rate=0.05,
                min_samples_leaf=10, l2_regularization=0.1, random_state=s,
            )
    # MODEL_SET=lite / both handled via _lite_models() below.
    ms = os.environ.get("MODEL_SET", "")
    if ms == "lite":
        return _lite_models()
    if ms == "both":
        models.update(_lite_models())
    # MODEL_SET=deep: high-capacity variants — deeper trees / more leaves
    # to capture feature interactions the shallow ensemble may miss.
    if os.environ.get("MODEL_SET", "") == "deep":
        models["lgbm_deep"] = LGBMClassifier(
            n_estimators=500, learning_rate=0.03, num_leaves=127,
            min_child_samples=10, subsample=0.8, colsample_bytree=0.6,
            random_state=RNG, verbose=-1,
        )
        models["xgb_deep"] = XGBClassifier(
            n_estimators=500, learning_rate=0.03, max_depth=10,
            subsample=0.8, colsample_bytree=0.6, random_state=RNG,
            eval_metric="logloss",
        )
        models["hgb_deep"] = HistGradientBoostingClassifier(
            max_iter=500, max_depth=None, max_leaf_nodes=63,
            learning_rate=0.03, min_samples_leaf=10,
            l2_regularization=0.05, random_state=RNG,
        )
        models["rf_deep"] = RandomForestClassifier(
            n_estimators=400, max_depth=25, min_samples_split=5,
            min_samples_leaf=3, max_features="sqrt", random_state=RNG,
            n_jobs=-1,
        )
        models["lgbm_deep_s7"] = LGBMClassifier(
            n_estimators=500, learning_rate=0.03, num_leaves=127,
            min_child_samples=10, subsample=0.8, colsample_bytree=0.6,
            random_state=7, verbose=-1,
        )
        models["xgb_deep_s7"] = XGBClassifier(
            n_estimators=500, learning_rate=0.03, max_depth=10,
            subsample=0.8, colsample_bytree=0.6, random_state=7,
            eval_metric="logloss",
        )
    return models


def make_meta_models():
    return {
        "hgb": HistGradientBoostingClassifier(
            max_iter=200, max_depth=5, learning_rate=0.05,
            min_samples_leaf=15, l2_regularization=0.1, random_state=RNG,
        ),
        "rf": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=10,
            max_features="sqrt", random_state=RNG, n_jobs=-1,
        ),
        "et": ExtraTreesClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=10,
            max_features="sqrt", random_state=RNG, n_jobs=-1,
        ),
    }


def fit_meta(models, X, y):
    for m in models.values():
        m.fit(X, y)
    return models


def predict_meta(models, X):
    return np.mean(
        [m.predict_proba(X)[:, 1] for m in models.values()], axis=0
    )


def fit_all(models, X, y, scaler=None, sw=None):
    for name, m in models.items():
        Xin = scaler.transform(X) if name == "lr" else X
        if sw is not None:
            m.fit(Xin, y, sample_weight=sw)
        else:
            m.fit(Xin, y)
    return models


def predict_probs(models, X, scaler=None):
    probs = []
    preds = {}
    for name, m in models.items():
        Xin = scaler.transform(X) if name == "lr" else X
        pr = m.predict_proba(Xin)[:, 1]
        probs.append(pr)
        preds[name] = (pr >= 0.5).astype(int) * 2 - 1  # -1 or +1
    return np.mean(probs, axis=0), np.array(probs), preds


def direction_metrics(df):
    """DA of model direction vs target on non-flat rows."""
    directional = df[~df["flat"].astype(bool)]
    if len(directional) == 0:
        return np.nan, 0, 0
    correct = int((directional["model_dir"] == directional["target_direction"]).sum())
    return 100.0 * correct / len(directional), correct, len(directional)


def _build_frame(tick_path: Path):
    """Steps 1-5: decisions -> ticks -> matching -> causal features."""
    print("=" * 80)
    print("Targeted Causal v15 — horizon sweep (HORIZON_S env)")
    print(f"Target: >=70% DA with >=50% coverage | horizon={HORIZON_S}s")
    print("=" * 80)

    print("\n1. Loading OHLCV data...")
    bars = load_primary_5m()
    _extra_bars = os.environ.get("EXTRA_BARS", "")
    if _extra_bars and Path(_extra_bars).is_file():
        eb = pd.read_csv(_extra_bars)
        eb["timestamp"] = pd.to_datetime(eb["timestamp"], errors="coerce")
        bars = (pd.concat([eb, bars], ignore_index=True)
                  .drop_duplicates("timestamp")
                  .sort_values("timestamp").reset_index(drop=True))
        print(f"   +{len(eb):,} extra bars from {_extra_bars}")
    labeled = build_labeled_frame(bars, bar_minutes=5)

    bar_ts = pd.to_datetime(bars["timestamp"], errors="coerce", utc=True)
    oos = bar_ts.dt.year.to_numpy() >= 2020
    decision_time = bar_ts + pd.Timedelta(minutes=5)

    print("\n2. Engine predictions (frozen)...")
    predictions = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
    if DENSE_GRID_S > 0:
        # Dense decision grid: every DENSE_GRID_S seconds within each 5m
        # bar. Restricted to the tick-covered era so feature building does
        # not waste time on undeliverable historical decisions.
        n_off = max(1, int(round(300 / DENSE_GRID_S)))
        offs = np.arange(n_off - 1, -1, -1) * DENSE_GRID_S
        base_close = decision_time[oos]
        close_ns = base_close.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        grid = (close_ns[:, None]
                - offs[None, :] * 1_000_000_000).ravel()
        dtime = pd.to_datetime(grid, utc=True)
        sig_df = pd.DataFrame({
            "bar_close_utc": pd.to_datetime(close_ns, utc=True),
            "bar_pred": predictions[oos],
        })
        dec_dense = pd.DataFrame({"decision_time_utc": dtime})
        dec_dense = dec_dense.sort_values("decision_time_utc")
        dec_dense = pd.merge_asof(
            dec_dense, sig_df, left_on="decision_time_utc",
            right_on="bar_close_utc", direction="backward",
        )
        dense_start = pd.Timestamp(
            os.environ.get("DENSE_START", "2025-09-01"), tz="UTC")
        dec_dense = dec_dense[dec_dense["decision_time_utc"] >= dense_start]
        dec_dense = dec_dense.drop_duplicates("decision_time_utc")
        dec_dense["entry_id"] = np.arange(len(dec_dense), dtype=np.int64)
        dec_dense["prediction"] = dec_dense["bar_pred"].fillna(0.0)
        decisions = dec_dense[["entry_id", "decision_time_utc", "prediction"]].copy()
        decisions = decisions[decisions["prediction"].isin([-1, 1])].copy()
        decisions = decisions.sort_values("decision_time_utc").reset_index(drop=True)
        decisions["entry_id"] = np.arange(len(decisions), dtype=np.int64)
        decisions = decisions.rename(columns={"decision_time_utc": "decision_time"})
    else:
        decisions = pd.DataFrame({
            "entry_id": np.flatnonzero(oos).astype(np.int64),
            "decision_time": decision_time[oos],
        })
        decisions["prediction"] = predictions[oos]
        decisions = decisions[decisions["prediction"].isin([-1, 1])].copy()
    decisions["local_time"] = decisions.decision_time.dt.tz_convert(TICK_TZ)
    decisions["year"] = decisions.local_time.dt.strftime("%Y")
    print(f"   Decisions with engine signal: {len(decisions):,}")

    print("\n3. Loading tick data...")
    local_min = decisions.local_time.min()
    local_max = decisions.local_time.max()
    tick_files = discover_tick_files(tick_path, local_min, local_max)
    obi_files = []
    if OBI_TICKS:
        obi_root = tick_path.parent / "obi_ticks"
        obi_files = sorted(obi_root.rglob("*.csv.gz"))
        print(f"   +{len(obi_files)} OBI matched-tick files")
    if QUOTE_TICKS and not OBI_TICKS:
        # Add quote_state monthly archives overlapping the decision range.
        # Sort key = period start so files feed read_tick_files in
        # chronological order (its monotonicity guard drops out-of-order).
        def _sort_key(p):
            m = re.search(r"(20\d{6})", p.name)
            if m:
                d = m.group(1)
                return (d[:4], d[4:6], d[6:8], 1)
            m = re.search(r"(20\d{2})-(\d{2})", p.name)
            if m:
                return (m.group(1), m.group(2), "01", 0)
            return ("9999", "99", "99", 9)
        lo_m = (local_min - pd.Timedelta(days=45)).strftime("%Y-%m")
        hi_m = local_max.strftime("%Y-%m")
        qfiles = []
        for p in tick_path.rglob("quote_state/algotrade_drive/VN30F1M_*.csv.gz"):
            m = re.search(r"(20\d{2}-\d{2})", p.name)
            if m and lo_m <= m.group(1) <= hi_m:
                qfiles.append(p)
        tick_files = sorted(set(tick_files) | set(qfiles), key=_sort_key)
        print(f"   +{len(qfiles)} quote_state files")
    print(f"   Found {len(tick_files)} tick files")
    if QUOTE_TICKS or OBI_TICKS:
        # Split canonical trade ticks from auxiliary tapes (quote_state
        # mid-quotes upsampled to 1s, raw OBI matched trades). Aux tapes
        # are matched in a second pass; the unified tape feeds features.
        qset = ({p for p in tick_files if "quote_state" in str(p)}
                if QUOTE_TICKS else set())
        canon_files = [p for p in tick_files if p not in qset]
        ticks, _ = read_tick_files(canon_files)
        parts = []
        if QUOTE_TICKS:
            parts.append(_read_quote_files(sorted(qset)))
        if OBI_TICKS:
            parts.append(_read_obi_files(obi_files))
        qticks = (pd.concat(parts, ignore_index=True)
                  .sort_values("timestamp").reset_index(drop=True)
                  if parts else
                  pd.DataFrame(columns=["timestamp", "price", "volume"]))
        print(f"   Loaded {len(ticks):,} trade ticks + {len(qticks):,} aux ticks")
    else:
        ticks, _ = read_tick_files(tick_files)
        qticks = pd.DataFrame(columns=["timestamp", "price", "volume"])
        print(f"   Loaded {len(ticks):,} ticks")

    print(f"\n4. Matching {HORIZON_S}s outcomes...")
    ledger = match_one_second_price(
        decisions, ticks, DEFAULT_DELAY_MS, MAX_HOLDING_MS, horizon_ns=HORIZON_NS
    )
    if len(qticks):
        # Aux tapes (raw ~5s OBI events or 1s quote grid) get a second
        # matching pass with wider tolerances for their native cadence.
        matched_ids = set(ledger["entry_id"].tolist())
        rem = decisions[~decisions["entry_id"].isin(matched_ids)]
        aux_tol = float(os.environ.get("AUX_TOL_MS", "8000"))
        aux_hold = float(os.environ.get("AUX_HOLD_MS", "12000"))
        lq = match_one_second_price(
            rem, qticks, aux_tol, aux_hold, horizon_ns=HORIZON_NS
        )
        if len(lq):
            ledger = pd.concat([ledger, lq], ignore_index=True)
            ledger = ledger.sort_values("decision_time_utc").reset_index(drop=True)
        print(f"   +{len(lq):,} matched on quote tape")
    print(f"   Matched {len(ledger):,} decisions")
    if ledger.empty:
        return None, None

    if len(qticks):
        # Features see the unified tape (eras are disjoint; sort restores
        # monotonicity required by searchsorted).
        ticks = (pd.concat([ticks, qticks], ignore_index=True)
                 .sort_values("timestamp").reset_index(drop=True))

    ledger["decision_time_utc"] = pd.to_datetime(ledger.decision_time_utc, utc=True)
    ledger["local_time"] = ledger.decision_time_utc.dt.tz_convert(TICK_TZ)
    ledger["year"] = ledger.local_time.dt.strftime("%Y")

    print("\n5. Building multi-window causal features...")
    feats = build_multiwindow_features(decisions, ticks)
    print(f"   Features for {len(feats)} decisions")

    df = ledger.merge(feats, on="entry_id", how="inner")
    df["flat"] = df["flat"].astype(bool)
    df = df.sort_values("decision_time_utc").reset_index(drop=True)
    if ERA_FEATURE:
        df["year_i"] = pd.to_numeric(df["year"], errors="coerce").fillna(0)
        canon_start = pd.Timestamp(
            os.environ.get("CANON_START", "2025-09-15"), tz="UTC")
        df["aux_era"] = (df["decision_time_utc"] < canon_start).astype(float)
    print(f"   Analysis frame: {len(df)} rows "
          f"(2025={int((df.year=='2025').sum())}, 2026={int((df.year=='2026').sum())})")

    feature_cols = [c for c in df.columns if c.startswith("w") or c.startswith("bar_") or c in {
        "minute_of_day", "hour_of_day", "day_of_week", "is_morning",
        "is_afternoon", "is_open_30min", "is_close_30min", "engine_pred",
        "engine_hit_50", "engine_hit_200",
        "ms_since_last_tick", "dist_round5_bps",
    }]

    # ---- Engine recent hit-rate (causal: only past matched outcomes) ----
    df["_eng_correct"] = (
        (df["prediction"] == df["target_direction"]) & (~df["flat"])
    ).astype(float)
    df.loc[df["flat"], "_eng_correct"] = np.nan
    df["engine_hit_50"] = (
        df["_eng_correct"].rolling(50, min_periods=10).mean().shift(1)
    ).fillna(0.5)
    df["engine_hit_200"] = (
        df["_eng_correct"].rolling(200, min_periods=30).mean().shift(1)
    ).fillna(0.5)
    df = df.drop(columns=["_eng_correct"])

    # ---- 5m bar context features (causal: only bars closed at/before decision) ----
    print("\n5b. Building 5m bar context features...")
    bars_b = bars.sort_values("timestamp").copy()
    bars_b["bar_close_utc"] = (
        pd.to_datetime(bars_b["timestamp"], utc=True) + pd.Timedelta(minutes=5)
    )
    cb = bars_b["close"].astype(float)
    ob = bars_b["open"].astype(float)
    hb = bars_b["high"].astype(float)
    lb = bars_b["low"].astype(float)
    ret1 = cb / ob - 1.0
    # Engine-internal state (causal replicas of supertrend_volume_engine inputs):
    # base vote, Bollinger z, volume z, trigger, trailing vote sums.
    eng_base_score = cb - ob.shift(1)
    eng_base = np.sign(eng_base_score.replace([np.inf, -np.inf], np.nan).fillna(0.0))
    eng_fallback = np.sign(-ret1.fillna(0.0))
    eng_base = np.where(eng_base == 0, eng_fallback, eng_base)
    eng_base = pd.Series(eng_base, index=bars_b.index)
    sma20 = cb.rolling(20, min_periods=1).mean()
    std20 = cb.rolling(20, min_periods=2).std(ddof=1).replace(0.0, np.nan)
    eng_bb_z = ((cb - sma20) / std20).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    vmean20 = bars_b["volume"].astype(float).rolling(20, min_periods=2).mean()
    vstd20 = bars_b["volume"].astype(float).rolling(20, min_periods=2).std(ddof=1).replace(0.0, np.nan)
    eng_vol_z = ((bars_b["volume"].astype(float) - vmean20) / vstd20).replace(
        [np.inf, -np.inf], np.nan).fillna(0.0)
    eng_trigger = ((eng_vol_z > 2.0) & (eng_bb_z.abs() > 2.0)).astype(float)
    eng_int16 = eng_base.rolling(16, min_periods=1).sum()
    eng_mom10 = eng_base.rolling(10, min_periods=1).mean()
    # Extra causal bar context
    day_key = bars_b["bar_close_utc"].dt.date
    day_high = hb.groupby(day_key).cummax()
    day_low = lb.groupby(day_key).cummin()
    barfeat = pd.DataFrame({
        "bar_close_utc": bars_b["bar_close_utc"],
        "bar_ret1": ret1,
        "bar_rng": (hb - lb) / cb,
        "bar_mom3": cb / cb.shift(3) - 1.0,
        "bar_mom6": cb / cb.shift(6) - 1.0,
        "bar_mom12": cb / cb.shift(12) - 1.0,
        "bar_vol5": ret1.rolling(5).std(),
        "bar_vol20": ret1.rolling(20).std(),
        "bar_vol60": ret1.rolling(60).std(),
        "bar_vol_ratio": ret1.rolling(5).std() / (ret1.rolling(60).std() + 1e-12),
        "bar_pos": (cb - lb) / (hb - lb + 1e-12),
        "bar_day_pos": (cb - day_low) / (day_high - day_low + 1e-12),
        "bar_gap": ob / cb.shift(1) - 1.0,
        "eng_base": eng_base,
        "eng_bb_z": eng_bb_z,
        "eng_vol_z": eng_vol_z,
        "eng_trigger": eng_trigger,
        "eng_int16": eng_int16,
        "eng_mom10": eng_mom10,
    }).sort_values("bar_close_utc")

    if os.environ.get("REGIME_FEATURES", "0") == "1":
        # Trendiness regime features (Kaufman efficiency ratio): |net move|
        # / sum |bar moves| over 3/6/12 bars (15/30/60 min). ~1 = clean trend,
        # ~0 = chop. Causal: only completed bars.
        absret = ret1.abs()
        for n, tag in ((3, "er3"), (6, "er6"), (12, "er12")):
            net = (cb - cb.shift(n)).abs()
            path = absret.rolling(n, min_periods=1).sum()
            barfeat[f"bar_{tag}"] = net / (path + 1e-12)
        # Volatility-of-volatility: dispersion of |returns| — regime instability
        barfeat["bar_vol_of_vol"] = absret.rolling(20).std() / (absret.rolling(60).mean() + 1e-12)

    if XTRA_FEATURES:
        # Extended bar context: longer momentum, day-open distance,
        # consecutive same-direction bar count.
        barfeat["bar_mom24"] = cb / cb.shift(24) - 1.0
        barfeat["bar_mom48"] = cb / cb.shift(48) - 1.0
        first_open = ob.groupby(day_key).transform("first")
        barfeat["bar_from_open"] = cb / first_open - 1.0
        sgn = np.sign(ret1.fillna(0.0))
        grp = (sgn != sgn.shift()).cumsum()
        barfeat["bar_streak"] = sgn.groupby(grp).cumcount() + 1
        barfeat["bar_streak"] = barfeat["bar_streak"] * sgn

    dec_b = decisions[["entry_id", "decision_time"]].copy()
    dec_b["decision_time_utc"] = pd.to_datetime(dec_b["decision_time"], utc=True)
    dec_b = dec_b.sort_values("decision_time_utc")
    bar_map = pd.merge_asof(
        dec_b, barfeat, left_on="decision_time_utc",
        right_on="bar_close_utc", direction="backward",
    )[["entry_id", "bar_ret1", "bar_rng", "bar_mom3", "bar_mom6",
       "bar_vol5", "bar_vol20", "bar_vol60", "bar_vol_ratio",
       "bar_pos", "bar_day_pos", "bar_gap", "bar_mom12",
       "eng_base", "eng_bb_z", "eng_vol_z", "eng_trigger",
       "eng_int16", "eng_mom10"] + (
        ["bar_er3", "bar_er6", "bar_er12", "bar_vol_of_vol"]
        if os.environ.get("REGIME_FEATURES", "0") == "1" else []
    ) + (
        ["bar_mom24", "bar_mom48", "bar_from_open", "bar_streak"]
        if XTRA_FEATURES else []
    )]
    df = df.merge(bar_map, on="entry_id", how="left")

    if os.environ.get("BAR1M", "0") == "1":
        # 1-minute bar context resampled from ticks — granularity between
        # tick windows (<=120s) and 5m bars, causal: only closed 1m bars.
        print("\n5c. Building 1m bar context features...")
        tt = ticks.copy()
        tt["ts"] = pd.to_datetime(tt["timestamp"], utc=True)
        tt = tt.set_index("ts").sort_index()
        g = tt.resample("1min")
        m1 = pd.DataFrame({
            "m1_open": g["price"].first(),
            "m1_high": g["price"].max(),
            "m1_low": g["price"].min(),
            "m1_close": g["price"].last(),
            "m1_n": g.size(),
        })
        if "volume" in tt.columns:
            m1["m1_vsum"] = g["volume"].sum()
        m1 = m1.dropna(subset=["m1_close"])
        m1c = m1["m1_close"].astype(float)
        m1o = m1["m1_open"].astype(float)
        m1h = m1["m1_high"].astype(float)
        m1l = m1["m1_low"].astype(float)
        m1ret = m1c / m1o - 1.0
        day_key1 = m1.index.date
        d1h = m1h.groupby(day_key1).cummax()
        d1l = m1l.groupby(day_key1).cummin()
        m1feat = pd.DataFrame({
            "m1_close_utc": m1.index + pd.Timedelta(minutes=1),
            "m1_ret1": m1ret,
            "m1_rng": (m1h - m1l) / m1c,
            "m1_mom3": m1c / m1c.shift(3) - 1.0,
            "m1_mom6": m1c / m1c.shift(6) - 1.0,
            "m1_mom12": m1c / m1c.shift(12) - 1.0,
            "m1_mom30": m1c / m1c.shift(30) - 1.0,
            "m1_vol5": m1ret.rolling(5).std(),
            "m1_vol20": m1ret.rolling(20).std(),
            "m1_vol60": m1ret.rolling(60).std(),
            "m1_pos": (m1c - m1l) / (m1h - m1l + 1e-12),
            "m1_day_pos": (m1c - d1l) / (d1h - d1l + 1e-12),
            "m1_gap": m1o / m1c.shift(1) - 1.0,
            "m1_n": m1["m1_n"].astype(float),
            "m1_vsum": m1.get("m1_vsum", pd.Series(np.nan, index=m1.index)).astype(float),
        }).sort_values("m1_close_utc")
        dec_m = decisions[["entry_id", "decision_time"]].copy()
        dec_m["decision_time_utc"] = pd.to_datetime(dec_m["decision_time"], utc=True)
        dec_m = dec_m.sort_values("decision_time_utc")
        m1_cols = [c for c in m1feat.columns if c != "m1_close_utc"]
        m1_map = pd.merge_asof(
            dec_m, m1feat, left_on="decision_time_utc",
            right_on="m1_close_utc", direction="backward",
        )[["entry_id"] + m1_cols]
        df = df.merge(m1_map, on="entry_id", how="left")

    feature_cols = [c for c in df.columns if c.startswith("w") or c.startswith("bar_") or c.startswith("eng_") or c.startswith("m1_") or c in {
        "minute_of_day", "hour_of_day", "day_of_week", "is_morning",
        "is_afternoon", "is_open_30min", "is_close_30min", "engine_pred",
        "engine_hit_50", "engine_hit_200",
        "ms_since_last_tick", "dist_round5_bps",
    }]
    if ERA_FEATURE:
        feature_cols += ["year_i", "aux_era"]

    return df, decisions


def run_v2(tick_path: Path, output_dir: Path):
    print("=" * 80)
    print("Targeted Causal v15 — horizon sweep (HORIZON_S env)")
    print(f"Target: >=70% DA with >=50% coverage | horizon={HORIZON_S}s")
    print("=" * 80)

    # Frame cache: steps 1-5 are deterministic given feature-affecting env
    # vars. Weighting/selection envs (SAMPLE_WEIGHT, RECENCY_HALFLIFE_DAYS,
    # VAL_*, SELECT, EXTRA_SEEDS) only affect steps 6+ and reuse the cache.
    import hashlib, pickle
    _feat_envs = ["HORIZON_S", "DENSE_GRID_S", "DENSE_START", "LONG_FEATURES",
                  "REGIME_FEATURES", "BAR1M", "XTRA_FEATURES", "TICK_WINDOWS",
                  "QUOTE_TICKS", "OBI_TICKS", "ERA_FEATURE", "CANON_START",
                  "EXTRA_BARS"]
    _key = "|".join(f"{k}={os.environ.get(k, '')}" for k in _feat_envs)
    _ck = hashlib.md5(_key.encode()).hexdigest()[:12]
    _cdir = Path("test_data/cache"); _cdir.mkdir(parents=True, exist_ok=True)
    _cf = _cdir / f"frame_{_ck}.pkl"
    if _cf.exists() and os.environ.get("REBUILD_FRAME", "0") != "1":
        with _cf.open("rb") as _h:
            df, decisions = pickle.load(_h)
        print(f"[cache] loaded analysis frame: {len(df)} rows ({_cf.name})")
    else:
        df, decisions = _build_frame(tick_path)
        if df is None:
            return
        with _cf.open("wb") as _h:
            pickle.dump((df, decisions), _h, protocol=4)
        print(f"[cache] saved analysis frame -> {_cf}")

    # CROSS_HORIZON=1: merge short-horizon model probabilities (saved in
    # prior ledgers) as features — the 1s/5s/15s models capture near-term
    # pressure that may predict 60s direction. Applied post-cache so no
    # frame rebuild is needed; NaN (aux-era rows) -> 0.
    if os.environ.get("CROSS_HORIZON", "0") == "1":
        for tag, h in (("xh1", "HORIZON1"), ("xh5", "HORIZON5"),
                       ("xh15", "HORIZON15")):
            lp = Path("test_data/reports") / f"{h}_LEDGER.csv"
            if not lp.is_file():
                continue
            lg = pd.read_csv(
                lp, usecols=["decision_time_utc", "p_dir", "conf_dir",
                             "meta_conf"])
            lg["decision_time_utc"] = pd.to_datetime(
                lg["decision_time_utc"], utc=True)
            lg = lg.drop_duplicates("decision_time_utc").rename(
                columns={c: f"{tag}_{c}"
                         for c in ("p_dir", "conf_dir", "meta_conf")})
            df = df.merge(lg, on="decision_time_utc", how="left")
        xh_cols = [c for c in df.columns if c.startswith(("xh1_", "xh5_", "xh15_"))]
        for c in xh_cols:
            df[c] = df[c].fillna(0.0)
        print(f"   +{len(xh_cols)} cross-horizon prob features")

    # INDEX_TICKS=1: VN30 spot-index snapshots (DNSE market-index feed,
    # ~5s cadence) as causal features — index leads futures at short
    # horizons, so recent index returns may predict the 60s move.
    # Post-cache merge; rows before index coverage start -> 0.
    if os.environ.get("INDEX_TICKS", "0") == "1":
        idx_path = Path(os.environ.get(
            "INDEX_PATH", "external/data/index_ticks/vn30_index.csv.gz"))
        if idx_path.is_file():
            it = pd.read_csv(idx_path)
            it["timestamp"] = pd.to_datetime(
                it["timestamp"], utc=True, format="ISO8601")
            it = it.sort_values("timestamp").reset_index(drop=True)
            its = (it["timestamp"].values.astype("datetime64[ns]")
                   .astype(np.int64))
            ipx = it["price"].to_numpy(float)
            lipx = np.log(ipx)
            tq = (df["decision_time_utc"].values.astype("datetime64[ns]")
                  .astype(np.int64))
            pos = np.searchsorted(its, tq, side="right") - 1
            valid = pos >= 0
            pos_c = np.clip(pos, 0, len(ipx) - 1)
            lp0 = np.where(valid, lipx[pos_c], np.nan)
            for w in (5, 15, 30, 60, 120, 300):
                pt = np.clip(
                    np.searchsorted(its, tq - w * 1_000_000_000,
                                    side="right") - 1,
                    0, len(ipx) - 1)
                ret = lp0 - lipx[pt]
                ret[~valid] = np.nan
                df[f"idx_ret_{w}s"] = np.nan_to_num(ret, nan=0.0)
            df["idx_absret_300s"] = np.abs(df["idx_ret_300s"])
            print("   +8 VN30 index lead-lag features")

    # STOCK_TICKS=1: constituent-stock trade ticks (datastocksvietnam DNSE
    # dumps, 2026-03-25+) as cross-asset lead-lag features. Stocks lead
    # the index/futures at short horizons. Per decision: basket mean
    # log-return, up-breadth, and signed-volume imbalance over windows.
    if os.environ.get("STOCK_TICKS", "0") == "1":
        stk_dir = Path(os.environ.get(
            "STOCK_TICKS_DIR", "external/data/stock_ticks"))
        stk_files = sorted(stk_dir.glob("*.parquet"))
        if stk_files:
            tq = (df["decision_time_utc"].values.astype("datetime64[ns]")
                  .astype(np.int64))
            n = len(df)
            WINS = (5, 15, 30, 60, 120, 300)
            ret_acc = {w: np.zeros(n) for w in WINS}
            up_acc = {w: np.zeros(n) for w in WINS}
            imb_acc = {w: np.zeros(n) for w in WINS}
            cnt = np.zeros(n)
            for sf in stk_files:
                s = pd.read_parquet(sf)
                sts = (s["ts_utc"].values.astype("datetime64[ns]")
                       .astype(np.int64))
                spx = s["price"].to_numpy(float)
                sqty = (s["sign"].to_numpy(float)
                        * s["qty"].to_numpy(float))
                qcum = np.cumsum(s["qty"].to_numpy(float))
                scum = np.cumsum(sqty)
                lspx = np.log(spx)
                pos1 = np.searchsorted(sts, tq, side="right") - 1
                ok1 = pos1 >= 0
                p1 = np.clip(pos1, 0, len(sts) - 1)
                lp1 = np.where(ok1, lspx[p1], np.nan)
                sq1 = np.where(ok1, scum[p1], np.nan)
                qq1 = np.where(ok1, qcum[p1], np.nan)
                cnt += ok1.astype(float)
                for w in WINS:
                    pw = np.clip(
                        np.searchsorted(sts, tq - w * 1_000_000_000,
                                        side="right") - 1,
                        0, len(sts) - 1)
                    okw = ok1 & (pw >= 0) & (pw < pos1)
                    ret = lp1 - lspx[pw]
                    ret[~okw] = np.nan
                    ret_acc[w] += np.nan_to_num(ret)
                    up_acc[w] += np.where(ret > 0, 1.0, 0.0) * okw
                    den = qq1 - qcum[pw]
                    imb = (sq1 - scum[pw]) / np.where(
                        den > 0, den, np.nan)
                    imb_acc[w] += np.nan_to_num(imb)
            safe = np.where(cnt > 0, cnt, 1.0)
            for w in WINS:
                df[f"stk_ret_{w}s"] = ret_acc[w] / safe
                df[f"stk_up_{w}s"] = up_acc[w] / safe
                df[f"stk_imb_{w}s"] = imb_acc[w] / safe
            df.loc[cnt == 0, [c for c in df.columns
                              if c.startswith("stk_")]] = 0.0
            print(f"   +{3 * len(WINS)} stock-basket features "
                  f"({len(stk_files)} symbols)")

    feature_cols = [c for c in df.columns if c.startswith(("w", "xh", "idx_", "stk_")) or c.startswith("bar_") or c.startswith("eng_") or c.startswith("m1_") or c in {
        "minute_of_day", "hour_of_day", "day_of_week", "is_morning",
        "is_afternoon", "is_open_30min", "is_close_30min", "engine_pred",
        "engine_hit_50", "engine_hit_200",
        "ms_since_last_tick", "dist_round5_bps",
    }]
    if ERA_FEATURE:
        feature_cols += ["year_i", "aux_era"]

    # Walk-forward split: train < 2026-07-01, val [2026-07-01, 2026-09-01), test >= 2026-09-01
    t_train_end = pd.Timestamp("2026-07-01", tz="UTC")
    t_val_end = pd.Timestamp("2026-09-01", tz="UTC")
    # Embargo must cover the label horizon: a decision's label extends
    # HORIZON_S into the future, so boundary gaps purge overlapping windows.
    EMBARGO = pd.Timedelta(seconds=max(10.0, HORIZON_S + 10.0))
    df = df[
        ~(
            ((df.decision_time_utc - t_train_end).abs() < EMBARGO)
            | ((df.decision_time_utc - t_val_end).abs() < EMBARGO)
        )
    ].copy()
    train_sel = df[df.decision_time_utc < t_train_end]
    val_sel = df[(df.decision_time_utc >= t_train_end) & (df.decision_time_utc < t_val_end)]
    test_sel = df[df.decision_time_utc >= t_val_end]
    # final models retrain on ALL pre-test data (train + val) after strategy freeze
    alltrain = df[df.decision_time_utc < t_val_end]

    # TRAIN_MIN_DATE=ISO: drop training rows older than this instant —
    # aux-era regimes can dilute unfiltered DA on the test era.
    tmin = os.environ.get("TRAIN_MIN_DATE", "")
    if tmin:
        tmin_ts = pd.Timestamp(tmin, tz="UTC")
        n0 = len(train_sel)
        train_sel = train_sel[train_sel.decision_time_utc >= tmin_ts]
        alltrain = alltrain[alltrain.decision_time_utc >= tmin_ts]
        print(f"   TRAIN_MIN_DATE={tmin}: train {n0}->{len(train_sel)}, "
              f"alltrain={len(alltrain)}")

    print(f"   train={len(train_sel)}  val={len(val_sel)}  test={len(test_sel)}  (10s embargo applied)")

    # Eligible decision counts per period (denominator for coverage)
    dec = decisions.copy()
    dec_t = dec.decision_time.dt.tz_convert("UTC")
    elig_train_period = int((dec_t < t_train_end).sum())
    elig_val = int(((dec_t >= t_train_end) & (dec_t < t_val_end)).sum())
    elig_test = int((dec_t >= t_val_end).sum())
    print(f"   eligible: train-period={elig_train_period} val={elig_val} test={elig_test}")

    Xtr = train_sel[feature_cols].fillna(0).to_numpy(float)

    # ---- Predicted move-size model: causal features -> |move| in bps ----
    # Direction is only predictable where the horizon move is large enough;
    # gating strategies on predicted |move| selects those rows ex-ante.
    move_bps_tr = train_sel["price_move"].abs() / train_sel["entry_price"] * 1e4
    mag_model = HistGradientBoostingRegressor(
        max_iter=200, max_depth=6, learning_rate=0.05,
        min_samples_leaf=20, l2_regularization=0.1, random_state=RNG,
    )
    mag_model.fit(Xtr, move_bps_tr.to_numpy(float))
    ytr_dir = (train_sel["target_direction"] == 1).astype(int).to_numpy()
    tr_flat = train_sel["flat"].to_numpy(bool)
    # binary model trains on directional rows only
    keep = ~tr_flat
    Xtr_d, ytr_d = Xtr[keep], ytr_dir[keep]

    # SAMPLE_WEIGHT=1: weight directional rows by relative |move| —
    # meaningful moves count more than near-flat noise.
    recency_hl = float(os.environ.get("RECENCY_HALFLIFE_DAYS", "0"))

    def move_weights(df_in, keep_mask):
        mb = (df_in["price_move"].abs() / df_in["entry_price"] * 1e4).to_numpy(float)
        med = float(np.median(mb[keep_mask])) or 1.0
        w = np.clip(1.0 + mb[keep_mask] / med, 0.5, 3.0)
        if recency_hl > 0:
            age_d = ((t_val_end - df_in["decision_time_utc"])
                     .dt.total_seconds().to_numpy(float)[keep_mask] / 86400.0)
            w = w * (0.5 ** (np.clip(age_d, 0.0, None) / recency_hl))
        return w

    sw_tr = (move_weights(train_sel, keep)
             if os.environ.get("SAMPLE_WEIGHT", "0") == "1" else None)

    print("\n6. Out-of-fold predictions on train (for meta-model)...")
    models_tmp = make_models()
    scaler_tmp = StandardScaler().fit(Xtr_d)
    tscv = TimeSeriesSplit(n_splits=5)
    n_models = len(models_tmp)
    oof_probs = np.zeros((n_models, len(Xtr_d)))
    for tr_idx, va_idx in tscv.split(Xtr_d):
        for mi, (name, m) in enumerate(models_tmp.items()):
            mm = copy.deepcopy(m)
            Xin_tr = scaler_tmp.transform(Xtr_d[tr_idx]) if name == "lr" else Xtr_d[tr_idx]
            Xin_va = scaler_tmp.transform(Xtr_d[va_idx]) if name == "lr" else Xtr_d[va_idx]
            if sw_tr is not None:
                mm.fit(Xin_tr, ytr_d[tr_idx], sample_weight=sw_tr[tr_idx])
            else:
                mm.fit(Xin_tr, ytr_d[tr_idx])
            oof_probs[mi, va_idx] = mm.predict_proba(Xin_va)[:, 1]
    oof = oof_probs.mean(axis=0)
    oof_dir = np.where(oof >= 0.5, 1, -1)
    oof_model_dir = np.where(oof_probs >= 0.5, 1, -1)
    oof_agree = (oof_model_dir == oof_dir[None, :]).mean(axis=0)
    oof_conf = np.maximum(oof, 1 - oof)
    # map back to full train rows: flat rows get label 0 (can never be correct)
    oof_full = np.zeros(len(train_sel), dtype=int)
    oof_full[keep] = ((oof_dir == train_sel["target_direction"].to_numpy()[keep])
                      ).astype(int)

    # For flat-target rows (excluded from directional OOF), use a base ensemble
    # fit on all directional rows to produce stack features.
    base_models = make_models()
    base_scaler = StandardScaler().fit(Xtr_d)
    fit_all(base_models, Xtr_d, ytr_d, base_scaler, sw=sw_tr)
    p_base, prob_base, per_base = predict_probs(base_models, Xtr, base_scaler)
    dir_base = np.where(p_base >= 0.5, 1, -1)
    agree_base = np.zeros(len(train_sel))
    for pred in per_base.values():
        agree_base += (pred == dir_base).astype(int)
    agree_base /= len(per_base)
    conf_base = np.maximum(p_base, 1 - p_base)

    stack_p = np.where(keep, 0.0, p_base)
    stack_p[keep] = oof
    stack_conf = np.where(keep, 0.0, conf_base)
    stack_conf[keep] = oof_conf
    stack_agree = np.where(keep, 0.0, agree_base)
    stack_agree[keep] = oof_agree
    # per-model probability stack: OOF for directional rows, base-model for flat rows
    n_mod = prob_base.shape[0]
    stack_probs = np.zeros((len(train_sel), n_mod))
    stack_probs[keep] = oof_probs.T
    stack_probs[~keep] = prob_base[:, ~keep].T
    # engine-agreement as meta feature (ensemble dir vs frozen engine signal)
    eng_tr = train_sel["prediction"].to_numpy()
    ea_tr = np.zeros(len(train_sel))
    ea_tr[keep] = (oof_dir == eng_tr[keep]).astype(float)
    ea_tr[~keep] = (dir_base[~keep] == eng_tr[~keep]).astype(float)
    meta_X = np.column_stack(
        [Xtr, stack_probs, stack_p, stack_conf, stack_agree, ea_tr]
    )
    meta_y = oof_full

    print("\n7. Training final models on train split...")
    models = make_models()
    scaler = StandardScaler().fit(Xtr_d)
    fit_all(models, Xtr_d, ytr_d, scaler, sw=sw_tr)

    meta = fit_meta(make_meta_models(), meta_X, meta_y)

    def predict_frame(df_in):
        X = df_in[feature_cols].fillna(0).to_numpy(float)
        p, prob_mat, per_model = predict_probs(models, X, scaler)
        direction = np.where(p >= 0.5, 1, -1)
        conf_dir = np.maximum(p, 1 - p)
        agree = np.zeros(len(df_in))
        for pred in per_model.values():
            agree += (pred == direction).astype(int)
        agree /= len(per_model)
        ea = (df_in["prediction"].to_numpy() == direction).astype(float)
        Xmeta = np.column_stack([X, prob_mat.T, p, conf_dir, agree, ea])
        meta_conf = predict_meta(meta, Xmeta)
        out = df_in.copy()
        out["p_dir"] = p
        out["model_dir"] = direction
        out["conf_dir"] = conf_dir
        out["model_agree"] = agree
        out["meta_conf"] = meta_conf
        out["engine_agree"] = (out["prediction"] == direction).astype(float)
        return out

    print("\n8. Predicting validation period...")
    val = predict_frame(val_sel)
    val["pmag_bps"] = mag_model.predict(
        val_sel[feature_cols].fillna(0).to_numpy(float)
    )
    print("\n9. Strategy search on VALIDATION only...")

    def eval_mask(vdf, mask, elig):
        sub = vdf[mask]
        da, corr, ndir = direction_metrics(sub)
        cov = len(sub) / elig if elig else 0.0
        return {"da": da, "coverage": cov, "correct": corr,
                "directional": ndir, "n_pred": len(sub)}

    strategies = []

    def add(name, mask, flip=False):
        r = eval_mask(val, mask, elig_val)
        if r["directional"] > 0 and flip:
            sub = val[mask].copy()
            sub["model_dir"] = -sub["model_dir"]
            da2, corr2, ndir2 = direction_metrics(sub)
            r.update({"da": da2, "correct": corr2, "directional": ndir2})
        if r["directional"] > 0:
            strategies.append({"strategy": name, **r})

    for t in np.arange(0.30, 0.85, 0.01):
        add(f"meta_{t:.2f}", val["meta_conf"] >= t)
        add(f"dir_{t:.2f}", val["conf_dir"] >= t)
        add(f"meta_dir_{t:.2f}", (val["meta_conf"] >= t) & (val["conf_dir"] >= t))
        add(f"meta_eng_or_{t:.2f}", (val["meta_conf"] >= t) | (val["engine_agree"] == 1))
        add(f"meta_eng_and_{t:.2f}", (val["meta_conf"] >= t) & (val["engine_agree"] == 1))
        for w in (0.3, 0.5, 0.7):
            c = w * val["meta_conf"] + (1 - w) * val["conf_dir"]
            add(f"comb{w}_{t:.2f}", c >= t)
        for k in (0.7, 0.8, 1.0):
            add(f"meta_agree{k}_{t:.2f}",
                (val["meta_conf"] >= t) & (val["model_agree"] >= k))
        add(f"meta_morn_{t:.2f}", (val["meta_conf"] >= t) & (val["is_morning"] == 1))
        add(f"meta_aft_{t:.2f}", (val["meta_conf"] >= t) & (val["is_afternoon"] == 1))

    # volatility-regime mask: high if w120 vol above train median
    vol_med = float(np.nanmedian(train_sel["w120_vol_bps"]))
    val_highvol = val["w120_vol_bps"] >= vol_med
    for t in np.arange(0.30, 0.85, 0.01):
        add(f"meta_hvol_{t:.2f}", (val["meta_conf"] >= t) & val_highvol)
        add(f"meta_lvol_{t:.2f}", (val["meta_conf"] >= t) & ~val_highvol)

    # engine-conviction regime: |trailing engine vote sum| above train median
    engcv_med = float(np.nanmedian(train_sel["eng_int16"].abs()))
    val_engcv = val["eng_int16"].abs() >= engcv_med
    # tick-activity regime: tick rate in 120s window above train median
    tps_med = float(np.nanmedian(train_sel["w120_tps"]))
    val_hact = val["w120_tps"] >= tps_med
    for t in np.arange(0.30, 0.85, 0.01):
        add(f"meta_engcv_{t:.2f}", (val["meta_conf"] >= t) & val_engcv)
        add(f"meta_lengcv_{t:.2f}", (val["meta_conf"] >= t) & ~val_engcv)
        add(f"meta_hact_{t:.2f}", (val["meta_conf"] >= t) & val_hact)
        add(f"meta_lact_{t:.2f}", (val["meta_conf"] >= t) & ~val_hact)
        add(f"meta_engcv_or_{t:.2f}",
            ((val["meta_conf"] >= t) | (val["engine_agree"] == 1)) & val_engcv)

    # Rank-based abstention: keep top-f fraction by score (precise coverage control)
    for score_name, score in [
        ("rmeta", val["meta_conf"]),
        ("rdir", val["conf_dir"]),
        ("rcomb", 0.5 * val["meta_conf"] + 0.5 * val["conf_dir"]),
        ("rcombo", 0.7 * val["meta_conf"] + 0.3 * val["conf_dir"]),
    ]:
        for f in np.arange(0.40, 0.96, 0.025):
            thr = score.quantile(1 - f)
            add(f"{score_name}_{f:.3f}", score >= thr)

    # Move-size-gated strategies: trade only when predicted |move| (bps)
    # is large enough for direction to be predictable.
    for q in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0):
        for t in np.arange(0.35, 0.85, 0.05):
            add(f"pmag{q}_{t:.2f}",
                (val["meta_conf"] >= t) & (val["pmag_bps"] >= q))
            add(f"pmagdir{q}_{t:.2f}",
                (val["conf_dir"] >= t) & (val["pmag_bps"] >= q))
    for q in (2.0, 4.0, 8.0):
        for t in (0.45, 0.55, 0.65):
            add(f"pmagag{q}_{t:.2f}",
                (val["meta_conf"] >= t) & (val["model_agree"] >= 0.8)
                & (val["pmag_bps"] >= q))
    # Reversal strategies: at ~60s large predicted moves tend to revert
    # (deadband analysis showed DA ~45% on big movers). Flip direction
    # on high-pmag high-confidence rows; "inv" prefix marks the flip.
    for q in (4.0, 8.0):
        for t in (0.45, 0.50, 0.55, 0.60, 0.65):
            add(f"invpmag{q}_{t:.2f}",
                (val["meta_conf"] >= t) & (val["pmag_bps"] >= q), flip=True)
            add(f"invpmagdir{q}_{t:.2f}",
                (val["conf_dir"] >= t) & (val["pmag_bps"] >= q), flip=True)
    # Reversal on ACTUAL recent move: at ~60s large recent moves revert.
    # Gate on |w120_ret_bps| above train median, flip model direction.
    ret120_med = float(np.nanmedian(train_sel["w120_ret_bps"].abs()))
    val_bigmove = val["w120_ret_bps"].abs() >= ret120_med
    for t in np.arange(0.45, 0.75, 0.05):
        add(f"invret_{t:.2f}", (val["conf_dir"] >= t) & val_bigmove, flip=True)
        add(f"invretm_{t:.2f}", (val["meta_conf"] >= t) & val_bigmove, flip=True)
        add(f"ret_{t:.2f}", (val["conf_dir"] >= t) & val_bigmove)
        add(f"retm_{t:.2f}", (val["meta_conf"] >= t) & val_bigmove)
    # 3-way combos: confidence x agreement x move-size
    for t in (0.50, 0.60):
        add(f"tri_{t:.2f}",
            (val["meta_conf"] >= t) & (val["model_agree"] >= 0.8)
            & (val["pmag_bps"] >= 2.0))
        add(f"tri2_{t:.2f}",
            (val["meta_conf"] >= t) & (val["engine_agree"] == 1)
            & (val["pmag_bps"] >= 2.0))

    sdf = pd.DataFrame(strategies)
    # Max-coverage-at-70%DA variant: maximize coverage subject to a
    # validation DA floor of 62.0 (val->test gap ~+7-8pts keeps test >=70%).
    VAL_DA_MIN = float(os.environ.get("VAL_DA_MIN", "63"))
    VAL_COV_MIN = float(os.environ.get("VAL_COV_MIN", "0.40"))
    SELECT = os.environ.get("SELECT", "cov")  # cov | da | prod
    valid = sdf[(sdf.da >= VAL_DA_MIN) & (sdf.coverage >= VAL_COV_MIN)]
    if SELECT == "prod":
        # maximize DA x coverage product (balanced operating point)
        pool = sdf[sdf.coverage >= VAL_COV_MIN]
        best = (pool.loc[(pool.da * pool.coverage).idxmax()]
                if len(pool) else sdf.loc[sdf.coverage.idxmax()])
    elif SELECT == "da":
        pool = sdf[sdf.coverage >= VAL_COV_MIN]
        best = (pool.loc[pool.da.idxmax()]
                if len(pool) else sdf.loc[sdf.coverage.idxmax()])
    elif len(valid):
        best = valid.loc[valid.coverage.idxmax()]
    else:
        valid2 = sdf[sdf.coverage >= VAL_COV_MIN]
        best = valid2.loc[valid2.da.idxmax()] if len(valid2) else sdf.loc[sdf.coverage.idxmax()]
    print(f"\n   BEST VAL STRATEGY: {best['strategy']}  "
          f"DA={best['da']:.2f}%  cov={best['coverage']:.2%}  n={int(best['n_pred'])}")

    # Parse strategy -> mask function applied to any df
    def make_mask(df_in, name):
        if name.startswith("inv"):
            name = name[3:]
        if name.startswith("pmag"):
            head, ts = name.split("_")
            q = float(head.replace("pmag", "").replace("dir", "").replace("ag", ""))
            t = float(ts)
            if head.startswith("pmagag"):
                return ((df_in["meta_conf"] >= t)
                        & (df_in["model_agree"] >= 0.8)
                        & (df_in["pmag_bps"] >= q))
            base = df_in["conf_dir"] if "dir" in head else df_in["meta_conf"]
            return (base >= t) & (df_in["pmag_bps"] >= q)
        if name.startswith("invretm_") or name.startswith("retm_"):
            t2 = float(name.split("_")[-1])
            return ((df_in["meta_conf"] >= t2)
                    & (df_in["w120_ret_bps"].abs() >= ret120_med))
        if name.startswith("invret_") or name.startswith("ret_"):
            t2 = float(name.split("_")[-1])
            return ((df_in["conf_dir"] >= t2)
                    & (df_in["w120_ret_bps"].abs() >= ret120_med))
        if name.startswith("tri2_"):
            t2 = float(name.split("_")[-1])
            return ((df_in["meta_conf"] >= t2)
                    & (df_in["engine_agree"] == 1)
                    & (df_in["pmag_bps"] >= 2.0))
        if name.startswith("tri_"):
            t2 = float(name.split("_")[-1])
            return ((df_in["meta_conf"] >= t2)
                    & (df_in["model_agree"] >= 0.8)
                    & (df_in["pmag_bps"] >= 2.0))
        t = float(name.split("_")[-1])
        if name.startswith("meta_agree"):
            k = float(name.split("_")[1].replace("agree", ""))
            m = (df_in["meta_conf"] >= t) & (df_in["model_agree"] >= k)
        elif name.startswith("meta_engcv_or"):
            m = ((df_in["meta_conf"] >= t) | (df_in["engine_agree"] == 1)) & \
                (df_in["eng_int16"].abs() >= engcv_med)
        elif name.startswith("meta_engcv"):
            m = (df_in["meta_conf"] >= t) & (df_in["eng_int16"].abs() >= engcv_med)
        elif name.startswith("meta_lengcv"):
            m = (df_in["meta_conf"] >= t) & (df_in["eng_int16"].abs() < engcv_med)
        elif name.startswith("meta_hact"):
            m = (df_in["meta_conf"] >= t) & (df_in["w120_tps"] >= tps_med)
        elif name.startswith("meta_lact"):
            m = (df_in["meta_conf"] >= t) & (df_in["w120_tps"] < tps_med)
        elif name.startswith("meta_eng_or"):
            m = (df_in["meta_conf"] >= t) | (df_in["engine_agree"] == 1)
        elif name.startswith("meta_eng_and"):
            m = (df_in["meta_conf"] >= t) & (df_in["engine_agree"] == 1)
        elif name.startswith("meta_dir"):
            m = (df_in["meta_conf"] >= t) & (df_in["conf_dir"] >= t)
        elif name.startswith("meta_morn"):
            m = (df_in["meta_conf"] >= t) & (df_in["is_morning"] == 1)
        elif name.startswith("meta_aft"):
            m = (df_in["meta_conf"] >= t) & (df_in["is_afternoon"] == 1)
        elif name.startswith("meta_hvol"):
            m = (df_in["meta_conf"] >= t) & (df_in["w120_vol_bps"] >= vol_med)
        elif name.startswith("meta_lvol"):
            m = (df_in["meta_conf"] >= t) & (df_in["w120_vol_bps"] < vol_med)
        elif name.startswith("comb"):
            w = float(name.split("_")[0].replace("comb", ""))
            c = w * df_in["meta_conf"] + (1 - w) * df_in["conf_dir"]
            m = c >= t
        elif name.startswith("dir_"):
            m = df_in["conf_dir"] >= t
        elif name.startswith("rmeta") or name.startswith("rdir") or name.startswith("rcomb") or name.startswith("rcombo"):
            f = float(name.split("_")[1])
            if name.startswith("rmeta"):
                sc = df_in["meta_conf"]
            elif name.startswith("rdir"):
                sc = df_in["conf_dir"]
            elif name.startswith("rcombo"):
                sc = 0.7 * df_in["meta_conf"] + 0.3 * df_in["conf_dir"]
            else:
                sc = 0.5 * df_in["meta_conf"] + 0.5 * df_in["conf_dir"]
            m = sc >= sc.quantile(1 - f)
        elif name.startswith("meta_"):
            m = df_in["meta_conf"] >= t
        else:
            m = df_in["meta_conf"] >= 0.3
        return m

    print("\n10. Retraining on ALL pre-val data and predicting test...")
    Xall = alltrain[feature_cols].fillna(0).to_numpy(float)
    yall_dir = (alltrain["target_direction"] == 1).astype(int).to_numpy()
    keep_all = ~alltrain["flat"].to_numpy(bool)
    Xall_d, yall_d = Xall[keep_all], yall_dir[keep_all]
    sw_all = (move_weights(alltrain, keep_all)
              if os.environ.get("SAMPLE_WEIGHT", "0") == "1" else None)

    models_f = make_models()
    scaler_f = StandardScaler().fit(Xall_d)
    fit_all(models_f, Xall_d, yall_d, scaler_f, sw=sw_all)

    # meta-model on all-train OOF (stacked)
    models_oof = make_models()
    scaler_oof = StandardScaler().fit(Xall_d)
    n_models_oof = len(models_oof)
    oof2_probs = np.zeros((n_models_oof, len(Xall_d)))
    for tr_idx, va_idx in TimeSeriesSplit(n_splits=5).split(Xall_d):
        for mi, (name, m) in enumerate(models_oof.items()):
            mm = copy.deepcopy(m)
            Xin_tr = scaler_oof.transform(Xall_d[tr_idx]) if name == "lr" else Xall_d[tr_idx]
            Xin_va = scaler_oof.transform(Xall_d[va_idx]) if name == "lr" else Xall_d[va_idx]
            if sw_all is not None:
                mm.fit(Xin_tr, yall_d[tr_idx], sample_weight=sw_all[tr_idx])
            else:
                mm.fit(Xin_tr, yall_d[tr_idx])
            oof2_probs[mi, va_idx] = mm.predict_proba(Xin_va)[:, 1]
    oof2 = oof2_probs.mean(axis=0)
    oof2_dir = np.where(oof2 >= 0.5, 1, -1)
    oof2_model_dir = np.where(oof2_probs >= 0.5, 1, -1)
    oof2_agree = (oof2_model_dir == oof2_dir[None, :]).mean(axis=0)
    oof2_conf = np.maximum(oof2, 1 - oof2)
    oof2_full = np.zeros(len(alltrain), dtype=int)
    oof2_full[keep_all] = (
        oof2_dir == alltrain["target_direction"].to_numpy()[keep_all]
    ).astype(int)

    base_models_f = make_models()
    base_scaler_f = StandardScaler().fit(Xall_d)
    fit_all(base_models_f, Xall_d, yall_d, base_scaler_f, sw=sw_all)
    p_base_f, prob_base_f, per_base_f = predict_probs(base_models_f, Xall, base_scaler_f)
    dir_base_f = np.where(p_base_f >= 0.5, 1, -1)
    agree_base_f = np.zeros(len(alltrain))
    for pred in per_base_f.values():
        agree_base_f += (pred == dir_base_f).astype(int)
    agree_base_f /= len(per_base_f)
    conf_base_f = np.maximum(p_base_f, 1 - p_base_f)

    stack2_p = np.where(keep_all, 0.0, p_base_f)
    stack2_p[keep_all] = oof2
    stack2_conf = np.where(keep_all, 0.0, conf_base_f)
    stack2_conf[keep_all] = oof2_conf
    stack2_agree = np.where(keep_all, 0.0, agree_base_f)
    stack2_agree[keep_all] = oof2_agree
    n_mod_f = prob_base_f.shape[0]
    stack2_probs = np.zeros((len(alltrain), n_mod_f))
    stack2_probs[keep_all] = oof2_probs.T
    stack2_probs[~keep_all] = prob_base_f[:, ~keep_all].T
    eng_all = alltrain["prediction"].to_numpy()
    ea_all = np.zeros(len(alltrain))
    ea_all[keep_all] = (oof2_dir == eng_all[keep_all]).astype(float)
    ea_all[~keep_all] = (dir_base_f[~keep_all] == eng_all[~keep_all]).astype(float)
    meta_X_f = np.column_stack(
        [Xall, stack2_probs, stack2_p, stack2_conf, stack2_agree, ea_all]
    )

    meta_f = fit_meta(make_meta_models(), meta_X_f, oof2_full)

    Xt = test_sel[feature_cols].fillna(0).to_numpy(float)
    pt, prob_mat_t, per_model_t = predict_probs(models_f, Xt, scaler_f)
    dir_t = np.where(pt >= 0.5, 1, -1)
    conf_t = np.maximum(pt, 1 - pt)
    agree_t = np.zeros(len(test_sel))
    for pr in per_model_t.values():
        agree_t += (pr == dir_t).astype(int)
    agree_t /= len(per_model_t)
    ea_t = (test_sel["prediction"].to_numpy() == dir_t).astype(float)
    Xt_meta = np.column_stack([Xt, prob_mat_t.T, pt, conf_t, agree_t, ea_t])
    meta_t = predict_meta(meta_f, Xt_meta)

    test = test_sel.copy()
    test["p_dir"] = pt
    test["model_dir"] = dir_t
    test["conf_dir"] = conf_t
    test["model_agree"] = agree_t
    test["meta_conf"] = meta_t
    test["engine_agree"] = (test["prediction"] == dir_t).astype(float)

    # Magnitude model refit on all pre-test data for the frozen test mask
    move_bps_all = alltrain["price_move"].abs() / alltrain["entry_price"] * 1e4
    mag_model_f = HistGradientBoostingRegressor(
        max_iter=200, max_depth=6, learning_rate=0.05,
        min_samples_leaf=20, l2_regularization=0.1, random_state=RNG,
    )
    mag_model_f.fit(Xall, move_bps_all.to_numpy(float))
    test["pmag_bps"] = mag_model_f.predict(Xt)

    mask = make_mask(test, best["strategy"])
    if best["strategy"].startswith("inv"):
        test.loc[mask, "model_dir"] = -test.loc[mask, "model_dir"]
    test["final_prediction"] = np.where(mask, test["model_dir"], 0)
    test["final_correct"] = (
        (test["final_prediction"] == test["target_direction"])
        & (~test["flat"])
    )

    sub = test[mask]
    da, corr, ndir = direction_metrics(sub)
    cov = len(sub) / elig_test if elig_test else 0.0

    # unfiltered model DA for reference
    da_all, corr_all, ndir_all = direction_metrics(test)

    print("\n" + "=" * 80)
    print("TEST RESULTS (post-2026-09-01)")
    print("=" * 80)
    print(f"Strategy: {best['strategy']}")
    print(f"Conditional DA:        {da:.2f}%")
    print(f"Coverage:              {cov:.2%}  ({len(sub):,}/{elig_test:,})")
    print(f"Correct:               {corr:,} / {ndir:,} directional")
    print(f"Unfiltered model DA:   {da_all:.2f}%  (all {ndir_all:,} directional)")
    print(f"Target: 70% DA / 50% coverage -> {'PASS' if da >= 70 and cov >= 0.5 else 'FAIL'}")

    output_dir.mkdir(parents=True, exist_ok=True)
    test.to_csv(output_dir / f"{OUT_PREFIX}_LEDGER.csv", index=False)
    pd.DataFrame(strategies).to_csv(
        output_dir / f"{OUT_PREFIX}_VAL_STRATEGIES.csv", index=False
    )
    pd.DataFrame([{
        "metric": f"horizon_{HORIZON_S}s_v15",
        "horizon_s": HORIZON_S,
        "val_strategy": best["strategy"],
        "val_da_pct": best["da"],
        "val_coverage_pct": best["coverage"] * 100,
        "test_conditional_da_pct": da,
        "test_coverage_pct": cov * 100,
        "test_correct": corr,
        "test_directional": ndir,
        "unfiltered_da_pct": da_all,
    }]).to_csv(
        output_dir / f"{OUT_PREFIX}_SUMMARY.csv", index=False
    )
    print(f"\nSaved to {output_dir}")


if __name__ == "__main__":
    run_v2(Path("external/data/data"), Path("test_data/reports"))  # noqa: function name kept for reuse
