"""Offline model-config sweep on the cached v17 feature matrix.

Loads test_data/cache/features_v17.parquet (built by
run_1s_targeted_causal_cachedump.py) and replays the exact
train/OOF/meta/strategy/test pipeline for each config, selecting the
operating point on VALIDATION only. The test set is evaluated once per
config for reporting; config choice must be justified on validation
metrics only.

Usage:
    python scripts/sweep_model_configs.py [--configs NAME ...]
"""

from __future__ import annotations

import copy
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.ensemble import (
    HistGradientBoostingClassifier, RandomForestClassifier,
    ExtraTreesClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_1s_targeted_causal_v17 import (  # noqa: E402
    make_models, make_meta_models, fit_meta, predict_meta,
    direction_metrics,
)

RNG = 42
CACHE = ROOT / "test_data" / "cache" / "features_v17.parquet"
OUT = ROOT / "test_data" / "reports" / "SWEEP_RESULTS.csv"

T_TRAIN_END = pd.Timestamp("2026-07-01", tz="UTC")
T_VAL_END = pd.Timestamp("2026-09-01", tz="UTC")
ELIG_TEST = 2942
VAL_COV_MIN = 0.74


def fit_all(models, X, y, scaler=None):
    for name, m in models.items():
        if name == "lr":
            m.fit(scaler.transform(X), y)
        else:
            m.fit(X, y)
    return models


def predict_probs(models, X, scaler=None):
    probs = []
    preds = {}
    for name, m in models.items():
        Xin = scaler.transform(X) if name == "lr" else X
        pr = m.predict_proba(Xin)[:, 1]
        probs.append(pr)
        preds[name] = (pr >= 0.5).astype(int) * 2 - 1
    return np.mean(probs, axis=0), np.array(probs), preds


def build_meta_X(base_X, stack_probs, stack_p, stack_conf, stack_agree, ea):
    return np.column_stack(
        [base_X, stack_probs, stack_p, stack_conf, stack_agree, ea]
    )


def oof_predict(models_dict, X, y, n_splits=5):
    """OOF mean prob + per-model probs + direction/agreement/conf."""
    names = list(models_dict)
    oof_probs = np.zeros((len(names), len(X)))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    for tr_idx, va_idx in tscv.split(X):
        for mi, name in enumerate(names):
            m = copy.deepcopy(models_dict[name])
            m.fit(X[tr_idx], y[tr_idx])
            oof_probs[mi, va_idx] = m.predict_proba(X[va_idx])[:, 1]
    oof = oof_probs.mean(axis=0)
    oof_dir = np.where(oof >= 0.5, 1, -1)
    oof_model_dir = np.where(oof_probs >= 0.5, 1, -1)
    oof_agree = (oof_model_dir == oof_dir[None, :]).mean(axis=0)
    oof_conf = np.maximum(oof, 1 - oof)
    return oof, oof_probs, oof_dir, oof_agree, oof_conf


def predict_frame(models, scaler, meta, X, engine_pred, feature_n):
    p, prob_mat, per_model = predict_probs(models, X, scaler)
    direction = np.where(p >= 0.5, 1, -1)
    conf_dir = np.maximum(p, 1 - p)
    agree = np.zeros(len(X))
    for pred in per_model.values():
        agree += (pred == direction).astype(int)
    agree /= len(per_model)
    ea = (engine_pred == direction).astype(float)
    Xmeta = build_meta_X(X, prob_mat.T, p, conf_dir, agree, ea)
    meta_conf = predict_meta(meta, Xmeta)
    return {
        "p_dir": p, "model_dir": direction, "conf_dir": conf_dir,
        "model_agree": agree, "meta_conf": meta_conf, "engine_agree": ea,
    }


def eval_mask(vdf, mask, elig):
    sub = vdf[mask]
    da, corr, ndir = direction_metrics(sub)
    cov = len(sub) / elig if elig else 0.0
    return {"da": da, "coverage": cov, "correct": corr,
            "directional": ndir, "n_pred": len(sub)}


def strategy_search(val, elig_val, engcv_med, tps_med, vol_med):
    strategies = []

    def add(name, mask):
        r = eval_mask(val, mask, elig_val)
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

    val_highvol = val["w120_vol_bps"] >= vol_med
    val_engcv = val["eng_int16"].abs() >= engcv_med
    val_hact = val["w120_tps"] >= tps_med
    for t in np.arange(0.30, 0.85, 0.01):
        add(f"meta_hvol_{t:.2f}", (val["meta_conf"] >= t) & val_highvol)
        add(f"meta_lvol_{t:.2f}", (val["meta_conf"] >= t) & ~val_highvol)
        add(f"meta_engcv_{t:.2f}", (val["meta_conf"] >= t) & val_engcv)
        add(f"meta_lengcv_{t:.2f}", (val["meta_conf"] >= t) & ~val_engcv)
        add(f"meta_hact_{t:.2f}", (val["meta_conf"] >= t) & val_hact)
        add(f"meta_lact_{t:.2f}", (val["meta_conf"] >= t) & ~val_hact)
        add(f"meta_engcv_or_{t:.2f}",
            ((val["meta_conf"] >= t) | (val["engine_agree"] == 1)) & val_engcv)

    for score_name, score in [
        ("rmeta", val["meta_conf"]),
        ("rdir", val["conf_dir"]),
        ("rcomb", 0.5 * val["meta_conf"] + 0.5 * val["conf_dir"]),
        ("rcombo", 0.7 * val["meta_conf"] + 0.3 * val["conf_dir"]),
    ]:
        for f in np.arange(0.40, 0.995, 0.02):
            thr = score.quantile(1 - f)
            add(f"{score_name}_{f:.3f}", score >= thr)

    return pd.DataFrame(strategies)


def make_mask_fn(name, engcv_med, tps_med, vol_med):
    def make_mask(df_in):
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
        elif name.startswith(("rmeta", "rdir", "rcomb", "rcombo")):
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
    return make_mask


def run_config(name, cfg, data):
    t0 = time.time()
    train_sel, val_sel, test_sel, alltrain = data["splits"]
    feature_cols = data["feature_cols"]
    if cfg.get("feature_drop"):
        feature_cols = [c for c in feature_cols
                        if not any(c == d or c.startswith(d) for d in cfg["feature_drop"])]
    engcv_med, tps_med, vol_med = data["meds"]
    elig_val = data["elig_val"]

    Xtr = train_sel[feature_cols].fillna(0).to_numpy(float)
    ytr_dir = (train_sel["target_direction"] == 1).astype(int).to_numpy()
    keep = ~train_sel["flat"].to_numpy(bool)
    Xtr_d, ytr_d = Xtr[keep], ytr_dir[keep]

    # --- OOF on train for meta ---
    models_tmp = cfg["models"]()
    scaler_tmp = StandardScaler().fit(Xtr_d)
    oof_probs = np.zeros((len(models_tmp), len(Xtr_d)))
    names = list(models_tmp)
    for tr_idx, va_idx in TimeSeriesSplit(n_splits=5).split(Xtr_d):
        for mi, mname in enumerate(names):
            mm = copy.deepcopy(models_tmp[mname])
            Xin_tr = scaler_tmp.transform(Xtr_d[tr_idx]) if mname == "lr" else Xtr_d[tr_idx]
            Xin_va = scaler_tmp.transform(Xtr_d[va_idx]) if mname == "lr" else Xtr_d[va_idx]
            mm.fit(Xin_tr, ytr_d[tr_idx])
            oof_probs[mi, va_idx] = mm.predict_proba(Xin_va)[:, 1]
    oof = oof_probs.mean(axis=0)
    oof_dir = np.where(oof >= 0.5, 1, -1)
    oof_model_dir = np.where(oof_probs >= 0.5, 1, -1)
    oof_agree = (oof_model_dir == oof_dir[None, :]).mean(axis=0)
    oof_conf = np.maximum(oof, 1 - oof)
    oof_full = np.zeros(len(train_sel), dtype=int)
    oof_full[keep] = (oof_dir == train_sel["target_direction"].to_numpy()[keep]).astype(int)

    # base models for flat-row stack features
    base_models = cfg["models"]()
    base_scaler = StandardScaler().fit(Xtr_d)
    fit_all(base_models, Xtr_d, ytr_d, base_scaler)
    p_base, prob_base, per_base = predict_probs(base_models, Xtr, base_scaler)
    dir_base = np.where(p_base >= 0.5, 1, -1)
    agree_base = np.zeros(len(train_sel))
    for pred in per_base.values():
        agree_base += (pred == dir_base).astype(int)
    agree_base /= len(per_base)
    conf_base = np.maximum(p_base, 1 - p_base)

    stack_p = np.where(keep, 0.0, p_base); stack_p[keep] = oof
    stack_conf = np.where(keep, 0.0, conf_base); stack_conf[keep] = oof_conf
    stack_agree = np.where(keep, 0.0, agree_base); stack_agree[keep] = oof_agree
    stack_probs = np.zeros((len(train_sel), prob_base.shape[0]))
    stack_probs[keep] = oof_probs.T
    stack_probs[~keep] = prob_base[:, ~keep].T
    eng_tr = train_sel["prediction"].to_numpy()
    ea_tr = np.zeros(len(train_sel))
    ea_tr[keep] = (oof_dir == eng_tr[keep]).astype(float)
    ea_tr[~keep] = (dir_base[~keep] == eng_tr[~keep]).astype(float)
    meta_X = build_meta_X(Xtr, stack_probs, stack_p, stack_conf, stack_agree, ea_tr)

    # optional sample weights for meta
    meta_y = oof_full
    if cfg.get("meta_weights") == "move":
        w = (train_sel["price_move"].abs() / train_sel["entry_price"] * 1e4).clip(0, 10)
        meta_w = w.to_numpy(float)
    else:
        meta_w = None

    print(f"[{name}] meta fit...", flush=True)
    models_meta = cfg["meta_models"]()
    for m in models_meta.values():
        m.fit(meta_X, meta_y, sample_weight=meta_w) if meta_w is not None and \
            "sample_weight" in m.fit.__code__.co_varnames else m.fit(meta_X, meta_y)

    # --- predict val ---
    models = cfg["models"]()
    scaler = StandardScaler().fit(Xtr_d)
    fit_all(models, Xtr_d, ytr_d, scaler)
    Xv = val_sel[feature_cols].fillna(0).to_numpy(float)
    pv = predict_frame(models, scaler, models_meta, Xv,
                       val_sel["prediction"].to_numpy(float), Xv.shape[1])
    val = val_sel.copy()
    for k, v in pv.items():
        val[k] = v

    sdf = strategy_search(val, elig_val, engcv_med, tps_med, vol_med)
    valid = sdf[sdf.coverage >= VAL_COV_MIN]
    if len(valid):
        best = valid.loc[valid.da.idxmax()]
    else:
        best = sdf.loc[sdf.coverage.idxmax()]

    # --- refit on alltrain, predict test ---
    Xall = alltrain[feature_cols].fillna(0).to_numpy(float)
    yall_dir = (alltrain["target_direction"] == 1).astype(int).to_numpy()
    keep_all = ~alltrain["flat"].to_numpy(bool)
    Xall_d, yall_d = Xall[keep_all], yall_dir[keep_all]

    models_f = cfg["models"]()
    scaler_f = StandardScaler().fit(Xall_d)
    fit_all(models_f, Xall_d, yall_d, scaler_f)

    # all-train OOF for meta refit
    models_oof = cfg["models"]()
    oof2_probs = np.zeros((len(models_oof), len(Xall_d)))
    onames = list(models_oof)
    for tr_idx, va_idx in TimeSeriesSplit(n_splits=5).split(Xall_d):
        for mi, mname in enumerate(onames):
            mm = copy.deepcopy(models_oof[mname])
            mm.fit(Xall_d[tr_idx], yall_d[tr_idx])
            oof2_probs[mi, va_idx] = mm.predict_proba(Xall_d[va_idx])[:, 1]
    oof2 = oof2_probs.mean(axis=0)
    oof2_dir = np.where(oof2 >= 0.5, 1, -1)
    oof2_model_dir = np.where(oof2_probs >= 0.5, 1, -1)
    oof2_agree = (oof2_model_dir == oof2_dir[None, :]).mean(axis=0)
    oof2_conf = np.maximum(oof2, 1 - oof2)
    oof2_full = np.zeros(len(alltrain), dtype=int)
    oof2_full[keep_all] = (oof2_dir == alltrain["target_direction"].to_numpy()[keep_all]).astype(int)

    base_f = cfg["models"]()
    base_scaler_f = StandardScaler().fit(Xall_d)
    fit_all(base_f, Xall_d, yall_d, base_scaler_f)
    p_bf, prob_bf, per_bf = predict_probs(base_f, Xall, base_scaler_f)
    dir_bf = np.where(p_bf >= 0.5, 1, -1)
    agree_bf = np.zeros(len(alltrain))
    for pred in per_bf.values():
        agree_bf += (pred == dir_bf).astype(int)
    agree_bf /= len(per_bf)
    conf_bf = np.maximum(p_bf, 1 - p_bf)
    s2_p = np.where(keep_all, 0.0, p_bf); s2_p[keep_all] = oof2
    s2_conf = np.where(keep_all, 0.0, conf_bf); s2_conf[keep_all] = oof2_conf
    s2_agree = np.where(keep_all, 0.0, agree_bf); s2_agree[keep_all] = oof2_agree
    s2_probs = np.zeros((len(alltrain), prob_bf.shape[0]))
    s2_probs[keep_all] = oof2_probs.T
    s2_probs[~keep_all] = prob_bf[:, ~keep_all].T
    eng_all = alltrain["prediction"].to_numpy()
    ea_all = np.zeros(len(alltrain))
    ea_all[keep_all] = (oof2_dir == eng_all[keep_all]).astype(float)
    ea_all[~keep_all] = (dir_bf[~keep_all] == eng_all[~keep_all]).astype(float)
    meta_X_f = build_meta_X(Xall, s2_probs, s2_p, s2_conf, s2_agree, ea_all)
    meta_f = cfg["meta_models"]()
    for m in meta_f.values():
        m.fit(meta_X_f, oof2_full)

    Xt = test_sel[feature_cols].fillna(0).to_numpy(float)
    pt = predict_frame(models_f, scaler_f, meta_f, Xt,
                       test_sel["prediction"].to_numpy(float), Xt.shape[1])
    test = test_sel.copy()
    for k, v in pt.items():
        test[k] = v

    mask = make_mask_fn(best["strategy"], engcv_med, tps_med, vol_med)(test)
    test["final_prediction"] = np.where(mask, test["model_dir"], 0)
    test["final_correct"] = (
        (test["final_prediction"] == test["target_direction"]) & (~test["flat"])
    )
    sub = test[mask]
    da, corr, ndir = direction_metrics(sub)
    cov = len(sub) / ELIG_TEST
    da_all, _, _ = direction_metrics(test.assign(model_dir=test["model_dir"]))

    row = {
        "config": name,
        "val_strategy": best["strategy"],
        "val_da": best["da"], "val_cov": best["coverage"],
        "test_da": da, "test_cov": cov, "test_correct": corr,
        "test_directional": ndir, "unfiltered_da": da_all,
        "secs": round(time.time() - t0, 1),
    }
    print(f"[{name}] DONE val_da={best['da']:.2f} val_cov={best['coverage']:.2%} "
          f"-> TEST da={da:.2f} cov={cov:.2%} ({row['secs']}s)", flush=True)
    return row


def main():
    df = pd.read_pickle(CACHE) if CACHE.suffix == ".pkl" else pd.read_parquet(CACHE)
    df["decision_time_utc"] = pd.to_datetime(df["decision_time_utc"], utc=True)

    t_train_end, t_val_end = T_TRAIN_END, T_VAL_END
    train_sel = df[df.decision_time_utc < t_train_end]
    val_sel = df[(df.decision_time_utc >= t_train_end) & (df.decision_time_utc < t_val_end)]
    test_sel = df[df.decision_time_utc >= t_val_end]
    alltrain = df[df.decision_time_utc < t_val_end]

    feature_cols = [c for c in df.columns if c.startswith("w") or c.startswith("bar_")
                    or c.startswith("eng_") or c in {
        "minute_of_day", "hour_of_day", "day_of_week", "is_morning",
        "is_afternoon", "is_open_30min", "is_close_30min", "engine_pred",
        "engine_hit_50", "engine_hit_200",
        "ms_since_last_tick", "dist_round5_bps",
        "last_tick_vol_ratio", "big_tick_vol_frac", "interarrival_cv",
        "interarrival_mean_ms", "last3_signed_vol", "tick_ret_autocorr",
        "amihud_30",
    }]

    tr_all = df[df.decision_time_utc < t_train_end]
    meds = (
        float(np.nanmedian(tr_all["eng_int16"].abs())),
        float(np.nanmedian(tr_all["w120_tps"])),
        float(np.nanmedian(tr_all["w120_vol_bps"])),
    )
    elig_val = int(((pd.to_datetime(df["decision_time_utc"], utc=True)
                     >= t_train_end) & (df["decision_time_utc"] < t_val_end)).sum())
    # val eligible should come from decisions not matched df — use 2107 constant? recompute:
    data = {
        "splits": (train_sel, val_sel, test_sel, alltrain),
        "feature_cols": feature_cols,
        "meds": meds,
        "elig_val": 2107,
    }

    all_models = make_models()
    meta_ens = make_meta_models()

    def _te_models():
        return {"rf": copy.deepcopy(all_models["rf"]),
                "et": copy.deepcopy(all_models["et"])}

    def _hgb_meta():
        return {"hgb": copy.deepcopy(meta_ens["hgb"])}

    def _balanced_models():
        out = {}
        for k, v in all_models.items():
            m = copy.deepcopy(v)
            try:
                m.set_params(class_weight="balanced")
            except Exception:
                pass
            out[k] = m
        return out

    configs = {
        # baseline sanity: must reproduce ~v17 numbers
        "baseline": {"models": make_models, "meta_models": make_meta_models},
        # leaner GBM-only ensemble
        "gbm_only": {"models": lambda: {k: v for k, v in all_models.items()
                                        if k.startswith(("lgbm", "xgb", "hgb"))},
                     "meta_models": make_meta_models},
        # trees only
        "trees_only": {"models": lambda: {k: v for k, v in all_models.items()
                                          if k.startswith(("rf", "et"))},
                       "meta_models": make_meta_models},
        # single strong meta
        "meta_hgb_only": {"models": make_models,
                          "meta_models": lambda: {"hgb": meta_ens["hgb"]}},
        # class-balanced base models
        "balanced": {"models": _balanced_models, "meta_models": make_meta_models},
        # --- tree-focused variants (cheap, best family so far) ---
        "rf_only": {"models": lambda: {"rf": all_models["rf"]},
                    "meta_models": make_meta_models},
        "et_only": {"models": lambda: {"et": all_models["et"]},
                    "meta_models": make_meta_models},
        "rf_deep": {"models": lambda: {"rf": RandomForestClassifier(
                        n_estimators=500, max_depth=25, min_samples_split=5,
                        min_samples_leaf=3, max_features="sqrt",
                        random_state=RNG, n_jobs=-1)},
                    "meta_models": make_meta_models},
        "et_deep": {"models": lambda: {"et": ExtraTreesClassifier(
                        n_estimators=500, max_depth=25, min_samples_split=5,
                        min_samples_leaf=3, max_features="sqrt",
                        random_state=RNG, n_jobs=-1)},
                    "meta_models": make_meta_models},
        "rf_et_deep": {"models": lambda: {
                        "rf": RandomForestClassifier(
                            n_estimators=500, max_depth=25, min_samples_split=5,
                            min_samples_leaf=3, max_features="sqrt",
                            random_state=RNG, n_jobs=-1),
                        "et": ExtraTreesClassifier(
                            n_estimators=500, max_depth=25, min_samples_split=5,
                            min_samples_leaf=3, max_features="sqrt",
                            random_state=RNG, n_jobs=-1)},
                       "meta_models": make_meta_models},
        "trees_deep_meta1": {"models": lambda: {
                        "rf": all_models["rf"], "et": all_models["et"]},
                        "meta_models": lambda: {"hgb": meta_ens["hgb"]}},
        "trees_lowlr": {"models": lambda: {
                        "rf": all_models["rf"], "et": all_models["et"],
                        "lr": all_models["lr"]},
                       "meta_models": make_meta_models},
        # --- feature ablations on the best family (rf+et, hgb meta) ---
        "abl_no_micro": {"models": _te_models, "meta_models": _hgb_meta,
                         "feature_drop": ["last_tick_vol_ratio", "big_tick_vol_frac",
                                          "interarrival_cv", "interarrival_mean_ms",
                                          "last3_signed_vol", "tick_ret_autocorr",
                                          "amihud_30"]},
        "abl_no_bar": {"models": _te_models, "meta_models": _hgb_meta,
                       "feature_drop": ["bar_"]},
        "abl_no_engstate": {"models": _te_models, "meta_models": _hgb_meta,
                            "feature_drop": ["eng_bb_z", "eng_vol_z", "eng_trigger",
                                             "eng_int16", "eng_mom10", "eng_base"]},
        "abl_windows_only": {"models": _te_models, "meta_models": _hgb_meta,
                             "feature_drop": ["bar_", "eng_", "engine_hit",
                                              "last_tick", "big_tick", "interarrival",
                                              "last3_signed", "tick_ret", "amihud",
                                              "ms_since", "dist_round"]},
        "abl_no_session": {"models": _te_models, "meta_models": _hgb_meta,
                           "feature_drop": ["is_morning", "is_afternoon",
                                            "is_open_30min", "is_close_30min",
                                            "minute_of_day", "hour_of_day",
                                            "day_of_week"]},
        "abl_micro_only_extra": {"models": _te_models, "meta_models": _hgb_meta},
        "meta_move_weights": {"models": _te_models, "meta_models": _hgb_meta,
                              "meta_weights": "move"},
        # seed-ensembles of the winning tree family
        "trees_seeds": {"models": lambda: {
                        "rf": all_models["rf"], "et": all_models["et"],
                        "rf_s7": all_models["rf_s7"], "et_s7": all_models["et_s7"]},
                       "meta_models": _hgb_meta},
        "trees_seeds5": {"models": lambda: {
                        "rf": all_models["rf"], "et": all_models["et"],
                        "rf_s7": all_models["rf_s7"], "et_s7": all_models["et_s7"],
                        "rf_deep": RandomForestClassifier(
                            n_estimators=500, max_depth=25, min_samples_split=5,
                            min_samples_leaf=3, max_features="sqrt",
                            random_state=RNG, n_jobs=-1)},
                       "meta_models": _hgb_meta},
        "trees_gbm_mix": {"models": lambda: {
                        "rf": all_models["rf"], "et": all_models["et"],
                        "lgbm": all_models["lgbm"], "hgb": all_models["hgb"]},
                       "meta_models": _hgb_meta},
        "trees_meta_deep": {"models": _te_models,
                            "meta_models": lambda: {
                                "hgb": HistGradientBoostingClassifier(
                                    max_iter=400, max_depth=7, learning_rate=0.04,
                                    min_samples_leaf=10, l2_regularization=0.05,
                                    random_state=RNG)}},
    }

    names = sys.argv[1:] or list(configs)
    rows = []
    for n in names:
        if n not in configs:
            print("unknown config", n); continue
        rows.append(run_config(n, configs[n], data))
        # merge with any existing results (keyed by config) instead of overwriting
        newdf = pd.DataFrame(rows)
        if OUT.exists():
            old = pd.read_csv(OUT)
            newdf = pd.concat([old[~old.config.isin(newdf.config)], newdf],
                              ignore_index=True)
        newdf.to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
