"""Deep sequence model experiment: GRU over raw tick sequences.

Trains a small GRU on the last-128-tick sequences cached by
build_seq_cache.py to predict 1s direction, evaluates standalone
validation/test DA, and saves val/test probability columns for
integration into the strategy framework.

Honesty notes: chronological splits identical to the tabular pipeline;
scaler stats fit on train rows only; early stopping on validation loss
(model selection uses val — same role as the strategy search).

Usage: python scripts/train_deepseq.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "test_data" / "cache"
OUT = ROOT / "test_data" / "reports" / "DEEPSEQ_PREDS.csv"

T_TRAIN_END = pd.Timestamp("2026-07-01", tz="UTC")
T_VAL_END = pd.Timestamp("2026-09-01", tz="UTC")


def main() -> None:
    import torch
    import torch.nn as nn

    torch.manual_seed(42)
    np.random.seed(42)

    z = np.load(CACHE / "seq_cache.npz", allow_pickle=True)
    seqs = z["seqs"]  # (N, K, 4) float32
    ids = z["entry_id"]
    dts = pd.to_datetime(z["decision_time_utc"], utc=True)

    feat = pd.read_parquet(CACHE / "features_v17.parquet",
                           columns=["entry_id", "decision_time_utc", "flat",
                                    "target_direction"])
    # seqs are in `ids` order; entry_id is unique per decision
    seq_pos = pd.Series(np.arange(len(ids)), index=ids)
    df = feat.copy()
    df["seq_idx"] = df["entry_id"].map(seq_pos).astype(int)
    assert df["seq_idx"].notna().all()
    df = df.sort_values("decision_time_utc").reset_index(drop=True)
    print(f"aligned rows={len(df)} seqs={seqs.shape}", flush=True)

    # splits (same boundaries; embargo already applied in feature frame)
    dtime = pd.to_datetime(df["decision_time_utc"], utc=True)
    tr = (dtime < T_TRAIN_END).to_numpy()
    va = ((dtime >= T_TRAIN_END) & (dtime < T_VAL_END)).to_numpy()
    te = (dtime >= T_VAL_END).to_numpy()

    # channel standardization on TRAIN directional rows only
    tr_idx = df.index[tr].to_numpy()
    tr_dir = tr_idx[~df.loc[tr_idx, "flat"].astype(bool).to_numpy()]
    Xtr_seq = seqs[df.loc[tr_dir, "seq_idx"].to_numpy()]
    mean = Xtr_seq.reshape(-1, 4).mean(axis=0)
    std = Xtr_seq.reshape(-1, 4).std(axis=0) + 1e-6
    seqs_n = (seqs - mean) / std

    y_all = (df["target_direction"] == 1).astype(int).to_numpy()

    class GRU(nn.Module):
        def __init__(self, in_f=4, hid=64, layers=2, drop=0.2):
            super().__init__()
            self.gru = nn.GRU(in_f, hid, num_layers=layers,
                              batch_first=True, dropout=drop)
            self.head = nn.Sequential(
                nn.Linear(hid, 32), nn.ReLU(), nn.Dropout(drop),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            out, _ = self.gru(x)
            return self.head(out[:, -1]).squeeze(-1)

    device = "cpu"
    model = GRU().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()

    tr_dir_mask = tr & ~df["flat"].astype(bool).to_numpy()
    tr_rows = np.where(tr_dir_mask)[0]
    va_rows = np.where(va)[0]
    te_rows = np.where(te)[0]

    Xtr_t = torch.tensor(seqs_n[df.loc[tr_rows, "seq_idx"].to_numpy()],
                         dtype=torch.float32)
    ytr_t = torch.tensor(y_all[tr_rows], dtype=torch.float32)
    Xva_t = torch.tensor(seqs_n[df.loc[va_rows, "seq_idx"].to_numpy()],
                         dtype=torch.float32)
    yva_t = torch.tensor(y_all[va_rows], dtype=torch.float32)

    best_val = 1e9
    best_state = None
    patience = 0
    bs = 256
    for epoch in range(60):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        tot = 0.0
        for i in range(0, len(Xtr_t), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xva_t), yva_t).item()
        if vl < best_val:
            best_val = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if epoch % 10 == 0 or patience == 0:
            print(f"epoch {epoch} train_loss={tot/len(Xtr_t):.4f} "
                  f"val_loss={vl:.4f}", flush=True)
        if patience >= 8:
            break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    def predict(rows):
        out = np.zeros(len(rows), dtype=float)
        with torch.no_grad():
            for i in range(0, len(rows), 512):
                r = rows[i:i + 512]
                x = torch.tensor(
                    seqs_n[df.loc[r, "seq_idx"].to_numpy()],
                    dtype=torch.float32,
                )
                out[i:i + 512] = torch.sigmoid(model(x)).numpy()
        return out

    pv = predict(va_rows)
    pt = predict(te_rows)

    res = pd.DataFrame({
        "split": ["val"] * len(va_rows) + ["test"] * len(te_rows),
        "entry_id": df.loc[va_rows, "entry_id"].tolist()
                   + df.loc[te_rows, "entry_id"].tolist(),
        "gru_p_up": np.concatenate([pv, pt]),
    })
    res.to_csv(OUT, index=False)

    # standalone DA on directional rows
    for name, rows, probs in [("val", va_rows, pv), ("test", te_rows, pt)]:
        sub = df.loc[rows]
        dirn = ~sub["flat"].astype(bool).to_numpy()
        pred_dir = np.where(probs >= 0.5, 1, -1)
        acc = (pred_dir[dirn] == sub["target_direction"].to_numpy()[dirn]).mean()
        print(f"{name}: standalone DA={100*acc:.2f}% n_dir={dirn.sum()}",
              flush=True)
    print(f"saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
