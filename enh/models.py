"""经典波动预测：HAR / HAR-X / Range / IV。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "enh" / "out"
VL = Path(__file__).resolve().parents[1] / "volcheck" / "out"
ANN = np.sqrt(252.0)


def fit_ols(X, y, ridge=1e-6):
    X = np.asarray(X, float); y = np.asarray(y, float)
    A = X.T @ X + ridge * np.eye(X.shape[1])
    b = X.T @ y
    return np.linalg.solve(A, b)


def main():
    P = pd.read_parquet(OUT / "panel2.parquet")
    P["date"] = pd.to_datetime(P["date"])
    O = pd.read_parquet(VL / "forecasts.parquet")[["date", "prod"]]
    O["date"] = pd.to_datetime(O["date"])
    origins = O.drop_duplicates()

    rows = []
    for p, g in P.groupby("prod"):
        g = g.set_index("date").sort_index()
        od = [d for d in origins.loc[origins["prod"] == p, "date"] if d in g.index]
        if not od:
            continue
        # 训练数组
        df = g[["fwd", "rv5", "rv20", "rv60", "iv", "vol_z", "oi_chg", "ts", "skew"]].copy()
        df["lv5"] = np.log(df.rv5.clip(1)); df["lv20"] = np.log(df.rv20.clip(1))
        df["lv60"] = np.log(df.rv60.clip(1)); df["lfwd"] = np.log(df.fwd.clip(1))
        last_fit, coef, coefx, coef2 = None, None, None, None
        for k, d in enumerate(od):
            if last_fit is None or k % 20 == 0:
                train = df.loc[:d].dropna(subset=["lfwd", "lv5", "lv20", "lv60"])
                train = train.iloc[-500:]
                if len(train) > 60:
                    X = np.c_[np.ones(len(train)), train.lv5, train.lv20, train.lv60]
                    coef = fit_ols(X, train.lfwd.values)
                    # HAR-X
                    cols = ["iv", "vol_z", "oi_chg", "ts", "skew"]
                    tr = train.dropna(subset=["iv"])
                    t2 = train.dropna(subset=["vol_z", "oi_chg", "ts", "skew"])
                    if len(t2) > 100:
                        cols2 = ["vol_z", "oi_chg", "ts", "skew"]
                        Z2 = t2[cols2].copy()
                        mu2, sd2 = Z2.mean(), Z2.std().replace(0, 1)
                        Z2 = ((Z2 - mu2) / sd2).values
                        X2 = np.c_[np.ones(len(t2)), t2.lv5, t2.lv20, t2.lv60, Z2]
                        coef2 = (fit_ols(X2, t2.lfwd.values), mu2.values, sd2.values)
                    else:
                        coef2 = None
                    if len(tr) > 100:
                        Z = tr[cols].copy()
                        mu, sd = Z.mean(), Z.std().replace(0, 1)
                        Z = ((Z - mu) / sd).values
                        Xx = np.c_[np.ones(len(tr)), tr.lv5, tr.lv20, tr.lv60, Z]
                        coefx = (fit_ols(Xx, tr.lfwd.values), mu.values, sd.values)
                    else:
                        coefx = None
                    last_fit = d
            row = dict(date=d, prod=p, park=float(g.loc[d, "park20"]) if "park20" in g else np.nan,
                       gk=float(g.loc[d, "gk20"]) if "gk20" in g else np.nan,
                       iv=float(g.loc[d, "iv"]) if np.isfinite(g.loc[d, "iv"]) else np.nan)
            if coef is not None:
                x = np.array([1, np.log(max(g.loc[d, "rv5"], 1)),
                              np.log(max(g.loc[d, "rv20"], 1)),
                              np.log(max(g.loc[d, "rv60"], 1))])
                row["har"] = float(np.exp(x @ coef))
            if coef2 is not None:
                c2, mu2, sd2 = coef2
                z2 = ((g.loc[d, ["vol_z", "oi_chg", "ts", "skew"]].astype(float).values - mu2) / sd2)
                if np.isfinite(z2).all():
                    x = np.r_[1, np.log(max(g.loc[d, "rv5"], 1)),
                              np.log(max(g.loc[d, "rv20"], 1)),
                              np.log(max(g.loc[d, "rv60"], 1)), z2]
                    row["harx2"] = float(np.exp(x @ c2))
            if coefx is not None:
                c, mu, sd = coefx
                z = ((g.loc[d, ["iv", "vol_z", "oi_chg", "ts", "skew"]].astype(float).values - mu) / sd)
                if np.isfinite(z).all():
                    x = np.r_[1, np.log(max(g.loc[d, "rv5"], 1)),
                              np.log(max(g.loc[d, "rv20"], 1)),
                              np.log(max(g.loc[d, "rv60"], 1)), z]
                    row["harx"] = float(np.exp(x @ c))
            rows.append(row)
    M = pd.DataFrame(rows)
    M.to_parquet(OUT / "model_fc.parquet", index=False)
    print(M.notna().mean().round(2).to_string())
    print(f"rows {len(M):,} prods {M['prod'].nunique()}")


if __name__ == "__main__":
    main()
