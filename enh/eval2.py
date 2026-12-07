"""汇总评估：单模型 + 因果加权集成 + 堆叠。"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "enh" / "out"
VL = Path(__file__).resolve().parents[1] / "volcheck" / "out"
PRODS = ["MO", "IO", "HO", "CU", "AL", "ZN", "AU", "AG", "RB", "SC",
         "MA", "TA", "SA", "CF", "SR", "RM", "PK", "OI"]
MAP = {"MO": "MO", "IO": "IO", "HO": "HO", "CU": "cu", "AL": "al", "ZN": "zn",
       "AU": "au", "AG": "ag", "RB": "rb", "SC": "sc"}
CAND = ["rv_hat", "har", "ewma", "px_vol", "iv"]
NAMES = {"rv_last": "Persistence(照抄当前)", "ewma": "EWMA(指数加权)",
         "har": "HAR(异质自回归)", "harx": "HAR-X(含协变量)",
         "park": "Parkinson(高低价)", "gk": "Garman-Klass(高低收开)",
         "iv": "IV(隐含波动率)", "rv_hat": "TimesFM(直接RV)",
         "rv_cov": "TimesFM+协变量", "px_vol": "Price-Band(价格带宽)",
         "ens": "Ensemble(误差加权集成)", "stack": "Stacking(回归堆叠)"}


def mae(x):
    return float(np.nanmean(np.abs(x)))


def qlike(pred, fwd):
    pred = np.maximum(np.asarray(pred, float), 1.0)
    r = (np.asarray(fwd, float) ** 2) / (pred ** 2)
    return float(np.nanmean(r - np.log(np.maximum(r, 1e-9)) - 1))


def main():
    F = pd.read_parquet(VL / "forecasts.parquet")
    F["date"] = pd.to_datetime(F["date"])
    M = pd.read_parquet(OUT / "model_fc.parquet")
    M["date"] = pd.to_datetime(M["date"])
    C = pd.read_parquet(OUT / "cov_fc.parquet")
    C["date"] = pd.to_datetime(C["date"])
    F = F.merge(M, on=["date", "prod"], how="left").merge(C, on=["date", "prod"], how="left")
    F = F.dropna(subset=["fwd"])
    F = F[(F.fwd > 0) & (F.fwd < 150)]

    rows, byyear = [], []
    for scope, prods, rich in [("18 品种（含期权）", [MAP.get(p, p) for p in PRODS], True),
                               ("62 品种（全样本）", sorted(F["prod"].unique()), False)]:
        G = F[F["prod"].isin(prods)].copy()
        G = G.sort_values(["date", "prod"])
        dates = sorted(G["date"].unique())
        # 因果集成/堆叠
        ens, stk, wlog = [], [], []
        for i, d in enumerate(dates):
            cur = G[G["date"] == d]
            if i >= 6:
                past = G[G["date"].isin(dates[max(0, i - 6):i])]
                w = {}
                for m in CAND:
                    e = (past[m] - past.fwd).dropna()
                    if len(e) > 20:
                        w[m] = 1.0 / max(mae(e), 1e-6)
                tot = sum(w.values()) if w else 0
                if tot > 0:
                    w = {k: v / tot for k, v in w.items()}
                    num = sum(cur[k].fillna(0) * v for k, v in w.items())
                    den = sum(cur[k].notna() * v for k, v in w.items())
                    ens.append((num / den.replace(0, np.nan)).values)
                else:
                    ens.append(np.full(len(cur), np.nan))
                # 堆叠（ridge，系数截断非负）
                Xp, yp = [], []
                for m in CAND:
                    Xp.append(past[m].fillna(past[m].median()).values)
                Xp = np.c_[np.ones(len(past)), np.array(Xp).T]
                yp = past.fwd.values
                ok = np.isfinite(yp) & np.isfinite(Xp).all(axis=1)
                if ok.sum() > 50:
                    A = Xp[ok].T @ Xp[ok] + 1e-3 * np.eye(Xp.shape[1])
                    b = Xp[ok].T @ yp[ok]
                    coef = np.linalg.solve(A, b)
                    coef = np.clip(coef, 0, None)
                    coef[1:] = coef[1:] / max(coef[1:].sum(), 1e-9)
                    Xc = np.c_[np.ones(len(cur)),
                               *[cur[m].fillna(cur[m].median()).values for m in CAND]]
                    stk.append(Xc @ coef)
                else:
                    stk.append(np.full(len(cur), np.nan))
            else:
                ens.append(np.full(len(cur), np.nan))
                stk.append(np.full(len(cur), np.nan))
        G["ens"] = np.concatenate(ens) if ens else np.nan
        G["stack"] = np.concatenate(stk) if stk else np.nan

        methods = ["rv_last", "ewma", "har", "harx2", "harx", "park", "gk", "iv",
                   "rv_hat", "rv_cov", "px_vol", "ens", "stack"]
        need = (["rv_cov", "rv_hat", "harx", "px_vol", "ens", "stack"]
                if rich else ["rv_hat", "har", "park", "ewma", "ens", "stack"])
        G = G.dropna(subset=[c for c in need if c in G.columns]).copy()
        G = G.sort_values(["date", "prod"])
        r = dict(scope=scope, n=len(G), prods=G["prod"].nunique())
        for m in methods:
            r[m] = mae(G[m] - G.fwd)
            r[m + "_q"] = qlike(G[m], G.fwd)
        rows.append(r)
        for y, gy in G.groupby(G.date.dt.year):
            rr = dict(scope=scope, year=y, n=len(gy))
            for m in methods:
                rr[m] = mae(gy[m] - gy.fwd)
            byyear.append(rr)
        G.to_parquet(OUT / f"eval_{scope[:2]}.parquet", index=False)

    T = pd.DataFrame(rows).set_index("scope")
    Y = pd.DataFrame(byyear)
    pickle.dump(dict(T=T, Y=Y), open(OUT / "eval2.pkl", "wb"))
    print(T.round(2).to_string())
    print()
    print(Y.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
