"""统一口径评估（common sample）。"""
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
CAND = ["rv_hat", "har", "ewma", "px_vol"]


def mae(x):
    return float(np.nanmean(np.abs(x)))


def qlike(pred, fwd):
    pred = np.maximum(np.asarray(pred, float), 1.0)
    r = (np.asarray(fwd, float) ** 2) / (pred ** 2)
    return float(np.nanmean(r - np.log(np.maximum(r, 1e-9)) - 1))


def main():
    F = pd.read_parquet(VL / "forecasts.parquet"); F["date"] = pd.to_datetime(F["date"])
    M = pd.read_parquet(OUT / "model_fc.parquet"); M["date"] = pd.to_datetime(M["date"])
    C = pd.read_parquet(OUT / "cov_fc.parquet"); C["date"] = pd.to_datetime(C["date"])
    F = F.merge(M, on=["date", "prod"], how="left").merge(C, on=["date", "prod"], how="left")
    F = F.dropna(subset=["fwd"]); F = F[(F.fwd > 0) & (F.fwd < 150)]

    scopes = [
        ("18 品种（含期权）", [MAP.get(p, p) for p in PRODS], True,
         ["rv_last", "ewma", "har", "park", "iv", "rv_hat", "rv_cov", "px_vol", "ens", "stack"]),
        ("62 品种（全样本）", sorted(F["prod"].unique()), False,
         ["rv_last", "ewma", "har", "park", "gk", "rv_hat", "px_vol", "ens", "stack"]),
    ]
    rows, byyear, wlog = [], [], []
    for scope, prods, rich, methods in scopes:
        G = F[F["prod"].isin(prods)].copy()
        base = [c for c in methods if c not in ("ens", "stack")]
        G = G.dropna(subset=base).copy()
        G = G.sort_values(["date", "prod"])
        cand = CAND + (["iv"] if rich else [])
        dates = sorted(G["date"].unique())
        ens, stk = [], []
        for i, d in enumerate(dates):
            cur = G[G["date"] == d]
            if i >= 6:
                past = G[G["date"].isin(dates[max(0, i - 6):i])]
                w = {m: 1.0 / max(mae((past[m] - past.fwd).dropna()), 1e-6)
                     for m in cand if m in past and past[m].notna().sum() > 20}
                tot = sum(w.values())
                if tot > 0:
                    w = {k: v / tot for k, v in w.items()}
                    wlog.append(dict(scope=scope, date=d, **w))
                    num = sum(cur[k].fillna(0) * v for k, v in w.items())
                    den = sum(cur[k].notna() * v for k, v in w.items())
                    ens.append((num / den.replace(0, np.nan)).values)
                else:
                    ens.append(np.full(len(cur), np.nan))
                Xp = [np.ones(len(past))] + [past[m].fillna(past[m].median()).values for m in cand]
                Xp = np.array(Xp).T; yp = past.fwd.values
                ok = np.isfinite(yp) & np.isfinite(Xp).all(axis=1)
                if ok.sum() > 50:
                    A = Xp[ok].T @ Xp[ok] + 1e-3 * np.eye(Xp.shape[1])
                    coef = np.linalg.solve(A, Xp[ok].T @ yp[ok])
                    coef = np.clip(coef, 0, None)
                    coef[1:] /= max(coef[1:].sum(), 1e-9)
                    Xc = np.array([np.ones(len(cur))] +
                                  [cur[m].fillna(cur[m].median()).values for m in cand]).T
                    stk.append(Xc @ coef)
                else:
                    stk.append(np.full(len(cur), np.nan))
            else:
                ens.append(np.full(len(cur), np.nan)); stk.append(np.full(len(cur), np.nan))
        G["ens"] = np.concatenate(ens); G["stack"] = np.concatenate(stk)
        r = dict(scope=scope, n=len(G), prods=G["prod"].nunique(),
                 years=f"{G.date.min().year}-{G.date.max().year}")
        for m in methods:
            r[m] = mae(G[m] - G.fwd); r[m + "_q"] = qlike(G[m], G.fwd)
        rows.append(r)
        for y, gy in G.groupby(G.date.dt.year):
            rr = dict(scope=scope, year=y, n=len(gy))
            for m in methods:
                rr[m] = mae(gy[m] - gy.fwd)
            byyear.append(rr)
        G.to_parquet(OUT / ("eval_rich.parquet" if "18" in scope else "eval_broad.parquet"),
                     index=False)

    # 协变量模型单独对比（共同样本）
    X = F[F["prod"].isin([MAP.get(p, p) for p in PRODS])].dropna(
        subset=["rv_cov", "harx", "harx2", "har", "rv_hat", "rv_last"]).copy()
    r = dict(scope="协变量模型（共同样本）", n=len(X), prods=X["prod"].nunique(),
             years=f"{X.date.min().year}-{X.date.max().year}")
    for m in ["rv_last", "har", "harx2", "harx", "rv_hat", "rv_cov"]:
        r[m] = mae(X[m] - X.fwd); r[m + "_q"] = qlike(X[m], X.fwd)
    rows.append(r)

    T = pd.DataFrame(rows).set_index("scope")
    Y = pd.DataFrame(byyear)
    pickle.dump(dict(T=T, Y=Y, W=pd.DataFrame(wlog)), open(OUT / "eval3.pkl", "wb"))
    pd.set_option("display.width", 260)
    print(T.round(2).to_string())
    print()
    print(Y.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
