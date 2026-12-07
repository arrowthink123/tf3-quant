"""推荐系统：归因 + 参数敏感性。

    python final_analysis.py
输出 out/final_analysis.pkl
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import backtest as B
import final_system as FS

OUT = __import__("data").OUT
EQ = 10_000_000.0


def contrib(run, W, R):
    Wd = W.reindex(R.index).ffill().fillna(0.0)
    Wprev = Wd.shift(1).fillna(0.0)
    s = run["scale"]
    c = Wprev.mul(R).mul(s, axis=0) * EQ
    prod = pd.Series([x.split("|")[0] for x in R.columns], index=R.columns)
    arch = pd.Series([B.archetype(x) for x in R.columns], index=R.columns)
    ap = c.T.groupby(prod).sum().T.sum().sort_values(ascending=False)
    aa = c.T.groupby(arch).sum().T.sum().sort_values(ascending=False)
    # 品种 × 策略族
    pa = {}
    for p in ap.index:
        cols = [x for x in R.columns if x.split("|")[0] == p]
        pa[p] = c[cols].T.groupby(lambda x: B.archetype(x)).sum().T.sum()
    pa = pd.DataFrame(pa).T.fillna(0)
    return ap, aa, pa, c


def main():
    F = pickle.load(open(OUT / "final_system.pkl", "rb"))
    base = F["res"]["base"]
    W, R, D, rvl, chg = F["W"], F["R"], F["D"], F["rvl"], F["chg"]
    ap, aa, pa, c = contrib(base["r"], W, R)

    # 敏感性
    rows = []
    for K in (6, 8, 10, 12):
        Wx = B.build_weights(R, D, F.get("st", None) or __import__("data").load_state(),
                             __import__("pandas").read_parquet(OUT / "fc.parquet").assign(
                                 date=lambda d: pd.to_datetime(d["date"])),
                             K=K, n_s=4, use_fc=True, w_v=0.5, w_s=1.0,
                             w_sv=0.0, w_ss=0.5, w_act=0.2)
        r = FS.run_system(D, R, Wx, rvl, chg)
        x = r["pnl"].loc["2022-01-03":]
        m = B.metric(x, EQ)
        rows.append(dict(param="K", value=K, **m))
    for ns in (2, 3, 4):
        Wx = B.build_weights(R, D, __import__("data").load_state(),
                             __import__("pandas").read_parquet(OUT / "fc.parquet").assign(
                                 date=lambda d: pd.to_datetime(d["date"])),
                             K=10, n_s=ns, use_fc=True, w_v=0.5, w_s=1.0,
                             w_sv=0.0, w_ss=0.5, w_act=0.2)
        r = FS.run_system(D, R, Wx, rvl, chg)
        x = r["pnl"].loc["2022-01-03":]
        rows.append(dict(param="n_s", value=ns, **B.metric(x, EQ)))
    sens = pd.DataFrame(rows)

    pickle.dump(dict(attr_p=ap, attr_a=aa, pa=pa, contrib=c, sens=sens,
                     base=base), open(OUT / "final_analysis.pkl", "wb"))
    print("归因(品种)\n", ap.round(0).to_string())
    print("归因(族)\n", aa.round(0).to_string())
    print(sens.round(3).to_string())


if __name__ == "__main__":
    main()
