"""对比：直接预测 RV vs 价格分位带宽反推波动。"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "volcheck" / "out"


def mae(x):
    return float(np.nanmean(np.abs(x)))


def main():
    F = pd.read_parquet(OUT / "forecasts.parquet")
    F["date"] = pd.to_datetime(F["date"])
    F = F.dropna(subset=["fwd"])
    F = F[(F.fwd > 0) & (F.fwd < 150)]
    F["blend"] = 0.5 * F.rv_hat + 0.5 * F.px_vol
    F["px_vol"] = F.px_vol.clip(1, 200)
    F["rv_hat"] = F.rv_hat.clip(1, 200)

    methods = ["rv_hat", "px_vol", "blend", "rv_last", "ewma"]
    rows = []
    for m in methods:
        e = F[m] - F.fwd
        rows.append(dict(method=m, n=len(F), mae=mae(e), rmse=float(np.sqrt((e**2).mean())),
                         bias=float(e.mean()), corr=float(np.corrcoef(F[m], F.fwd)[0, 1]),
                         p90=float(e.abs().quantile(.9))))
    overall = pd.DataFrame(rows).set_index("method")

    by = []
    for p, g in F.groupby("prod"):
        r = dict(prod=p, n=len(g))
        for m in methods:
            r[m] = mae(g[m] - g.fwd)
        by.append(r)
    by = pd.DataFrame(by).set_index("prod")
    by["gain_direct"] = 1 - by.rv_hat / by.rv_last
    by["gain_price"] = 1 - by.px_vol / by.rv_last
    by["gain_blend"] = 1 - by.blend / by.rv_last

    # 按年份
    yr = []
    for y, g in F.groupby(F.date.dt.year):
        r = dict(year=y, n=len(g))
        for m in methods:
            r[m] = mae(g[m] - g.fwd)
        yr.append(r)
    yr = pd.DataFrame(yr).set_index("year")

    # 按波动水平分组
    F["q"] = pd.qcut(F.fwd, 4, labels=["低波", "中低", "中高", "高波"])
    qg = []
    for k, g in F.groupby("q", observed=True):
        r = dict(bucket=k, n=len(g))
        for m in methods:
            r[m] = mae(g[m] - g.fwd)
        qg.append(r)
    qg = pd.DataFrame(qg).set_index("bucket")

    out = dict(overall=overall, by=by, year=yr, bucket=qg, F=F)
    pickle.dump(out, open(OUT / "compare.pkl", "wb"))
    print(overall.round(2).to_string())
    print()
    print(by[["rv_hat", "px_vol", "rv_last", "gain_direct", "gain_price"]].round(2).to_string())
    print("\nby year\n", yr.round(2).to_string())
    print("\nby bucket\n", qg.round(2).to_string())


if __name__ == "__main__":
    main()
