"""纯价格类排序指标（不跑模型，秒级）：给"换排序指标能不能提高 Calmar"一个基准。

每期在时点宇宙上算 12 个截面指标（全部 z-score），存成 out/scores_<name>/<date>.parquet
（列 code/score），可直接喂给 cs1000.improve 的回测引擎。

用法：python -m cs1000.signals_price
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"

IND = ["rev5", "rev20", "rev60", "rev120", "rel_rev20", "vol20", "vol60",
       "maxret20", "skew20", "dist_high60", "ma_gap20", "beta60", "amihud20"]


def z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std() + 1e-12)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    px = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    vol = pd.read_parquet(OUT / "volume.parquet")
    rebal = pd.read_parquet(OUT / "rebal.parquet")
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    rep = pd.read_parquet(OUT / "replica_ret.parquet")["rep"]
    ir = idx["close"].pct_change()
    dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
    ret = px.pct_change()

    for name in IND:
        (OUT / f"scores_{name}").mkdir(exist_ok=True)

    print(f"共 {len(dates)} 期 × {len(IND)} 个指标")
    for d in dates:
        uni = rebal.loc[rebal["date"] == d].set_index("code")["weight"].index
        i = px.index.get_loc(d)
        p = px.iloc[i]
        r = ret.iloc[i]
        cols = [c for c in uni if c in px.columns]

        def past(n):
            j = max(0, i - n)
            return px.iloc[i] / px.iloc[j] - 1

        f = pd.DataFrame(index=pd.Index(cols, name="code"))
        f["rev5"] = -(p / px.iloc[max(0, i - 5)] - 1)
        f["rev20"] = -past(20)
        f["rev60"] = -past(60)
        f["rev120"] = -past(120)
        f["rel_rev20"] = -(past(20) - (idx["close"].iloc[i] / idx["close"].iloc[max(0, i - 20)] - 1)
                           if len(idx["close"]) > i else 0.0)
        w20 = ret.iloc[max(0, i - 19):i + 1]
        w60 = ret.iloc[max(0, i - 59):i + 1]
        f["vol20"] = -w20.std()
        f["vol60"] = -w60.std()
        f["maxret20"] = -w20.max()
        f["skew20"] = -w20.skew()
        hi60 = px.iloc[max(0, i - 59):i + 1].max()
        f["dist_high60"] = p / hi60 - 1
        f["ma_gap20"] = p / px.iloc[max(0, i - 19):i + 1].mean() - 1
        # 60 日 β（相对复刻指数）
        rr = ret.iloc[max(0, i - 59):i + 1].reindex(columns=cols)
        rb = rep.reindex(rr.index)
        cv = rr.apply(lambda s: s.cov(rb))
        f["beta60"] = -cv / (rb.var() + 1e-12)
        # 简化 Amihud：|收益| / 成交额（用 volume×price_hfq 作金额代理）
        v20 = vol.iloc[max(0, i - 19):i + 1].reindex(columns=cols).mean()
        f["amihud20"] = -((w20.abs().mean()) / (v20 * p + 1e-9))

        for name in IND:
            s = f[name].replace([np.inf, -np.inf], np.nan)
            if s.notna().sum() < 50:
                continue
            out = pd.DataFrame({"code": s.dropna().index, "score": z(s.dropna()).values})
            out = out.reindex(out["score"].abs().sort_values(ascending=False).index)
            out.to_parquet(OUT / f"scores_{name}" / f"{d.date()}.parquet", index=False)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
