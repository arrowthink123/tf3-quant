"""中证500 的「时点成分代理」：用市值排名构造 500 只的月度池（2026-12-05）。

为什么用代理
    Tushare 的 `index_weight`（历史成分权重）当前 token **无权限**，拿不到中证500 的官方时点成分。
    这里用「每月底按流通市值排名取第 301~800 名」作为中证500 的代理池：
        · 中证500 的编制规则本来就是「剔除沪深300 后按市值/流动性选 500 只」，第 301~800 名是最接近的近似；
        · 全部用**当时**的市值（mcap_long = 流通股本 × 不复权收盘），没有未来信息；
        · 权重用流通市值占比（复刻指数的常用近似）。

产出
    cs500/out/rebal500_proxy.parquet     date, code, weight（月度）
    cs500/out/codes_500.json             出现过的全部代码（给推理用）
    cs500/out/rebal1000_daily.parquet    中证1000 的同一口径（月度，来自 rebal.parquet）
用法
    python -X utf8 -m cs500.universe
"""
from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "cs500" / "out"
OUT.mkdir(parents=True, exist_ok=True)
CS = BASE / "cs1000" / "out"
MIN_DAYS = 120          # 上市不足 120 个交易日不进池（避免次新股）
LO_RANK, HI_RANK = 301, 800


def say(*a):
    print(*a, flush=True)


def main() -> None:
    close = pd.read_parquet(CS / "close_hfq_long.parquet")
    mcap = pd.read_parquet(CS / "mcap_long.parquet")
    close.index = pd.to_datetime(close.index)
    mcap.index = pd.to_datetime(mcap.index)

    marks = pd.Series(close.index).groupby(pd.Series(close.index).dt.to_period("M")).max().tolist()
    marks = [d for d in marks if d >= pd.Timestamp("2022-08-01")]

    rows = []
    for d in marks:
        mc = mcap.loc[d].dropna()
        # 上市满 MIN_DAYS：用该股在 d 之前的有效交易日数
        alive = mc.index.intersection(close.columns)
        n_days = close.loc[:d, alive].notna().sum()
        mc = mc[alive][n_days >= MIN_DAYS].dropna()
        if len(mc) < 1200:
            say(f"[skip] {d.date()} 可交易 {len(mc)} 只，不足")
            continue
        rank = mc.rank(ascending=False, method="first")
        sel = rank[(rank >= LO_RANK) & (rank <= HI_RANK)].index
        w = mc.reindex(sel)
        w = w / w.sum()
        for code, wt in w.items():
            rows.append(dict(date=d, code=code, weight=float(wt), mcap=float(mc[code])))
        say(f"[{d.date()}] 池 {len(sel)} 只，合计市值 {mc[sel].sum() / 1e12:.2f} 万亿，"
            f"权重最大 {w.max() * 100:.2f}%")

    P = pd.DataFrame(rows)
    P.to_parquet(OUT / "rebal500_proxy.parquet", index=False)
    codes = sorted(P["code"].unique())
    (OUT / "codes_500.json").write_text(json.dumps(codes), "utf-8")
    say(f"-> rebal500_proxy.parquet  {len(P)} 行 / {len(codes)} 个代码 / {P['date'].nunique()} 个月")

    # 中证1000 的同一口径（直接用官方时点成分 rebal.parquet）
    r1 = pd.read_parquet(CS / "rebal.parquet")
    r1["date"] = pd.to_datetime(r1["date"])
    r1["code"] = r1["code"].astype(str)
    r1.to_parquet(OUT / "rebal1000_daily.parquet", index=False)
    say(f"-> rebal1000（官方） {len(r1)} 行 / {r1['code'].nunique()} 个代码 / {r1['date'].nunique()} 个月")


import pandas as pd  # noqa: E402

if __name__ == "__main__":
    main()
