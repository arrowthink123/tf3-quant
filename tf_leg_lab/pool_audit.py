"""趋势腿 27 品种池「历史可交易性」审核（2026-12-05）。

为什么做
--------
趋势腿（海龟 27 品种等风险，10% 目标波动）在 2005-2026 的 20 年回测里，
有 **9 个品种是 2019 年后才上市**（EC/LC/AO/BR/BZ/PL/SA/PK/LH）。
新品种前 1~2 年往往「趋势特别顺 + 波动特别大」，会让 20 年数字虚高；
更现实的问题是：**新品种上市初期滑点和保证金都更贵，回测里体现不出来。**

这个脚本回答三个问题
--------------------
① 每个品种到底哪年能交易？上市后前 60 个交易日是否该剔除？
② 样本期内「每年真正在池里的品种数」是多少？（决定分散度是否被夸大）
③ 如果只用 2020 年前就上市的老品种，20 年收益要打几折？

产出
----
tf_leg_lab/out/pool/{pool_products.csv, pool_by_year.csv, pool_variants.csv}
报告归档_20261205b_品种池审核/00_品种池审核.md (+ pdf)

用法：python -X utf8 tf_leg_lab/pool_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "tf_leg_lab" / "out" / "pool"
OUT.mkdir(parents=True, exist_ok=True)
ANN = 252


def say(*a):
    print(*a, flush=True)


def load_px():
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet",
                         columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    px = mc.pivot_table(index="date", columns="prod", values="adj_close", aggfunc="last").sort_index()
    return px


def load_liquidity():
    """每个品种每个交易日「成交额最大的合约」的成交额（元）与持仓量。"""
    d = pd.read_parquet(BASE / "db/tables/futures_daily.parquet",
                        columns=["date", "prod", "contract", "close", "volume", "oi", "mult"])
    d["date"] = pd.to_datetime(d["date"])
    d["prod"] = d["prod"].astype(str).str.upper()
    d = d[(d.volume > 0) & (d.close > 0)]
    i = d.groupby(["date", "prod"])["volume"].idxmax()
    m = d.loc[i]
    m["amt"] = m.volume * m.mult * m.close
    return m.pivot_table(index="date", columns="prod", values="amt", aggfunc="last")


def products_table(px, pnl, amt) -> pd.DataFrame:
    rows = []
    for c in pnl.columns:
        if c not in px.columns:
            rows.append(dict(prod=c, first=np.nan, live_days=0, note="价格表里没有"))
            continue
        live = px[c].dropna()
        f = live.index.min()
        lr = np.log(live).diff()
        a = amt[c].dropna() if c in amt.columns else pd.Series(dtype=float)
        rows.append(dict(
            prod=c, first=f, live_days=int(len(live)),
            yrs=round(len(live) / ANN, 2),
            vol=round(float(lr.tail(504).std() * np.sqrt(ANN) * 100), 1) if len(lr) > 60 else np.nan,
            amt_med_1y=round(float(a.tail(ANN).median() / 1e8), 2) if len(a) else np.nan,
            amt_med_all=round(float(a.median() / 1e8), 3) if len(a) else np.nan,
        ))
    T = pd.DataFrame(rows).sort_values("first")
    T["age_bucket"] = np.where(T.first < pd.Timestamp("2019-01-01"), "老品种(2019前)",
                               np.where(T.first < pd.Timestamp("2021-01-01"), "2019-2020上市", "2021后上市"))
    return T


def pool_by_year(T: pd.DataFrame) -> pd.DataFrame:
    yrs = range(2005, 2027)
    rows = []
    for y in yrs:
        end = pd.Timestamp(f"{y}-12-31")
        alive = T[(T.first <= end - pd.Timedelta(days=90))]        # 上市满 ~60 交易日
        new = T[(T.first.dt.year == y)] if T.first.notna().any() else T.iloc[:0]
        rows.append(dict(year=y, n_alive=int(len(alive)),
                         n_new=int(len(new)), new=",".join(new["prod"].tolist())))
    return pd.DataFrame(rows)


def variant_backtests(px, pnl, T) -> pd.DataFrame:
    from portfolio.trend_top10 import build_leg, marks_of, perf
    marks = [d for d in marks_of(pnl.index) if d >= pd.Timestamp("2005-06-01")]
    old = T.loc[T.first < pd.Timestamp("2019-01-01"), "prod"].tolist()
    variants = {
        "全 27 品种（现行）": pnl,
        "只做 2019 年前上市的老品种": pnl[[c for c in pnl.columns if c in old]],
        "剔除上市前 2 年（min_live=504）": pnl,      # 通过 min_live 实现
    }
    rows, eqs, yrs_all = [], {}, {}
    for nm, P in variants.items():
        ml = 504 if "504" in nm else 60
        leg, _ = build_leg(px, P, marks, len(P.columns) + 99, "all", min_live=ml, live_sd=True)
        eqs[nm] = (1 + leg).cumprod()
        yrs_all[nm] = ((1 + leg).groupby(leg.index.year).prod() - 1) * 100
        p = perf(leg)
        yr = (1 + leg).groupby(leg.index.year).prod() - 1
        rows.append(dict(方案=nm, n_prod=len(P.columns), **{k: round(v, 3) for k, v in p.items()},
                         首年=str(leg.index.min().date()),
                         y2008=round(float(yr.get(2008, np.nan)) * 100, 2),
                         y2015=round(float(yr.get(2015, np.nan)) * 100, 2),
                         y2023=round(float(yr.get(2023, np.nan)) * 100, 2)))
    pd.DataFrame(eqs).to_csv(OUT / "pool_variants_equity.csv", encoding="utf-8-sig")
    pd.DataFrame(yrs_all).to_csv(OUT / "pool_variants_yearly.csv", encoding="utf-8-sig")
    return pd.DataFrame(rows)


def main() -> None:
    px = load_px()
    pnl = pd.read_parquet(BASE / "portfolio" / "out" / "turtle_products_pnl.parquet")
    pnl.index = pd.to_datetime(pnl.index)
    amt = load_liquidity()

    T = products_table(px, pnl, amt)
    T.to_csv(OUT / "pool_products.csv", index=False, encoding="utf-8-sig")
    say("=== 27 品种可交易起点 ===")
    say(T[["prod", "first", "live_days", "vol", "amt_med_1y", "age_bucket"]].to_string(index=False))

    Y = pool_by_year(T)
    Y.to_csv(OUT / "pool_by_year.csv", index=False, encoding="utf-8-sig")
    say("\n=== 每年在池品种数 ===")
    say(Y.to_string(index=False))

    V = variant_backtests(px, pnl, T)
    V.to_csv(OUT / "pool_variants.csv", index=False, encoding="utf-8-sig")
    say("\n=== 20 年口径对照 ===")
    say(V.to_string(index=False))

    from tf_leg_lab.pool_audit_report import run as build_report
    build_report()
    say("\n报告 -> 报告归档_20261205b_品种池审核/")


if __name__ == "__main__":
    main()
