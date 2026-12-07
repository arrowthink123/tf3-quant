"""板块分得更细有没有用？（2026-12-06）

比较三种分组粒度（都用「每月末每板块按流动性取前 k 个」，无未来信息）：
    5 组 ：能化 / 黑色 / 有色 / 贵金属 / 农产品
    8 组 ：黑色 / 有色 / 贵金属 / 能源 / 化工油头 / 化工煤头 / 油脂油料 / 农副软商品
    11 组：在 8 组基础上再拆（聚酯 / 烯烃塑料 / 软商品 / 养殖谷物 / 新能源 / 航运）

另外算两件事
    · 每种分组下「组内平均相关」vs「组间平均相关」（用 T6 交易的日 P&L）
    · 每种分组在「总品种数≈15 / ≈25」时的组合表现

产出
    portfolio/out/stx/granularity.json / corr_by_scheme.csv
用法
    python -X utf8 -m portfolio.st_sector_granularity
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portfolio.st_trend_stops import load, signals  # noqa: E402
from portfolio.st_long_filter import build, trades_mask  # noqa: E402
from portfolio.st_top20 import filter_trades, stats_block  # noqa: E402
from portfolio.st_round2 import equity  # noqa: E402

OUT = BASE / "portfolio" / "out" / "stx"
ANN = 252

G5 = {
    "能化": "MA PP EG TA FG EB V L SC BU RU PG LU PF PR PX SA UR SH",
    "黑色": "I JM J RB HC SF SM ZC SS",
    "有色": "CU AL ZN NI SN PB AO BC",
    "贵金属": "AU AG",
    "农产品": "M Y P OI CF SR RM A C CS JD LH PK AP CJ JR LR RI WH CY RS RR FB WR",
}
G8 = {
    "黑色": "I JM J RB HC SF SM ZC SS",
    "有色": "CU AL ZN NI SN PB AO BC",
    "贵金属": "AU AG",
    "能源": "SC FU BU LU PG NR RU",
    "化工油头": "TA EG PF PR PX EB L PP V",
    "化工煤头": "MA UR SA FG SH",
    "油脂油料": "M Y P OI RM A B PK",
    "农副软商品": "CF CY SR AP CJ LH JD C CS JR LR RI WH RS RR FB WR",
}
G11 = dict(G8)
G11.pop("化工油头"); G11.pop("农副软商品")
G11.update({
    "聚酯": "TA EG PF PR PX",
    "烯烃塑料": "EB L PP V",
    "软商品": "CF CY SR AP CJ",
    "养殖谷物": "LH JD C CS JR LR RI WH RS RR FB WR",
    "新能源": "SI LC PS",
    "航运": "EC",
})


def say(*a):
    print(*a, flush=True)


def build_memb(data, liq, marks, groups, k):
    rows = {}
    for d in marks:
        l = liq.loc[d].dropna()
        if len(l) < 20:
            continue
        pick = []
        for g, pools in groups.items():
            cols = [p for p in pools.split() if p in l.index]
            if cols:
                pick += list(l[cols].nlargest(k).index)
        rows[d] = pick
    return pd.DataFrame({d: pd.Series(True, index=v) for d, v in rows.items()}).T.fillna(False)


def corr_block(T, dates, groups):
    """组内/组间平均相关（用每日 R 变化）。"""
    P = {}
    for t in T:
        s = pd.Series(np.diff(np.concatenate([[0.0], t["path"]])),
                      index=dates[t["i_in"]:t["i_in"] + len(t["path"])])
        P.setdefault(t["prod"], []).append(s)
    M = pd.DataFrame({p: pd.concat(v).groupby(level=0).sum() for p, v in P.items()}).fillna(0.0)
    M = M.loc["2008-01-01":]
    g = {}
    for name, pools in groups.items():
        for p in pools.split():
            g[p] = name
    cols = [c for c in M.columns if c in g]
    if len(cols) < 10:
        return {}
    C = M[cols].corr()
    same, diff = [], []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            v = C.loc[a, b]
            if not np.isfinite(v):
                continue
            (same if g[a] == g[b] else diff).append(v)
    return dict(n_prod=len(cols), within=round(float(np.mean(same)), 3) if same else None,
                across=round(float(np.mean(diff)), 3) if diff else None)


def main() -> None:
    data = load()
    SIGL, _ = build(data)
    dates = pd.DatetimeIndex(sorted(set().union(*[a["idx"] for a in data.values()])))
    px = pd.DataFrame({p: pd.Series(a["c"], index=a["idx"]) for p, a in data.items()}).sort_index()
    oi = pd.read_parquet(BASE / "db/tables/main_close.parquet", columns=["date", "prod", "oi"])
    oi["date"] = pd.to_datetime(oi["date"])
    oi["prod"] = oi["prod"].astype(str).str.upper()
    O = oi.pivot_table(index="date", columns="prod", values="oi", aggfunc="last").sort_index()
    O = O.reindex(columns=px.columns).reindex(px.index).ffill()
    liq = O.rolling(60, min_periods=30).mean()
    marks = pd.Series(px.index).groupby(pd.Series(px.index).dt.to_period("M")).max().tolist()

    T = trades_mask(data, SIGL, "T6", k=1.0, m=3.0, H=20)
    out, corrs = {}, []
    stats_block(T, dates, "全部 80（基准）")
    for name, groups in (("5组", G5), ("8组", G8), ("11组", G11)):
        c = corr_block(T, dates, groups)
        c["scheme"] = name
        corrs.append(c)
        say(f"[{name}] 组内相关 {c['within']} / 组间相关 {c['across']}（品种 {c['n_prod']}）")
        for k in (1, 2, 3, 4):
            m = build_memb(data, liq, marks, groups, k)
            cnt = m.sum(axis=1).mean()
            TT = filter_trades(T, m, dates)
            d = stats_block(TT, dates, f"{name}×{k}（均 {cnt:.0f} 个）")
            out[f"{name}×{k}"] = d
    pd.DataFrame(corrs).to_csv(OUT / "corr_by_scheme.csv", index=False, encoding="utf-8-sig")
    (OUT / "granularity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    D = pd.DataFrame(out.values())
    say("\n=== 汇总 ===")
    say(D[["label", "trades", "prods", "win", "payoff", "pf", "exp", "cagr", "mdd", "sharpe", "win_year"]]
        .to_string(index=False))
    say(f"-> {OUT/'granularity.json'}")


if __name__ == "__main__":
    main()
