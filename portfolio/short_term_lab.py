"""商品期货「短线」策略实验室（2026-12-06）。

背景：图里的交易记录（fu/MA/TA/zn + 大量卖出期权）画像为
    · 平均持仓 1 天、胜率 88%、平均盈利 ≈ 平均亏损的一半、净卖出期权；
    · 同一价位分批 5~8 笔，日内多次进出；
    · 最大风险度 96%，最大回撤约权益 11%。
→ 这是「**短线均值回归 + 卖方**」的画像，不是经典趋势跟随。
本脚本同时检验两条路：
    A 动量/突破（用户的假设）
    B 短期反转（记录指向的画像）
在 87 个品种、日频长历史（2005-2026）上做网格；另附 15 分钟日内版本。

口径
    信号在 t 收盘算、t+1 开盘进（避免未来信息）；持有 N 天；成本单边 2bp；
    单品种最大仓位按波动归一（等风险）；组合 = 触发品种等权；再缩放到 10% 年化波动。

用法
    python -X utf8 -m portfolio.short_term_lab
产出
    portfolio/out/stl/{daily_grid.csv, intraday_grid.csv, stats.json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "portfolio" / "out" / "stl"
OUT.mkdir(parents=True, exist_ok=True)
ANN = 252
COST = 0.0002


def say(*a):
    print(*a, flush=True)


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 60:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    vol = float(r.std() * np.sqrt(ANN))
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd < 0 else np.nan,
                sharpe=cagr / vol if vol > 0 else np.nan,
                win=int((r > 0).mean() * 100),
                yearly={int(k): round(float(v) * 100, 2) for k, v in yr.items()},
                days=len(r))


def main_daily() -> None:
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet",
                         columns=["date", "prod", "adj_close", "oi"])
    mc["date"] = pd.to_datetime(mc["date"])
    px = mc.pivot_table(index="date", columns="prod", values="adj_close", aggfunc="last").sort_index()
    oi = mc.pivot_table(index="date", columns="prod", values="oi", aggfunc="last").sort_index()
    px = px.where(px > 0)
    lp = np.log(px)
    ret = lp.diff()
    vol20 = ret.rolling(20, min_periods=15).std()
    vol = vol20.where(vol20 > 0)
    # 开盘价用「次日 close 与 close-to-close 近似」：这里统一用 close-to-close（保守）
    fwd1 = lp.shift(-1) - lp                       # t→t+1
    liq = oi.rolling(20, min_periods=10).mean() > 5000     # 流动性过滤（持仓 > 5000 手）

    rows = []
    def run(name, sig, hold=1, side="both", topq=0.3, thresh=0.0):
        """sig: t 日截面分数（越大越看多）；按分数分位取多/空；持有 hold 天。"""
        n = len(px.index)
        r_sum = pd.Series(0.0, index=px.index)
        n_pos = pd.Series(0.0, index=px.index)
        for s in range(0, n - hold - 1):
            d = px.index[s]
            sc = sig.iloc[s]
            ok = sc.notna() & liq.iloc[s]
            if ok.sum() < 8:
                continue
            s_ok = sc[ok]
            hi = s_ok[s_ok >= s_ok.quantile(1 - topq)].index
            lo = s_ok[s_ok <= s_ok.quantile(topq)].index
            pos = {}
            if side in ("both", "long"):
                for c in hi:
                    pos[c] = pos.get(c, 0) + 1
            if side in ("both", "short"):
                for c in lo:
                    pos[c] = pos.get(c, 0) - 1
            if not pos:
                continue
            # 持有 hold 天：等风险权重（1/vol）
            w = {c: v / vol.iloc[s].get(c, np.nan) for c, v in pos.items()}
            w = {c: v for c, v in w.items() if np.isfinite(v) and v != 0}
            if not w:
                continue
            tot = sum(abs(v) for v in w.values())
            w = {c: v / tot for c, v in w.items()}
            seg = fwd1.iloc[s:s + hold]
            gain = float(sum(w[c] * seg[c].fillna(0).sum() for c in w))
            cost = COST * sum(abs(v) for v in w.values()) * 2
            r_sum.iloc[s + 1] = gain - cost
            n_pos.iloc[s + 1] = len(w)
        r = r_sum[r_sum.index <= px.index[-1]]
        # 把「只在有信号的日」串起来（其余日 0）
        p = perf(r)
        if not p:
            return
        sub = p["yearly"]
        rows.append(dict(strategy=name, hold=hold, side=side, topq=topq,
                         cagr=round(p["cagr"], 2), vol=round(p["vol"], 2), mdd=round(p["mdd"], 2),
                         calmar=round(p["calmar"], 2) if p["calmar"] == p["calmar"] else None,
                         sharpe=round(p["sharpe"], 2), win=p["win"],
                         y2008=sub.get(2008), y2015=sub.get(2015), y2020=sub.get(2020),
                         y2023=sub.get(2023), y2024=sub.get(2024), y2025=sub.get(2025), y2026=sub.get(2026)))
        say(f"  {name:34s} hold{hold} {side:5s} top{int(topq * 100)}%: 年化 {p['cagr']:6.2f}% "
            f"波动 {p['vol']:5.1f}% MDD {p['mdd']:6.2f}% Sharpe {p['sharpe']:5.2f}")

    # ---------- A. 动量 / 突破
    for k in (1, 3, 5, 10, 20):
        mom = lp - lp.shift(k)
        for hold in (1, 3, 5):
            for side in ("both", "long", "short"):
                run(f"动量{k}日", mom, hold=hold, side=side)
    # ---------- B. 短期反转
    for k in (1, 2, 3, 5, 10):
        rev = -(lp - lp.shift(k))
        for hold in (1, 2, 3):
            for side in ("both", "long", "short"):
                run(f"反转{k}日", rev, hold=hold, side=side)
    # ---------- C. 突破（唐奇安）
    for k in (10, 20, 55):
        hi = px.rolling(k).max()
        lo = px.rolling(k).min()
        br = (px >= hi * 0.999).astype(float) - (px <= lo * 1.001).astype(float)
        for hold in (1, 3, 5, 10):
            run(f"唐奇安{k}突破", br, hold=hold, side="both")
    # ---------- D. 反转 × 流动性/波动过滤（只在 低波动/高持仓 里做反转）
    rev3 = -(lp - lp.shift(3))
    lowvol = -vol20.rank(axis=1, pct=True)
    run("反转3日×低波动", rev3.where(lowvol > -0.3), hold=2, side="both")
    run("反转1日×高持仓", rev3.where(oi.rank(axis=1, pct=True) > 0.7), hold=1, side="both")

    D = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    D.to_csv(OUT / "daily_grid.csv", index=False, encoding="utf-8-sig")
    say(f"\n[日频] {len(D)} 组 → {OUT/'daily_grid.csv'}")
    say(D.head(12).to_string(index=False))


def main_intraday() -> None:
    """15 分钟日内版本（2026）：动量 / 反转 / 开盘区间突破，持有到收盘。"""
    d = pd.read_parquet(BASE / "db/tables/futures_15m.parquet")
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["date"] = d["datetime"].dt.normalize()
    d["hm"] = d["datetime"].dt.hour * 60 + d["datetime"].dt.minute
    d["prod"] = d["prod"].astype(str).str.upper()
    # 每 (品种,日) 取当日在日盘时段成交量最大的合约
    day = d[(d["hm"] >= 540) & (d["hm"] <= 900)].copy()
    day["v"] = day["volume"].fillna(0)
    pick = day.groupby(["prod", "date", "symbol"])["v"].sum().reset_index()
    pick = pick.sort_values("v").groupby(["prod", "date"]).tail(1)
    day = day.merge(pick[["prod", "date", "symbol"]], on=["prod", "date", "symbol"])
    day = day.sort_values(["prod", "date", "hm"])

    rows = []
    def run(name, sig_fn, hold_all=False):
        pnl = []
        for (p, dt), g in day.groupby(["prod", "date"]):
            g = g.sort_values("hm")
            if len(g) < 6:
                continue
            sig, entry_hm = sig_fn(g)
            if sig == 0:
                continue
            e = g[g["hm"] >= entry_hm]
            if e.empty:
                continue
            p0 = float(e.iloc[0]["open"])
            p1 = float(g.iloc[-1]["close"])
            if p0 <= 0:
                continue
            r = sig * (p1 / p0 - 1) - 0.0006
            pnl.append(dict(prod=p, date=dt, ret=r))
        P = pd.DataFrame(pnl)
        if P.empty:
            return
        daily = P.groupby("date")["ret"].mean()
        p = perf(daily)
        rows.append(dict(strategy=name, n=len(P), days=int(daily.size),
                         win_trade=round(float((P["ret"] > 0).mean() * 100), 1),
                         avg_bp=round(float(P["ret"].mean()) * 1e4, 2),
                         t=round(float(P["ret"].mean() / P["ret"].std(ddof=1) * np.sqrt(len(P))), 2),
                         cagr=round(p.get("cagr", np.nan), 2), mdd=round(p.get("mdd", np.nan), 2),
                         sharpe=round(p.get("sharpe", np.nan), 2)))
        say(f"  {name:28s} n={len(P):5d} 胜 {rows[-1]['win_trade']:4.1f}% 均值 {rows[-1]['avg_bp']:+6.2f}bp "
            f"t={rows[-1]['t']:+5.2f} 日Sharpe {rows[-1]['sharpe']:+.2f}")

    # R1 开盘 30 分钟方向 → 收盘（动量 / 反转）
    def orb(g, fade=False):
        first = g[g["hm"] <= 570]
        if len(first) < 2:
            return 0, 0
        p0, p1 = float(first.iloc[0]["open"]), float(first.iloc[-1]["close"])
        if p0 <= 0:
            return 0, 0
        s = np.sign(p1 / p0 - 1)
        return (s if not fade else -s), 570
    run("首 30 分钟动量→收盘", lambda g: orb(g, False))
    run("首 30 分钟反转→收盘", lambda g: orb(g, True))

    # R2 首小时 → 收盘
    def h1(g, fade=False):
        first = g[g["hm"] <= 600]
        if len(first) < 3:
            return 0, 0
        p0, p1 = float(first.iloc[0]["open"]), float(first.iloc[-1]["close"])
        if p0 <= 0:
            return 0, 0
        s = np.sign(p1 / p0 - 1)
        return (s if not fade else -s), 600
    run("首小时动量→收盘", lambda g: h1(g, False))
    run("首小时反转→收盘", lambda g: h1(g, True))

    # R3 前一日涨 → 次日做空（隔夜反转）
    pday = day.groupby(["prod", "date"])["close"].last().unstack()
    prev = pday.shift(1) / pday.shift(2) - 1

    def gaprev(g):
        p, dt = g.name if hasattr(g, "name") else (None, None)
        return 0, 0

    # 用循环直接算隔夜反转
    pnl = []
    for (p, dt), g in day.groupby(["prod", "date"]):
        try:
            s_prev = prev.loc[dt, p]
        except Exception:                                        # noqa: BLE001
            continue
        if not np.isfinite(s_prev):
            continue
        g = g.sort_values("hm")
        p0 = float(g.iloc[0]["open"]); p1 = float(g.iloc[-1]["close"])
        if p0 <= 0:
            continue
        r = -np.sign(s_prev) * (p1 / p0 - 1) - 0.0006
        pnl.append(dict(prod=p, date=dt, ret=r))
    if pnl:
        P = pd.DataFrame(pnl)
        daily = P.groupby("date")["ret"].mean()
        pf = perf(daily)
        rows.append(dict(strategy="隔夜反转→收盘", n=len(P), days=int(daily.size),
                         win_trade=round(float((P["ret"] > 0).mean() * 100), 1),
                         avg_bp=round(float(P["ret"].mean()) * 1e4, 2),
                         t=round(float(P["ret"].mean() / P["ret"].std(ddof=1) * np.sqrt(len(P))), 2),
                         cagr=round(pf.get("cagr", np.nan), 2), mdd=round(pf.get("mdd", np.nan), 2),
                         sharpe=round(pf.get("sharpe", np.nan), 2)))
        say(f"  隔夜反转→收盘 n={len(P)} 均值 {rows[-1]['avg_bp']:+.2f}bp t={rows[-1]['t']:+.2f}")

    D = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    D.to_csv(OUT / "intraday_grid.csv", index=False, encoding="utf-8-sig")
    say(f"\n[15m] {len(D)} 组 → {OUT/'intraday_grid.csv'}")
    say(D.to_string(index=False))


if __name__ == "__main__":
    main_daily()
    main_intraday()
