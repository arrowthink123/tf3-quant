"""① 突破失败反转（failed breakout reversal）—— 日线，2005-2026

思路来源
--------
Ross Hook / 海龟这类「突破类形态」在 2013 年后失效、2019 年后显著反向
（见 `报告归档_20261124b_RossHook`）。那么把信号**反过来**：
突破（20 日新高/新低）之后**收盘又跌回突破位**（失败），反向开仓。

规则（对称）
------------
1. 上破：`high[t] > max(high[t-20..t-1])`（20 日新高，盘中突破即可）
2. 失败：其后 `confirm` 根内，出现某根 `close[s] < max(high[t-20..t-1])`（收回突破位之下）
3. 开仓：`s+1` 根**开盘价**做空（下破失败则做多）
4. 止损：突破段最高价 + 0.5×ATR14（多头止损对称）—— 即「假突破的高点被打回去就认输」
5. 止盈：RR × 风险（1.5 / 2 / 3）；超时 `max_bars` 根按收盘平
6. 成本：往返 2.5 tick（按 bp = 2.5×tick/price）

用法
----
    .venv\\Scripts\\python.exe -m shortterm.daily_breakout --lookback 20 --confirm 3 --rr 2
    .venv\\Scripts\\python.exe -m shortterm.daily_breakout --scan
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from .data import cost_bp, specs

ROOT_TABLES = "db/tables"


def load_minutes(period: int = 15) -> pd.DataFrame:
    """分钟口径：直接用入库的 web_minute_{p}m（57 合约）。"""
    d = pd.read_parquet(f"{ROOT_TABLES}/web_minute_{period}m.parquet")
    d = d.rename(columns={"datetime": "date", "symbol": "prod"})
    d["prod"] = d["prod"].str.replace(r"\d+$", "", regex=True).str.upper()
    return d.sort_values(["prod", "date"]).reset_index(drop=True)[
        ["date", "prod", "open", "high", "low", "close", "volume"]]


def load_daily(prods: set[str] | None = None) -> pd.DataFrame:
    m = pd.read_parquet(f"{ROOT_TABLES}/main_vendor.parquet")
    m["date"] = pd.to_datetime(m["date"])
    m["prod"] = m["prod"].str.upper()
    if prods:
        m = m[m["prod"].isin(prods)]
    m = m.sort_values(["prod", "date"]).reset_index(drop=True)
    return m[["date", "prod", "open", "high", "low", "close", "volume"]]


def atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).rolling(n, min_periods=n).mean().to_numpy()


def find_failures(g: pd.DataFrame, lookback: int = 20, confirm: int = 3) -> list[dict]:
    """返回 setup 列表：side(+1 多 / -1 空)、entry_idx、stop、failed_extreme。"""
    o = g["open"].to_numpy(float)
    h = g["high"].to_numpy(float)
    l = g["low"].to_numpy(float)
    c = g["close"].to_numpy(float)
    a = atr(h, l, c, 14)
    N = len(c)
    hh = pd.Series(h).rolling(lookback).max().shift(1).to_numpy()
    ll = pd.Series(l).rolling(lookback).min().shift(1).to_numpy()
    out: list[dict] = []
    t = lookback + 1
    while t < N - 2:
        up = np.isfinite(hh[t]) and h[t] > hh[t]
        dn = np.isfinite(ll[t]) and l[t] < ll[t]
        if not (up or dn):
            t += 1
            continue
        level = hh[t] if up else ll[t]
        ext = h[t] if up else l[t]
        s = None
        for k in range(t, min(t + confirm + 1, N - 1)):
            if up and c[k] < level:
                s = k
                break
            if dn and c[k] > level:
                s = k
                break
        if s is None or not np.isfinite(a[s]):
            t = s + 1 if s is not None else t + 1
            continue
        # 假突破的极值（含失败确认前的最远点）
        if up:
            ext = float(np.max(h[t:s + 1]))
            stop = ext + 0.5 * a[s]
            side = -1
        else:
            ext = float(np.min(l[t:s + 1]))
            stop = ext - 0.5 * a[s]
            side = 1
        entry_idx = s + 1
        out.append(dict(side=side, entry_idx=entry_idx, stop=float(stop),
                        ext=ext, brk_idx=t, fail_idx=s))
        t = entry_idx  # 不重叠
    return out


def simulate(g: pd.DataFrame, st: dict, rr: float, max_bars: int,
             tick: float) -> dict | None:
    o = g["open"].to_numpy(float)
    h = g["high"].to_numpy(float)
    l = g["low"].to_numpy(float)
    c = g["close"].to_numpy(float)
    dt = g["date"].to_numpy()
    i0 = st["entry_idx"]
    N = len(c)
    if i0 >= N:
        return None
    side, entry, stop = st["side"], float(o[i0]), float(st["stop"])
    if side == 1 and stop >= entry:
        return None
    if side == -1 and stop <= entry:
        return None
    risk = abs(entry - stop)
    if risk <= 0 or risk / entry > 0.05:
        return None
    tp = entry + side * rr * risk
    exit_i, exit_px, reason = None, np.nan, "timeout"
    for t in range(i0, min(i0 + max_bars + 1, N)):
        if side == 1:
            if l[t] <= stop:
                exit_i, exit_px, reason = t, stop, "stop"
                break
            if h[t] >= tp:
                exit_i, exit_px, reason = t, tp, "target"
                break
        else:
            if h[t] >= stop:
                exit_i, exit_px, reason = t, stop, "stop"
                break
            if l[t] <= tp:
                exit_i, exit_px, reason = t, tp, "target"
                break
    if exit_i is None:
        exit_i = min(i0 + max_bars, N - 1)
        exit_px, reason = c[exit_i], "timeout"
    cb = float(cost_bp(np.array([entry]), tick, 2.5)[0])
    gross = side * (exit_px / entry - 1) * 1e4
    return dict(side=side, entry_time=pd.Timestamp(dt[i0]), entry=entry, stop=stop, tp=tp,
                exit_time=pd.Timestamp(dt[exit_i]), exit=float(exit_px), reason=reason,
                bars=exit_i - i0 + 1, r=side * (exit_px - entry) / risk,
                gross_bp=gross, cost=cb, net_bp=gross - cb, risk_bp=risk / entry * 1e4)


def run(lookback=20, confirm=3, rr=2.0, max_bars=20, start=None, end=None,
        period: int | None = None) -> pd.DataFrame:
    _, tick_s, _ = specs()
    d = load_minutes(period) if period else load_daily()
    rows = []
    for prod, g in d.groupby("prod"):
        tick = float(tick_s.get(prod, np.nan))
        if not np.isfinite(tick):
            continue
        g = g.reset_index(drop=True)
        for st in find_failures(g, lookback, confirm):
            tr = simulate(g, st, rr, max_bars, tick)
            if tr:
                tr["symbol"] = prod
                rows.append(tr)
    t = pd.DataFrame(rows)
    if not len(t):
        return t
    if start:
        t = t[t.entry_time >= pd.Timestamp(start)]
    if end:
        t = t[t.entry_time <= pd.Timestamp(end)]
    return t.reset_index(drop=True)


def agg(t: pd.DataFrame) -> pd.Series:
    if not len(t):
        return pd.Series(dtype=float)
    ps = t.groupby("symbol")["net_bp"].mean()
    return pd.Series({
        "笔数": len(t),
        "品种数": t.symbol.nunique(),
        "胜率": round(float((t.r > 0).mean()), 3),
        "R均值": round(float(t.r.mean()), 3),
        "净bp/笔": round(float(t.net_bp.mean()), 1),
        "净bp中位": round(float(t.net_bp.median()), 1),
        "正品种%": round(float(100 * (ps > 0).mean()), 1),
        "t(品种间)": round(float(ps.mean() / ps.std(ddof=1) * np.sqrt(len(ps))), 2)
        if len(ps) > 2 and ps.std(ddof=1) > 0 else np.nan,
        "风险bp中位": round(float(t.risk_bp.median()), 1),
        "止损%": round(float((t.reason == "stop").mean()), 3),
        "止盈%": round(float((t.reason == "target").mean()), 3),
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback", type=int, default=20)
    ap.add_argument("--confirm", type=int, default=3)
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--max-bars", type=int, default=20)
    ap.add_argument("--period", type=int, default=0, help=">0 用分钟数据（5/15）")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    pd.set_option("display.width", 200)

    if args.scan:
        rows = []
        for lb, cf, rr, mb in itertools.product((20, 40, 60), (1, 3, 5), (1.5, 2.0, 3.0), (10, 20)):
            t = run(lb, cf, rr, mb, period=(args.period or None))
            if len(t) < 100:
                continue
            row = agg(t).to_dict()
            row.update({"lookback": lb, "confirm": cf, "rr": rr, "max_bars": mb})
            rows.append(row)
        r = pd.DataFrame(rows)
        cols = ["lookback", "confirm", "rr", "max_bars", "笔数", "胜率", "R均值",
                "净bp/笔", "正品种%", "t(品种间)"]
        print(r[cols].sort_values("净bp/笔", ascending=False).to_string(index=False))
        if args.out:
            r.to_csv(args.out, index=False, encoding="utf-8-sig")
        return

    t = run(args.lookback, args.confirm, args.rr, args.max_bars,
            period=(args.period or None))
    if not len(t):
        raise SystemExit("没有成交")
    print(f"突破失败反转  lb={args.lookback} confirm={args.confirm} rr={args.rr} "
          f"max_bars={args.max_bars}")
    print(agg(t).to_string())
    print("\n分时代：")
    for lo, hi in ((2005, 2012), (2013, 2018), (2019, 2026)):
        s = t[(t.entry_time.dt.year >= lo) & (t.entry_time.dt.year <= hi)]
        if len(s) < 30:
            continue
        a = agg(s)
        print(f"  {lo}-{hi}: n={len(s):4d} 胜率={a['胜率']:.3f} R={a['R均值']:+.3f} "
              f"净bp/笔={a['净bp/笔']:+8.1f} 正品种%={a['正品种%']:5.1f} t={a['t(品种间)']:+.2f}")
    print("\n分方向：")
    for sd, nm in ((1, "向上假突破→做空"), (-1, "向下假突破→做多")):
        s = t[t.side == sd]
        if len(s) < 30:
            continue
        a = agg(s)
        print(f"  {nm}: n={len(s):4d} 胜率={a['胜率']:.3f} R={a['R均值']:+.3f} "
              f"净bp/笔={a['净bp/笔']:+8.1f} t={a['t(品种间)']:+.2f}")
    print("\n2019-2026 (重点)：")
    s = t[t.entry_time >= "2019-01-01"]
    for sd, nm in ((1, "向上假突破→做空"), (-1, "向下假突破→做多")):
        x = s[s.side == sd]
        if len(x) < 30:
            continue
        a = agg(x)
        print(f"  {nm}: n={len(x):4d} 胜率={a['胜率']:.3f} R={a['R均值']:+.3f} "
              f"净bp/笔={a['净bp/笔']:+8.1f} 正品种%={a['正品种%']:5.1f} t={a['t(品种间)']:+.2f}")
    if args.out:
        t.to_csv(args.out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
