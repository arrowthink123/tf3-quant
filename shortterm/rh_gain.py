"""Ross Hook 对 5 分钟动量交易有没有「增益」？

三种加法都测：
  A. **过滤**：只在最近 L 根内出现过「同向 Ross Hook」时，才做动量单（RH 确认结构）
  B. **回避**：最近 L 根内出现过反向 Ross Hook 就不做（RH 冲突过滤）
  C. **出场**：动量单的止损改用最近同向 RH 的「钩子低点（空头为钩子高点）」

基准 = 纯动量（过去 k 根方向，持 h 根，下一根开盘进）。全部按合约等权、bp 口径、往返 2.5 tick。

用法
----
    .venv\\Scripts\\python.exe -m shortterm.rh_gain --period 5
    .venv\\Scripts\\python.exe -m shortterm.rh_gain --period 15
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from .data import cost_bp, specs
from .momo_suite import load
from .rosshook import find_setups


def rh_signals(g: pd.DataFrame, tick: float, n: int = 2, rr: float = 1.5) -> pd.DataFrame:
    """该合约的 Ross Hook 触发点（只有入场 bar / 方向 / 止损）。"""
    ss = find_setups(g["symbol"].iloc[0], g["open"].to_numpy(float), g["high"].to_numpy(float),
                     g["low"].to_numpy(float), tick, n=n, rr=rr)
    if not ss:
        return pd.DataFrame(columns=["idx", "side", "stop"])
    return pd.DataFrame([{"idx": s.entry_idx, "side": s.side, "stop": s.stop} for s in ss])


def trades(g: pd.DataFrame, k: int, h: int, tick: float, rh: pd.DataFrame,
           lookback: int = 20, mode: str = "base", cost_ticks: float = 2.5) -> pd.DataFrame:
    o = g["open"].to_numpy(float)
    hi = g["high"].to_numpy(float)
    lo = g["low"].to_numpy(float)
    c = g["close"].to_numpy(float)
    dt = g["datetime"].to_numpy()
    day = g["day"].to_numpy()
    n = len(c)
    ridx = rh["idx"].to_numpy() if len(rh) else np.array([], int)
    rside = rh["side"].to_numpy() if len(rh) else np.array([], int)
    rstop = rh["stop"].to_numpy() if len(rh) else np.array([], float)
    rows = []
    last = -1
    for t in range(k, n - h):
        if t <= last:
            continue
        sig = int(np.sign(c[t] / c[t - k] - 1))
        if sig == 0:
            continue
        # 最近 L 根里的 RH
        m = (ridx >= t - lookback) & (ridx <= t)
        same = m & (rside == sig)
        opp = m & (rside == -sig)
        if mode == "confirm" and not same.any():
            continue
        if mode == "avoid" and opp.any():
            continue
        i0 = t + 1
        entry = float(o[i0])
        stop = None
        if mode == "rh_stop" and same.any():
            stop = float(rstop[np.flatnonzero(same)[-1]])
            if (sig > 0 and stop >= entry) or (sig < 0 and stop <= entry):
                stop = None
        exit_i, px, reason = min(i0 + h - 1, n - 1), None, "time"
        px = float(c[exit_i])
        if stop is not None:
            for u in range(i0, min(i0 + h, n)):
                if sig > 0 and lo[u] <= stop:
                    exit_i, px, reason = u, stop, "stop"
                    break
                if sig < 0 and hi[u] >= stop:
                    exit_i, px, reason = u, stop, "stop"
                    break
        cb = float(cost_bp(np.array([entry]), tick, cost_ticks)[0])
        gross = sig * (px / entry - 1) * 1e4
        rows.append(dict(symbol=g["symbol"].iloc[0], day=str(day[t]), side=sig,
                         time=pd.Timestamp(dt[i0]), reason=reason,
                         gross_bp=gross, net_bp=gross - cb, cost_bp=cb,
                         risk_bp=(abs(entry - stop) / entry * 1e4) if stop else np.nan))
        last = i0 + h - 2
    return pd.DataFrame(rows)


def summarize(T: pd.DataFrame, label: str) -> dict:
    if not len(T):
        return {"口径": label, "笔数": 0}
    ps = T.groupby("symbol")["net_bp"].mean()
    per_day = T.groupby("day")["net_bp"].mean()
    return {"口径": label, "笔数": len(T),
            "毛bp/笔": round(float(T.gross_bp.mean()), 1),
            "净bp/笔": round(float(T.net_bp.mean()), 1),
            "胜率": round(float((T.gross_bp > 0).mean()), 3),
            "正合约%": round(float(100 * (ps > 0).mean()), 1),
            "t(合约间)": round(float(ps.mean() / ps.std(ddof=1) * np.sqrt(len(ps))), 2)
            if len(ps) > 2 and ps.std(ddof=1) > 0 else np.nan,
            "正日": int((per_day > 0).sum()), "天数": len(per_day)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=int, default=5)
    ap.add_argument("--lookback", type=int, default=20)
    ap.add_argument("--out", default="报告归档_20261124e_5分钟动量与RH增益")
    args = ap.parse_args()
    pd.set_option("display.width", 240)

    d = load("sina", args.period)
    _, tick_s, _ = specs()
    rh_map, frames = {}, []
    for sym, g in d.groupby("symbol"):
        tick = float(tick_s.get(g["prod"].iloc[0], np.nan))
        if not np.isfinite(tick):
            continue
        g = g.sort_values("datetime").reset_index(drop=True)
        rh = rh_signals(g, tick)
        rh_map[sym] = (g, tick, rh)
        frames.append((sym, g, tick, rh))

    print(f"{args.period}m：{len(frames)} 合约，RH 触点数合计 "
          f"{sum(len(r) for _, _, _, r in frames)}")

    rows = []
    for k, h in itertools.product((3, 6, 12), (3, 6, 12)):
        for mode, label in (("base", "纯动量"), ("confirm", "RH同向确认"),
                            ("avoid", "RH反向回避"), ("rh_stop", "RH钩子止损")):
            parts = [trades(g, k, h, tick, rh, args.lookback, mode) for _, g, tick, rh in frames]
            T = pd.concat([x for x in parts if len(x)], ignore_index=True) if any(
                len(x) for x in parts) else pd.DataFrame()
            s = summarize(T, label)
            s.update({"k": k, "h": h})
            rows.append(s)
            if (k, h, mode) == (6, 6, "confirm") and len(T):
                T.to_csv(f"{args.out}/rh确认_m{args.period}_k6_h6_明细.csv", index=False,
                         encoding="utf-8-sig")
    r = pd.DataFrame(rows)
    print("\n=== 基准 vs RH 三种加法（按 k,h 分组）===")
    cols = ["k", "h", "口径", "笔数", "毛bp/笔", "净bp/笔", "胜率", "正合约%", "t(合约间)", "正日", "天数"]
    print(r[cols].to_string(index=False))

    print("\n=== 增益（同 k,h 内：各口径 − 纯动量）===")
    base = r[r["口径"] == "纯动量"].set_index(["k", "h"])["净bp/笔"]
    g_rows = []
    for _, row in r.iterrows():
        if row["口径"] == "纯动量":
            continue
        b = base.get((row["k"], row["h"]), np.nan)
        g_rows.append({"k": row["k"], "h": row["h"], "口径": row["口径"],
                       "净bp": row["净bp/笔"], "基准": b,
                       "Δ": round(row["净bp/笔"] - b, 1) if np.isfinite(b) else np.nan,
                       "正合约%": row["正合约%"], "t": row["t(合约间)"]})
    G = pd.DataFrame(g_rows)
    print(G.to_string(index=False))
    print(f"\nΔ 中位 {G['Δ'].median():+.1f} bp，Δ>0 的组 {int((G['Δ'] > 0).sum())}/{len(G)}")
    r.to_csv(f"{args.out}/rh增益_m{args.period}.csv", index=False, encoding="utf-8-sig")
    print(f"落盘：{args.out}/rh增益_m{args.period}.csv")


if __name__ == "__main__":
    main()
