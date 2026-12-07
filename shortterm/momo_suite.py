"""用现有的 1 分钟 K 线，验证几种常见短线动量策略

数据：`db/tables/web_minute_1m.parquet`（新浪，57 合约 × 1023 根 ≈ 4 个交易日）
      `db/tables/bars1m_all.parquet`（CTP 自采，40 合约 × 3 天）—— 用 --source ctp 交叉验证

测试的策略（都是「经典款」，不是调出来的）
------------------------------------------------
| 代号 | 规则 | 参数 |
|---|---|---|
| mom      | 过去 k 根收益方向 → 顺/反 | k=1/3/5/15, 持 h=1/3/5/15 |
| brk      | 收盘突破 N 根新高/新低 | N=15/30/60, 持 h=5/15, 止损 1.5ATR |
| ema      | EMA(f) 与 EMA(s) 金叉死叉，逐根持仓 | (3,10)/(5,20)/(10,60) |
| vwap     | 价格相对当日 VWAP 偏离（死区 0.5ATR） | 逐根持仓 |
| orb      | 开盘 30 分钟区间突破（日内，收盘平） | 区间 20/30/60 根 |
| volspike | 成交量 > 3×近 20 根中位且方向明确 | 持 h=3/5 |
| push3    | 连续 3 根同向 → 顺势 | 持 h=3/5 |

口径（重要）
------------
* 信号只用**已收线**的 bar，**下一根开盘**成交（无前视）。
* 成本 = 往返 2.5 tick，按每笔价格折 bp：`2.5×tick/price×1e4`（MA≈8bp、IM≈0.9bp）。
* 每笔/每根都是**单合约**，最后按**合约等权**汇总（不是按 tick 池化——那会被高价位合约带偏）。
* 样本只有 4 个交易日 → 结论只能当「结构检查」：
  唯一有意义的筛选是 **毛收益 / 成本 > 2** 且**逐日同号**，否则一律当噪声。

用法
----
    .venv\\Scripts\\python.exe -m shortterm.momo_suite
    .venv\\Scripts\\python.exe -m shortterm.momo_suite --source ctp
"""
from __future__ import annotations

import argparse
import itertools
import re

import numpy as np
import pandas as pd

from .data import specs

ROOT_TABLES = "db/tables"
COST_TICKS = 2.5


# ---------------------------------------------------------------- 数据
def load(source: str = "sina", period: int = 1) -> pd.DataFrame:
    if source == "ctp":
        d = pd.read_parquet(f"{ROOT_TABLES}/bars1m_all.parquet")
        d = d.rename(columns={"contract": "symbol"})
        d["prod"] = d["symbol"].str.replace(r"\d.*$", "", regex=True).str.upper()
    else:
        d = pd.read_parquet(f"{ROOT_TABLES}/web_minute_{period}m.parquet")
        d["prod"] = d["symbol"].str.replace(r"\d+$", "", regex=True).str.upper()
    d["datetime"] = pd.to_datetime(d["datetime"])
    d = d.sort_values(["symbol", "datetime"]).reset_index(drop=True)
    d["day"] = d["datetime"].dt.date
    d["session"] = np.where((d["datetime"].dt.hour >= 21) | (d["datetime"].dt.hour < 3),
                            "night", "day")
    return d[["datetime", "symbol", "prod", "open", "high", "low", "close", "volume", "day", "session"]]


def atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).rolling(n, min_periods=n).mean().to_numpy()


# ---------------------------------------------------------------- 交易型策略
def _sim(g: pd.DataFrame, i0: int, side: int, hold: int, stop: float | None,
         tick: float, cost_ticks: float = COST_TICKS) -> dict | None:
    """i0 = 入场 bar（开盘成交）；止损优先；否则持满 hold 根收盘平。"""
    o = np.asarray(g["_o"], dtype=float)
    h = np.asarray(g["_h"], dtype=float)
    l = np.asarray(g["_l"], dtype=float)
    c = np.asarray(g["_c"], dtype=float)
    dt = np.asarray(g["_dt"])
    N = len(c)
    if i0 >= N:
        return None
    entry = float(o[i0])
    if entry <= 0:
        return None
    exit_px, reason = float(c[min(i0 + hold - 1, N - 1)]), "time"
    exit_i = min(i0 + hold - 1, N - 1)
    if stop is not None and np.isfinite(stop):
        for t in range(i0, min(i0 + hold, N)):
            if side > 0 and l[t] <= stop:
                exit_px, exit_i, reason = float(stop), t, "stop"
                break
            if side < 0 and h[t] >= stop:
                exit_px, exit_i, reason = float(stop), t, "stop"
                break
    cb = cost_ticks * tick / entry * 1e4
    gross = side * (exit_px / entry - 1) * 1e4
    return dict(symbol=g["symbol"].iloc[0], day=str(g["day"].iloc[i0]), side=side,
                entry_time=pd.Timestamp(dt[i0]), bars=exit_i - i0 + 1, reason=reason,
                gross_bp=gross, net_bp=gross - cb, cost_bp=cb, risk_bp=(
                    abs(entry - stop) / entry * 1e4 if stop is not None and np.isfinite(stop) else np.nan))


def strat_mom(g, k, hold, tick, mode="follow"):
    c = np.asarray(g["_c"], float)
    n = len(c)
    out = []
    last = -1
    for t in range(k, n - hold):
        if t <= last:
            continue
        sig = np.sign(c[t] / c[t - k] - 1)
        if sig == 0:
            continue
        tr = _sim(g, t + 1, int(sig) if mode == "follow" else -int(sig), hold, None, tick)
        if tr:
            out.append(tr)
            last = t + 1 + hold - 2
    return out


def strat_brk(g, N, hold, atr_mult, tick):
    h, l, c = (np.asarray(g["_h"], float), np.asarray(g["_l"], float),
               np.asarray(g["_c"], float))
    a = atr(h, l, c, 14)
    n = len(c)
    out = []
    last = -1
    for t in range(max(N, 15), n - hold):
        if t <= last:
            continue
        hh = h[t - N:t].max()
        ll = l[t - N:t].min()
        side = 0
        if c[t] > hh:
            side = 1
        elif c[t] < ll:
            side = -1
        if side == 0:
            continue
        entry = g["_o"][t + 1]
        stop = entry - side * atr_mult * a[t] if np.isfinite(a[t]) else None
        tr = _sim(g, t + 1, side, hold, stop, tick)
        if tr:
            out.append(tr)
            last = t + 1 + hold - 2
    return out


def strat_orb(g, rmin, tick):
    """开盘前 rmin 根定区间，突破后入场，区间另一端止损，当日收盘平。"""
    h, l, c, o = (np.asarray(g["_h"], float), np.asarray(g["_l"], float),
                  np.asarray(g["_c"], float), np.asarray(g["_o"], float))
    day = g["day"].to_numpy()
    n = len(c)
    out = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and day[j + 1] == day[i]:
            j += 1
        # 只用日盘（第一根 >= 09:00 且 < 11:00）
        dt = pd.Timestamp(g["_dt"][i])
        if 9 <= dt.hour < 11:
            end = min(i + rmin, j)
            if end - i >= rmin - 1 and j - end > 10:
                hi = h[i:end].max()
                lo = l[i:end].min()
                side, entry_i = 0, -1
                for t in range(end, j + 1):
                    if h[t] > hi:
                        side, entry_i = 1, t
                        break
                    if l[t] < lo:
                        side, entry_i = -1, t
                        break
                if side:
                    risk = (hi - lo)
                    stop = lo if side > 0 else hi
                    tr = _sim(g, entry_i, side, j - entry_i + 1, stop, tick)
                    if tr:
                        tr["reason"] = "session"
                        out.append(tr)
        i = j + 1
    return out


def strat_volspike(g, mult, hold, tick):
    c, v = np.asarray(g["_c"], float), np.asarray(g["_v"], float)
    n = len(c)
    out = []
    last = -1
    for t in range(21, n - hold):
        if t <= last:
            continue
        base = np.median(v[t - 20:t])
        if base <= 0 or v[t] < mult * base:
            continue
        r = c[t] / c[t - 1] - 1
        if r == 0 or abs(r) < 1e-5:
            continue
        tr = _sim(g, t + 1, int(np.sign(r)), hold, None, tick)
        if tr:
            out.append(tr)
            last = t + 1 + hold - 2
    return out


def strat_push3(g, hold, tick):
    c = np.asarray(g["_c"], float)
    n = len(c)
    out = []
    last = -1
    for t in range(3, n - hold):
        if t <= last:
            continue
        r = np.sign(np.diff(c[t - 3:t + 1]))
        if abs(r.sum()) < 3:
            continue
        tr = _sim(g, t + 1, int(np.sign(r.sum())), hold, None, tick)
        if tr:
            out.append(tr)
            last = t + 1 + hold - 2
    return out


# ---------------------------------------------------------------- 持仓型策略
def pos_ema(g, fast, slow, tick, cost_ticks=COST_TICKS):
    c = np.asarray(g["_c"], dtype=float)
    ef = pd.Series(c).ewm(span=fast, adjust=False).mean().to_numpy()
    es = pd.Series(c).ewm(span=slow, adjust=False).mean().to_numpy()
    pos = np.sign(ef - es)
    return _pos_eval(g, pos, tick, cost_ticks)


def vwap_pos(c: np.ndarray, v: np.ndarray, day: np.ndarray, band: float,
             min_hold: int = 0, min_bars: int = 20) -> np.ndarray:
    """当日 VWAP 偏离 / 扩张窗口 σ（只用过去，无前视）→ 仓位。

    * σ 用**扩张窗口**（min_bars 根起），并夹在 [0.3×当日中位, 5×] 之间，避免开盘 σ≈0 把 z 炸掉；
    * z 截断 ±5；
    * min_hold：信号变化后至少持有这么多根才允许再变（压换手）。
    """
    pos = np.zeros(len(c))
    for d in pd.unique(day):
        m = np.flatnonzero(day == d)
        if len(m) < min_bars + 10:
            continue
        cc, vv = c[m].astype(float), v[m].astype(float)
        vwap = np.cumsum(cc * vv) / np.maximum(np.cumsum(vv), 1e-9)
        r = np.zeros(len(cc))
        if len(cc) > 1:
            r[1:] = cc[1:] / cc[:-1] - 1
        sd = pd.Series(r).expanding(min_periods=min_bars).std().shift(1).to_numpy()
        med = np.nanmedian(sd)
        if not np.isfinite(med) or med <= 0:
            continue
        sd = np.clip(sd, 0.3 * med, 5.0 * med)
        z = np.clip((cc / vwap - 1) / sd, -5, 5)
        z[~np.isfinite(z)] = 0.0
        sig = np.where(z > band, 1, np.where(z < -band, -1, 0))
        if min_hold > 0:
            cur, held = 0, 10 ** 9
            for i, s0 in enumerate(sig):
                if s0 != cur and held >= min_hold:
                    cur, held = s0, 0
                held += 1
                sig[i] = cur
        sig[:min_bars] = 0
        pos[m] = sig
    return pos


def pos_vwap(g, band, tick, cost_ticks=COST_TICKS, min_hold: int = 0):
    c = np.asarray(g["_c"], dtype=float)
    v = np.asarray(g["_v"], dtype=float)
    day = g["day"].to_numpy()
    pos = vwap_pos(c, v, day, band, min_hold)
    return _pos_eval(g, pos, tick, cost_ticks)


def _pos_eval(g, pos, tick, cost_ticks=COST_TICKS):
    """逐根持仓 → 每天每合约一条记录（bp），成本按换手计。"""
    c = np.asarray(g["_c"], float)
    day = g["day"].to_numpy()
    ret = np.concatenate([[0.0], np.diff(c) / c[:-1]])
    # ★ t 根的信号只能用 t+1 根的收益（否则用了当根收盘价，是前视）
    pos_lag = np.concatenate([[0.0], pos[:-1]])
    flips = np.abs(np.diff(np.concatenate([[0.0], pos])))
    cb = cost_ticks * tick / c * 1e4
    pnl = pos_lag * ret * 1e4 - flips * cb
    rows = []
    for d in pd.unique(day):
        m = day == d
        if m.sum() < 10:      # 15m 一个日盘只有 ~24 根，阈值不能按 1m 的 30 根来
            continue
        rows.append({"symbol": g["symbol"].iloc[0], "day": str(d),
                     "gross_bp": float((pos_lag[m] * ret[m] * 1e4).sum()),
                     "net_bp": float(pnl[m].sum()),
                     "cost_bp": float((flips[m] * cb[m]).sum()),
                     "n_flip": int(flips[m].sum())})
    return rows


# ---------------------------------------------------------------- 汇总
def run(source: str = "sina", period: int = 1) -> pd.DataFrame:
    d = load(source, period)
    _, tick_s, _ = specs()
    trade_rows, pos_rows = [], []
    for sym, g in d.groupby("symbol"):
        tick = float(tick_s.get(g["prod"].iloc[0], np.nan))
        if not np.isfinite(tick):
            continue
        g = g.reset_index(drop=True)
        g.attrs = {}
        g["_o"], g["_h"], g["_l"], g["_c"], g["_v"] = (g["open"].to_numpy(float),
                                                       g["high"].to_numpy(float),
                                                       g["low"].to_numpy(float),
                                                       g["close"].to_numpy(float),
                                                       g["volume"].to_numpy(float))
        g["_dt"] = g["datetime"].to_numpy()
        for k, hold in itertools.product((1, 3, 5, 15), (1, 3, 5, 15)):
            for mode, tag in (("follow", "顺势"), ("fade", "反转")):
                for tr in strat_mom(g, k, hold, tick, mode):
                    tr.update({"strat": f"mom{k}_{hold}{tag}"})
                    trade_rows.append(tr)
        for N, hold, am in itertools.product((15, 30, 60), (5, 15), (1.5,)):
            for tr in strat_brk(g, N, hold, am, tick):
                tr.update({"strat": f"brk{N}_{hold}"})
                trade_rows.append(tr)
        for rmin in (20, 30, 60):
            for tr in strat_orb(g, rmin, tick):
                tr.update({"strat": f"orb{rmin}"})
                trade_rows.append(tr)
        for mult, hold in itertools.product((3, 5), (3, 5)):
            for tr in strat_volspike(g, mult, hold, tick):
                tr.update({"strat": f"volspk{mult}_{hold}"})
                trade_rows.append(tr)
        for hold in (3, 5):
            for tr in strat_push3(g, hold, tick):
                tr.update({"strat": f"push3_{hold}"})
                trade_rows.append(tr)
        for fast, slow in ((3, 10), (5, 20), (10, 60)):
            for r in pos_ema(g, fast, slow, tick):
                r.update({"strat": f"ema{fast}_{slow}"})
                pos_rows.append(r)
        for band in (0.5, 1.0):
            for r in pos_vwap(g, band, tick):
                r.update({"strat": f"vwap{band}"})
                pos_rows.append(r)
    T = pd.DataFrame(trade_rows)
    P = pd.DataFrame(pos_rows)
    return T, P


def summarize(T: pd.DataFrame) -> pd.DataFrame:
    if not len(T):
        return pd.DataFrame()
    rows = []
    for s, g in T.groupby("strat"):
        per_sym = g.groupby("symbol")["net_bp"].mean()
        per_day = g.groupby("day")["net_bp"].mean()
        rows.append({
            "策略": s, "笔数": len(g),
            "毛bp/笔": round(float(g.gross_bp.mean()), 1),
            "净bp/笔": round(float(g.net_bp.mean()), 1),
            "成本bp": round(float(g.cost_bp.mean()), 1),
            "毛/成本": round(float(g.gross_bp.mean() / g.cost_bp.mean()), 2) if g.cost_bp.mean() else np.nan,
            "胜率": round(float((g.gross_bp > 0).mean()), 3),
            "正合约%": round(float(100 * (per_sym > 0).mean()), 1),
            "t(合约间)": round(float(per_sym.mean() / per_sym.std(ddof=1) * np.sqrt(len(per_sym))), 2)
            if len(per_sym) > 2 and per_sym.std(ddof=1) > 0 else np.nan,
            "逐日同号": int((per_day > 0).sum()), "天数": len(per_day),
        })
    return pd.DataFrame(rows).sort_values("净bp/笔", ascending=False)


def summarize_pos(P: pd.DataFrame) -> pd.DataFrame:
    if not len(P):
        return pd.DataFrame()
    rows = []
    for s, g in P.groupby("strat"):
        per_sym = g.groupby("symbol")["net_bp"].mean()
        per_day = g.groupby("day")["net_bp"].mean()
        rows.append({
            "策略": s, "合约日数": len(g),
            "毛bp/日": round(float(g.gross_bp.mean()), 1),
            "净bp/日": round(float(g.net_bp.mean()), 1),
            "成本bp/日": round(float(g.cost_bp.mean()), 1),
            "毛/成本": round(float(g.gross_bp.mean() / g.cost_bp.mean()), 2) if g.cost_bp.mean() else np.nan,
            "正合约%": round(float(100 * (per_sym > 0).mean()), 1),
            "t(合约间)": round(float(per_sym.mean() / per_sym.std(ddof=1) * np.sqrt(len(per_sym))), 2)
            if len(per_sym) > 2 and per_sym.std(ddof=1) > 0 else np.nan,
            "逐日同号": int((per_day > 0).sum()), "天数": len(per_day),
            "日均换手": round(float(g.n_flip.mean()), 1),
        })
    return pd.DataFrame(rows).sort_values("净bp/日", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sina", "ctp"], default="sina")
    ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    T, P = run(args.source, args.period)
    print(f"数据源 {args.source} {args.period}m：交易型 {len(T)} 笔 / 持仓型 {P.symbol.nunique() if len(P) else 0} 合约")
    if len(T):
        print("\n=== 交易型策略（每笔）===")
        S = summarize(T)
        print(S.to_string(index=False))
    if len(P):
        print("\n=== 持仓型策略（每合约每日 bp）===")
        Sp = summarize_pos(P)
        print(Sp.to_string(index=False))
    if args.out:
        if len(T):
            T.to_csv(args.out.replace(".csv", "_trades.csv"), index=False, encoding="utf-8-sig")
            summarize(T).to_csv(args.out.replace(".csv", "_summary.csv"), index=False, encoding="utf-8-sig")
        if len(P):
            summarize_pos(P).to_csv(args.out.replace(".csv", "_pos_summary.csv"), index=False,
                                    encoding="utf-8-sig")


if __name__ == "__main__":
    main()
