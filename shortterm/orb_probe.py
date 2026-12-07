"""开盘区间突破（ORB）深挖：5 分钟口径，注意「交易日」划分与收盘强平

背景
----
`shortterm.momo_suite` 在 5m 上跑出唯一正收益：`orb30`（开盘 30 根 = 150 分钟区间突破）
净 **+16.3 bp/笔**、胜率 61%、65% 合约为正、t=2.37。但那个实现有两个隐患，本脚本修正后重验：

1. **交易日的划分**：21:00-23:00 的夜盘属于**下一个交易日**，不能和当天日盘混在一个组里；
2. **持仓过夜**：原实现持到当日 23:00（含夜盘），本脚本改成**日盘收盘（14:55）强平**，
   并同时给出「持到夜盘结束」的对照。

规则
----
* 区间：交易日日盘前 R 根（5m → R=6 是 30 分钟，R=30 是 150 分钟）的最高/最低。
* 入场：日盘内、14:50 之前，价格突破区间上/下沿 → 下一根开盘做多/做空。
* 止损：区间另一端。
* 出场：日盘收盘强平（或止损先到）。
* 成本：往返 2.5 tick 折 bp。

用法
----
    .venv\\Scripts\\python.exe -m shortterm.orb_probe --period 5
    .venv\\Scripts\\python.exe -m shortterm.orb_probe --period 5 --hold-night
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from .data import specs

ROOT_TABLES = "db/tables"


def load(period: int) -> pd.DataFrame:
    d = pd.read_parquet(f"{ROOT_TABLES}/web_minute_{period}m.parquet")
    d["dt"] = pd.to_datetime(d["datetime"])
    d["prod"] = d["symbol"].str.replace(r"\d+$", "", regex=True).str.upper()
    d["is_day"] = (d["dt"].dt.hour >= 8) & (d["dt"].dt.hour < 16)
    d = d.sort_values(["symbol", "dt"]).reset_index(drop=True)
    # 交易日：夜盘（18 点后）归到**下一个有日盘的交易日**（周五夜盘 → 下周一）
    out = []
    for sym, g in d.groupby("symbol", sort=False):
        g = g.copy()
        day_ts = g.loc[g["is_day"], "dt"].to_numpy()
        if len(day_ts) == 0:
            continue
        idx = np.searchsorted(day_ts, g["dt"].to_numpy(), side="left")
        idx = np.clip(idx, 0, len(day_ts) - 1)
        g["tday"] = pd.to_datetime(day_ts[idx]).date
        out.append(g)
    return pd.concat(out, ignore_index=True)


def atr(h, l, c, n=14):
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).rolling(n, min_periods=n).mean().to_numpy()


def run_contract(g: pd.DataFrame, rmin: int, tick: float, hold_night: bool,
                 stop_mode: str = "range", cost_ticks: float = 2.5,
                 entry_scope: str = "day") -> pd.DataFrame:
    o = g["open"].to_numpy(float)
    h = g["high"].to_numpy(float)
    l = g["low"].to_numpy(float)
    c = g["close"].to_numpy(float)
    dt = g["dt"].to_numpy()
    tday = g["tday"].to_numpy()
    is_day = g["is_day"].to_numpy()
    a = atr(h, l, c, 14)
    rows = []
    for d in pd.unique(tday):
        m = np.flatnonzero(tday == d)
        day_idx = [i for i in m if is_day[i]]
        if len(day_idx) < rmin + 6:
            continue
        # 区间 = 日盘前 rmin 根
        rng_idx = day_idx[:rmin]
        hi, lo = h[rng_idx].max(), l[rng_idx].min()
        # 入场窗口：区间之后、14:50 之前
        if entry_scope == "all":
            scan_idx, last_entry = [i for i in m if i > rng_idx[-1]], m[-1]
        else:
            scan_idx = day_idx
            last_entry = day_idx[-1] if hold_night else max(
                [i for i in day_idx if pd.Timestamp(dt[i]).hour < 14 or
                 (pd.Timestamp(dt[i]).hour == 14 and pd.Timestamp(dt[i]).minute < 50)] or [day_idx[-1]])
        entry_i, side = -1, 0
        for i in scan_idx[rmin:]:
            if i > last_entry:
                break
            if h[i] > hi:
                side, entry_i = 1, i
                break
            if l[i] < lo:
                side, entry_i = -1, i
                break
        if entry_i < 0 or entry_i + 1 >= len(c):
            continue
        i0 = entry_i + 1
        entry = float(o[i0])
        stop = lo if side > 0 else hi
        if stop_mode == "atr" and np.isfinite(a[entry_i]):
            stop = entry - side * 1.0 * a[entry_i]
        if (side > 0 and stop >= entry) or (side < 0 and stop <= entry):
            continue
        # 出场：日盘最后一根收盘 / 自然日最后一根（含当晚夜盘，跨夜 carry 口径）
        if hold_night:
            e = i0
            day0 = np.datetime64(pd.Timestamp(dt[i0]).date())
            while e + 1 < len(c) and np.datetime64(pd.Timestamp(dt[e + 1]).date()) == day0:
                e += 1
            exit_i = e
        else:
            exit_i = day_idx[-1]
        exit_px, reason = float(c[exit_i]), "close"
        for t in range(i0, exit_i + 1):
            if side > 0 and l[t] <= stop:
                exit_px, reason, exit_i = float(stop), "stop", t
                break
            if side < 0 and h[t] >= stop:
                exit_px, reason, exit_i = float(stop), "stop", t
                break
        cb = cost_ticks * tick / entry * 1e4
        gross = side * (exit_px / entry - 1) * 1e4
        rows.append(dict(symbol=g["symbol"].iloc[0], tday=str(d), side=side,
                         entry_time=pd.Timestamp(dt[i0]), exit_time=pd.Timestamp(dt[exit_i]),
                         entry=entry, stop=stop, exit=exit_px, reason=reason,
                         bars=exit_i - i0 + 1, gross_bp=gross, cost_bp=cb, net_bp=gross - cb,
                         risk_bp=abs(entry - stop) / entry * 1e4,
                         rng_bp=(hi - lo) / entry * 1e4))
    return pd.DataFrame(rows)


def evaluate(T: pd.DataFrame, label: str) -> dict:
    if not len(T):
        return {}
    per_sym = T.groupby("symbol")["net_bp"].mean()
    per_day = T.groupby("tday")["net_bp"].mean()
    return {
        "口径": label, "笔数": len(T), "合约数": T.symbol.nunique(),
        "毛bp/笔": round(float(T.gross_bp.mean()), 1),
        "成本bp": round(float(T.cost_bp.mean()), 1),
        "净bp/笔": round(float(T.net_bp.mean()), 1),
        "净bp中位": round(float(T.net_bp.median()), 1),
        "胜率": round(float((T.gross_bp > 0).mean()), 3),
        "正合约%": round(float(100 * (per_sym > 0).mean()), 1),
        "t(合约间)": round(float(per_sym.mean() / per_sym.std(ddof=1) * np.sqrt(len(per_sym))), 2)
        if len(per_sym) > 2 and per_sym.std(ddof=1) > 0 else np.nan,
        "正日": int((per_day > 0).sum()), "天数": len(per_day),
        "止损%": round(float((T.reason == "stop").mean()), 3),
        "区间宽度bp": round(float(T.rng_bp.median()), 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=int, default=5)
    ap.add_argument("--hold-night", action="store_true")
    ap.add_argument("--entry-scope", choices=["day", "all"], default="day")
    ap.add_argument("--out", default="报告归档_20261124e_5分钟动量与RH增益")
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    d = load(args.period)
    _, tick_s, _ = specs()
    rows = []
    for rmin in (3, 6, 12, 18, 24, 30, 36):
        frames = []
        for sym, g in d.groupby("symbol"):
            tick = float(tick_s.get(g["prod"].iloc[0], np.nan))
            if not np.isfinite(tick):
                continue
            tr = run_contract(g, rmin, tick, args.hold_night, entry_scope=args.entry_scope)
            if len(tr):
                frames.append(tr)
        if not frames:
            continue
        T = pd.concat(frames, ignore_index=True)
        rows.append(evaluate(T, f"R={rmin}根({rmin*args.period}分钟)"))
        if rmin == 30:
            T.to_csv(f"{args.out}/orb{args.period}m_R30_明细.csv", index=False, encoding="utf-8-sig")
    r = pd.DataFrame(rows)
    print(f"=== ORB 区间长度（{args.period}m，{'持到夜盘收' if args.hold_night else '日盘收盘强平'}）===")
    print(r.to_string(index=False))

    # 最好一组做分布
    if len(r):
        best = r.sort_values("净bp/笔", ascending=False).iloc[0]
        rmin = int(best["口径"].split("=")[1].split("根")[0])
        frames = []
        for sym, g in d.groupby("symbol"):
            tick = float(tick_s.get(g["prod"].iloc[0], np.nan))
            if not np.isfinite(tick):
                continue
            tr = run_contract(g, rmin, tick, args.hold_night, entry_scope=args.entry_scope)
            if len(tr):
                frames.append(tr)
        T = pd.concat(frames, ignore_index=True)
        days = sorted(T.tday.unique())
        cut = days[int(len(days) * 0.6)]
        print(f"\n=== 最好：{best['口径']}  切点 {cut} ===")
        for seg, m in (("IS", T.tday <= cut), ("OOS", T.tday > cut)):
            x = T[m]
            ps = x.groupby("symbol")["net_bp"].mean()
            print(f"  {seg}: n={len(x):4d} 毛={x.gross_bp.mean():+6.1f} 净={x.net_bp.mean():+6.1f} "
                  f"胜率={(x.gross_bp>0).mean():.3f} 正合约%={100*(ps>0).mean():5.1f} "
                  f"t={ps.mean()/ps.std(ddof=1)*np.sqrt(len(ps)):+.2f}")
        print("\n分方向：")
        for sd, nm in ((1, "上破做多"), (-1, "下破做空")):
            x = T[T.side == sd]
            print(f"  {nm}: n={len(x):4d} 净={x.net_bp.mean():+6.1f} 胜率={(x.gross_bp>0).mean():.3f}")
        print("\n逐日净 bp：")
        print(T.groupby("tday")["net_bp"].agg(["mean", "size"]).round(1).to_string())
        per_sym = T.groupby(["symbol"])["net_bp"].agg(["mean", "size"]).sort_values("mean", ascending=False)
        print("\n最好/最差 6 个合约：")
        print(pd.concat([per_sym.head(6), per_sym.tail(6)]).round(1).to_string())
        T.to_csv(f"{args.out}/orb{args.period}m_best_明细.csv", index=False, encoding="utf-8-sig")
    r.to_csv(f"{args.out}/orb{args.period}m_扫描.csv", index=False, encoding="utf-8-sig")
    print(f"\n落盘：{args.out}/orb{args.period}m_*.csv")


if __name__ == "__main__":
    main()
