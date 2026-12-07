# -*- coding: utf-8 -*-
"""短线策略实验室：用实盘 tick 合成的 1 分钟 K 线，检验 4 类短周期信号有没有超额。

四类信号（都在 1 分钟粒度）
    1) 盘口不平衡 OBI = (买一量 − 卖一量) / (买一量 + 卖一量)  → 预测下一分钟收益
    2) 分钟动量/反转：1 分钟收益的一阶自相关（按行情段切分，避免隔夜跳空污染）
    3) 短区间突破：过去 15 分钟的最高/最低被突破 → 未来 5 分钟收益
    4) 量能异常：成交量 z-score → 预测未来 5 分钟振幅（用于仓位/止损，不用于方向）

判读标准
    IC（Spearman）绝对值 > 0.03 且 |t| > 2 才算有信号；再扣掉成本（价差+手续费）看还剩多少。

用法
    .venv\\Scripts\\python.exe -m execution.shortterm_lab
    .venv\\Scripts\\python.exe -m execution.shortterm_lab --bar-sec 60 --min-ticks 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
TICK = ROOT / "db" / "raw" / "tick"
OUT = ROOT / "execution" / "out" / "shortterm"
FEE = 0.0046 / 100            # 来回手续费（万分之 0.23 / 边）


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 10:
        return np.nan
    ra = pd.Series(a).rank().values
    rb = pd.Series(b).rank().values
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def load_bars(inst: str, bar_sec: int) -> pd.DataFrame:
    f = TICK / "20261120" / f"{inst}.parquet"
    if not f.exists():
        return pd.DataFrame()
    t = pd.read_parquet(f)
    t["t"] = pd.to_datetime(t["LocalTime"])
    for c in ("LastPrice", "BidPrice1", "AskPrice1", "BidVolume1", "AskVolume1", "Volume", "OpenInterest"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t = t[(t["LastPrice"] > 0) & (t["AskPrice1"] < 1e30) | (t["BidPrice1"] > 0)]
    t = t[t["LastPrice"] > 0].sort_values("t")
    if t.empty:
        return pd.DataFrame()
    t["spread"] = (t["AskPrice1"] - t["BidPrice1"]).where(t["AskPrice1"] < 1e30, np.nan)
    t["obi"] = (t["BidVolume1"] - t["AskVolume1"]) / (t["BidVolume1"] + t["AskVolume1"]).replace(0, np.nan)
    g = t.set_index("t").resample(f"{bar_sec}s")
    bars = pd.DataFrame({
        "open": g["LastPrice"].first(), "high": g["LastPrice"].max(),
        "low": g["LastPrice"].min(), "close": g["LastPrice"].last(),
        "n_tick": g["LastPrice"].size(),
        "obi": g["obi"].mean(), "spread": g["spread"].median(),
        "oi": g["OpenInterest"].last(),
    }).dropna(subset=["close"])
    bars["ret"] = bars["close"].pct_change()
    # 行情段（相邻 bar 间隔 > 5 分钟算断点）
    gap = bars.index.to_series().diff().dt.total_seconds()
    bars["seg"] = (gap > 300).cumsum().values
    bars = bars[bars["seg"] == bars["seg"].max()] if bars["seg"].max() > 0 else bars
    return bars


def analyse(inst: str, bars: pd.DataFrame, bar_sec: int) -> dict:
    if len(bars) < 60:
        return {"inst": inst, "n": len(bars), "skip": "样本不足"}
    px = bars["close"].values
    ret = bars["ret"].values
    obi = bars["obi"].values
    spread_px = float(np.nanmedian(bars["spread"].values))
    cost = spread_px / float(np.nanmedian(px)) + FEE

    # 1) 盘口不平衡 → 下一分钟收益
    mask = ~np.isnan(obi) & ~np.isnan(ret)
    fwd = np.full(len(ret), np.nan)
    fwd[:-1] = ret[1:]
    m2 = mask & ~np.isnan(fwd)
    ic_obi = spearman(obi[m2], fwd[m2])
    # 分五组看单调性
    q = pd.qcut(pd.Series(obi[m2]), 5, labels=False, duplicates="drop") if m2.sum() > 20 else None
    grp = {}
    if q is not None:
        for k in sorted(pd.Series(q).dropna().unique()):
            sel = fwd[m2][np.asarray(q) == k]
            sel = sel[~np.isnan(sel)]
            if len(sel):
                grp[int(k)] = float(sel.mean() * 100)
    t_obi = np.nan
    if q is not None and len(grp) >= 4:
        hi = fwd[m2][np.asarray(q) == max(grp)]
        lo = fwd[m2][np.asarray(q) == min(grp)]
        hi, lo = hi[~np.isnan(hi)], lo[~np.isnan(lo)]
        if len(hi) > 5 and len(lo) > 5:
            d = np.r_[hi, -lo]
            t_obi = float(d.mean() / d.std(ddof=1) * np.sqrt(len(d)))

    # 2) 1 分钟动量/反转（一阶自相关 + 跟随策略）
    r = pd.Series(ret).dropna()
    ac1 = float(r.autocorr(1)) if len(r) > 30 else np.nan
    mom = (np.sign(np.asarray(r[:-1])) * np.asarray(r[1:]))
    mom = mom[~np.isnan(mom)]
    t_mom = float(mom.mean() / mom.std(ddof=1) * np.sqrt(len(mom))) if len(mom) > 20 and mom.std() else np.nan

    # 3) 15 分钟区间突破 → 未来 5 分钟
    w, h = 15, 5
    sig, fwd5 = [], []
    hi15 = bars["high"].rolling(w).max().values
    lo15 = bars["low"].rolling(w).min().values
    for i in range(w, len(bars) - h):
        c = px[i]
        if c > hi15[i - 1]:
            s = 1
        elif c < lo15[i - 1]:
            s = -1
        else:
            continue
        sig.append(s)
        fwd5.append(px[i + h] / c - 1)
    sig, fwd5 = np.array(sig, float), np.array(fwd5, float)
    t_brk = np.nan
    if len(sig) >= 10:
        net = sig * fwd5 - cost
        t_brk = float(net.mean() / net.std(ddof=1) * np.sqrt(len(net))) if net.std() else np.nan

    # 4) 量能 → 振幅（波动可预测性）
    vol = bars["n_tick"].values.astype(float)
    amp = np.full(len(px), np.nan)
    for i in range(len(px) - 5):
        amp[i] = (np.max(px[i + 1:i + 6]) - np.min(px[i + 1:i + 6])) / px[i]
    mv = ~np.isnan(amp)
    ic_vol = spearman(vol[mv], amp[mv]) if mv.sum() > 20 else np.nan

    return {"inst": inst, "n": len(bars), "px": float(np.nanmedian(px)),
            "spread_px": round(spread_px, 3), "cost_pct": round(cost * 100, 4),
            "ic_obi": None if np.isnan(ic_obi) else round(ic_obi, 3),
            "obi_quintiles_pct": {k: round(v, 4) for k, v in grp.items()},
            "t_obi": None if np.isnan(t_obi) else round(t_obi, 2),
            "ac1": None if np.isnan(ac1) else round(ac1, 3),
            "mom_pct": round(float(mom.mean() * 100), 5) if len(mom) else None,
            "t_mom": None if np.isnan(t_mom) else round(t_mom, 2),
            "break_n": int(len(sig)),
            "t_break_net": None if np.isnan(t_brk) else round(t_brk, 2),
            "ic_vol": None if np.isnan(ic_vol) else round(ic_vol, 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="shortterm_lab")
    ap.add_argument("--bar-sec", type=int, default=60)
    ap.add_argument("--min-ticks", type=int, default=100)
    a = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted((TICK / "20261120").glob("*.parquet")):
        inst = f.stem
        if inst.startswith("bars") or inst.startswith("_"):
            continue
        raw = pd.read_parquet(f)
        if "LastPrice" not in raw or len(raw) < a.min_ticks:
            continue
        bars = load_bars(inst, a.bar_sec)
        if bars.empty:
            continue
        rows.append(analyse(inst, bars, a.bar_sec))
    df = pd.DataFrame(rows).sort_values("n", ascending=False)
    res = {"ts": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "bar_sec": a.bar_sec,
           "items": rows}

    print(f"短线信号实验室 · {a.bar_sec}s K 线 · {len(df)} 个合约 · 数据 2026-11-20 13:05~15:00\n")
    print(f"{'合约':9s}{'bar':>5s}{'成本%':>8s}{'OBI IC':>9s}{'OBI t':>8s}"
          f"{'OBI Q5-Q1':>11s}{'AC(1)':>7s}{'动量%/次':>10s}{'动量 t':>8s}{'突破 t':>8s}{'量能 IC':>8s}")
    for _, r in df.iterrows():
        q = r.get("obi_quintiles_pct") or {}
        qq = ""
        if isinstance(q, dict) and len(q) >= 2:
            ks = sorted(q)
            qq = f"{q[ks[-1]]:+.4f}/{q[ks[0]]:+.4f}"
        print(f"{r['inst']:9s}{r['n']:>5d}{r.get('cost_pct', 0):>8.4f}"
              f"{(r.get('ic_obi') if r.get('ic_obi') is not None else 0):>9.3f}"
              f"{(r.get('t_obi') if r.get('t_obi') is not None else 0):>8.2f}"
              f"{qq:>11s}"
              f"{(r.get('ac1') if r.get('ac1') is not None else 0):>7.3f}"
              f"{(r.get('mom_pct') or 0):>10.5f}"
              f"{(r.get('t_mom') if r.get('t_mom') is not None else 0):>8.2f}"
              f"{(r.get('t_break_net') if r.get('t_break_net') is not None else 0):>8.2f}"
              f"{(r.get('ic_vol') if r.get('ic_vol') is not None else 0):>8.3f}")

    # 汇总：按合约数等权看方向一致性
    def _cnt(key, thresh):
        v = [x[key] for x in rows if isinstance(x.get(key), (int, float))]
        return len(v), sum(1 for x in v if abs(x) >= thresh)
    print("\n汇总")
    for key, thresh, label in [("ic_obi", 0.03, "OBI 的 IC ≥0.03"), ("t_obi", 2.0, "OBI 分组的 |t|≥2"),
                               ("t_mom", 2.0, "1 分钟动量的 |t|≥2"), ("t_break_net", 2.0, "15 分钟突破（净）|t|≥2"),
                               ("ic_vol", 0.15, "量能→振幅 IC ≥0.15")]:
        n, k = _cnt(key, thresh)
        print(f"  {label}: {k}/{n} 个合约达到")

    p = OUT / f"20261120_{a.bar_sec}s.json"
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n已写 {p}")
    print("注：单日 2 小时样本，只能当「有没有苗头」；要下结论需要 2~4 周同类数据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
