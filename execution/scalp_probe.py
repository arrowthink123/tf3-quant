# -*- coding: utf-8 -*-
"""刮头皮可行性探针：把今天采到的 tick 合成秒级 K 线 → TimesFM 预测下一根 → 和成本对比。

为什么要这么算
    刮头皮能不能做，只看一个不等式：**每次交易的预期收益 > 成本**（价差 + 手续费 + 滑点）。
    仿真盘口实测：IF 买卖价差 1.0 点（0.026%）、IC 1.8 点（0.030%）、IH 1.0 点（0.037%），
    而单笔 tick 的中位波动只有 0.005%~0.013% —— 先记着这两个数，后面看预测能不能跨过去。

用法
    :: 10 秒 K 线，ctx=64，IF/IC/IH 各跑一遍
    .venv\\Scripts\\python.exe -m execution.scalp_probe --bar-sec 10 --ctx 64

    :: 只统计盘口成本、不跑模型
    .venv\\Scripts\\python.exe -m execution.scalp_probe --no-model

产出
    execution/out/scalp/<date>_<bar>s.json   每个合约的逐笔预测与统计
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
TICK = ROOT / "db" / "raw" / "tick"
OUT = ROOT / "execution" / "out" / "scalp"
FEE_PCT = 0.0023 * 2 / 100        # 股指期货手续费：万分之 0.23 / 边，来回
DEFAULT = ["IF2612", "IC2612", "IH2612"]


def load_bars(inst: str, bar_sec: int) -> pd.DataFrame:
    fs = sorted(TICK.glob(f"*/{inst}.parquet"))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df["t"] = pd.to_datetime(df["LocalTime"])
    df = df.sort_values("t")
    for c in ("LastPrice", "BidPrice1", "AskPrice1", "Volume", "OpenInterest"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["LastPrice"] > 0) & (df["AskPrice1"] < 1e30) & (df["BidPrice1"] > 0)]
    if df.empty:
        return df
    df["spread"] = df["AskPrice1"] - df["BidPrice1"]
    g = df.set_index("t").resample(f"{bar_sec}s")
    bars = pd.DataFrame({
        "open": g["LastPrice"].first(), "high": g["LastPrice"].max(),
        "low": g["LastPrice"].min(), "close": g["LastPrice"].last(),
        "n_tick": g["LastPrice"].size(), "spread": g["spread"].median(),
    })
    bars = bars.dropna(subset=["close"])
    bars["close"] = bars["close"].astype(float)
    # 断点过滤：跨日/午休的空档不能当成「连续两根」，否则动量基线会被隔夜跳空污染
    gap = bars.index.to_series().diff().dt.total_seconds()
    keep, seg = [], 0
    for i, g in enumerate(gap.values):
        if i == 0:
            keep.append(i); continue
        if g is not None and g > max(300, bar_sec * 3):
            seg += 1
        keep.append(i)
    bars = bars.iloc[keep]
    # 只在同一段连续行情里算收益（seg 用来分组）
    seg_id, cur = [], 0
    for i, g in enumerate(gap.values):
        if i and g is not None and g > max(300, bar_sec * 3):
            cur += 1
        seg_id.append(cur)
    bars["seg"] = seg_id
    bars["ret"] = bars.groupby("seg")["close"].pct_change()
    return bars


def run_model(inst: str, bars: pd.DataFrame, ctx: int, bar_sec: int) -> dict:
    import tf3lib
    closes = bars["close"].values.astype(np.float32)
    n = len(closes)
    if n <= ctx + 5:
        return {"ok": False, "error": f"{inst} 只有 {n} 根 {bar_sec}s K 线，ctx={ctx} 不够"}
    model = tf3lib.get_model()
    ctxs = [closes[i - ctx:i] for i in range(ctx, n)]
    preds, los, his = tf3lib.predict(model, ctxs, horizon=1)  # 预测下一根
    rows = []
    for k, i in enumerate(range(ctx, n)):
        p = float(np.asarray(preds[k]).ravel()[0])
        last = float(closes[i - 1])
        if i >= n:
            continue
        nxt = float(closes[i])
        sig = 1 if p > last else (-1 if p < last else 0)
        ret = nxt / last - 1
        rows.append({"t": str(bars.index[i]), "last": last, "pred": p,
                     "next": nxt, "sig": sig, "ret": ret,
                     "gross": sig * ret, "spread_pct": float(bars["spread"].iloc[i] or 0) / last})
    df = pd.DataFrame(rows)
    if df.empty:
        return {"ok": False, "error": "没有可评估的样本"}

    cost = float(df["spread_pct"].median()) + FEE_PCT
    net = df["gross"] - np.where(df["sig"] != 0, cost, 0.0)
    # 基线：动量（上一根方向）、反转（反着上一根）
    # 动量基线：只用同一段连续行情内的一阶差分
    seg = bars["seg"].values
    rr = bars["ret"].values
    mom_list = []
    for i in range(ctx, n):
        if seg[i] == seg[i - 1] and i - 1 >= 1 and not np.isnan(rr[i]) and not np.isnan(rr[i - 1]):
            mom_list.append(np.sign(rr[i - 1]) * rr[i])
    mom = np.array(mom_list, dtype=float)
    t_mom = mom.mean() / mom.std() * np.sqrt(len(mom)) if len(mom) > 2 and mom.std() else 0
    t_net = net.mean() / net.std() * np.sqrt(len(net)) if net.std() else 0
    hit = float((np.sign(df["gross"]) > 0).mean())
    hi = float((df["gross"] > 0).mean())   # 含 0 的胜率
    return {
        "ok": True, "inst": inst, "bars": len(bars), "samples": len(df),
        "bar_sec": bar_sec, "ctx": ctx,
        "median_abs_bar_ret_pct": float(df["ret"].abs().median() * 100),
        "mean_abs_bar_ret_pct": float(df["ret"].abs().mean() * 100),
        "spread_pct": float(df["spread_pct"].median() * 100),
        "cost_pct": cost * 100,
        "hit_rate": hit, "win_rate_gt0": hi,
        "gross_mean_pct": float(df["gross"].mean() * 100),
        "net_mean_pct": float(net.mean() * 100),
        "net_t": float(t_net),
        "net_sum_pct": float(net.sum() * 100),
        "momentum_mean_pct": float(np.mean(mom) * 100) if len(mom) else None,
        "momentum_t": float(t_mom),
        "rows": rows[-6:],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="scalp_probe")
    ap.add_argument("--inst", default=",".join(DEFAULT))
    ap.add_argument("--bar-sec", type=int, default=10)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--no-model", action="store_true")
    a = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    out = {"ts": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
           "bar_sec": a.bar_sec, "ctx": a.ctx, "fee_pct": FEE_PCT * 100, "items": []}

    print(f"刮头皮探针 · {a.bar_sec}s K 线 · ctx={a.ctx} · 手续费来回 {FEE_PCT*100:.4f}%\n")
    for inst in [x.strip() for x in a.inst.split(",") if x.strip()]:
        bars = load_bars(inst, a.bar_sec)
        if bars.empty:
            print(f"{inst}: 没有 tick")
            continue
        sp = float(bars["spread"].median())
        inst_info = {"inst": inst, "bars": len(bars), "ticks": int(bars["n_tick"].sum()),
                     "span_min": round((bars.index[-1] - bars.index[0]).total_seconds() / 60, 1),
                     "median_spread": sp,
                     "median_abs_bar_ret_pct": float((bars["close"].pct_change().abs().median() or 0) * 100)}
        print(f"{inst}: {len(bars)} 根 {a.bar_sec}s（{inst_info['span_min']} 分钟，"
              f"{inst_info['ticks']} tick）价差中位 {sp:.2f} 点，"
              f"单根中位波动 {inst_info['median_abs_bar_ret_pct']:.4f}%")
        if a.no_model:
            out["items"].append(inst_info)
            continue
        r = run_model(inst, bars, a.ctx, a.bar_sec)
        if not r.get("ok"):
            print(f"   ✗ {r.get('error')}")
            out["items"].append({**inst_info, "error": r.get("error")})
            continue
        print(f"   样本 {r['samples']} 次 · 命中率 {r['hit_rate']*100:.1f}% · "
              f"毛收益/次 {r['gross_mean_pct']:+.4f}% · 成本 {r['cost_pct']:.4f}% · "
              f"净收益/次 {r['net_mean_pct']:+.4f}% (t={r['net_t']:+.2f})")
        print(f"   基线动量：{r['momentum_mean_pct']:+.4f}%/次 (t={r['momentum_t']:+.2f})")
        out["items"].append({**inst_info, **r})

    p = OUT / f"{date.today():%Y%m%d}_{a.bar_sec}s.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n已写 {p}")
    print("\n判读：净收益/次 要显著 > 0（t>2）才谈得上刮头皮；\n"
          "      成本 = 价差 + 手续费，现在的仿真盘口价差就已经吃掉 0.026%~0.037%。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
