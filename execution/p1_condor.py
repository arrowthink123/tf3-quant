"""P1 验证：卖方结构换成「窄铁鹰 25Δ 卖 + 15Δ 买」后，真实 Calmar 还剩多少。

背景（2026-11-17 审计）
----------------------
* 研究口径 Calmar 3.04 / 可执行口径 1.74
* 卖方腿占 50% 资金权重，但只贡献 15% 风险；S1/S2/S11/S15/S18 是**裸卖**跨式/宽跨，
  结构上没有尾部截断；2024-02 雪球崩盘没打到组合 → 尾部未被真正检验
* 结论：卖方权重再往上加之前，必须先把结构换成有界风险

本脚本做什么
------------
用 `execution.sleeve_engine`（tf3 db 口径）跑两套结构：
    base   → qiquan 原版 28 个 sleeve（裸卖为主）
    narrow → 卖方 sleeve 统一换成窄铁鹰 25Δ/15Δ，门控完全不变
门控状态用 qiquan 的 research state（与原始回测一致），资本口径用**同一套 caps**，
所以 base vs narrow 的差只来自「结构」，不来自配权或杠杆变化。

然后按组合口径合成三腿（卖方 book + 期货趋势 + 严格套利），给出：
    研究口径 / 可执行口径 × base / narrow 的 年化、回撤、Calmar、最差单日
以及两种结构的单组保证金（资本效率）。

用法
----
    .venv\\Scripts\\python.exe -m execution.p1_condor
    .venv\\Scripts\\python.exe -m execution.p1_condor --wing 0.10
"""
from __future__ import annotations

import argparse
import glob
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import sleeve_engine as E
from .sleeves import SHORT_SIDS

OUT = C.OUT
CAP = 10_000_000.0
ANN = 252
PROFILES = {"稳健版 50/35/15": (0.50, 0.35, 0.15),
            "执行保守版 30/50/20": (0.30, 0.50, 0.20)}


# ------------------------------------------------------------------ 参照数据
def load_w_caps() -> tuple[pd.DataFrame, pd.Series]:
    f = pickle.load(open(C.ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    W = f["W"].astype(float).sort_index()
    cands = list(Path(r"D:\qiquan").glob("*/04_*/data/multi18_results.pkl"))
    caps = pickle.load(open(cands[0], "rb"))["caps"].astype(float) if cands else pd.Series(dtype=float)
    return W, caps


def load_other_legs() -> pd.DataFrame:
    """期货趋势 + 严格套利（与 portfolio/data.py 同源）。"""
    cands = list(Path(r"D:\qiquan").glob("*/04_*/data/fut_results.pkl"))
    fut = pickle.load(open(cands[0], "rb"))["41 品种 top25"]["bt"]["pnl_yuan"]
    arb = pd.read_parquet(C.ROOT / "arb" / "out" / "daily_cr.parquet")["pnl"]
    return pd.concat([fut.rename("fut"), arb.rename("arb")], axis=1, sort=True).dropna()


def perf(x: pd.Series, cap: float = CAP) -> dict:
    x = x.dropna()
    eq = cap + x.cumsum()
    r = x / eq.shift(1).fillna(cap)
    ann_r = (eq.iloc[-1] / cap) ** (ANN / len(x)) - 1
    dd = float((eq / eq.cummax() - 1).min())
    sd = float(r.std())
    worst = float(x.min())
    # 尾部：最差 1% 日损、CVaR5%
    q = float(x.quantile(0.01))
    cvar = float(x[x <= q].mean()) if len(x[x <= q]) else np.nan
    return dict(days=int(len(x)), ann=float(ann_r), vol=float(sd * np.sqrt(ANN)),
                sharpe=float(r.mean() / sd * np.sqrt(ANN)) if sd > 0 else np.nan,
                dd=dd, calmar=float(ann_r / abs(dd)) if dd < 0 else np.nan,
                worst_day=worst, p01_day=q, cvar1pct=cvar,
                total=float(eq.iloc[-1] / cap - 1))


# ------------------------------------------------------------------ 卖方 book
def sell_book(daily: pd.DataFrame, W: pd.DataFrame, caps: pd.Series) -> pd.Series:
    """卖方 sleeve 合成一条腿：W 归一 × (单组日损益 / caps) × 权益。

    caps 固定用研究口径那套 → base 与 narrow 之间不掺入杠杆差异。
    """
    cols = [c for c in daily.columns if c.split("|")[-1] in SHORT_SIDS]
    cols = [c for c in cols if c in caps.index]
    R = daily[cols].div(caps[cols], axis=1).fillna(0.0)
    Wa = W.reindex(daily.index, method="ffill").fillna(0.0)
    Wsub = Wa.reindex(columns=cols).fillna(0.0)
    row = Wsub.sum(axis=1)
    Wn = Wsub.div(row.replace(0, np.nan), axis=0).fillna(0.0)
    # 没有 W 的日期（2022 之前 / 数据缺口）退回等权
    mask = row <= 0
    if mask.any():
        Wn.loc[mask] = 1.0 / max(len(cols), 1)
    return (Wn * R).sum(axis=1) * CAP


def margin_stats(trades: pd.DataFrame) -> dict:
    if trades is None or trades.empty:
        return {}
    return dict(median_group_margin=float(trades["margin"].median()),
                mean_group_margin=float(trades["margin"].mean()),
                n=int(len(trades)))


# ------------------------------------------------------------------ 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wings", default="0.10,0.15,0.20")
    ap.add_argument("--start", default="2022-01-04")
    ap.add_argument("--end", default="2026-10-30")
    ap.add_argument("--rebuild", action="store_true", help="重跑（默认复用已有 pkl）")
    args = ap.parse_args()

    W, caps = load_w_caps()
    other = load_other_legs()
    wings = [float(x) for x in args.wings.split(",") if x.strip()]

    variants: dict[str, dict] = {}
    # 基线
    f = OUT / "sleeves_base.pkl"
    if not args.rebuild and f.exists():
        variants["base"] = pickle.load(open(f, "rb"))
        print(f"[reuse] {f.name}")
    else:
        variants["base"] = E.run_universe("base", 0.15, ("research", "exec"),
                                          start=args.start, save=True,
                                          state_source="research")
    # 窄铁鹰（不同翼）
    for w in wings:
        tag = f"narrow_w{w:.2f}"
        f = OUT / f"sleeves_{tag}.pkl"
        if not args.rebuild and f.exists():
            variants[tag] = pickle.load(open(f, "rb"))
            print(f"[reuse] {f.name}")
        else:
            variants[tag] = E.run_universe("narrow", w, ("research", "exec"),
                                           start=args.start, save=True,
                                           state_source="research")

    rows = []
    for structure, res in variants.items():
        for caliber, v in res.items():
            daily = v["daily"].loc[args.start:args.end]
            sv = sell_book(daily, W, caps)
            legs = pd.concat([sv.rename("sv"), other], axis=1, sort=True).dropna()
            ms = margin_stats(v["trades"])
            q = perf(sv.loc[legs.index])
            rows.append(dict(structure=structure, caliber=caliber, leg="卖方单独",
                             profile="-", ann=q["ann"], vol=q["vol"], dd=q["dd"],
                             calmar=q["calmar"], sharpe=q["sharpe"],
                             worst_day=q["worst_day"], cvar1pct=q["cvar1pct"],
                             total=q["total"], **ms))
            for name, (a, b, c) in PROFILES.items():
                p = a * legs["sv"] + b * legs["fut"] + c * legs["arb"]
                qq = perf(p)
                rows.append(dict(structure=structure, caliber=caliber, leg="三腿组合",
                                 profile=name, ann=qq["ann"], vol=qq["vol"], dd=qq["dd"],
                                 calmar=qq["calmar"], sharpe=qq["sharpe"],
                                 worst_day=qq["worst_day"], cvar1pct=qq["cvar1pct"],
                                 total=qq["total"], **ms))

    df = pd.DataFrame(rows)
    f = OUT / "p1_condor_report.csv"
    df.to_csv(f, index=False, encoding="utf-8-sig")

    show = df.copy()
    for c in ("ann", "vol", "dd", "total"):
        show[c] = show[c].map(lambda x: f"{x * 100:.2f}%" if pd.notna(x) else "-")
    for c in ("worst_day", "cvar1pct"):      # 元 → 万元
        show[c] = show[c].map(lambda x: f"{x / 1e4:,.1f}万" if pd.notna(x) else "-")
    for c in ("sharpe", "calmar", "median_group_margin"):
        show[c] = show[c].map(lambda x: f"{x:,.3f}" if pd.notna(x) else "-")
    cols = ["structure", "caliber", "leg", "profile", "ann", "dd", "calmar",
            "sharpe", "worst_day", "cvar1pct", "median_group_margin"]
    print(show[cols].to_string(index=False))

    print()
    print("== base -> narrow (gates=research state, caps unchanged)")
    base = df[df["structure"] == "base"].set_index(["caliber", "leg", "profile"])
    for sname in [s for s in variants if s != "base"]:
        cur = df[df["structure"] == sname].set_index(["caliber", "leg", "profile"])
        print(f"-- {sname}")
        for k in cur.index:
            if k not in base.index:
                continue
            b, n = base.loc[k], cur.loc[k]
            print(f"   {k[0]:<8} {k[1]:<6} {k[2]:<16} "
                  f"Calmar {b['calmar']:.2f} → {n['calmar']:.2f}   "
                  f"年化 {b['ann'] * 100:5.2f}% → {n['ann'] * 100:5.2f}%   "
                  f"回撤 {b['dd'] * 100:6.2f}% → {n['dd'] * 100:6.2f}%   "
                  f"最差单日 {b['worst_day'] / 1e4:7.1f}万 → {n['worst_day'] / 1e4:7.1f}万")

    (OUT / "p1_condor_summary.json").write_text(json.dumps(
        dict(rows=df.to_dict("records"), profiles=PROFILES, wings=wings,
             note="门控=research state；caps 固定用研究口径，避免杠杆差异污染结构对比；"
                  "margin 未计组合保证金优惠（铁鹰实际占用更低）"),
        ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print()
    print(f"-> {f}")


if __name__ == "__main__":
    main()
