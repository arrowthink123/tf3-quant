"""每日卖方信号：从 `db/tables` 现算，不再依赖研究侧 pkl（P3 最大缺口）。

问题
----
`execution.run_daily` 默认从 `multi18_results.pkl` 取 `entry == 今天` 的信号，而那份
pkl 截止 **2026-10-30**。所以即使 db 日更到最新，也永远产不出新单（2026-11-17 实测 0 组）。

做法
----
`execution.sleeve_engine.current_signals()` 用 tf3 自己的 db：
    期权链 → 近月 IV / 25Δ 偏斜 / 期限斜率 → 250 日滚动分位 + 20 日趋势
    → 过 28 个 sleeve 的硬门控 → 选出腿（按 delta 选行权价）
再把结果写成 `run_daily --signals` 能吃的 CSV：

    product,sleeve,entry,exit,legs[,weight]
    MO,S1,2026-11-17,2026-12-18,MO2612C6100:-1|MO2612P6100:-1

下游链路不变：
    daily_signals → run_daily --signals（定手数/保证金）→ live_bridge（风控+报单）→ pythonGO

P0 规则已内建
------------
* 剩余到期 ≤7 天的期权**不生成信号**（`--min-dte 7`）
* 只生成「卖方」sleeve（S1/S2/S3/S4/S11/S12/S15/S18/S21），与组合里的 sv 腿一致

用法
----
    :: 出今天（或指定日）的卖方信号
    .venv\\Scripts\\python.exe -m execution.daily_signals --date 2026-11-17

    :: 用窄铁鹰结构（P1 备选方案）
    .venv\\Scripts\\python.exe -m execution.daily_signals --structure narrow

    :: 只算信号不入库，并打印每组的门控值（排错用）
    .venv\\Scripts\\python.exe -m execution.daily_signals --date 2026-11-17 --explain
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import config as C
from . import sleeve_engine as E
from .sleeves import SHORT_SIDS

LIVE = C.OUT / "live"
LIVE.mkdir(parents=True, exist_ok=True)


def expiry_of(prod: str, contracts: list[str]) -> str | None:
    """从 db 期权链里查这些合约的到期日（取最早的）。"""
    ch = E.load_chain(prod, "2024-01-01")
    last = ch[ch["date"] == ch["date"].max()]
    g = last[last["instrumentid"].isin(contracts)]
    if g.empty:
        return None
    return str(pd.Timestamp(g["expiry"].min()).date())


def build(date: str, structure: str = "base", wing: float = 0.15,
          min_dte: int = 7, only_short: bool = True,
          state_source: str = "db") -> pd.DataFrame:
    sig = E.current_signals(date, structure, wing, min_dte=min_dte,
                            state_source=state_source)
    if sig.empty:
        return sig
    if only_short:
        sig = sig[sig["sid"].isin(SHORT_SIDS)].copy()
    if sig.empty:
        return sig
    # 各品种数据截止日可能不同（今天有的已入库、有的还没有）：
    # 统一用「最新一个决策日」做信号日，老数据品种的自然滞后（不含未来信息）
    asof = pd.to_datetime(sig["date"]).max()
    rows = []
    for r in sig.itertuples(index=False):
        legs = []
        for part in str(r.legs).split("|"):
            c, q = part.split(":")
            legs.append((c.strip(), int(q)))
        exp = expiry_of(r.product, [c for c, _ in legs])
        rows.append(dict(product=r.product, sleeve=r.sid, entry=str(asof.date()),
                         exit=exp or "",
                         legs="|".join(f"{c}:{q}" for c, q in legs),
                         weight=1.0, F=round(float(r.F), 3),
                         iv=round(float(r.iv), 4), iv_pct=round(float(r.iv_pct), 4)
                         if pd.notna(r.iv_pct) else None,
                         dte=int(r.dte), structure=structure,
                         data_asof=str(pd.Timestamp(r.date).date())))
    out = pd.DataFrame(rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="从 db 现算卖方信号（替代过期的研究 pkl）")
    ap.add_argument("--date", default=None, help="信号日（默认今天；非交易日自动取最近交易日）")
    ap.add_argument("--structure", default="base", choices=["base", "narrow"])
    ap.add_argument("--wing", type=float, default=0.15)
    ap.add_argument("--min-dte", type=int, default=7, help="P0：剩余到期 ≤N 天不出信号")
    ap.add_argument("--all-sleeves", action="store_true", help="连买方/日内 sleeve 一起出")
    ap.add_argument("--state", default="db", choices=["db", "research"])
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    date = args.date or str(pd.Timestamp.today().date())
    df = build(date, args.structure, args.wing, args.min_dte,
               only_short=not args.all_sleeves, state_source=args.state)
    # 信号日 = 数据截止日（各品种取最新），不是用户传的日期
    date = str(df["entry"].iloc[0]) if len(df) else date
    tag = pd.Timestamp(date).strftime("%Y%m%d")
    out = args.out or (LIVE / f"signals_sv_{tag}.csv")
    if df.empty:
        print(f"[signals] {date} 没有门控通过的卖方信号（写入空文件 {out.name}）")
        pd.DataFrame(columns=["product", "sleeve", "entry", "exit", "legs", "weight"]) \
            .to_csv(out, index=False, encoding="utf-8-sig")
        return

    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[signals] {date} 卖方信号 {len(df)} 组（结构={args.structure}, "
          f"min_dte={args.min_dte}）")
    cols = ["product", "sleeve", "dte", "iv", "iv_pct", "legs"]
    print(df[cols].to_string(index=False))
    if args.explain:
        print("\n门控值（iv_pct=近月IV 250日分位，dte=近月剩余天数）：")
        print(df[["product", "sleeve", "F", "iv", "iv_pct", "dte"]].to_string(index=False))
    print(f"\n-> {out}")
    print("下一步： .venv\\Scripts\\python.exe -m execution.run_daily "
          f"--date {date} --signals {out.as_posix()}")


if __name__ == "__main__":
    main()
