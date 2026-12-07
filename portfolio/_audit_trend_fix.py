"""审计：趋势腿「上市前 0 填充」权重 bug 的修复效果（2026-12-05）。

对照三组口径（同一套 marks / 同一套等风险配权）：
  旧口径  min_live=0  live_sd=False  → 上市前 0 参与估波动（bug）
  半修    min_live=60 live_sd=False  → 只过滤上市不足的，波动仍含 0
  新口径  min_live=60 live_sd=True   → 只过滤 + 波动只用上市后（已落地到 build_leg 默认值）

产出 portfolio/out/trend_fix_audit.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.trend_top10 import build_leg, load, marks_of, perf

OUT = Path(__file__).resolve().parents[1] / "portfolio" / "out"


def yearly(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.year).prod() - 1


def main() -> None:
    pnl, px, _ = load()
    marks = [d for d in marks_of(pnl.index) if d >= pd.Timestamp("2005-06-01")]
    cfgs = {"旧口径(bug)": dict(min_live=0, live_sd=False),
            "半修(过滤但波动含0)": dict(min_live=60, live_sd=False),
            "新口径(fix)": dict(min_live=60, live_sd=True)}
    legs = {k: build_leg(px, pnl, marks, 99, "all", **v)[0] for k, v in cfgs.items()}
    Y = pd.DataFrame({k: yearly(v) for k, v in legs.items()}) * 100
    Y.index.name = "year"
    P = pd.DataFrame({k: perf(v) for k, v in legs.items()}).T
    print("\n=== 全期（2005-07 ~ 2026-11）===")
    print(P.round(2).to_string())
    print("\n=== 逐年收益 %（只有这几年有差异）===")
    diff = (Y["旧口径(bug)"] - Y["新口径(fix)"]).abs() > 0.5
    print(Y[diff].round(2).to_string())
    print(f"\n差异年份：{list(Y[diff].index)}")
    for y in Y[diff].index:
        print(f"  {y}: 旧 {Y.loc[y, '旧口径(bug)']:+.2f}% → 新 {Y.loc[y, '新口径(fix)']:+.2f}%"
              f"（修正 {Y.loc[y, '新口径(fix)'] - Y.loc[y, '旧口径(bug)']:+.2f}pp）")
    Y.to_csv(OUT / "trend_fix_audit.csv", encoding="utf-8-sig")
    P.to_csv(OUT / "trend_fix_audit_perf.csv", encoding="utf-8-sig")
    print(f"\n-> {OUT / 'trend_fix_audit.csv'}")


if __name__ == "__main__":
    main()
