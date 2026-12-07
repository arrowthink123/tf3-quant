"""把「全 27 品种等风险海龟」这条趋势腿固化下来，拼成四腿表给影子账本用。

产出 `portfolio/out/legs_trend.parquet`：sv / arb / cs / trend 日收益（严格对齐 legs4 交易日）

用法：python -m portfolio.build_trend_leg
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.trend_top10 import build_leg, load, marks_of

OUT = Path(__file__).resolve().parents[1] / "portfolio" / "out"


def main():
    pnl, px, legs = load()
    idx = legs.index
    marks = [d for d in marks_of(pnl.index) if d >= pd.Timestamp("2022-01-01")]  # 用全历史日历，提前备足，保证覆盖 legs4 首日
    leg, _ = build_leg(px, pnl, marks, 99, "all")        # 99 = 全品种
    trend = leg.reindex(idx)
    if trend.isna().any():
        raise SystemExit(f"趋势腿缺 {int(trend.isna().sum())} 天数据，拒绝填 0")
    df = pd.DataFrame({"sv": legs["sv"], "arb": legs["arb"], "cs": legs["cs"],
                       "trend": trend})
    p = OUT / "legs_trend.parquet"
    df.to_parquet(p)
    r = df["trend"]
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    print(f"趋势腿：年化 {((eq.iloc[-1] ** (1 / yrs)) - 1) * 100:.2f}%  "
          f"波动 {r.std() * np.sqrt(252) * 100:.2f}%  "
          f"MDD {((eq / eq.cummax() - 1).min()) * 100:.2f}%  n={len(r)}")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
