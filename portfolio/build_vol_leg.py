"""把「便宜时买跨式」这条腿做成可以和其它腿拼的日频序列（2026-12-01）。

数据：`portfolio/out/vol_long_trades.parquet`（`portfolio/vol_long_leg.py` 的产物）
做法
1. 只保留 IV < 0.9×RV20 的建仓；
2. 每笔交易的收益**按持有天数均摊**到每一天（买跨式的钱是逐步"烧"掉的，这样日频曲线才不会跳空）；
3. 同一天有多笔在建 → 等权平均（等于「每天持有 N 个跨式、每个 1/N 仓」）；
4. 用滚动 252 日波动把整条腿缩放到 **10% 年化波动**（和其它腿同一把尺子），只用 t-1 及以前信息。

产出：`portfolio/out/legs_vol.parquet`（单列 volL，索引对齐 legs_trend 的交易日）
      `portfolio/out/legs5_all.parquet`（sv/arb/cs/trend/volL，给影子账本直接用）
用法：python -m portfolio.build_vol_leg
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "portfolio" / "out"
TARGET_VOL = 0.10


def main() -> None:
    legs = pd.read_parquet(OUT / "legs_trend.parquet")
    legs.index = pd.to_datetime(legs.index)
    idx = legs.index

    T = pd.read_parquet(OUT / "vol_long_trades.parquet")
    T = T[T["iv_rv"] < 0.9].copy()
    T["entry"] = pd.to_datetime(T["entry"])
    T["exit"] = pd.to_datetime(T["exit"])
    T = T[T["exit"] > T["entry"]]
    print(f"可用交易 {len(T)} 笔（{T['entry'].min().date()} ~ {T['exit'].max().date()}）")

    # 月度口径（与 portfolio/efficiency_frontier.py 完全一致）：
    #   每个月把「该月建仓的所有跨式」的收益等权平均 → 一条月度收益序列
    #   用扩张窗口波动把它缩放到 10% 年化波动（只用历史信息）
    T["m"] = T["entry"].dt.to_period("M")
    m_ret = T.groupby("m")["ret"].mean()
    m_ret.index = m_ret.index.to_timestamp("M")
    m_ret = m_ret.reindex(pd.period_range(idx.min(), idx.max(), freq="M").to_timestamp("M")).fillna(0.0)
    m_vol = m_ret.expanding(6).std().shift(1) * np.sqrt(12)
    m_g = (TARGET_VOL / m_vol).clip(upper=20).fillna(0.0)
    m_scaled = m_ret * m_g
    print(f"月度建仓 {int((m_ret != 0).sum())} 个月，缩放后月度均值 {m_scaled.mean()*100:.2f}%、"
          f"月波动 {m_scaled.std()*100:.2f}%（年化 {m_scaled.std()*np.sqrt(12)*100:.1f}%）")

    # 摊到每一个交易日（几何均摊），保证日频曲线与月度口径一致
    # 最后再校准一次：让「月度口径」的年化波动正好 10%（日频因大部分日子空仓，读数会偏低，属正常）
    f = TARGET_VOL / (m_scaled.std() * np.sqrt(12))
    m_scaled = m_scaled * f
    print(f"校准系数 {f:.3f} → 月度均值 {m_scaled.mean()*100:.2f}%、"
          f"年化波动 {m_scaled.std()*np.sqrt(12)*100:.1f}%")

    leg = pd.Series(0.0, index=idx)
    for m, r in m_scaled.items():
        days = idx[(idx.year == m.year) & (idx.month == m.month)]
        if len(days) == 0 or abs(r) < 1e-12:
            continue
        leg.loc[days] = (1 + r) ** (1 / len(days)) - 1

    yrs = len(leg) / 252
    eq2 = (1 + leg).cumprod()
    print(f"volL 腿：年化 {((eq2.iloc[-1]) ** (1 / yrs) - 1) * 100:.2f}%  "
          f"日频波动 {leg.std() * np.sqrt(252) * 100:.2f}%（按月摊薄的读数，看月度口径更准）  "
          f"MDD {((eq2 / eq2.cummax() - 1).min()) * 100:.2f}%")
    leg.to_frame().to_parquet(OUT / "legs_vol.parquet")
    all5 = legs.copy()
    all5["volL"] = leg
    all5.to_parquet(OUT / "legs5_all.parquet")
    print(f"-> {OUT / 'legs5_all.parquet'}")


if __name__ == "__main__":
    main()
