"""引擎怎么算账：撮合、滑点、保证金、权益、平仓盈亏。

不需要任何数据文件 —— 用合成 bar。运行：python examples/01_engine_basics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from sim.engine import Engine, Order


def synth(n=120, seed=1):
    rng = np.random.default_rng(seed)
    close = 3000 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    open_ = close * (1 + rng.normal(0, 0.001, n))
    hi = np.maximum(open_, close) * 1.002
    lo = np.minimum(open_, close) * 0.998
    return pd.DataFrame(dict(dt=pd.bdate_range("2025-01-01", periods=n), o=open_, h=hi,
                             l=lo, c=close, v=5000.0))


def main():
    bars = synth()
    eng = Engine("RB0", "1d", bars=bars, equity0=1_000_000, strat="none")
    print(f"合约 RB0：乘数 {eng.mult}，1 跳 {eng.tick}，手续费 {eng.fee}/手，保证金率 {eng.margin_rate:.0%}")
    eng.arm(20)
    print(f"起点：第 {eng.i} 根，权益 {eng.equity():,.0f}")

    eng.submit(Order(1, 2, note="市价买开 2 手"))
    eng.step()
    t = eng.trades[-1]
    print(f"\n成交 #1：{t.dt}  买 {t.lots} 手 @ {t.price:,.1f}（下一根开盘 + 1 跳滑点）")
    print(f"  现金 {eng.cash:,.0f}（已扣手续费 {t.fee:.1f}）  保证金 {eng.margin_used():,.0f}  "
          f"浮动 {eng.equity() - eng.eq0 + t.fee:+,.0f}")

    for _ in range(5):
        eng.step()
    print(f"\n5 根之后：现价 {eng.price():,.1f}  浮动盈亏 "
          f"{(eng.price() - eng.entry_price) * eng.pos * eng.mult:+,.0f}")

    eng.submit(Order(-1, 2, note="卖平"))
    eng.step()
    print(f"平仓：实现盈亏 {eng.trades[-1].pnl:+,.0f}（含手续费）  权益 {eng.equity():,.0f}")
    st = eng.stats()
    print(f"\n统计：{st['n_trade']} 笔成交，{st['n_close']} 笔平仓，胜率 {st['win_rate']:.0f}%，"
          f"回撤 {st['mdd']:.2f}%")
    print("\n口径：市价单在**下一根开盘**成交（不是当根收盘），买卖各加 1 跳滑点；"
          "权益 = 现金 + 浮动盈亏；平仓盈亏里已扣手续费。")


if __name__ == "__main__":
    main()
