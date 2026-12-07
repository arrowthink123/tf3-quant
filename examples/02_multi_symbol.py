"""多品种共享账户：一条时间轴、一份现金、一道保证金闸门。

前置：python scripts/fetch_sample.py（抓样例日线）
运行：python examples/02_multi_symbol.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.multi import MultiEngine


def main():
    syms = ["AG0", "CU0", "RB0", "I0", "MA0"]
    me = MultiEngine(syms, "1d", equity0=1_000_000, strat="atrchan",
                     params=dict(n=20, k=3), max_margin=0.85)
    print(f"品种 {len(me.legs)} 个，时间轴 {me.T:,} 点（{me.time[0].date()} ~ {me.time[-1].date()}）")

    me.arm(max(0, me.T - 600))          # 从倒数 600 根开始交易（之前只跑行情）
    while me.step():
        pass

    st = me.stats()
    print(f"\n期末权益 {st['equity']:,.0f}（{st['ret'] * 100:+.2f}%）  "
          f"回撤 {st['mdd']:.2f}%  风险度 {st['risk_deg']:.2f}%  成交 {st['n_trade']} 笔")
    print("\n持仓（同一份账户里的所有品种）：")
    for p in me.positions():
        print(f"  {p['symbol']:5s} {p['lots']:+4.0f} 手  均价 {p['avg']:9,.1f}  现价 {p['price']:9,.1f}  "
              f"浮盈 {p['pnl']:+10,.0f}  占用 {p['margin']:9,.0f}")

    # 一次「钱不够」的演示：把保证金闸门压到 0，同样的下单会被拒
    print("\n把 max_margin 压到 0（等价于账户已经没有可用保证金）：")
    me2 = MultiEngine(syms, "1d", 1_000_000, "none", {}, max_margin=0.0)
    me2.arm(0)
    from sim.engine import Order
    me2.submit(me2.legs[syms[0]], Order(1, 10))
    for _ in range(3):
        me2.step()
    rej = [o for o in me2.order_log if o.status == "rejected"]
    print(f"  被拒 {len(rej)} 笔，原因：{rej[-1].note if rej else '—'}")
    print("\n这就是共享账户和小账户的本质区别：现金只有一份，谁先占谁用。")


if __name__ == "__main__":
    main()
