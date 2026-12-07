"""无数据也能跑的冒烟测试：验证撮合、共享账户、风控闸门、绩效口径、刹车状态机。

这些测试不读任何行情文件 —— 全部用合成 bar，所以 CI 30 秒内跑完。
跑：pytest -q      （在仓库根目录）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio.rpt import drawdown, perf
from sim.engine import Engine


# ------------------------------------------------------------------ 合成数据
def synth_bars(n=400, seed=7, start="2024-01-01", base=100.0):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.01, n)
    close = base * np.exp(np.cumsum(ret))
    open_ = close * (1 + rng.normal(0, 0.001, n))
    high = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.003, n)))
    dt = pd.bdate_range(start, periods=n)
    return pd.DataFrame(dict(dt=dt, o=open_, h=high, l=low, c=close,
                             v=np.full(n, 10000.0)))


# ------------------------------------------------------------------ 单标的引擎
def test_engine_buy_and_mark_to_market():
    bars = synth_bars()
    eng = Engine("RB0", "1d", bars=bars, equity0=1_000_000, strat="none")
    eng.arm(20)
    eng.submit(__import__("sim.engine", fromlist=["Order"]).Order(1, 2, note="t"))
    eng.step()                     # 下一根开盘成交
    assert eng.pos == 2
    assert len(eng.trades) == 1
    filled = eng.trades[0].price
    # 1 tick 滑点 + 手续费：现金减少，权益 = 现金 + 浮动盈亏
    assert eng.cash <= 1_000_000 - 2 * eng.fee + 1e-9
    px = float(bars["c"].iloc[eng.i])
    assert eng.equity() == pytest.approx(eng.cash + 2 * eng.mult * (px - filled))
    assert abs(eng.equity() - 1_000_000) < 1_000_000 * 0.05


def test_engine_close_realises_pnl():
    bars = synth_bars()
    eng = Engine("RB0", "1d", bars=bars, equity0=1_000_000, strat="none")
    eng.arm(10)
    from sim.engine import Order
    eng.submit(Order(1, 1))
    eng.step()
    eng.submit(Order(-1, 1, offset="close"))
    eng.step()
    assert eng.pos == 0
    assert eng.trades[-1].pnl != 0 or eng.trades[-1].fee != 0


def test_engine_rejects_closing_without_position():
    bars = synth_bars()
    eng = Engine("RB0", "1d", bars=bars, equity0=1_000_000, strat="none")
    eng.arm(10)
    from sim.engine import Order
    eng.submit(Order(1, 1, offset="close"))
    assert eng.order_log[-1].status == "rejected"


# ------------------------------------------------------------------ 组合账户
def test_multi_engine_shares_one_account():
    from sim.multi import MultiEngine
    syms = ["RB0", "CU0", "I0"]
    frames = {s: synth_bars(seed=i) for i, s in enumerate(syms)}
    me = MultiEngine(syms, "1d", 3_000_000, "none", {}, frames=frames)
    assert me.T > 100 and len(me.legs) == 3
    me.arm(0)
    for lg in me.legs.values():                      # 每个品种 1 手
        me.submit(lg, __import__("sim.engine", fromlist=["Order"]).Order(1, 1))
    for _ in range(5):
        me.step()
    st = me.stats()
    assert st["n_legs"] == 3
    assert st["margin"] > 0
    # 权益 = 本金 + 浮动盈亏（含手续费），不允许凭空多钱
    assert abs(st["equity"] - (me.equity0 + st["realized"] + st["unrealized"])) < 1.0
    assert st["avail"] == pytest.approx(st["equity"] - st["margin"], rel=1e-9)


def test_multi_engine_margin_gate_rejects():
    from sim.multi import MultiEngine
    from sim.engine import Order
    frames = {"RB0": synth_bars()}
    me = MultiEngine(["RB0"], "1d", 100_000, "none", {}, max_margin=0.0, frames=frames)  # 闸门=0 → 全拒
    me.arm(0)
    lg = me.legs["RB0"]
    me.submit(lg, Order(1, 100))
    for _ in range(3):
        me.step()
    assert lg.lots == 0
    assert any("保证金不足" in (o.note or "") for o in me.order_log)


def test_multi_engine_timeline_uses_union():
    from sim.multi import MultiEngine
    frames = {"RB0": synth_bars(seed=1), "CU0": synth_bars(seed=2, n=600)}
    me = MultiEngine(["RB0", "CU0"], "1d", 1_000_000, "none", {}, frames=frames)
    n_max = max(len(v.c) for v in me.legs.values())
    assert me.T >= n_max


# ------------------------------------------------------------------ 绩效口径
def test_perf_and_drawdown():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.0004, 0.008, 300))
    p = perf(r)
    assert p["cagr"] > -100
    assert p["mdd"] <= 0
    dd = drawdown(r)
    assert dd.min() < 0 and dd.max() == pytest.approx(0.0)


def test_perf_flat_series_is_zero():
    p = perf(pd.Series(np.zeros(300)))
    assert p["cagr"] == pytest.approx(0.0, abs=1e-9)
    assert p["mdd"] == pytest.approx(0.0)


# ------------------------------------------------------------------ 波动刹车
def test_brake_state_machine_hysteresis():
    from portfolio.vol_brake import brake_mult
    # 1 = 平稳，2 = 高波动；阈值 1.5、收 30%、跌回 1.2 以下才复位
    vr = pd.Series([1.0, 1.6, 1.4, 1.3, 1.1, 1.6, 1.9])
    m = brake_mult(vr, thr=1.5, cut=0.3, exit_ratio=0.8)
    # 决策在 t，作用在 t+1 → 第 2 天起生效；1.4/1.3 仍 > 1.2 保持刹车，1.1 才复位
    assert list(m.round(2)) == [1.0, 1.0, 0.7, 0.7, 0.7, 1.0, 0.7]


def test_brake_never_triggers_on_flat_ratio():
    from portfolio.vol_brake import brake_mult
    vr = pd.Series(np.ones(50))
    assert (brake_mult(vr, 1.5, 0.3) == 1.0).all()
