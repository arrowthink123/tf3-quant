"""CFFEX 股指期权 / 期货套利参数。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "db" / "tables"
ARB = ROOT / "arb"
DATA = ARB / "data"
OUT = ARB / "out"
for p in (DATA, OUT):
    p.mkdir(parents=True, exist_ok=True)

# 品种映射：期权 -> 同到期月的期货（结算价同源）
UNDER = {"IO": "IF", "HO": "IH", "MO": "IM"}
FUT_MULT = {"IF": 300, "IH": 300, "IM": 200}
OPT_MULT = {"IO": 100, "HO": 100, "MO": 100}


@dataclass
class ArbConfig:
    start: str = "2022-01-04"
    end: str = "2026-10-30"
    r: float = 0.02                     # 无风险/融资利率（DF=exp(-rT)）
    min_strikes: int = 6
    min_volume: int = 100               # 单腿日成交量下限
    min_oi: int = 200                   # 单腿持仓量下限
    fee_opt: float = 15.0               # 元/手/边
    fee_exercise: float = 2.0           # 到期行权/交割费 元/手
    slip_opt: float = 0.2               # 期权滑点（指数点）
    slip_fut: float = 0.2               # 期货滑点（指数点）
    fee_fut_bp: float = 0.23 / 10000    # 期货手续费（按名义）
    buffer: float = 100.0               # 额外冲击/误差缓冲（元/包）
    min_net: float = 500.0              # 单包净收益下限（元）
    min_ann: float = 0.02               # 年化净收益下限（占名义）
    max_margin_usage: float = 0.60      # 组合保证金/权益上限
    margin_rate_fut: float = 0.12
    margin_rate_opt: float = 0.12
    margin_min_opt: float = 0.07
    capital: float = 10_000_000.0
    scale: float = 1.0                  # 每个信号的手数倍数


@dataclass
class BoxConfig:
    min_width: float = 50.0             # 盒式最小宽度（点）
    max_width: float = 400.0
    min_edge: float = 80.0              # 元/包（扣成本后）
    min_ann: float = 0.01
    fee_opt: float = 15.0
    slip_opt: float = 0.2
    buffer: float = 50.0
