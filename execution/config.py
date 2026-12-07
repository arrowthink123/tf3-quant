"""模拟交易/纸面撮合的统一参数。

口径与 `D:\\qiquan\\全部进度_20261031\\03_代码\\src\\mo\\backtest\\eod.py` 保持一致：
- 期权乘数/最小变动/手续费/保证金率来自 `mo.data.multi.REG`
- 滑点按 moneyness 取 1/2/4 tick
- 卖方保证金 = 权利金 + 保证金率 × 标的价（每手）
这样 paper 与回测的差异只剩「成交时点/成交价来源」，便于对账。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parents[1]
EXEC = ROOT / "execution"
DATA = EXEC / "data"
OUT = EXEC / "out"
DB = ROOT / "db" / "tables"
QQ = Path(r"D:\qiquan\全部进度_20261031")
QQ_DATA = QQ / "04_数据" / "data"

for p in (DATA, OUT):
    p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 品种参数
# prod: (交易所, 中文名, 乘数, 最小变动, 手续费/手, 保证金率, 流动性门槛, 最小DTE)
REG = {
    "MO": ("CFFEX", "中证1000", 100, 0.2, 15.0, 0.12, 3000, 8),
    "IO": ("CFFEX", "沪深300", 100, 0.2, 15.0, 0.12, 3000, 8),
    "HO": ("CFFEX", "上证50", 100, 0.2, 15.0, 0.12, 1500, 8),
    "CU": ("SHFE", "铜", 5, 10.0, 5.0, 0.12, 150, 5),
    "AL": ("SHFE", "铝", 5, 5.0, 3.0, 0.12, 120, 5),
    "ZN": ("SHFE", "锌", 5, 5.0, 3.0, 0.12, 100, 5),
    "AU": ("SHFE", "黄金", 1000, 0.02, 2.0, 0.12, 100, 5),
    "AG": ("SHFE", "白银", 15, 1.0, 2.0, 0.15, 200, 5),
    "RB": ("SHFE", "螺纹钢", 10, 0.5, 3.0, 0.12, 120, 5),
    "SC": ("SHFE", "原油", 1000, 0.05, 5.0, 0.15, 80, 5),
    "MA": ("CZCE", "甲醇", 10, 0.5, 3.0, 0.12, 300, 5),
    "TA": ("CZCE", "PTA", 5, 0.5, 3.0, 0.12, 300, 5),
    "SA": ("CZCE", "纯碱", 20, 1.0, 3.0, 0.12, 250, 5),
    "CF": ("CZCE", "棉花", 5, 1.0, 3.0, 0.12, 200, 5),
    "SR": ("CZCE", "白糖", 10, 0.5, 3.0, 0.12, 150, 5),
    "RM": ("CZCE", "菜粕", 10, 0.5, 3.0, 0.12, 120, 5),
    "PK": ("CZCE", "花生", 5, 2.0, 3.0, 0.12, 100, 5),
    "OI": ("CZCE", "菜油", 10, 0.5, 3.0, 0.12, 80, 5),
}

# 总保证金占用上限（与 portfolio/config.yaml 的 risk.arb_margin_cap 对齐）
MAX_MARGIN_USAGE = 0.65
# 单品种保证金上限（与 portfolio/config.yaml 的 option_sell.product_cap 对齐）
PRODUCT_MARGIN_CAP = 0.20

# 数据库 prod 大小写 -> REG 代码
DB2REG = {p.lower(): p for p in REG}


def prod_of(db_prod: str) -> str | None:
    return DB2REG.get(str(db_prod).lower())


# ---------------------------------------------------------------- 账户/风控
@dataclass
class Account:
    equity0: float = 10_000_000.0      # 初始权益（与 qiquan 报告一致）
    opt_margin_budget: float = 6_000_000.0   # 期权 book 保证金预算（ERC 权重口径）
    max_margin_usage: float = 0.65      # 总占用资金 / 权益 上限
    max_pos_margin_pct: float = 0.08    # 单仓位占用 / 权益 上限
    daily_loss_stop: float = 0.05       # 单日亏损熔断（默认只记录，不强制平仓）
    enforce_daily_stop: bool = False


@dataclass
class FillModel:
    """t 日收盘决策，t+delay 个交易日成交。

    price_order: 成交价来源优先级；缺失则降级。
        open  -> 集合竞价/开盘价（最贴近实盘）
        close -> 收盘价
        settle-> 结算价（VWAP 近似，兜底）
    """
    delay: int = 1
    price_order: tuple[str, ...] = ("open", "close", "settle")
    max_retry_days: int = 2             # 成交失败最多顺延 2 个交易日
    require_volume: bool = True         # 成交日成交量必须 > 0
    slip_mult: float = 1.0              # 滑点倍数（压力测试用 2.0）
    all_or_none: bool = True            # 组合腿必须全部成交，否则整单重试/拒绝


@dataclass
class Costs:
    fee_exercise: float = 2.0           # 行权/到期手续费（元/手）
    # 手续费按 REG 的 fee/手；滑点按 tick 数 × tick × 乘数


@dataclass
class ReplayConfig:
    start: str = "2022-01-04"           # W（推荐系统权重）的起点
    end: str = "2026-10-30"
    account: Account = field(default_factory=Account)
    fill: FillModel = field(default_factory=FillModel)
    costs: Costs = field(default_factory=Costs)
    use_weights: bool = True            # True: 按 final_system.W 配权；False: 每笔固定 1 手
    scale: float = 1.0                  # 全局手数倍数（资金放大/压力测试）
    seed: int = 20261116


def slip_ticks(strike: float, fwd: float) -> int:
    """与 qiquan 回测相同的 moneyness 滑点：1/2/4 tick。"""
    import numpy as np

    if not (fwd and fwd > 0 and strike and strike > 0):
        return 2
    m = abs(np.log(strike / fwd))
    return 1 if m < 0.02 else (2 if m < 0.05 else 4)
