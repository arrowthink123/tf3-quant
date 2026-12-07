"""EOD 事件驱动回测：以交易所结算价 MTM，成本显式建模，每个策略同时只持一笔。

设计原则
--------
1. 成交与估值都用**真实结算价**（不是理论价），避免"曲线拟合出来的收益"。
2. 入场只允许用 t 日收盘信息，t 日结算价成交，持有到到期（现金交割）。
3. 每个策略同一时间只持有一笔仓位 → 样本不重叠，统计量不被稀释。
4. 成本 = 手续费 15 元/手/边 + 滑点（按 moneyness 取 1/2/4 tick）+ 行权费 2 元。
"""
from __future__ import annotations

import glob
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

MULT = 100.0        # 默认（股指期权）；商品期权按品种改写
TICK = 0.2
FEE = 15.0
MARGIN_RATE = 0.12
# 多品种回测时由 run() 根据品种覆盖
RUN = dict(mult=100.0, tick=0.2, fee=15.0, margin=0.12, min_vol=3000, min_dte=8)
FEE_EXERCISE = 2.0
ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------- 数据
def load_chain(product: str = "MO") -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / "data" / "eod" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    c = df[df["product"] == product].copy()
    keep = ["date", "instrumentid", "ym", "expiry", "T", "strike", "cp",
            "settlementprice", "closeprice", "volume", "openinterest", "delta"]
    c = c[keep].rename(columns={"settlementprice": "settle", "closeprice": "close",
                                "volume": "vol", "openinterest": "oi"})
    c["settle"] = c["settle"].fillna(0.0)
    c["close"] = c["close"].fillna(0.0)
    c["dte"] = (c["expiry"] - c["date"]).dt.days
    return c


def slip_ticks(strike: float, fwd: float) -> int:
    m = abs(np.log(strike / fwd))
    return 1 if m < 0.02 else (2 if m < 0.05 else 4)


# ---------------------------------------------------------------- 选腿工具
def front_ym(c: pd.DataFrame, min_dte: int | None = None,
             min_vol: float | None = None) -> str | None:
    min_dte = RUN["min_dte"] if min_dte is None else min_dte
    min_vol = RUN["min_vol"] if min_vol is None else min_vol
    g = c[c["dte"] >= min_dte].groupby("ym").agg(dte=("dte", "min"), vol=("vol", "sum"),
                                                 expiry=("expiry", "first"))
    g = g[g["vol"] >= min_vol].sort_values("dte")
    return g.index[0] if len(g) else None


def next_ym(c: pd.DataFrame, ym: str) -> str | None:
    s = c[c["dte"] >= 8].groupby("ym")["dte"].min().sort_values()
    s = s[s.index != ym]
    return s.index[0] if len(s) else None


def atm_strike(c: pd.DataFrame, ym: str, fwd: float) -> float | None:
    g = c[(c["ym"] == ym) & (c["settle"] > 0)]
    both = g.groupby("strike")["cp"].nunique()
    ks = both[both == 2].index
    if not len(ks):
        ks = g["strike"].unique()
    return float(min(ks, key=lambda k: abs(k - fwd))) if len(ks) else None


def by_delta(c: pd.DataFrame, ym: str, cp: str, target: float) -> float | None:
    g = c[(c["ym"] == ym) & (c["cp"] == cp) & (c["settle"] > 0) & (c["vol"] > 0)
          & c["delta"].notna()]
    if g.empty:
        return None
    i = (g["delta"].abs() - target).abs().idxmin()
    return float(g.loc[i, "strike"])


def leg_id(c: pd.DataFrame, ym: str, cp: str, strike: float) -> str | None:
    g = c[(c["ym"] == ym) & (c["cp"] == cp) & (c["strike"] == strike)]
    if g.empty or float(g["settle"].iloc[0]) <= 0:
        return None
    return str(g["instrumentid"].iloc[0])


# ---------------------------------------------------------------- 策略定义
@dataclass
class Sleeve:
    name: str
    gate: Callable[[pd.Series], bool]
    build: Callable[[pd.DataFrame, pd.Series], list[tuple[str, int]] | None]
    note: str = ""
    gate_spec: dict = field(default_factory=dict)
    intraday: bool = False          # True = 开盘进、收盘出（当日了结）
    size: Callable | None = None    # 软门控：返回 0~1 的仓位系数


def _needs(st: pd.Series, **kw) -> bool:
    for k, (op, thr) in kw.items():
        v = st.get(k)
        if v is None or not np.isfinite(v):
            return False
        if op == "ge" and not v >= thr:
            return False
        if op == "le" and not v <= thr:
            return False
    return True


def build_straddle(sign: int):
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        k = atm_strike(c, ym, st["F"])
        if k is None:
            return None
        legs = [(leg_id(c, ym, "C", k), sign), (leg_id(c, ym, "P", k), sign)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_strangle(sign: int, d_c: float, d_p: float):
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        kc = by_delta(c, ym, "C", d_c)
        kp = by_delta(c, ym, "P", d_p)
        if kc is None or kp is None:
            return None
        legs = [(leg_id(c, ym, "C", kc), sign), (leg_id(c, ym, "P", kp), sign)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_straddle_far(sign: int, which: int = 1):
    """次月/第三个到期月的 ATM 跨式。"""
    def f(c, st):
        chain_dte = (c[c["dte"] >= 8].groupby("ym")["dte"].min().sort_values())
        if len(chain_dte) <= which:
            return None
        ym = chain_dte.index[which]
        k = atm_strike(c, ym, st["F"])
        if k is None:
            return None
        legs = [(leg_id(c, ym, "C", k), sign), (leg_id(c, ym, "P", k), sign)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_synthetic(sign: int = 1):
    """合成期货：买 call 卖 put（ATM）。"""
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        k = atm_strike(c, ym, st["F"])
        if k is None:
            return None
        legs = [(leg_id(c, ym, "C", k), sign), (leg_id(c, ym, "P", k), -sign)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_fly(d_short: float = 0.50, d_long: float = 0.15):
    """铁蝶：卖 ATM 跨式 + 买两翼（比铁鹰更集中、theta 更高、翼更贵）。"""
    return build_iron_fly(d_short, d_long)


def build_iron_fly(d_short: float = 0.25, d_long: float = 0.10):
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        kc, kp = by_delta(c, ym, "C", d_short), by_delta(c, ym, "P", d_short)
        kcl, kpl = by_delta(c, ym, "C", d_long), by_delta(c, ym, "P", d_long)
        if None in (kc, kp, kcl, kpl):
            return None
        legs = [(leg_id(c, ym, "C", kc), -1), (leg_id(c, ym, "P", kp), -1),
                (leg_id(c, ym, "C", kcl), +1), (leg_id(c, ym, "P", kpl), +1)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_short_put(d: float = 0.5):
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        k = by_delta(c, ym, "P", d)
        if k is None:
            return None
        l = leg_id(c, ym, "P", k)
        return [(l, -1)] if l else None
    return f


def build_vertical(cp: str = "C", d_long: float = 0.5, d_short: float = 0.2):
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        kl, ks = by_delta(c, ym, cp, d_long), by_delta(c, ym, cp, d_short)
        if kl is None or ks is None or kl == ks:
            return None
        legs = [(leg_id(c, ym, cp, kl), +1), (leg_id(c, ym, cp, ks), -1)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_calendar(sign_near: int, sign_far: int):
    """sign_near=-1, sign_far=+1 → 卖近月买次月（赚时间衰减差）。"""
    def f(c, st):
        ym1 = front_ym(c)
        if ym1 is None:
            return None
        ym2 = next_ym(c, ym1)
        if ym2 is None:
            return None
        k1 = atm_strike(c, ym1, st["F"])
        k2 = atm_strike(c, ym2, st["F"])
        if k1 is None or k2 is None:
            return None
        legs = [(leg_id(c, ym1, "C", k1), sign_near), (leg_id(c, ym2, "C", k2), sign_far)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_ratio(w_long: int = 1, w_short: int = -2, d_long: float = 0.5, d_short: float = 0.2):
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        kl, ks = by_delta(c, ym, "C", d_long), by_delta(c, ym, "C", d_short)
        if kl is None or ks is None or kl == ks:
            return None
        legs = [(leg_id(c, ym, "C", kl), w_long), (leg_id(c, ym, "C", ks), w_short)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_backspread(cp: str = "C", d_long: float = 0.25, d_short: float = 0.5):
    """反向比率：买 2 张虚值 + 卖 1 张平值（凸性多头，尾部越大越赚）。"""
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        kl, ks = by_delta(c, ym, cp, d_long), by_delta(c, ym, cp, d_short)
        if kl is None or ks is None or kl == ks:
            return None
        legs = [(leg_id(c, ym, cp, kl), +2), (leg_id(c, ym, cp, ks), -1)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_broken_wing(d_sell: float = 0.30, d_wing_call: float = 0.08,
                      d_wing_put: float = 0.15):
    """位移铁鹰：卖宽跨 + 不对称双翼（左翼更宽，换取更高权利金）。"""
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        kc, kp = by_delta(c, ym, "C", d_sell), by_delta(c, ym, "P", d_sell)
        kcl, kpl = by_delta(c, ym, "C", d_wing_call), by_delta(c, ym, "P", d_wing_put)
        if None in (kc, kp, kcl, kpl):
            return None
        legs = [(leg_id(c, ym, "C", kc), -1), (leg_id(c, ym, "P", kp), -1),
                (leg_id(c, ym, "C", kcl), +1), (leg_id(c, ym, "P", kpl), +1)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_diagonal(cp: str = "C", d_far: float = 0.25, d_near: float = 0.5):
    """对角价差：买次月虚值 + 卖近月平值（吃近月衰减，留远月 vega）。"""
    def f(c, st):
        ym1 = front_ym(c)
        if ym1 is None:
            return None
        ym2 = next_ym(c, ym1)
        if ym2 is None:
            return None
        k1 = by_delta(c, ym1, cp, d_near)
        k2 = by_delta(c, ym2, cp, d_far)
        if k1 is None or k2 is None:
            return None
        legs = [(leg_id(c, ym1, cp, k1), -1), (leg_id(c, ym2, cp, k2), +1)]
        return None if any(l is None for l, _ in legs) else legs
    return f


def build_collar(d_put: float = 0.25, d_call: float = 0.25):
    """零成本领口：买虚值 put + 卖虚值 call（保护下行、封顶上行）。"""
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        kp, kc = by_delta(c, ym, "P", d_put), by_delta(c, ym, "C", d_call)
        if kp is None or kc is None:
            return None
        legs = [(leg_id(c, ym, "P", kp), +1), (leg_id(c, ym, "C", kc), -1)]
        return None if any(l is None for l, _ in legs) else legs

    return f


def build_long_call(d: float = 0.05):
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        k = by_delta(c, ym, "C", d)
        if k is None:
            return None
        l = leg_id(c, ym, "C", k)
        return [(l, +1)] if l else None
    return f


def build_long_put(d: float = 0.1):
    def f(c, st):
        ym = front_ym(c)
        if ym is None:
            return None
        k = by_delta(c, ym, "P", d)
        if k is None:
            return None
        l = leg_id(c, ym, "P", k)
        return [(l, +1)] if l else None
    return f


SLEEVES: list[Sleeve] = [
    Sleeve("S1 卖平值跨式（高IV+IV>RV）",
           lambda s: _needs(s, iv_pct=("ge", 0.80), rv_iv=("le", 1.00)),
           build_straddle(-1), "经典波动率溢价收割",
           dict(iv_pct=">=0.80", rv_iv="<=1.00")),
    Sleeve("S2 卖25Δ宽跨（高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.60)),
           build_strangle(-1, 0.25, 0.25), "更宽的盈利区间",
           dict(iv_pct=">=0.60")),
    Sleeve("S3 铁鹰 25Δ/10Δ（高IV+期限正挂）",
           lambda s: _needs(s, iv_pct=("ge", 0.60), term_slope=("ge", 0.0)),
           build_iron_fly(), "有限风险收租",
           dict(iv_pct=">=0.60", term_slope=">=0.000")),
    Sleeve("S4 卖平值put（偏斜极端）",
           lambda s: _needs(s, skew_pct=("ge", 0.80), iv_pct=("ge", 0.55)),
           build_short_put(0.5), "吃左尾溢价",
           dict(skew_pct=">=0.80", iv_pct=">=0.55")),
    Sleeve("S5 买平值跨式（低IV）",
           lambda s: _needs(s, iv_pct=("le", 0.20), rv_iv=("ge", 0.95)),
           build_straddle(+1), "低波买波动",
           dict(iv_pct="<=0.20", rv_iv=">=0.95")),
    Sleeve("S6 买call垂直 50/20Δ（强趋势）",
           lambda s: _needs(s, trend=("ge", 1.0), iv_pct=("le", 0.85)),
           build_vertical("C", 0.5, 0.2), "趋势跟踪限损",
           dict(trend=">=1.00", iv_pct="<=0.85")),
    Sleeve("S7 卖近月买次月日历（期限倒挂）",
           lambda s: _needs(s, term_slope=("le", -0.02)),
           build_calendar(-1, +1), "倒挂时收近月 theta",
           dict(term_slope="<=-0.020")),
    Sleeve("S8 买近月卖次月（期限正挂）",
           lambda s: _needs(s, term_slope=("ge", 0.005)),
           build_calendar(+1, -1), "正挂时买近月 gamma",
           dict(term_slope=">=0.005")),
    Sleeve("S9 1x2 call 比率（低IV+凸性）",
           lambda s: _needs(s, iv_pct=("le", 0.40)),
           build_ratio(1, -2, 0.5, 0.2), "凸性交易",
           dict(iv_pct="<=0.40")),
    Sleeve("S10 买10Δ put 尾部保护（低IV）",
           lambda s: _needs(s, iv_pct=("le", 0.55)),
           build_long_put(0.10), "尾部对冲成本池",
           dict(iv_pct="<=0.55")),
    Sleeve("S11 卖15Δ宽跨（极高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.70)),
           build_strangle(-1, 0.15, 0.15), "更宽安全垫、更少 theta",
           dict(iv_pct=">=0.70")),
    Sleeve("S12 铁蝶 50Δ/10Δ（极高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.75), rv_iv=("le", 1.00)),
           build_fly(0.50, 0.10), "theta 最高、盈利区最窄",
           dict(iv_pct=">=0.75", rv_iv="<=1.00")),
    Sleeve("S13 买call垂直 30/10Δ（强趋势）",
           lambda s: _needs(s, trend=("ge", 1.5), iv_pct=("le", 0.90)),
           build_vertical("C", 0.3, 0.1), "更便宜的趋势表达",
           dict(trend=">=1.50", iv_pct="<=0.90")),
    Sleeve("S14 bull put 垂直 30/10Δ（偏斜极端）",
           lambda s: _needs(s, skew_pct=("ge", 0.70), trend=("ge", -1.5)),
           build_vertical("P", 0.1, 0.3), "有限风险的卖 put",
           dict(skew_pct=">=0.70", trend=">=-1.50")),
    Sleeve("S15 卖次月平值跨式（高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.75)),
           build_straddle_far(-1, 1), "用久期换更慢的 gamma",
           dict(iv_pct=">=0.75")),
    Sleeve("S16 合成多头 call-put（趋势）",
           lambda s: _needs(s, trend=("ge", 1.0)),
           build_synthetic(+1), "最便宜的 delta 表达",
           dict(trend=">=1.00")),
    Sleeve("S17 买5Δ call 彩票（低IV）",
           lambda s: _needs(s, iv_pct=("le", 0.30)),
           build_long_call(0.05), "低IV时的右尾彩票",
           dict(iv_pct="<=0.30")),
    Sleeve("S19 反向比率 call 2x1（低IV）",
           lambda s: _needs(s, iv_pct=("le", 0.40)),
           build_backspread("C", 0.25, 0.50), "右尾凸性，越涨越赚",
           dict(iv_pct="<=0.40")),
    Sleeve("S20 反向比率 put 2x1（偏斜便宜）",
           lambda s: _needs(s, skew_pct=("le", 0.40)),
           build_backspread("P", 0.25, 0.50), "左尾凸性",
           dict(skew_pct="<=0.40")),
    Sleeve("S21 位移铁鹰（高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.65), term_slope=("ge", -0.02)),
           build_broken_wing(0.30, 0.08, 0.15), "不对称双翼，权利金更高",
           dict(iv_pct=">=0.65", term_slope=">=-0.02")),
    Sleeve("S22 对角价差（期限倒挂）",
           lambda s: _needs(s, term_slope=("le", -0.015)),
           build_diagonal("C", 0.25, 0.50), "卖近月衰减 + 留远月 vega",
           dict(term_slope="<=-0.015")),
    Sleeve("S23 零成本领口（偏斜高）",
           lambda s: _needs(s, skew_pct=("ge", 0.60)),
           build_collar(0.25, 0.25), "买下行保护、卖上行空间",
           dict(skew_pct=">=0.60")),
    Sleeve("S24 bear call 垂直 20/50Δ（右尾便宜）",
           lambda s: _needs(s, skew_pct=("le", 0.45), iv_pct=("ge", 0.45)),
           build_vertical("C", 0.20, 0.50), "有限风险的卖 call",
           dict(skew_pct="<=0.45", iv_pct=">=0.45")),
    Sleeve("I1 日内卖平值跨式（开盘高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.70)),
           build_straddle(-1), "开盘进、收盘出",
           dict(iv_pct=">=0.70"), intraday=True),
    Sleeve("I2 日内买平值跨式（开盘低IV）",
           lambda s: _needs(s, iv_pct=("le", 0.30)),
           build_straddle(+1), "开盘进、收盘出",
           dict(iv_pct="<=0.30"), intraday=True),
    Sleeve("I3 日内顺趋势买 call（趋势z≥1）",
           lambda s: _needs(s, trend=("ge", 1.0)),
           build_long_call(0.35), "开盘进、收盘出",
           dict(trend=">=1.00"), intraday=True),
    Sleeve("I4 日内卖25Δ宽跨（中高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.45)),
           build_strangle(-1, 0.25, 0.25), "开盘进、收盘出",
           dict(iv_pct=">=0.45"), intraday=True),
    Sleeve("S18 卖25Δ宽跨（高IV+IV>RV+短期限）",
           lambda s: _needs(s, iv_pct=("ge", 0.65), rv_iv=("le", 0.95), dte=("le", 25)),
           build_strangle(-1, 0.25, 0.25), "短期限 theta 加速段",
           dict(iv_pct=">=0.65", rv_iv="<=0.95", dte="<=25")),
]


# ---------------------------------------------------------------- 回测
@dataclass
class Trade:
    sleeve: str
    entry: pd.Timestamp
    exit: pd.Timestamp
    legs: list[tuple[str, int]]
    entry_px: dict[str, float]
    exit_px: dict[str, float]
    pnl: float
    cost: float
    fwd_entry: float
    fwd_exit: float
    margin: float


@dataclass
class Result:
    trades: list[Trade] = field(default_factory=list)
    daily: pd.DataFrame | None = None


def run(sleeves: list[Sleeve], chain: pd.DataFrame, state: pd.DataFrame,
        min_dte: int | None = None, verbose: bool = True, cfg: dict | None = None) -> Result:
    if cfg:
        RUN.update(cfg)
    min_dte = RUN["min_dte"] if min_dte is None else min_dte
    MULT, TICK, FEE, MR = RUN["mult"], RUN["tick"], RUN["fee"], RUN["margin"]
    px = chain.pivot_table(index="date", columns="instrumentid", values="settle", aggfunc="last")
    px = px.sort_index().ffill(limit=3)
    intraday_mode = any(getattr(s, "intraday", False) for s in sleeves)
    if intraday_mode:
        px_open = chain.pivot_table(index="date", columns="instrumentid", values="open", aggfunc="last")
        px_close = chain.pivot_table(index="date", columns="instrumentid", values="close", aggfunc="last")
    else:
        px_open = px_close = None
    last_day = {s: px[s].last_valid_index() for s in px.columns}
    by_date = {d: g for d, g in chain.groupby("date")}
    strike_map = dict(zip(chain["instrumentid"], chain["strike"]))
    dates = list(state["date"])
    st_map = state.set_index("date")
    daily = {s.name: pd.Series(0.0, index=dates) for s in sleeves}
    open_pos: dict[str, dict] = {}
    trades: list[Trade] = []

    for d in dates:
        c = by_date.get(d)
        if c is None:
            continue
        st = st_map.loc[d]
        for s in sleeves:
            # ---- 0) 日内族：开盘进、收盘出，当日了结
            if getattr(s, "intraday", False):
                try:
                    if not s.gate(st):
                        continue
                    legs = s.build(c, st)
                except Exception:              # noqa: BLE001
                    legs = None
                if not legs:
                    continue
                mult = float(s.size(st)) if s.size else 1.0
                if not np.isfinite(mult) or mult <= 0.05:
                    continue
                legs = [(sid, q * mult) for sid, q in legs]
                kmap = dict(zip(c["instrumentid"], c["strike"]))
                po, pc_, cost = {}, {}, 0.0
                ok = True
                for sid, q in legs:
                    a = px_open.at[d, sid] if sid in px_open.columns else np.nan
                    b = px_close.at[d, sid] if sid in px_close.columns else np.nan
                    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0 or b <= 0:
                        ok = False
                        break
                    po[sid], pc_[sid] = float(a), float(b)
                    cost += 2 * abs(q) * (FEE + slip_ticks(kmap.get(sid, st["F"]), st["F"]) * TICK * MULT)
                if not ok:
                    continue
                gross = sum(q * (pc_[sid] - po[sid]) for sid, q in legs) * MULT
                daily[s.name].at[d] = gross - cost
                trades.append(Trade(s.name, d, d, legs, po, pc_, gross - cost, cost,
                                    float(st["F"]), float(st["F"]), float(st["F"]) * MULT * 0.12))
                continue
            # ---- 1) 已有仓位：按结算价 MTM，并在最后交易日了结
            pos = open_pos.get(s.name)
            if pos is not None:
                mv = 0.0
                for sid, q in pos["legs"]:
                    p = px.at[d, sid] if sid in px.columns else np.nan
                    if not np.isfinite(p):
                        p = pos["last_px"].get(sid, pos["entry_px"].get(sid, 0.0))
                    mv += q * (p - pos["last_px"].get(sid, pos["entry_px"][sid]))
                    pos["last_px"][sid] = p
                    pos["cur_px"][sid] = p
                daily[s.name].at[d] = mv * MULT
                expired = any(d >= last_day.get(sid, d) for sid, _ in pos["legs"])
                if expired:
                    exit_px = dict(pos["cur_px"])
                    gross = sum(q * (exit_px[sid] - pos["entry_px"][sid])
                                for sid, q in pos["legs"]) * MULT
                    cost = sum(abs(q) * FEE_EXERCISE for _, q in pos["legs"])
                    trades.append(Trade(s.name, pos["entry"], d, pos["legs"],
                                        pos["entry_px"], exit_px,
                                        gross - cost - pos["cost_entry"], cost + pos["cost_entry"],
                                        pos["fwd"], float(st["F"]), pos["margin"]))
                    daily[s.name].at[d] = daily[s.name].at[d] - cost
                    del open_pos[s.name]
                continue
            # ---- 2) 空仓：门控通过则开仓
            try:
                if not s.gate(st):
                    continue
                legs = s.build(c, st)
            except Exception:                   # noqa: BLE001
                legs = None
            if not legs:
                continue
            mult = float(s.size(st)) if s.size else 1.0
            if not np.isfinite(mult) or mult <= 0.05:
                continue
            legs = [(sid, q * mult) for sid, q in legs]
            entry = {}
            cost = 0.0
            margin = 0.0
            for sid, q in legs:
                p = float(chain.loc[chain["instrumentid"] == sid, "settle"].iloc[0]) \
                    if False else float(px.at[d, sid])
                entry[sid] = p
                k = float(strike_map[sid])
                cost += abs(q) * (FEE + slip_ticks(k, st["F"]) * TICK * MULT)
                margin += (abs(q) * (p * MULT + MR * st["F"] * MULT) if q < 0
                           else abs(q) * p * MULT)
            daily[s.name].at[d] = daily[s.name].at[d] - cost
            open_pos[s.name] = dict(legs=legs, entry=d, entry_px=entry, last_px=dict(entry),
                                    cur_px=dict(entry), cost_entry=cost, fwd=float(st["F"]),
                                    margin=margin)
    if verbose:
        print(f"回测完成：{len(trades)} 笔交易，{len(dates)} 个交易日")
    return Result(trades, pd.DataFrame(daily))


def metrics(res: Result) -> pd.DataFrame:
    rows = []
    t = pd.DataFrame([x.__dict__ for x in res.trades])
    daily = res.daily
    for name in daily.columns:
        s = daily[name]
        dt = t[t["sleeve"] == name] if len(t) else pd.DataFrame()
        eq = s.cumsum()
        dd = float((eq - eq.cummax()).min()) if len(eq) else 0.0
        sd = s.std()
        rows.append(dict(
            sleeve=name,
            n=len(dt),
            win=float((dt["pnl"] > 0).mean()) if len(dt) else np.nan,
            pnl=float(dt["pnl"].sum()) if len(dt) else 0.0,
            cost=float(dt["cost"].sum()) if len(dt) else 0.0,
            avg=float(dt["pnl"].mean()) if len(dt) else 0.0,
            med=float(dt["pnl"].median()) if len(dt) else 0.0,
            worst=float(dt["pnl"].min()) if len(dt) else 0.0,
            best=float(dt["pnl"].max()) if len(dt) else 0.0,
            sharpe=float(s.mean() / sd * np.sqrt(252)) if sd and sd > 0 else np.nan,
            maxdd=dd,
            avg_margin=float(dt["margin"].mean()) if len(dt) else np.nan,
            rom=float(dt["pnl"].sum() / dt["margin"].sum()) if len(dt) and dt["margin"].sum() else np.nan,
        ))
    return pd.DataFrame(rows)
