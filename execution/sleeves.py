"""期权策略族定义（28 个 sleeve）——tf3 版，直接跑在 `db/tables` 上。

来源：`D:\\qiquan\\...\\src\\mo\\backtest\\eod.py` 的 `SLEEVES`（18 品种 × 28 策略），
本文件把「选腿逻辑」原样搬过来，只把依赖从 qiquan 的 chain 换成 tf3 db 的 chain：
    date / instrumentid / ym / expiry / T / strike / cp / settle / open / close
    / vol / oi / delta / dte / F / product

和原版的差异（有意为之，写在代码里避免下次再猜）
------------------------------------------------
1. 新增 `build_iron_condor(d_sell, d_long)`：与铁蝶同构，但翼在更外侧（更宽的安全垫）。
2. 新增 `apply_structure(sleeves, structure)`：
      base   → 原版 28 个 sleeve（对账用）
      narrow → **卖方 sleeve 的结构统一换成「窄铁鹰 25Δ 卖 + 15Δ 买」，门控完全不变**
               这是 2026-11-17 审计后 P1 的正式方案（原来 S1/S2/S11/S15/S18 是裸卖跨式/宽跨，
               尾部无截断）。
3. sleeve 的 `sid`（S1/S11/I1…）保持不变 → 与 final_system 的权重 W、caps 的键
   `prod|S1` 天然对齐，改结构后可以直接和原版对比 Calmar。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

# 卖方 sleeve（裸卖 / 有限风险收租），P0 审计里被点名的尾部来源
SHORT_SIDS = {"S1", "S2", "S3", "S4", "S11", "S12", "S15", "S18", "S21"}


# ------------------------------------------------------------------ 选腿工具
def front_ym(c: pd.DataFrame, cfg: dict) -> str | None:
    """近月：dte >= min_dte 且该月总成交量 >= min_vol 的最早到期月。"""
    g = c[c["dte"] >= cfg["min_dte"]].groupby("ym").agg(
        dte=("dte", "min"), vol=("vol", "sum"), expiry=("expiry", "first"))
    g = g[g["vol"] >= cfg["min_vol"]].sort_values("dte")
    return g.index[0] if len(g) else None


def next_ym(c: pd.DataFrame, ym: str, cfg: dict) -> str | None:
    s = c[c["dte"] >= cfg["min_dte"]].groupby("ym")["dte"].min().sort_values()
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
    g = c[(c["ym"] == ym) & (c["cp"] == cp) & (c["strike"] == strike) & (c["settle"] > 0)]
    if g.empty:
        return None
    return str(g["instrumentid"].iloc[0])


def _pick(c, st, ym_idx: int = 0) -> str | None:
    """第 ym_idx 个到期月（0=近月，1=次月）。"""
    s = c[c["dte"] >= 8].groupby("ym")["dte"].min().sort_values()
    if len(s) <= ym_idx:
        return None
    return s.index[ym_idx]


# ------------------------------------------------------------------ 构造器
def _legs_ok(legs: list[tuple[str | None, int]] | None) -> bool:
    return bool(legs) and all(l is not None for l, _ in legs)


def build_straddle(sign: int) -> Callable:
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        k = atm_strike(c, ym, st["F"])
        if k is None:
            return None
        legs = [(leg_id(c, ym, "C", k), sign), (leg_id(c, ym, "P", k), sign)]
        return legs if _legs_ok(legs) else None
    return f


def build_strangle(sign: int, d_c: float, d_p: float) -> Callable:
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        kc, kp = by_delta(c, ym, "C", d_c), by_delta(c, ym, "P", d_p)
        if kc is None or kp is None:
            return None
        legs = [(leg_id(c, ym, "C", kc), sign), (leg_id(c, ym, "P", kp), sign)]
        return legs if _legs_ok(legs) else None
    return f


def build_straddle_far(sign: int, which: int = 1) -> Callable:
    def f(c, st, cfg):
        ym = _pick(c, st, which)
        if ym is None:
            return None
        k = atm_strike(c, ym, st["F"])
        if k is None:
            return None
        legs = [(leg_id(c, ym, "C", k), sign), (leg_id(c, ym, "P", k), sign)]
        return legs if _legs_ok(legs) else None
    return f


def build_iron_fly(d_short: float = 0.25, d_long: float = 0.10) -> Callable:
    """铁鹰 / 铁蝶：卖 d_short 宽跨 + 买 d_long 双翼。"""
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        kc, kp = by_delta(c, ym, "C", d_short), by_delta(c, ym, "P", d_short)
        kcl, kpl = by_delta(c, ym, "C", d_long), by_delta(c, ym, "P", d_long)
        if None in (kc, kp, kcl, kpl) or kcl <= kc or kpl >= kp:
            return None
        legs = [(leg_id(c, ym, "C", kc), -1), (leg_id(c, ym, "P", kp), -1),
                (leg_id(c, ym, "C", kcl), +1), (leg_id(c, ym, "P", kpl), +1)]
        return legs if _legs_ok(legs) else None
    return f


def build_iron_condor(d_sell: float = 0.25, d_long: float = 0.15) -> Callable:
    """窄铁鹰：25Δ 卖出 + 15Δ 买入（翼更近 = 风险有界、权利金略低）。（新增）"""
    return build_iron_fly(d_sell, d_long)


def build_broken_wing(d_sell: float = 0.30, d_wing_call: float = 0.08,
                      d_wing_put: float = 0.15) -> Callable:
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        kc, kp = by_delta(c, ym, "C", d_sell), by_delta(c, ym, "P", d_sell)
        kcl, kpl = by_delta(c, ym, "C", d_wing_call), by_delta(c, ym, "P", d_wing_put)
        if None in (kc, kp, kcl, kpl):
            return None
        if kcl <= kc or kpl >= kp:      # 翼必须在卖腿外侧，否则结构失效
            return None
        legs = [(leg_id(c, ym, "C", kc), -1), (leg_id(c, ym, "P", kp), -1),
                (leg_id(c, ym, "C", kcl), +1), (leg_id(c, ym, "P", kpl), +1)]
        return legs if _legs_ok(legs) else None
    return f


def build_short_put(d: float = 0.5) -> Callable:
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        k = by_delta(c, ym, "P", d)
        if k is None:
            return None
        l = leg_id(c, ym, "P", k)
        return [(l, -1)] if l else None
    return f


def build_vertical(cp: str = "C", d_long: float = 0.5, d_short: float = 0.2) -> Callable:
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        kl, ks = by_delta(c, ym, cp, d_long), by_delta(c, ym, cp, d_short)
        if kl is None or ks is None or kl == ks:
            return None
        legs = [(leg_id(c, ym, cp, kl), +1), (leg_id(c, ym, cp, ks), -1)]
        return legs if _legs_ok(legs) else None
    return f


def build_calendar(sign_near: int, sign_far: int) -> Callable:
    def f(c, st, cfg):
        ym1 = front_ym(c, cfg)
        if ym1 is None:
            return None
        ym2 = next_ym(c, ym1, cfg)
        if ym2 is None:
            return None
        k1 = atm_strike(c, ym1, st["F"])
        k2 = atm_strike(c, ym2, st["F"])
        if k1 is None or k2 is None:
            return None
        legs = [(leg_id(c, ym1, "C", k1), sign_near), (leg_id(c, ym2, "C", k2), sign_far)]
        return legs if _legs_ok(legs) else None
    return f


def build_ratio(w_long: int = 1, w_short: int = -2, d_long: float = 0.5,
                d_short: float = 0.2) -> Callable:
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        kl, ks = by_delta(c, ym, "C", d_long), by_delta(c, ym, "C", d_short)
        if kl is None or ks is None or kl == ks:
            return None
        legs = [(leg_id(c, ym, "C", kl), w_long), (leg_id(c, ym, "C", ks), w_short)]
        return legs if _legs_ok(legs) else None
    return f


def build_backspread(cp: str = "C", d_long: float = 0.25, d_short: float = 0.5) -> Callable:
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        kl, ks = by_delta(c, ym, cp, d_long), by_delta(c, ym, cp, d_short)
        if kl is None or ks is None or kl == ks:
            return None
        legs = [(leg_id(c, ym, cp, kl), +2), (leg_id(c, ym, cp, ks), -1)]
        return legs if _legs_ok(legs) else None
    return f


def build_diagonal(cp: str = "C", d_far: float = 0.25, d_near: float = 0.5) -> Callable:
    def f(c, st, cfg):
        ym1 = front_ym(c, cfg)
        if ym1 is None:
            return None
        ym2 = next_ym(c, ym1, cfg)
        if ym2 is None:
            return None
        k1, k2 = by_delta(c, ym1, cp, d_near), by_delta(c, ym2, cp, d_far)
        if k1 is None or k2 is None:
            return None
        legs = [(leg_id(c, ym1, cp, k1), -1), (leg_id(c, ym2, cp, k2), +1)]
        return legs if _legs_ok(legs) else None
    return f


def build_collar(d_put: float = 0.25, d_call: float = 0.25) -> Callable:
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        kp, kc = by_delta(c, ym, "P", d_put), by_delta(c, ym, "C", d_call)
        if kp is None or kc is None:
            return None
        legs = [(leg_id(c, ym, "P", kp), +1), (leg_id(c, ym, "C", kc), -1)]
        return legs if _legs_ok(legs) else None
    return f


def build_long_call(d: float = 0.05) -> Callable:
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        k = by_delta(c, ym, "C", d)
        if k is None:
            return None
        l = leg_id(c, ym, "C", k)
        return [(l, +1)] if l else None
    return f


def build_long_put(d: float = 0.1) -> Callable:
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        k = by_delta(c, ym, "P", d)
        if k is None:
            return None
        l = leg_id(c, ym, "P", k)
        return [(l, +1)] if l else None
    return f


def build_synthetic(sign: int = 1) -> Callable:
    """合成期货：买 call 卖 put（ATM）。"""
    def f(c, st, cfg):
        ym = front_ym(c, cfg)
        if ym is None:
            return None
        k = atm_strike(c, ym, st["F"])
        if k is None:
            return None
        legs = [(leg_id(c, ym, "C", k), sign), (leg_id(c, ym, "P", k), -sign)]
        return legs if _legs_ok(legs) else None
    return f


def sane_legs(legs: list[tuple[str, int]], c: pd.DataFrame, fwd: float) -> bool:
    """数据健全性检查：期权行权价必须在标的价格附近（防 delta/IV 数据错导致瞎选腿）。

    SR/SA 这类品种偶尔会出现「call 行权价低于标的价格」的脏数据，
    直接交易这种腿等于白送钱，所以宁可不出信号。
    """
    if not (fwd and fwd > 0):
        return False
    kmap = dict(zip(c["instrumentid"], c["strike"]))
    cpmap = dict(zip(c["instrumentid"], c["cp"]))
    for sid, _ in legs:
        k = kmap.get(sid)
        if k is None:
            return False
        cp = cpmap.get(sid)
        if cp == "C" and k < fwd * 0.92:
            return False
        if cp == "P" and k > fwd * 1.08:
            return False
    return True


# ------------------------------------------------------------------ sleeve 表
@dataclass
class Sleeve:
    sid: str
    name: str
    gate: Callable[[pd.Series], bool]
    build: Callable
    note: str = ""
    gate_spec: dict = field(default_factory=dict)
    intraday: bool = False

    @property
    def key(self) -> str:
        return self.sid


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


BASE_SLEEVES: list[Sleeve] = [
    Sleeve("S1", "S1 卖平值跨式（高IV+IV>RV）",
           lambda s: _needs(s, iv_pct=("ge", 0.80), rv_iv=("le", 1.00)),
           build_straddle(-1), "经典波动率溢价收割",
           dict(iv_pct=">=0.80", rv_iv="<=1.00")),
    Sleeve("S2", "S2 卖25Δ宽跨（高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.60)),
           build_strangle(-1, 0.25, 0.25), "更宽的盈利区间", dict(iv_pct=">=0.60")),
    Sleeve("S3", "S3 铁鹰 25Δ/10Δ（高IV+期限正挂）",
           lambda s: _needs(s, iv_pct=("ge", 0.60), term_slope=("ge", 0.0)),
           build_iron_fly(), "有限风险收租",
           dict(iv_pct=">=0.60", term_slope=">=0.000")),
    Sleeve("S4", "S4 卖平值put（偏斜极端）",
           lambda s: _needs(s, skew_pct=("ge", 0.80), iv_pct=("ge", 0.55)),
           build_short_put(0.5), "吃左尾溢价",
           dict(skew_pct=">=0.80", iv_pct=">=0.55")),
    Sleeve("S5", "S5 买平值跨式（低IV）",
           lambda s: _needs(s, iv_pct=("le", 0.20), rv_iv=("ge", 0.95)),
           build_straddle(+1), "低波买波动",
           dict(iv_pct="<=0.20", rv_iv=">=0.95")),
    Sleeve("S6", "S6 买call垂直 50/20Δ（强趋势）",
           lambda s: _needs(s, trend=("ge", 1.0), iv_pct=("le", 0.85)),
           build_vertical("C", 0.5, 0.2), "趋势跟踪限损",
           dict(trend=">=1.00", iv_pct="<=0.85")),
    Sleeve("S7", "S7 卖近月买次月日历（期限倒挂）",
           lambda s: _needs(s, term_slope=("le", -0.02)),
           build_calendar(-1, +1), "倒挂时收近月 theta",
           dict(term_slope="<=-0.020")),
    Sleeve("S8", "S8 买近月卖次月（期限正挂）",
           lambda s: _needs(s, term_slope=("ge", 0.005)),
           build_calendar(+1, -1), "正挂时买近月 gamma",
           dict(term_slope=">=0.005")),
    Sleeve("S9", "S9 1x2 call 比率（低IV+凸性）",
           lambda s: _needs(s, iv_pct=("le", 0.40)),
           build_ratio(1, -2, 0.5, 0.2), "凸性交易", dict(iv_pct="<=0.40")),
    Sleeve("S10", "S10 买10Δ put 尾部保护（低IV）",
           lambda s: _needs(s, iv_pct=("le", 0.55)),
           build_long_put(0.10), "尾部对冲成本池", dict(iv_pct="<=0.55")),
    Sleeve("S11", "S11 卖15Δ宽跨（极高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.70)),
           build_strangle(-1, 0.15, 0.15), "更宽安全垫、更少 theta",
           dict(iv_pct=">=0.70")),
    Sleeve("S12", "S12 铁蝶 50Δ/10Δ（极高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.75), rv_iv=("le", 1.00)),
           build_iron_fly(0.50, 0.10), "theta 最高、盈利区最窄",
           dict(iv_pct=">=0.75", rv_iv="<=1.00")),
    Sleeve("S13", "S13 买call垂直 30/10Δ（强趋势）",
           lambda s: _needs(s, trend=("ge", 1.5), iv_pct=("le", 0.90)),
           build_vertical("C", 0.3, 0.1), "更便宜的趋势表达",
           dict(trend=">=1.50", iv_pct="<=0.90")),
    Sleeve("S14", "S14 bull put 垂直 30/10Δ（偏斜极端）",
           lambda s: _needs(s, skew_pct=("ge", 0.70), trend=("ge", -1.5)),
           build_vertical("P", 0.1, 0.3), "有限风险的卖 put",
           dict(skew_pct=">=0.70", trend=">=-1.50")),
    Sleeve("S15", "S15 卖次月平值跨式（高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.75)),
           build_straddle_far(-1, 1), "用久期换更慢的 gamma", dict(iv_pct=">=0.75")),
    Sleeve("S16", "S16 合成多头 call-put（趋势）",
           lambda s: _needs(s, trend=("ge", 1.0)),
           build_synthetic(+1), "最便宜的 delta 表达", dict(trend=">=1.00")),
    Sleeve("S17", "S17 买5Δ call 彩票（低IV）",
           lambda s: _needs(s, iv_pct=("le", 0.30)),
           build_long_call(0.05), "低IV时的右尾彩票", dict(iv_pct="<=0.30")),
    Sleeve("S18", "S18 卖25Δ宽跨（高IV+IV>RV+短期限）",
           lambda s: _needs(s, iv_pct=("ge", 0.65), rv_iv=("le", 0.95), dte=("le", 25)),
           build_strangle(-1, 0.25, 0.25), "短期限 theta 加速段",
           dict(iv_pct=">=0.65", rv_iv="<=0.95", dte="<=25")),
    Sleeve("S19", "S19 反向比率 call 2x1（低IV）",
           lambda s: _needs(s, iv_pct=("le", 0.40)),
           build_backspread("C", 0.25, 0.50), "右尾凸性，越涨越赚",
           dict(iv_pct="<=0.40")),
    Sleeve("S20", "S20 反向比率 put 2x1（偏斜便宜）",
           lambda s: _needs(s, skew_pct=("le", 0.40)),
           build_backspread("P", 0.25, 0.50), "左尾凸性", dict(skew_pct="<=0.40")),
    Sleeve("S21", "S21 位移铁鹰（高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.65), term_slope=("ge", -0.02)),
           build_broken_wing(0.30, 0.08, 0.15), "不对称双翼，权利金更高",
           dict(iv_pct=">=0.65", term_slope=">=-0.02")),
    Sleeve("S22", "S22 对角价差（期限倒挂）",
           lambda s: _needs(s, term_slope=("le", -0.015)),
           build_diagonal("C", 0.25, 0.50), "卖近月衰减 + 留远月 vega",
           dict(term_slope="<=-0.015")),
    Sleeve("S23", "S23 零成本领口（偏斜高）",
           lambda s: _needs(s, skew_pct=("ge", 0.60)),
           build_collar(0.25, 0.25), "买下行保护、卖上行空间",
           dict(skew_pct=">=0.60")),
    Sleeve("S24", "S24 bear call 垂直 20/50Δ（右尾便宜）",
           lambda s: _needs(s, skew_pct=("le", 0.45), iv_pct=("ge", 0.45)),
           build_vertical("C", 0.20, 0.50), "有限风险的卖 call",
           dict(skew_pct="<=0.45", iv_pct=">=0.45")),
    Sleeve("I1", "I1 日内卖平值跨式（开盘高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.70)),
           build_straddle(-1), "开盘进、收盘出",
           dict(iv_pct=">=0.70"), intraday=True),
    Sleeve("I2", "I2 日内买平值跨式（开盘低IV）",
           lambda s: _needs(s, iv_pct=("le", 0.30)),
           build_straddle(+1), "开盘进、收盘出",
           dict(iv_pct="<=0.30"), intraday=True),
    Sleeve("I3", "I3 日内顺趋势买 call（趋势z≥1）",
           lambda s: _needs(s, trend=("ge", 1.0)),
           build_long_call(0.35), "开盘进、收盘出",
           dict(trend=">=1.00"), intraday=True),
    Sleeve("I4", "I4 日内卖25Δ宽跨（中高IV）",
           lambda s: _needs(s, iv_pct=("ge", 0.45)),
           build_strangle(-1, 0.25, 0.25), "开盘进、收盘出",
           dict(iv_pct=">=0.45"), intraday=True),
]


# ------------------------------------------------------------------ 结构切换
def apply_structure(sleeves: list[Sleeve], structure: str = "base",
                    wing: float = 0.15) -> list[Sleeve]:
    """把卖方 sleeve 的结构换成「窄铁鹰 25Δ 卖 + wingΔ 买」，门控一律不动。

    依据（2026-11-17 审计）：裸卖跨式/宽跨没有尾部截断，卖方占 50% 资金却只贡献
    15% 风险，且 2024-02 这类崩盘没被打到——所以先补结构，再看 Calmar 掉多少。
    """
    st = (structure or "base").lower()
    if st == "base":
        return sleeves
    if st not in ("narrow", "condor", "iron"):
        raise ValueError(f"未知结构 {structure!r}（base/narrow）")
    out: list[Sleeve] = []
    for s in sleeves:
        if s.sid in SHORT_SIDS:
            out.append(Sleeve(s.sid, s.name.replace("卖平值跨式", "窄铁鹰").replace(
                "卖25Δ宽跨", "窄铁鹰").replace("卖15Δ宽跨", "窄铁鹰"),
                s.gate, build_iron_condor(0.25, wing), s.note, s.gate_spec, s.intraday))
        else:
            out.append(s)
    return out


def get_sleeves(structure: str = "base", wing: float = 0.15) -> list[Sleeve]:
    return apply_structure(BASE_SLEEVES, structure, wing)
