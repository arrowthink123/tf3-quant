"""把研究信号（逐笔交易）转成可执行订单：定手数、估保证金、排成交日。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from . import data as D


@dataclass
class Leg:
    contract: str
    qty: int                 # 组合内每 1 单位的腿数量（+买 / -卖）
    strike: float
    prod: str


@dataclass
class Intent:
    """一张待执行的组合订单（同一策略的腿一起成交，避免裸腿）。"""
    tid: int
    product: str
    sleeve: str
    key: str
    entry: pd.Timestamp          # 信号日（收盘后决策）
    exit: pd.Timestamp           # 计划了结日（到期日）
    legs: list[Leg]
    units: int                   # 组合份数
    weight: float
    est_margin: float            # 每份保证金（研究口径）× units
    is_intraday: bool = False
    first_fill_date: pd.Timestamp | None = None
    attempts: int = 0
    status: str = "pending"      # pending / filled / rejected / cancelled
    reason: str = ""
    extra: dict = field(default_factory=dict)


def _next_day(cal: pd.DatetimeIndex, d: pd.Timestamp, n: int = 1) -> pd.Timestamp | None:
    i = cal.searchsorted(d, side="right")
    j = i + n - 1
    return cal[j] if 0 <= j < len(cal) else None


def build_intents(
    trades: pd.DataFrame,
    W: pd.DataFrame,
    caps: pd.Series,
    cal: pd.DatetimeIndex,
    cfg: C.ReplayConfig,
) -> list[Intent]:
    """按推荐系统权重 W 定手数；W=0 的策略不建仓（与 final_system 一致）。"""
    acct = cfg.account
    out: list[Intent] = []
    for ti, r in enumerate(trades.itertuples(index=False)):
        tid = int(getattr(r, "orig_tid", ti))
        if not (pd.Timestamp(cfg.start) <= r.entry <= pd.Timestamp(cfg.end)):
            continue
        if r.is_intraday:
            first = r.entry
        else:
            first = _next_day(cal, r.entry, cfg.fill.delay)
            if first is None:
                continue
        w = D.weight_asof(W, r.entry, r.key) if cfg.use_weights else 1.0
        if cfg.use_weights and w <= 0:
            continue
        cap = float(caps.get(r.key, np.nan))
        if not np.isfinite(cap) or cap <= 0:
            cap = float(r.margin) if np.isfinite(r.margin) else 50_000.0
        cap = max(cap, 1.0)
        if cfg.use_weights:
            base = int(round(w * acct.opt_margin_budget / cap))
            if base < 1:          # 先按原始预算判断是否入选，再放大，避免“放大后凭空多出仓位”
                continue
            units = max(1, int(round(base * cfg.scale)))
        else:
            units = max(1, int(round(cfg.scale)))
        if units < 1:
            continue
        # 单仓位占用上限（按研究口径的每份保证金估算）
        um = float(r.margin) if np.isfinite(r.margin) else cap
        est = um * units
        lim = acct.max_pos_margin_pct * acct.equity0
        if est > lim and um > 0:
            units = max(1, int(np.floor(lim / um)))
            est = um * units
        legs = [Leg(contract=c, qty=int(q), strike=float(k), prod=pl)
                for c, q, pl, k in zip(r.legs_contract, r.legs_qty, r.legs_prod,
                                       r.legs_strike)]
        out.append(Intent(
            tid=tid, product=r.product, sleeve=r.sleeve, key=r.key,
            entry=r.entry, exit=r.exit, legs=legs, units=units, weight=w,
            est_margin=est, is_intraday=bool(r.is_intraday),
            first_fill_date=first, extra={"fwd": float(r.fwd_entry)},
        ))
    return out


def attach_legs(trades: pd.DataFrame, legs: pd.DataFrame) -> pd.DataFrame:
    """把展开后的腿聚合回每笔交易（保持顺序）。"""
    t = trades.reset_index(drop=True).copy()
    agg = (legs.groupby("trade_id")
           .agg(legs_contract=("contract", list),
                legs_qty=("qty", list),
                legs_prod=("pl", list),
                legs_strike=("strike", list)))
    t = t.join(agg, how="left")
    t = t[t["legs_contract"].notna()].reset_index(drop=True)
    return t
