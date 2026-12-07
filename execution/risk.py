"""盘前/盘中风控：保证金、单仓、日亏熔断。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C


@dataclass
class RiskDecision:
    units: int
    reason: str = ""
    ok: bool = True


def pretrade(unit_margin: float, desired: int, current_margin: float,
             equity: float, cfg: C.ReplayConfig,
             pos_cap_pct: float | None = None) -> RiskDecision:
    """成交前检查：单仓上限 + 组合保证金上限；不足则缩手，缩到 0 则拒单。"""
    if desired < 1:
        return RiskDecision(0, "zero_units", False)
    cap = cfg.account.max_pos_margin_pct if pos_cap_pct is None else pos_cap_pct
    lim = cap * equity
    if unit_margin * desired > lim:
        desired = max(1, int(np.floor(lim / max(unit_margin, 1e-9))))
    budget = cfg.account.max_margin_usage * equity
    if current_margin + unit_margin * desired > budget:
        allow = int(np.floor((budget - current_margin) / max(unit_margin, 1e-9)))
        if allow < 1:
            return RiskDecision(0, "margin_cap", False)
        return RiskDecision(allow, "scaled_margin_cap", True)
    return RiskDecision(desired, "", True)


def breach(daily_margin: float, equity: float, cfg: C.ReplayConfig) -> bool:
    return daily_margin > cfg.account.max_margin_usage * equity
