"""纸面撮合引擎：信号日 t 收盘决策 -> t+delay 成交 -> 逐日盯市 -> 到期了结。

设计原则
--------
1. **不做未来函数**：成交价只取信号日之后的行情；成交失败的组合整单重试，不裸腿。
2. **成本显式**：手续费/滑点/行权费与 qiquan 回测同一套公式。
3. **逐日账本**：每个持仓每天记 margin / P&L，组合层做保证金上限与单仓上限。
4. **可对账**：同一套 engine 用 delay=0 再跑一遍，作为「同配权、同成本、无延迟」基准。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from .targets import Intent, Leg


@dataclass
class Position:
    intent: Intent
    fill_date: pd.Timestamp
    fill_px: dict[str, float]
    fill_fields: dict[str, str]
    entry_cost: float
    last_settle: dict[str, float]
    margin: float = 0.0
    pnl_cum: float = 0.0


@dataclass
class ReplayResult:
    daily: pd.DataFrame
    orders: pd.DataFrame
    fills: pd.DataFrame
    positions: pd.DataFrame
    intents: list[Intent] = field(default_factory=list)


def _get(px: pd.DataFrame, d: pd.Timestamp, col: str) -> float:
    if d not in px.index:
        return np.nan
    v = px.at[d, col]
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _quote(px: pd.DataFrame, d: pd.Timestamp, fields: tuple[str, ...],
           require_volume: bool) -> tuple[str, float]:
    """按优先级取一个有效成交价；返回 (字段, 价格)。"""
    for f in fields:
        v = _get(px, d, f)
        if np.isfinite(v) and v > 0:
            if require_volume:
                vol = _get(px, d, "volume")
                if not (np.isfinite(vol) and vol > 0):
                    continue
            return f, v
    return "", np.nan


def _unit_margin(legs: list[Leg], px: dict[str, float],
                 fwd: dict[str, float]) -> float:
    """与 qiquan 回测一致的单份占用资金。"""
    m = 0.0
    for leg in legs:
        mult, mr = C.REG[leg.prod][2], C.REG[leg.prod][5]
        p = px[leg.contract]
        f = fwd.get(leg.contract, np.nan)
        if leg.qty < 0:
            if not np.isfinite(f) or f <= 0:
                f = p
            m += abs(leg.qty) * (p * mult + mr * f * mult)
        else:
            m += abs(leg.qty) * p * mult
    return m


def _entry_cost(legs: list[Leg], units: int, fwd: dict[str, float],
                slip_mult: float) -> float:
    c = 0.0
    for leg in legs:
        _, _, mult, tick, fee, *_ = C.REG[leg.prod]
        st = C.slip_ticks(leg.strike, fwd.get(leg.contract, np.nan))
        c += abs(leg.qty) * units * (fee + st * tick * mult * slip_mult)
    return c


def _exit_cost(legs: list[Leg], units: int, costs: C.Costs) -> float:
    return sum(abs(leg.qty) * units * costs.fee_exercise for leg in legs)


def run(intents: list[Intent], cfg: C.ReplayConfig) -> ReplayResult:
    cal = D.calendar()
    start, end = pd.Timestamp(cfg.start), pd.Timestamp(cfg.end)
    days = [d for d in cal if start <= d <= end]
    px_map = D.price_by_contract()
    settle_map = D.settle_ffill()
    f_map = D.fwd_ffill()

    # 待执行：first_fill_date -> [intent]
    pending: dict[pd.Timestamp, list[Intent]] = {}
    for it in intents:
        if it.first_fill_date is not None:
            pending.setdefault(it.first_fill_date, []).append(it)

    open_pos: dict[int, Position] = {}
    equity = cfg.account.equity0
    rows, pos_rows, order_rows, fill_rows = [], [], [], []
    for it in intents:
        it.status = "pending"
        it.reason = ""
        it.extra["fill_date"] = None
        it.extra["fill_fields"] = {}
        it.extra["entry_cost"] = 0.0

    for d in days:
        day_pnl = 0.0
        day_fee = 0.0
        n_new = n_closed = n_rej = 0

        # ---------------- 1) 成交（t+delay）
        for it in pending.pop(d, []):
            if it.status != "pending":
                continue
            fwd = {lg.contract: (it.extra.get("fwd") or np.nan) for lg in it.legs}
            fields, pxs = {}, {}
            ok = True
            for leg in it.legs:
                px = px_map.get(leg.contract)
                if px is None:
                    ok = False
                    break
                fields_ok = ("open", "close") if it.is_intraday else cfg.fill.price_order
                f, v = _quote(px, d, fields_ok, cfg.fill.require_volume)
                if f == "":
                    ok = False
                    break
                fields[leg.contract], pxs[leg.contract] = f, v
            if not ok:
                it.attempts += 1
                if (not it.is_intraday) and it.attempts <= cfg.fill.max_retry_days:
                    i = cal.searchsorted(d, side="right")
                    if i < len(cal):
                        pending.setdefault(cal[i], []).append(it)
                        continue
                it.status = "rejected"
                it.reason = "no_price"
                n_rej += 1
                continue

            # 到达/超过了结日则不再建仓
            if (not it.is_intraday) and d >= it.exit:
                it.status = "rejected"
                it.reason = "too_late"
                n_rej += 1
                continue

            # 保证金上限：按成交价重估，必要时缩手
            um = _unit_margin(it.legs, pxs, fwd)
            total_m = sum(p.margin for p in open_pos.values())
            budget = cfg.account.max_margin_usage * equity
            need = um * it.units
            if total_m + need > budget:
                allow = max(0, int(np.floor((budget - total_m) / max(um, 1e-9))))
                if allow < 1:
                    it.status = "rejected"
                    it.reason = "margin_cap"
                    n_rej += 1
                    continue
                if allow < it.units:
                    it.extra["scaled_from"] = it.units
                    it.units = allow
                    need = um * allow

            # 成交成本
            ecost = _entry_cost(it.legs, it.units, fwd, cfg.fill.slip_mult)
            it.extra.update(fill_date=d, fill_fields=fields, entry_cost=ecost)
            it.status = "filled"
            day_fee += ecost
            n_new += 1

            for leg in it.legs:
                fill_rows.append(dict(
                    date=d, tid=it.tid, product=it.product, sleeve=it.sleeve,
                    contract=leg.contract, qty=leg.qty, units=it.units,
                    side="buy" if leg.qty > 0 else "sell",
                    fill_field=fields[leg.contract], fill_px=pxs[leg.contract],
                    strike=leg.strike, signal_date=it.entry,
                ))

            if it.is_intraday:
                # 开盘进、收盘出：当日了结
                pnl = 0.0
                ok = True
                for leg in it.legs:
                    px = px_map[leg.contract]
                    c = _get(px, d, "close")
                    o = pxs[leg.contract]
                    if not (np.isfinite(c) and c > 0):
                        ok = False
                        break
                    mult = C.REG[leg.prod][2]
                    pnl += leg.qty * it.units * (c - o) * mult
                if not ok:
                    it.status = "rejected"
                    it.reason = "no_close"
                    it.extra["fill_date"] = None
                    fill_rows = [x for x in fill_rows if x["tid"] != it.tid]
                    n_new -= 1
                    n_rej += 1
                    continue
                # 日内平仓也是真实成交：手续费+滑点，而不是行权费
                xcost = _entry_cost(it.legs, it.units, fwd, cfg.fill.slip_mult)
                pnl -= (ecost + xcost)
                day_fee += xcost
                day_pnl += pnl
                it.extra["pnl"] = pnl
                it.status = "closed"
                n_closed += 1
                continue

            pos = Position(intent=it, fill_date=d, fill_px=pxs,
                           fill_fields=fields, entry_cost=ecost,
                           last_settle=dict(pxs))
            pos.margin = um * it.units
            open_pos[it.tid] = pos
            # 成交当天先按结算价盯市（若当日无结算价则用成交价）
            pnl0 = -ecost
            for leg in it.legs:
                s = settle_map[leg.contract].get(d, np.nan)
                if np.isfinite(s) and s >= 0:
                    pos.last_settle[leg.contract] = float(s)
                mult = C.REG[leg.prod][2]
                pnl0 += leg.qty * it.units * (pos.last_settle[leg.contract]
                                              - pxs[leg.contract]) * mult
            pos.pnl_cum += pnl0
            day_pnl += pnl0

        # ---------------- 2) 逐日盯市 + 到期了结
        to_close = []
        for tid, p in list(open_pos.items()):
            if d < p.fill_date:
                continue
            it = p.intent
            # 结算价 MTM
            for leg in it.legs:
                s = settle_map[leg.contract].get(d, np.nan)
                if np.isfinite(s) and s >= 0:
                    mult = C.REG[leg.prod][2]
                    pnl = leg.qty * it.units * (float(s) - p.last_settle[leg.contract]) * mult
                    if d != p.fill_date:
                        day_pnl += pnl
                    p.pnl_cum += pnl
                    p.last_settle[leg.contract] = float(s)
            # 更新保证金（用结算价与标的价）
            p.margin = _unit_margin(
                it.legs,
                {lg.contract: p.last_settle[lg.contract] for lg in it.legs},
                {lg.contract: f_map[lg.contract].get(d, np.nan) for lg in it.legs},
            ) * it.units
            if d >= it.exit:
                to_close.append(tid)

        for tid in to_close:
            p = open_pos.pop(tid)
            xcost = _exit_cost(p.intent.legs, p.intent.units, cfg.costs)
            day_fee += xcost
            day_pnl -= xcost
            p.pnl_cum -= xcost
            p.intent.extra["pnl"] = p.pnl_cum
            p.intent.status = "closed"
            n_closed += 1

        # ---------------- 3) 日终权益
        margin = sum(p.margin for p in open_pos.values())
        equity += day_pnl
        rows.append(dict(
            date=d, pnl=day_pnl, fee=day_fee, equity=equity,
            margin=margin, margin_usage=margin / equity if equity > 0 else np.nan,
            n_open=len(open_pos), n_new=n_new, n_closed=n_closed, n_reject=n_rej,
            daily_ret=day_pnl / (equity - day_pnl) if (equity - day_pnl) > 0 else np.nan,
            loss_stop=1 if (day_pnl / (equity - day_pnl) < -cfg.account.daily_loss_stop) else 0,
        ))
        for tid, p in open_pos.items():
            pos_rows.append(dict(
                date=d, tid=tid, product=p.intent.product,
                sleeve=p.intent.sleeve, units=p.intent.units,
                margin=p.margin, pnl_cum=p.pnl_cum, n_legs=len(p.intent.legs),
                expiry=p.intent.exit,
            ))

    # 订单汇总
    for it in intents:
        order_rows.append(dict(
            tid=it.tid, product=it.product, sleeve=it.sleeve, key=it.key,
            signal_date=it.entry, planned_exit=it.exit,
            fill_date=it.extra.get("fill_date"),
            status=it.status, reason=it.reason, units=it.units,
            weight=it.weight, est_margin=it.est_margin,
            entry_cost=it.extra.get("entry_cost", 0.0),
            attempts=it.attempts,
            fill_fields="|".join(f"{k}:{v}" for k, v in it.extra.get("fill_fields", {}).items()),
            pnl=it.extra.get("pnl", np.nan),
            scaled_from=it.extra.get("scaled_from", np.nan),
            intraday=it.is_intraday,
        ))

    daily = pd.DataFrame(rows).set_index("date")
    orders = pd.DataFrame(order_rows)
    fills = pd.DataFrame(fill_rows)
    positions = pd.DataFrame(pos_rows)
    return ReplayResult(daily, orders, fills, positions, intents)
