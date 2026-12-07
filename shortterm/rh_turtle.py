"""Ross Hook × 海龟 CTA：交易端与风控端的互补性研究

问题
----
海龟（15/15 突破 + 2N 止损，20 商品，0.5% 风险/单位）是本项目在跑的 CTA 腿；
Ross Hook（1-2-3 → 钩子点突破 → 钩子低点止损 + 1R 移动止损）在分钟级无效、
日线 2012 后也失效。但两者**结构不同**：

    海龟   = 直接突破 N 日极值（追突破，止损 2N，宽）
    Ross   = 先有 1-2-3 回撤结构，再突破钩子点（突破前确认，止损钩子低点，窄）

所以互补可能不在「另一个独立信号」，而在：
    A. 交易端：RH 给海龟做**入场确认 / 加仓点 / 止损后重入**
    B. 风控端：RH 的钩子低点 + 1R 移动止损替换海龟的固定 2N 止损
    C. 组合端：RH 独立腿与海龟腿的相关性（若高度相关则无分散价值）

口径
----
- 数据：`v4.data.wide_long_clean`，换月拼接后的复权日线，2005-2026，20 个在跑品种。
- 海龟：收盘突破前 15 日高/低 → 次日开盘；反向 15 日通道 → 次日开盘；入场 ±2N（ATR20，前一日）。
- RH：zigzag(2) 确认摆动点，1-2-3 后突破钩子点 → 次日开盘；止损=钩子低点；可选 1R 移动。
- 成本：单边 2bp（与海龟报告一致）。风险预算：基础仓 0.5%、RH 加仓 0.25%、RH 重入 0.5%。
- 无前视：信号用 t 收盘，成交 t+1 开盘；移动止损用 t 收盘更新、t+1 生效。

用法
----
    .venv\\Scripts\\python.exe -m shortterm.rh_turtle            # 全量对比 + 落 csv
    .venv\\Scripts\\python.exe -m shortterm.rh_turtle --quick    # 只跑核心变体
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import specs
from .rosshook import zigzag

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "报告归档_20261125b_RossHook_海龟互补"
ANN = 252
COST = 0.0002          # 单边 2bp
EQUITY = 10_000_000.0
RISK = 0.005           # 基础仓风险 / 单位
ADD_RISK = 0.0025      # RH 加仓风险
REENTRY_RISK = 0.005   # RH 止损后重入风险

LIVE20 = ["HC", "RB", "AL", "CU", "J", "SC", "P", "RU", "TA", "SA", "CF", "Y",
          "LC", "BZ", "EC", "BR", "LH", "AO", "PL", "AU"]
CORE12 = ["CU", "AL", "RU", "CF", "TA", "Y", "P", "AU", "RB", "J", "HC", "SC"]


# ------------------------------------------------------------------ 数据
def load_panel(prods: list[str] | None = None) -> dict[str, pd.DataFrame]:
    from v4.data import ohlc_long_clean  # noqa: PLC0415

    D = ohlc_long_clean()
    out = {}
    for p in (prods if prods is not None else LIVE20):
        if p not in D["close"].columns:
            continue
        g = pd.DataFrame({k: D[k][p] for k in ("open", "high", "low", "close")})
        g = g.dropna()
        g = g[(g[["open", "high", "low", "close"]] > 0).all(axis=1)]
        if len(g) < 250:
            continue
        g = g.reset_index().rename(columns={"index": "date"})
        g["date"] = pd.to_datetime(g["date"])
        out[p] = g.reset_index(drop=True)
    return out


def atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 20) -> np.ndarray:
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).rolling(n, min_periods=n).mean().to_numpy()


# ------------------------------------------------------------------ Ross Hook 事件
@dataclass
class RHEvent:
    signal_idx: int          # 收盘突破钩子点的那根（收盘后知道）
    entry_idx: int           # 次日开盘
    side: int
    hook_idx: int
    hook_px: float
    stop: float
    entry: float
    p1: float
    r: float = 0.0           # 风险距离 = entry - stop
    rh_age: int = 0          # 钩子点确认到触发隔了几根


def rh_events(g: pd.DataFrame, tick: float, n: int = 2, max_wait: int = 30) -> list[RHEvent]:
    """日线 Ross Hook 触发事件（无前视）。

    结构：L-H-L（多）且 p3>p1、p2>p3 → 找第一个高于 p2 的 H 作为钩子点 →
    钩子低点=钩子点之后到触发前的最低价（必须 > p1）→ 收盘上破钩子点+1tick 触发。
    空头对称。
    """
    h = g["high"].to_numpy(float)
    l = g["low"].to_numpy(float)
    c = g["close"].to_numpy(float)
    o = g["open"].to_numpy(float)
    N = len(c)
    piv = zigzag(h, l, n)
    ev: list[RHEvent] = []
    for i in range(len(piv) - 2):
        k1, k2, k3 = piv[i], piv[i + 1], piv[i + 2]
        if (k1[0], k2[0], k3[0]) not in (("L", "H", "L"), ("H", "L", "H")):
            continue
        if k1[0] == "L":
            p1, p2, p3 = k1[2], k2[2], k3[2]
            if not (p3 > p1 and p2 > p3):
                continue
            j = i + 3
            while j < len(piv) and not (piv[j][0] == "H" and piv[j][2] > p2):
                j += 1
            if j >= len(piv):
                continue
            rh_idx, rh_px = piv[j][1], piv[j][2]
            side, stop0, trigger = 1, np.inf, lambda t: c[t] > rh_px + tick
            valid = lambda t: c[t] > p1
        else:
            p1, p2, p3 = k1[2], k2[2], k3[2]
            if not (p3 < p1 and p2 < p3):
                continue
            j = i + 3
            while j < len(piv) and not (piv[j][0] == "L" and piv[j][2] < p2):
                j += 1
            if j >= len(piv):
                continue
            rh_idx, rh_px = piv[j][1], piv[j][2]
            side, stop0, trigger = -1, -np.inf, lambda t: c[t] < rh_px - tick
            valid = lambda t: c[t] < p1
        start = rh_idx + n + 1          # 钩子点要 n 根右侧确认
        if start >= N - 1:
            continue
        stop = stop0
        for t in range(start, min(start + max_wait, N - 1)):
            # 触发前的最低价（含触发那根）：钩子回撤极值
            if side == 1:
                stop = min(stop, l[t])
                if stop <= p1 or not valid(t):
                    break
            else:
                stop = max(stop, h[t])
                if stop >= p1 or not valid(t):
                    break
            if trigger(t):
                entry = o[t + 1]
                if side == 1 and not (entry > stop):
                    break
                if side == -1 and not (entry < stop):
                    break
                ev.append(RHEvent(signal_idx=t, entry_idx=t + 1, side=side,
                                  hook_idx=rh_idx, hook_px=rh_px, stop=float(stop),
                                  entry=float(entry), p1=float(p1),
                                  r=abs(float(entry) - float(stop)),
                                  rh_age=t - rh_idx))
                break
    return ev


_RH_CACHE: dict[tuple, list[RHEvent]] = {}


def rh_events_cached(p: str, g: pd.DataFrame, tick: float) -> list[RHEvent]:
    key = (p, len(g), float(tick), str(g["date"].iloc[0]), str(g["date"].iloc[-1]))
    if key not in _RH_CACHE:
        _RH_CACHE[key] = rh_events(g, tick)
    return _RH_CACHE[key]


def rh_state(n: int, ev: list[RHEvent]) -> dict[str, np.ndarray]:
    """每个交易日的 RH 状态（只用 <= 当日收盘的信息），按方向分别记录。

    age_long / age_short : 距最近一次该方向触发几天（10**6 = 从未触发）
    stop_long / stop_short : 该次触发的钩子止损价
    """
    age_l = np.full(n, 10 ** 6, int)
    age_s = np.full(n, 10 ** 6, int)
    stop_l = np.full(n, np.nan)
    stop_s = np.full(n, np.nan)
    trig = {}
    for e in ev:
        # 同一根 K 线只保留最后一个事件
        trig[e.signal_idx] = e
    last_l = last_s = None
    for t in range(n):
        if t in trig:
            e = trig[t]
            if e.side > 0:
                last_l = t
            else:
                last_s = t
        if last_l is not None:
            age_l[t] = t - last_l
            stop_l[t] = trig[last_l].stop
        if last_s is not None:
            age_s[t] = t - last_s
            stop_s[t] = trig[last_s].stop
    return {"age_long": age_l, "age_short": age_s,
            "stop_long": stop_l, "stop_short": stop_s}


def _risk_ok(entry: float, R: float) -> bool:
    """过滤钩子止损过近/过远的异常形态，避免 qty 爆炸。"""
    if not (np.isfinite(entry) and np.isfinite(R)) or entry <= 0 or R <= 0:
        return False
    return 0.002 <= R / entry <= 0.20


# ------------------------------------------------------------------ 海龟引擎（多批次仓位）
@dataclass
class Lot:
    side: int
    entry: float
    stop: float
    qty: float
    R: float
    kind: str                 # base / add / reentry
    entry_idx: int
    hi_run: float = 0.0
    lo_run: float = 0.0
    bars: int = 0


@dataclass
class Config:
    entry_n: int = 15
    exit_n: int = 15
    stop_n: float = 2.0
    trail: str = "none"       # none / r1 / r05 / chand
    trail_trigger: float = 1.0
    trail_mult: float = 1.0
    chand_atr: float = 3.0
    rh_filter: int = 0        # >0: 只在最近 K 日有同向 RH 触发时入场；0=不过滤
    rh_opp_filter: int = 0    # >0: 最近 K 日有反向 RH 触发则不做
    rh_add: bool = False      # 持仓中遇同向 RH 触发加 0.25% 风险仓
    rh_reentry: int = 0       # 止损后 K 日内遇同向 RH 触发则重入
    rh_stop: bool = False     # 入场时用最近的钩子低点做止损（限制在 0.5~2N）
    rh_exit: int = 0          # 最近 K 日出现反向 RH 触发则平仓
    lockout: int = 0          # 止损后禁止开新基础仓的天数
    rh_size: float = 1.0      # RH 确认后的基础仓风险倍数（1.0=不加权）
    rh_size_k: int = 10       # 「RH 确认」的回看窗口（交易日）
    rh_avoid: int = 0         # >0: 同向 RH 刚触发过则不做（避免追高）
    add_risk: float = ADD_RISK
    add_min_r: float = 0.0    # 加仓要求基础仓已有多少 R 浮盈
    max_adds: int = 1
    label: str = ""


@dataclass
class ProductResult:
    pnl: pd.Series
    trades: pd.DataFrame
    n_entries: int
    n_stops: int
    n_rh_add: int
    n_rh_reentry: int
    pnl_kind: dict[str, pd.Series] = field(default_factory=dict)


def run_product(p: str, g: pd.DataFrame, mult: float, tick: float,
                cfg: Config) -> ProductResult:
    o = g["open"].to_numpy(float)
    h = g["high"].to_numpy(float)
    l = g["low"].to_numpy(float)
    c = g["close"].to_numpy(float)
    dates = g["date"].to_numpy()
    N = len(c)

    a = atr(h, l, c, 20)
    a1 = np.concatenate([[np.nan], a[:-1]])
    hi_e = pd.Series(h).rolling(cfg.entry_n).max().shift(1).to_numpy()
    lo_e = pd.Series(l).rolling(cfg.entry_n).min().shift(1).to_numpy()
    lo_x = pd.Series(l).rolling(cfg.exit_n).min().shift(1).to_numpy()
    hi_x = pd.Series(h).rolling(cfg.exit_n).max().shift(1).to_numpy()

    ev = rh_events_cached(p, g, tick)
    RS = rh_state(N, ev)
    age_l, age_s = RS["age_long"], RS["age_short"]
    stop_l, stop_s = RS["stop_long"], RS["stop_short"]

    pnl = np.zeros(N)
    pk = {k: np.zeros(N) for k in ("base", "add", "reentry")}

    def book(lot: Lot, i: int, amt: float) -> None:
        pnl[i] += amt
        pk[lot.kind][i] += amt

    lots: list[Lot] = []
    trades: list[dict] = []
    n_entries = n_stops = n_add = n_re = 0
    adds = 0
    pending_add = None
    last_stop_idx = -10 ** 6
    last_stop_side = 0

    def close_lot(lot: Lot, i: int, px: float, reason: str) -> None:
        nonlocal n_stops
        qty, m = lot.qty, mult
        book(lot, i, qty * m * (px - c[i - 1]) * lot.side)
        book(lot, i, -qty * m * abs(px) * COST)
        rr = lot.side * (px - lot.entry) / lot.R if lot.R > 0 else np.nan
        trades.append(dict(prod=p, kind=lot.kind, side=lot.side,
                           entry_idx=lot.entry_idx, exit_idx=i,
                           entry_time=dates[lot.entry_idx], exit_time=dates[i],
                           entry=lot.entry, exit=px, R=lot.R, r_mult=rr,
                           bars=i - lot.entry_idx, reason=reason,
                           pnl=qty * m * (px - lot.entry) * lot.side))
        if reason == "stop":
            n_stops += 1

    for i in range(1, N):
        started_flat = not lots
        # ---------- 1. 止损（用当日 high/low；跳空按开盘）
        keep = []
        for lot in lots:
            lot.bars += 1
            hit = (lot.side > 0 and l[i] <= lot.stop) or (lot.side < 0 and h[i] >= lot.stop)
            if hit:
                px = min(o[i], lot.stop) if lot.side > 0 else max(o[i], lot.stop)
                close_lot(lot, i, px, "stop")
                if lot.kind == "base":
                    last_stop_idx, last_stop_side = i, lot.side
            else:
                keep.append(lot)
        lots = keep

        # ---------- 2. 反向通道出场（前收 vs 前一日通道）
        if lots:
            ex = ((lots[0].side > 0 and np.isfinite(lo_x[i - 1]) and c[i - 1] < lo_x[i - 1]) or
                  (lots[0].side < 0 and np.isfinite(hi_x[i - 1]) and c[i - 1] > hi_x[i - 1]))
            if cfg.rh_exit > 0:
                opp_age = age_s[i - 1] if lots[0].side > 0 else age_l[i - 1]
                if opp_age <= cfg.rh_exit:
                    ex = True
            if ex:
                px = o[i]
                for lot in lots:
                    close_lot(lot, i, px, "channel")
                lots = []

        # ---------- 3. 入场（前收突破；RH 过滤）
        if started_flat and not lots and np.isfinite(hi_e[i - 1]) and np.isfinite(a1[i - 1]) and a1[i - 1] > 0:
            sig = 0
            if c[i - 1] > hi_e[i - 1]:
                sig = 1
            elif c[i - 1] < lo_e[i - 1]:
                sig = -1
            ok = sig != 0
            if ok and cfg.lockout > 0 and last_stop_side != 0 and i - last_stop_idx <= cfg.lockout:
                ok = False
            if ok and cfg.rh_avoid > 0:
                aa = age_l[i - 1] if sig > 0 else age_s[i - 1]
                if aa <= cfg.rh_avoid:
                    ok = False
            if ok and cfg.rh_filter > 0:
                ok = (age_l[i - 1] if sig > 0 else age_s[i - 1]) <= cfg.rh_filter
            if ok and cfg.rh_opp_filter > 0:
                ok = (age_s[i - 1] if sig > 0 else age_l[i - 1]) > cfg.rh_opp_filter
            if ok:
                entry = o[i]
                n0 = a1[i - 1]
                stop = entry - sig * cfg.stop_n * n0
                R = abs(entry - stop)
                hs = stop_l[i - 1] if sig > 0 else stop_s[i - 1]
                age = age_l[i - 1] if sig > 0 else age_s[i - 1]
                if cfg.rh_stop and age <= 20 and np.isfinite(hs):
                    if (sig > 0 and 0.5 * n0 <= entry - hs <= cfg.stop_n * n0) or \
                       (sig < 0 and 0.5 * n0 <= hs - entry <= cfg.stop_n * n0):
                        stop, R = hs, abs(entry - hs)
                if not _risk_ok(entry, R):
                    continue
                rk = 1.0
                if cfg.rh_size != 1.0:
                    aa = age_l[i - 1] if sig > 0 else age_s[i - 1]
                    if aa <= cfg.rh_size_k:
                        rk = cfg.rh_size
                qty = RISK * EQUITY * rk / (R * mult)
                lots = [Lot(sig, entry, stop, qty, R, "base", i,
                            hi_run=entry, lo_run=entry)]
                book(lots[0], i, qty * mult * (c[i] - entry) * sig - qty * mult * abs(entry) * COST)
                n_entries += 1
                adds = 0
                last_stop_side = 0

        # ---------- 4. RH 加仓（持仓中、同向、未加满）
        if lots and cfg.rh_add and adds < cfg.max_adds and any(x.entry_idx < i for x in lots):
            side = lots[0].side
            age = age_l[i - 1] if side > 0 else age_s[i - 1]
            hs = stop_l[i - 1] if side > 0 else stop_s[i - 1]
            if cfg.add_min_r > 0:
                base_lots = [x for x in lots if x.kind == "base"]
                gain_r = ((base_lots[0].hi_run - base_lots[0].entry) / base_lots[0].R
                          if side > 0 else (base_lots[0].entry - base_lots[0].lo_run) / base_lots[0].R)
                if not base_lots or gain_r < cfg.add_min_r:
                    age = 10 ** 6
            if age == 0 and np.isfinite(hs):
                entry = o[i]
                R = abs(entry - hs)
                if _risk_ok(entry, R) and ((side > 0 and 0 < entry - hs) or (side < 0 and 0 < hs - entry)):
                    qty = cfg.add_risk * EQUITY / (R * mult)
                    lot_add = Lot(side, entry, hs, qty, R, "add", i,
                                  hi_run=entry, lo_run=entry)
                    lots.append(lot_add)
                    book(lot_add, i, qty * mult * (c[i] - entry) * side - qty * mult * abs(entry) * COST)
                    adds += 1
                    n_add += 1

        # ---------- 5. RH 止损后重入（空仓 + 刚被 2N 打掉 + 同向钩子触发）
        if last_stop_side != 0:
            age_re = age_l[i - 1] if last_stop_side > 0 else age_s[i - 1]
            hs_re = stop_l[i - 1] if last_stop_side > 0 else stop_s[i - 1]
        else:
            age_re, hs_re = 10 ** 6, np.nan
        if not lots and cfg.rh_reentry > 0 and last_stop_side != 0 and \
           i - last_stop_idx <= cfg.rh_reentry and age_re == 0 and np.isfinite(hs_re):
            hs = hs_re
            entry = o[i]
            R = abs(entry - hs)
            if _risk_ok(entry, R) and ((last_stop_side > 0 and 0 < entry - hs) or (last_stop_side < 0 and 0 < hs - entry)):
                qty = REENTRY_RISK * EQUITY / (R * mult)
                lot_re = Lot(last_stop_side, entry, hs, qty, R, "reentry", i,
                             hi_run=entry, lo_run=entry)
                lots.append(lot_re)
                book(lot_re, i, qty * mult * (c[i] - entry) * last_stop_side - qty * mult * abs(entry) * COST)
                n_re += 1
                last_stop_side = 0

        # ---------- 6. 盯市 + 移动止损更新（收盘后，次日生效）
        for lot in lots:
            if lot.entry_idx == i:
                continue
            book(lot, i, lot.qty * mult * (c[i] - c[i - 1]) * lot.side)
            if lot.side > 0:
                lot.hi_run = max(lot.hi_run, h[i])
            else:
                lot.lo_run = min(lot.lo_run, l[i])
            if cfg.trail == "r1" or cfg.trail == "r05":
                gain = (lot.hi_run - lot.entry) if lot.side > 0 else (lot.entry - lot.lo_run)
                if gain >= cfg.trail_trigger * lot.R:
                    cand = lot.hi_run - cfg.trail_mult * lot.R if lot.side > 0 else \
                           lot.lo_run + cfg.trail_mult * lot.R
                    lot.stop = max(lot.stop, cand) if lot.side > 0 else min(lot.stop, cand)
            elif cfg.trail == "chand" and np.isfinite(a[i]):
                cand = lot.hi_run - cfg.chand_atr * a[i] if lot.side > 0 else \
                       lot.lo_run + cfg.chand_atr * a[i]
                lot.stop = max(lot.stop, cand) if lot.side > 0 else min(lot.stop, cand)

    # 期末按收盘平掉，便于逐日口径一致
    if lots:
        px = c[-1]
        for lot in lots:
            qty, m = lot.qty, mult
            book(lot, N - 1, qty * m * (px - c[-1]) * lot.side)
            rr = lot.side * (px - lot.entry) / lot.R if lot.R > 0 else np.nan
            trades.append(dict(prod=p, kind=lot.kind, side=lot.side,
                               entry_idx=lot.entry_idx, exit_idx=N - 1,
                               entry_time=dates[lot.entry_idx], exit_time=dates[-1],
                               entry=lot.entry, exit=px, R=lot.R, r_mult=rr,
                               bars=N - 1 - lot.entry_idx, reason="eod",
                               pnl=qty * m * (px - lot.entry) * lot.side))
    s = pd.Series(pnl, index=pd.to_datetime(dates), name=p)
    dd = pd.to_datetime(dates)
    pks = {k: pd.Series(v, index=dd, name=p) for k, v in pk.items()}
    return ProductResult(s, pd.DataFrame(trades), n_entries, n_stops, n_add, n_re, pks)


# ------------------------------------------------------------------ 组合与指标
def run_all(panel: dict[str, pd.DataFrame], cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sp, tm, summ = specs()
    pnls, trades, rows = [], [], []
    for p, g in panel.items():
        mult = float(sp.at[p, "mult"]) if p in sp.index else 10.0
        tick = float(sp.at[p, "tick"]) if p in sp.index else 1.0
        r = run_product(p, g, mult, tick, cfg)
        pnls.append(r.pnl)
        if len(r.trades):
            trades.append(r.trades)
        rows.append(dict(prod=p, entries=r.n_entries, stops=r.n_stops,
                         rh_add=r.n_rh_add, rh_reentry=r.n_rh_reentry))
    raw = pd.concat(pnls, axis=1).sort_index()
    tr = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    return raw, tr, pd.DataFrame(rows)


def agg_returns(raw: pd.DataFrame, vol_target: float = 0.10) -> pd.Series:
    p = raw.fillna(0.0).sum(axis=1) / EQUITY
    vol = p.rolling(60, min_periods=30).std() * np.sqrt(ANN)
    lev = (vol_target / vol).clip(0, 3).shift(1).fillna(0)
    return (p * lev - (lev - lev.shift(1)).abs() * COST).dropna()


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 60:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(ANN)
    dd = (eq / eq.cummax() - 1).min()
    return {"年化%": round(cagr * 100, 2), "波动%": round(vol * 100, 2),
            "Sharpe": round(cagr / vol, 2) if vol > 0 else np.nan,
            "最大回撤%": round(dd * 100, 2),
            "Calmar": round(cagr / abs(dd), 2) if dd < 0 else np.nan}


def trade_stats(tr: pd.DataFrame) -> dict:
    if not len(tr):
        return {}
    return {"笔数": len(tr), "胜率": round((tr.r_mult > 0).mean(), 3),
            "R均值": round(tr.r_mult.mean(), 3), "R中位": round(tr.r_mult.median(), 3),
            "R总和": round(tr.r_mult.sum(), 1),
            "盈亏比": round(tr.loc[tr.r_mult > 0, "r_mult"].mean() /
                          abs(tr.loc[tr.r_mult < 0, "r_mult"].mean()), 2)
            if (tr.r_mult < 0).any() and (tr.r_mult > 0).any() else np.nan}


# ------------------------------------------------------------------ 变体
def variants(quick: bool = False) -> dict[str, Config]:
    v = {
        "base": Config(label="海龟 15/15 + 2N"),
        "trail_r1": Config(trail="r1", trail_trigger=1.0, trail_mult=1.0,
                           label="+Ross 1R 移动止损"),
        "trail_r05": Config(trail="r05", trail_trigger=0.5, trail_mult=0.5,
                            label="+0.5R 移动止损"),
        "chand3": Config(trail="chand", chand_atr=3.0, label="+Chandelier 3ATR（对照）"),
    }
    if quick:
        return v
    v.update({
        "base_lock10": Config(lockout=10, label="海龟 + 止损后 10 日冷静期"),
        "base_lock20": Config(lockout=20, label="海龟 + 止损后 20 日冷静期"),
        "rh_filter5": Config(rh_filter=5, label="只做 5 日内同向 RH 确认的突破"),
        "rh_filter10": Config(rh_filter=10, label="只做 10 日内同向 RH 确认的突破"),
        "rh_filter20": Config(rh_filter=20, label="只做 20 日内同向 RH 确认的突破"),
        "rh_filter40": Config(rh_filter=40, label="只做 40 日内同向 RH 确认的突破"),
        "rh_opp10": Config(rh_opp_filter=10, label="10 日内有反向 RH 则不做"),
        "rh_stop": Config(rh_stop=True, label="入场用钩子低点止损"),
        "rh_size15": Config(rh_size=1.5, rh_size_k=10, label="RH 确认的突破仓位×1.5"),
        "rh_size20": Config(rh_size=2.0, rh_size_k=10, label="RH 确认的突破仓位×2"),
        "rh_size30": Config(rh_size=3.0, rh_size_k=10, label="RH 确认的突破仓位×3"),
        "rh_size20_1r": Config(rh_size=2.0, rh_size_k=10, trail="r1", label="RH 仓位×2 + 1R 移动止损"),
        "trail_2r_be": Config(trail="r1", trail_trigger=2.0, trail_mult=2.0, label="+2R 后移到保本"),
        "trail_2r_1r": Config(trail="r1", trail_trigger=2.0, trail_mult=1.0, label="+2R 后锁 1R"),
        "trail_3r_1r": Config(trail="r1", trail_trigger=3.0, trail_mult=1.0, label="+3R 后锁 1R"),
        "trail_r1_lock20": Config(trail="r1", lockout=20, label="1R 移动止损 + 止损后 20 日冷静期"),
        "trail_r1_lock40": Config(trail="r1", lockout=40, label="1R 移动止损 + 止损后 40 日冷静期"),
        "rh_add": Config(rh_add=True, label="持仓中同向 RH 触发加 0.25% 仓"),
        "rh_add50": Config(rh_add=True, add_risk=0.005, label="RH 加仓 0.5% 风险"),
        "rh_add_profit": Config(rh_add=True, add_min_r=1.0, label="仅在基础仓浮盈 1R 后 RH 加仓"),
        "rh_avoid10": Config(rh_avoid=10, label="同向 RH 刚触发过则不做（避免追高）"),
        "rh_avoid20": Config(rh_avoid=20, label="同向 RH 20 日内触发过则不做"),
        "rh_reentry10": Config(rh_reentry=10, label="止损后 10 日内 RH 触发重入"),
        "rh_reentry20": Config(rh_reentry=20, label="止损后 20 日内 RH 触发重入"),
        "rh_exit10": Config(rh_exit=10, label="10 日内反向 RH 触发即平"),
        "rh_1r_filter10": Config(trail="r1", rh_filter=10,
                                 label="1R 移动止损 + 10 日 RH 确认"),
        "rh_1r_add": Config(trail="r1", rh_add=True,
                            label="1R 移动止损 + RH 加仓"),
        "rh_all": Config(trail="r1", rh_filter=10, rh_add=True, rh_reentry=10,
                         label="1R + RH 确认 + 加仓 + 重入"),
    })
    return v


def run_rh_only(panel: dict[str, pd.DataFrame], rr: float = 2.0,
                mb: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RH 独立腿：同一套钩子触发，1:rr 止盈 / 钩子止损 / 1R 移动止损 / 超时。"""
    sp, _, _ = specs()
    outs, trades = [], []
    for p, g in panel.items():
        mult = float(sp.at[p, "mult"]) if p in sp.index else 10.0
        tick = float(sp.at[p, "tick"]) if p in sp.index else 1.0
        o, h, l, c = (g[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        dates = pd.to_datetime(g["date"].to_numpy())
        N = len(c)
        ev = rh_events_cached(p, g, tick)
        evmap = {x.entry_idx: x for x in ev}
        pnl = np.zeros(N)
        lot = None
        for i in range(1, N):
            carried = lot is not None
            if carried:
                side, entry, stop, R, qty = lot["side"], lot["entry"], lot["stop"], lot["R"], lot["qty"]
                tp = entry + side * rr * R
                ex_px, reason = None, ""
                if side > 0:
                    if l[i] <= stop:
                        ex_px, reason = min(o[i], stop), "stop"
                    elif h[i] >= tp:
                        ex_px, reason = max(o[i], tp), "target"
                else:
                    if h[i] >= stop:
                        ex_px, reason = max(o[i], stop), "stop"
                    elif l[i] <= tp:
                        ex_px, reason = min(o[i], tp), "target"
                if ex_px is None and i - lot["i0"] >= mb:
                    ex_px, reason = c[i], "timeout"
                if ex_px is not None:
                    pnl[i] += qty * mult * (ex_px - c[i - 1]) * side
                    pnl[i] -= qty * mult * abs(ex_px) * COST
                    trades.append(dict(prod=p, side=side, entry_time=dates[lot["i0"]],
                                       exit_time=dates[i], entry=entry, exit=ex_px,
                                       R=R, r_mult=side * (ex_px - entry) / R,
                                       reason=reason, bars=i - lot["i0"],
                                       pnl=qty * mult * (ex_px - entry) * side))
                    lot = None
                else:
                    pnl[i] += qty * mult * (c[i] - c[i - 1]) * side
                    if side > 0:
                        lot["hi"] = max(lot["hi"], h[i])
                    else:
                        lot["lo"] = min(lot["lo"], l[i])
                    gain = (lot["hi"] - entry) if side > 0 else (entry - lot["lo"])
                    if gain >= R:
                        cand = lot["hi"] - R if side > 0 else lot["lo"] + R
                        lot["stop"] = max(stop, cand) if side > 0 else min(stop, cand)
            if lot is None and not carried and i in evmap:
                x = evmap[i]
                if not _risk_ok(x.entry, x.r) or x.entry_idx >= N - 1:
                    continue
                side, entry, stop, R = x.side, x.entry, x.stop, x.r
                qty = RISK * EQUITY / (R * mult)
                pnl[i] += qty * mult * (c[i] - entry) * side - qty * mult * abs(entry) * COST
                lot = dict(side=side, entry=entry, stop=stop, R=R, qty=qty, i0=i,
                           hi=entry, lo=entry)
        if lot is not None:
            side, entry, stop, R, qty = lot["side"], lot["entry"], lot["stop"], lot["R"], lot["qty"]
            pnl[-1] += qty * mult * (c[-1] - c[-1]) * side
            trades.append(dict(prod=p, side=side, entry_time=dates[lot["i0"]],
                               exit_time=dates[-1], entry=entry, exit=c[-1], R=R,
                               r_mult=side * (c[-1] - entry) / R, reason="eod",
                               bars=N - 1 - lot["i0"], pnl=qty * mult * (c[-1] - entry) * side))
        outs.append(pd.Series(pnl, index=dates, name=p))
    raw = pd.concat(outs, axis=1).sort_index()
    return raw, pd.DataFrame(trades)


def event_study(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """海龟突破信号（不限是否有仓位）的前瞻收益，按 RH 同向确认分组。"""
    sp, _, _ = specs()
    rows = []
    for p, g in panel.items():
        tick = float(sp.at[p, "tick"]) if p in sp.index else 1.0
        o, h, l, c = (g[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        N = len(c)
        a = atr(h, l, c, 20)
        a1 = np.concatenate([[np.nan], a[:-1]])
        hi_e = pd.Series(h).rolling(15).max().shift(1).to_numpy()
        lo_e = pd.Series(l).rolling(15).min().shift(1).to_numpy()
        ev = rh_events_cached(p, g, tick)
        RS = rh_state(N, ev)
        age_l, age_s = RS["age_long"], RS["age_short"]
        for i in range(25, N - 61):
            if not np.isfinite(a1[i - 1]) or a1[i - 1] <= 0:
                continue
            sig = 0
            if c[i - 1] > hi_e[i - 1]:
                sig = 1
            elif c[i - 1] < lo_e[i - 1]:
                sig = -1
            if sig == 0:
                continue
            risk = 2 * a1[i - 1]
            age = age_l[i - 1] if sig > 0 else age_s[i - 1]
            opp = age_s[i - 1] if sig > 0 else age_l[i - 1]
            f20 = sig * (c[i + 19] - o[i]) / risk
            f60 = sig * (c[i + 59] - o[i]) / risk
            rows.append({"prod": p, "date": g["date"].iloc[i], "side": sig,
                         "year": pd.Timestamp(g["date"].iloc[i]).year,
                         "rh_age_same": age, "rh_conf": int(age <= 10),
                         "rh_opp10": int(opp <= 10),
                         "fwd_r20": f20, "fwd_r60": f60,
                         "bp20": sig * (c[i + 19] / o[i] - 1) * 1e4})
    d = pd.DataFrame(rows)
    if not len(d):
        return d
    d["era"] = pd.cut(d.year, [2004, 2012, 2018, 2026],
                      labels=["2005-2012", "2013-2018", "2019-2026"])
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--prods", default="live20", choices=["live20", "core12", "all", "liquid"])
    ap.add_argument("--tag", default="", help="输出到 REP/tag 子目录")
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    OUT = REP / args.tag if args.tag else REP
    OUT.mkdir(parents=True, exist_ok=True)

    if args.prods == "all":
        from v4.data import wide_long_clean  # noqa: PLC0415
        prods = list(wide_long_clean("close").columns)
    elif args.prods == "liquid":
        from v4.data import wide_long_clean  # noqa: PLC0415
        V = wide_long_clean("volume")
        prods = []
        for q in V.columns:
            sq = V[q].dropna()
            if len(sq) < 1500 or q in ("FB", "LR", "JR", "WH"):
                continue
            if sq.tail(500).median() < 1000:
                continue
            prods.append(q)
    else:
        prods = LIVE20 if args.prods == "live20" else CORE12
    panel = load_panel(prods)
    print(f"品种 {len(panel)}  区间 {min(g.date.min() for g in panel.values()).date()} ~ "
          f"{max(g.date.max() for g in panel.values()).date()}")

    # 基准覆盖
    cov = pd.DataFrame([{"prod": p, "days": len(g), "start": g.date.min().date(),
                         "end": g.date.max().date()} for p, g in panel.items()])
    cov.to_csv(OUT / "品种覆盖.csv", index=False, encoding="utf-8-sig")

    V = variants(args.quick)
    rets, raws, all_tr, summary = {}, {}, {}, []
    for name, cfg in V.items():
        raw, tr, per = run_all(panel, cfg)
        r = agg_returns(raw)
        rets[name] = r
        raws[name] = raw.fillna(0.0).sum(axis=1) / EQUITY
        all_tr[name] = tr
        m = metrics(r)
        bt = tr[tr.kind == "base"] if len(tr) else tr
        ts = trade_stats(bt)
        ex = tr[tr.kind.isin(["add", "reentry"])] if len(tr) else tr
        row = {"变体": name, "说明": cfg.label, **m, **ts,
               "开仓数": int(per.entries.sum()), "止损数": int(per.stops.sum()),
               "RH加仓": int(per.rh_add.sum()), "RH重入": int(per.rh_reentry.sum()),
               "RH仓笔数": len(ex), "RH仓R均值": round(ex.r_mult.mean(), 3) if len(ex) else np.nan}
        summary.append(row)
        print(f"{name:16s} {cfg.label:34s} 年化{m.get('年化%',0):6.2f}% "
              f"回撤{m.get('最大回撤%',0):7.2f}% Calmar{m.get('Calmar',0):5.2f} "
              f"笔{ts.get('笔数',0):5d} 胜率{ts.get('胜率',0):.3f} R{ts.get('R均值',0):+.3f}")
    S = pd.DataFrame(summary)
    S.to_csv(OUT / "变体汇总.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rets).to_csv(OUT / "变体日收益.csv", encoding="utf-8-sig")

    # ---------------- 分时代
    era_rows = []
    for name, r in rets.items():
        for era, (s, e) in {"2005-2012": ("2005-01-01", "2012-12-31"),
                            "2013-2018": ("2013-01-01", "2018-12-31"),
                            "2019-2026": ("2019-01-01", "2026-12-31")}.items():
            m = metrics(r.loc[s:e])
            if m:
                era_rows.append({"变体": name, "时代": era, **m})
    pd.DataFrame(era_rows).to_csv(OUT / "分时代.csv", index=False, encoding="utf-8-sig")

    # ---------------- 分品种（基准 vs 最优组合）
    per_rows = []
    for name in [x for x in ("base", "trail_r1", "rh_filter10", "rh_add", "rh_reentry20", "rh_all") if x in V]:
        ra, tr, per = run_all(panel, V[name])
        for _, row in per.iterrows():
            p = row["prod"]
            r = ra[p].fillna(0.0) / EQUITY
            m = metrics(r.dropna())
            per_rows.append({"变体": name, "prod": p, **m,
                             "entries": row["entries"], "stops": row["stops"]})
    pd.DataFrame(per_rows).to_csv(OUT / "分品种.csv", index=False, encoding="utf-8-sig")

    # ---------------- RH 事件与海龟入场的关系（严格只用入场前已知的 RH）
    sp, _, _ = specs()
    base_tr = all_tr["base"]
    base_in = base_tr[base_tr.kind == "base"].copy()
    rel_rows, lead_rows = [], []
    for p, g in panel.items():
        tick = float(sp.at[p, "tick"]) if p in sp.index else 1.0
        ev = rh_events_cached(p, g, tick)
        if not ev:
            continue
        trp = base_in[base_in["prod"] == p].sort_values("entry_idx")
        for _, t in trp.iterrows():
            same = [x for x in ev if x.side == t.side and x.entry_idx < t.entry_idx]
            opp = [x for x in ev if x.side == -t.side and x.entry_idx < t.entry_idx]
            gap = (t.entry_idx - same[-1].entry_idx) if same else np.nan
            gapo = (t.entry_idx - opp[-1].entry_idx) if opp else np.nan
            rel_rows.append({"prod": p, "entry_time": t.entry_time, "side": t.side,
                             "r_mult": t.r_mult, "reason": t.reason,
                             "gap_same_rh": gap,
                             "same_rh_10": int(np.isfinite(gap) and gap <= 10),
                             "same_rh_20": int(np.isfinite(gap) and gap <= 20),
                             "opp_rh_10": int(np.isfinite(gapo) and gapo <= 10)})
        for x in ev:
            nxt = trp[(trp.side == x.side) & (trp.entry_idx > x.entry_idx)]
            lead = (nxt.entry_idx.min() - x.entry_idx) if len(nxt) else np.nan
            lead_rows.append({"prod": p, "rh_entry": g["date"].iloc[x.entry_idx],
                              "side": x.side, "lead_days": lead,
                              "followed_20d": int(np.isfinite(lead) and lead <= 20)})
    rel = pd.DataFrame(rel_rows)
    if len(rel):
        rel.to_csv(OUT / "海龟入场_RH关系.csv", index=False, encoding="utf-8-sig")
        gg = rel.groupby("same_rh_10").agg(
            n=("r_mult", "size"), 胜率=("r_mult", lambda x: (x > 0).mean()),
            R均值=("r_mult", "mean"), R中位=("r_mult", "median"),
            R总和=("r_mult", "sum"))
        print(); print("海龟基础仓按「10 交易日内有同向 RH 触发」分组：")
        print(gg.round(3).to_string())
        for k in ("same_rh_20", "opp_rh_10"):
            print(rel.groupby(k).agg(n=("r_mult", "size"), R均值=("r_mult", "mean")).round(3).to_string())
    lead = pd.DataFrame(lead_rows)
    if len(lead):
        lead.to_csv(OUT / "RH触发_海龟跟随.csv", index=False, encoding="utf-8-sig")
        fu = lead[lead.lead_days.notna()]
        print()
        print(f"RH 触发后 20 交易日内出现同向海龟开仓的比例："
              f"{lead.followed_20d.mean():.1%}（n={len(lead)}）；"
              f"跟随样本中位间隔 {fu.lead_days.median():.0f} 交易日")

    # ---------------- RH 独立腿 + 相关性
    rh_cfg_rows = []
    for rr in (1.5, 2.0, 3.0):
        for mb in (20, 40):
            raw, tr = run_rh_only(panel, rr, mb)
            r = agg_returns(raw)
            m = metrics(r)
            ts = trade_stats(tr)
            rh_cfg_rows.append({"rr": rr, "max_bars": mb, **m, **ts})
            print(f"RH独立 rr{rr} mb{mb}: 年化{m.get('年化%',0):6.2f}% 回撤{m.get('最大回撤%',0):7.2f}% "
                  f"Calmar{m.get('Calmar',0):5.2f} 笔{ts.get('笔数',0):4d} R{ts.get('R均值',0):+.3f}")
            if rr == 2.0 and mb == 40:
                rets["rh_only"] = r
                raws["rh_only"] = raw.fillna(0.0).sum(axis=1) / EQUITY
                all_tr["rh_only"] = tr
    pd.DataFrame(rh_cfg_rows).to_csv(OUT / "RH独立腿.csv", index=False, encoding="utf-8-sig")

    if "rh_only" in rets:
        pd.DataFrame(rets).corr().round(3).to_csv(OUT / "日收益相关性.csv", encoding="utf-8-sig")
        print(); print("日收益相关性（节选）：")
        print(pd.DataFrame(rets).corr().round(2).to_string())

    # ---------------- 事件研究：海龟突破信号的前瞻收益，按 RH 是否确认分组
    es = event_study(panel)
    if len(es):
        es.to_csv(OUT / "事件研究_海龟突破.csv", index=False, encoding="utf-8-sig")
        print(); print("海龟突破信号 20 日前瞻（R 单位，按 RH 10 交易日内同向确认分组）：")
        print(es.groupby(["era", "rh_conf"], observed=True).agg(
            n=("fwd_r20", "size"), R20均值=("fwd_r20", "mean"),
            R20中位=("fwd_r20", "median"),
            t=("fwd_r20", lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan)
        ).round(3).to_string())

    # ---------------- 组合：海龟 + RH 独立腿
    raws["base"], _, _ = run_all(panel, V["base"])
    raws["base"] = raws["base"].fillna(0.0).sum(axis=1) / EQUITY
    b = raws["base"].copy()
    h = raws["rh_only"].copy()
    idx = b.index.union(h.index)
    b, h = b.reindex(idx).fillna(0), h.reindex(idx).fillna(0)
    comb = []
    for w in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
        p = ((1 - w) * b + w * h) * EQUITY
        r = agg_returns(p.to_frame("x"))
        comb.append({"RH权重": w, **metrics(r)})
    C = pd.DataFrame(comb)
    C.to_csv(OUT / "组合_海龟加RH独立腿.csv", index=False, encoding="utf-8-sig")
    print(); print("海龟 + RH 独立腿（静态权重，10% 波动目标）：")
    print(C.to_string(index=False))
    print(f"原始日收益相关（未加杠杆）：{pd.DataFrame({'base': b, 'rh_only': h}).corr().iloc[0, 1]:.3f}")

    print(); print("输出目录：{REP}")


if __name__ == "__main__":
    main()
