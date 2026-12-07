"""策略库：可参数化、可扫描、可自动交易。

每个策略实现 on_bar(eng)，用 eng.submit(Order(...)) 下单（下一根开盘成交）。
仓位模式
    fixed  固定 1 手（默认）
    risk   按风险预算：手数 = 权益 × risk% ÷ (k × ATR)，最少 1 手
"""
from __future__ import annotations

import numpy as np

from sim.engine import Order


class Base:
    name = "base"
    label = "基础"
    params: dict = {}

    def __init__(self, **kw):
        self.p = dict(self.params)
        self.p.update({k: v for k, v in kw.items() if v is not None})
        self.sizing = self.p.pop("sizing", "fixed")
        self.risk = self.p.pop("risk", 0.005)
        self.lev = self.p.pop("lev", 0.5)          # 名义敞口 ≤ 权益 × lev（杠杆上限）
        self._day_tag = None

    # ---------- 工具
    def describe(self) -> str:
        return "，".join(f"{k}={v}" for k, v in self.p.items())

    def _lots(self, eng, atr_n=20) -> int:
        px = max(eng.price(), 1e-9)
        notional = px * eng.mult
        # 杠杆上限：已有仓位 + 本次 ≤ 权益 × lev
        max_total = int(eng.equity() * self.lev / max(notional, 1e-9))
        room = max_total - abs(eng.pos_lots)
        if room <= 0:
            return 0
        if self.sizing != "risk":
            return 1
        n = eng.atr(atr_n)
        if not np.isfinite(n) or n <= 0:
            return 1
        budget = eng.equity() * self.risk
        lots = int(budget // max(n * eng.mult, 1e-9))
        return int(max(1, min(lots, room, 20)))

    def _trend_ok(self, eng, side: int, n: int = 200) -> bool:
        if not self.p.get("filter", 0):
            return True
        if eng.i < n:
            return True
        ma = float(eng.closes()[-n:].mean())
        px = eng.price()
        return (px > ma) if side > 0 else (px < ma)

    def _flat(self, eng):
        return eng.pos_lots == 0

    def _go(self, eng, side: int):
        if eng.orders:
            return
        lots = self._lots(eng)
        if lots <= 0:
            return
        eng.submit(Order(side, lots, note=self.name))

    def _close(self, eng):
        if eng.orders or not eng.pos_lots:
            return
        eng.submit(Order(-np.sign(eng.pos_lots), abs(eng.pos_lots), note=self.name + "平"))

    def on_start(self, eng):
        return None

    def on_bar(self, eng):
        raise NotImplementedError


class MACross(Base):
    name, label = "ma", "均线交叉"
    params = dict(fast=5, slow=20)

    def on_bar(self, eng):
        if eng.i < self.p["slow"] + 1 or eng.orders:
            return
        c = eng.closes()
        f, s = c[-self.p["fast"]:].mean(), c[-self.p["slow"]:].mean()
        q = eng.pos_lots
        if f > s and q <= 0:
            if q < 0:
                self._close(eng)
            else:
                self._go(eng, 1)
        elif f < s and q >= 0:
            if q > 0:
                self._close(eng)
            else:
                self._go(eng, -1)


class Donchian(Base):
    name, label = "donchian", "海龟突破"
    params = dict(n=20, exit_n=10, k=2.0, filter=0, add=0)

    def on_bar(self, eng):
        if eng.i < self.p["n"] + 1 or eng.orders:
            return
        hi, lo = eng.highs(), eng.lows()
        c = float(eng.c[eng.i])
        up = float(hi[-self.p["n"] - 1:-1].max())
        dn = float(lo[-self.p["n"] - 1:-1].min())
        q = eng.pos_lots
        if q == 0:
            if c > up and self._trend_ok(eng, 1):
                self._go(eng, 1)
            elif c < dn and self._trend_ok(eng, -1):
                self._go(eng, -1)
            return
        n = eng.atr(20)
        px = eng.entry_price
        if self.p.get("add") and eng.units < 4 and not eng.orders:
            fav = (c - px) * q                     # 浮盈（价格距离）
            if abs(fav) >= 0.5 * self.p["k"] * n and (
                    (q > 0 and c > up) or (q < 0 and c < dn)):
                lots = self._lots(eng)
                if lots > 0:
                    eng.submit(Order(q // abs(q), lots, note=self.name + "加仓"))
                return
        ex_hi = float(hi[-self.p["exit_n"] - 1:-1].max())
        ex_lo = float(lo[-self.p["exit_n"] - 1:-1].min())
        if q > 0 and (c < ex_lo or c < px - self.p["k"] * n):
            self._close(eng)
        elif q < 0 and (c > ex_hi or c > px + self.p["k"] * n):
            self._close(eng)


class Boll(Base):
    name, label = "boll", "布林突破"
    params = dict(n=20, k=2.0)

    def on_bar(self, eng):
        if eng.i < self.p["n"] + 1 or eng.orders:
            return
        c = eng.closes()[-self.p["n"]:]
        mid, sd = c.mean(), c.std()
        px = eng.price()
        q = eng.pos_lots
        if px > mid + self.p["k"] * sd and q <= 0:
            self._go(eng, 1) if q == 0 else self._close(eng)
        elif px < mid - self.p["k"] * sd and q >= 0:
            self._go(eng, -1) if q == 0 else self._close(eng)
        elif q != 0 and abs(px - mid) < 0.2 * sd:
            self._close(eng)


class DualThrust(Base):
    name, label = "dual", "DualThrust"
    params = dict(n=20, k1=0.5, k2=0.5)

    def on_bar(self, eng):
        if eng.i < self.p["n"] + 1 or eng.orders:
            return
        h = eng.highs()[-self.p["n"] - 1:-1]
        l = eng.lows()[-self.p["n"] - 1:-1]
        cprev = eng.closes()[-self.p["n"] - 1:-1]
        rng = max(h.max() - min(cprev[-1], l.min()), max(h.max(), cprev[-1]) - l.min())
        buy = cprev[-1] + self.p["k1"] * rng
        sell = cprev[-1] - self.p["k2"] * rng
        px = eng.price()
        q = eng.pos_lots
        if px > buy and q <= 0:
            self._go(eng, 1) if q == 0 else self._close(eng)
        elif px < sell and q >= 0:
            self._go(eng, -1) if q == 0 else self._close(eng)


class RSIRev(Base):
    name, label = "rsi", "RSI 反转"
    params = dict(n=14, lo=30, hi=70)

    def on_bar(self, eng):
        n = self.p["n"]
        if eng.i < n + 1 or eng.orders:
            return
        c = eng.closes()[-(n + 1):]
        d = np.diff(c)
        up = d[d > 0].sum()
        dn = -d[d < 0].sum()
        rsi = 100.0 if dn == 0 else 100 - 100 / (1 + up / dn)
        q = eng.pos_lots
        if rsi < self.p["lo"] and q <= 0:
            self._go(eng, 1) if q == 0 else self._close(eng)
        elif rsi > self.p["hi"] and q >= 0:
            self._go(eng, -1) if q == 0 else self._close(eng)
        elif q > 0 and rsi > 55:
            self._close(eng)
        elif q < 0 and rsi < 45:
            self._close(eng)


class MACDTrend(Base):
    name, label = "macd", "MACD 趋势"
    params = dict(fast=12, slow=26, sig=9)

    def on_bar(self, eng):
        if eng.i < self.p["slow"] + self.p["sig"] + 1 or eng.orders:
            return
        c = eng.closes()
        k1, k2 = 2 / (self.p["fast"] + 1), 2 / (self.p["slow"] + 1)
        e1 = e2 = c[0]
        dif = []
        for x in c:
            e1 = x * k1 + e1 * (1 - k1)
            e2 = x * k2 + e2 * (1 - k2)
            dif.append(e1 - e2)
        dea = dif[0]
        hist = []
        for d in dif:
            dea = d * 0.2 + dea * 0.8
            hist.append(d - dea)
        q = eng.pos_lots
        if hist[-1] > 0 > hist[-2] and q <= 0:
            self._go(eng, 1) if q == 0 else self._close(eng)
        elif hist[-1] < 0 < hist[-2] and q >= 0:
            self._go(eng, -1) if q == 0 else self._close(eng)


class ATRChan(Base):
    name, label = "atrchan", "ATR 通道（吊灯止损）"
    params = dict(n=20, k=3.0, filter=0, add=0)

    def on_bar(self, eng):
        if eng.i < self.p["n"] + 1 or eng.orders:
            return
        n = eng.atr(self.p["n"])
        px = eng.price()
        q = eng.pos_lots
        c = eng.closes()
        if q == 0:
            hi = float(eng.highs()[-self.p["n"] - 1:-1].max())
            lo = float(eng.lows()[-self.p["n"] - 1:-1].min())
            if px > hi and self._trend_ok(eng, 1):
                self._go(eng, 1)
            elif px < lo and self._trend_ok(eng, -1):
                self._go(eng, -1)
            return
        if self.p.get("add") and eng.units < 4 and not eng.orders:
            fav = (px - eng.entry_price) * q
            if abs(fav) >= 0.5 * self.p["k"] * n:
                lots = self._lots(eng)
                if lots > 0:
                    eng.submit(Order(1 if q > 0 else -1, lots, note=self.name + "加仓"))
                return
        if q > 0:
            chand = float(eng.highs()[-self.p["n"]:].max() - self.p["k"] * n)
            if px < chand or px < c[-self.p["n"]:].min():
                self._close(eng)
        else:
            chand = float(eng.lows()[-self.p["n"]:].min() + self.p["k"] * n)
            if px > chand or px > c[-self.p["n"]:].max():
                self._close(eng)


class ORB(Base):
    name, label = "orb", "开盘区间突破（日内）"
    params = dict(bars=2, k=1.0)

    def on_bar(self, eng):
        # 需要 bar 的时间：用 dt 判断当天第一根
        i = eng.i
        if i < 2 or eng.orders:
            return
        day = str(eng.dt[i])[:10]
        if self._day_tag != day:          # 换日：先平掉，再重置
            self._day_tag = day
            if eng.pos_lots:
                self._close(eng)
                return
        # 当日开盘区间 = 当天前 `bars` 根
        idx = [k for k in range(i, max(-1, i - 40), -1) if str(eng.dt[k])[:10] == day]
        if len(idx) < self.p["bars"] + 1:
            return
        first = sorted(idx)[: self.p["bars"]]
        hi = max(eng.h[first].max(), eng.h[i - 1] if i else eng.h[i])
        lo = min(eng.l[first].min(), eng.l[i - 1] if i else eng.l[i])
        px = eng.price()
        q = eng.pos_lots
        if q == 0:
            if px > hi:
                self._go(eng, 1)
            elif px < lo:
                self._go(eng, -1)
        # 收盘前平（当天最后一根：下一根是另一天或没有）
        if q != 0 and i + 1 < len(eng.c) and str(eng.dt[i + 1])[:10] != day:
            self._close(eng)


REGISTRY = {c.name: c for c in (MACross, Donchian, Boll, DualThrust, RSIRev, MACDTrend, ATRChan, ORB)}


def make(name: str, **kw) -> Base:
    cls = REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"未知策略 {name}，可选 {list(REGISTRY)}")
    return cls(**kw)


def catalog() -> list[dict]:
    out = []
    for k, c in REGISTRY.items():
        out.append(dict(name=k, label=c.label, params=c.params))
    return out


def default_grid() -> list[tuple[str, dict]]:
    """扫描用：每个策略 2~3 组参数。"""
    return [
        ("ma", dict(fast=5, slow=20)), ("ma", dict(fast=10, slow=60)),
        ("donchian", dict(n=20)), ("donchian", dict(n=20, add=1)),
        ("donchian", dict(n=20, add=1, filter=1)), ("donchian", dict(n=55)),
        ("boll", dict(n=20)), ("boll", dict(n=20, k=2.5)),
        ("dual", dict(n=20)), ("rsi", dict(n=14)), ("macd", dict()),
        ("atrchan", dict(n=20, k=3.0)), ("atrchan", dict(n=20, k=3.0, add=1)),
        ("atrchan", dict(n=55, k=2.5)),
        ("orb", dict(bars=2)),
    ]
