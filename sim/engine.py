"""回放式模拟交易引擎：逐 bar 推进，撮合、持仓、盈亏、策略挂载。

设计要点
    * 一根 bar 一次 step：先按「本 bar 开盘价」撮合挂着的市价单 / 触价限价单，再用「收盘价」盯市；
    * 市价单默认「下一根开盘成交」（真实可执行）；可选「当前收盘价即时成交」（练手模式）；
    * 保证金、手续费、滑点都算：滑点 1 tick，手续费按手，保证金率按品种；
    * 策略与手动共用同一个下单队列，所以策略跑出来的成交和手动完全一致。
用法
    python -m sim.engine --list
    python -m sim.engine --symbol AG0 --period 15m --strategy donchian --bars 800
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sim import data as D

SPECS = D.products()


@dataclass
class Order:
    side: int                 # +1 买 / -1 卖
    lots: int
    kind: str = "market"      # market / limit
    price: float | None = None
    note: str = ""
    offset: str = "auto"      # auto / open / close
    seq: int = 0
    status: str = "pending"   # pending / filled / cancelled / rejected
    fill_px: float | None = None
    fill_dt: str = ""


@dataclass
class Trade:
    i: int
    dt: str
    symbol: str
    side: int
    lots: int
    price: float
    fee: float
    note: str
    pnl: float = 0.0          # 平仓部分实现盈亏


class Strategy:
    name = "none"
    label = "手动"

    def on_bar(self, eng: "Engine") -> None:   # noqa: D401
        return None

    def on_start(self, eng: "Engine") -> None:
        return None


class MACross(Strategy):
    name, label = "ma", "均线交叉 5/20"

    def __init__(self, fast=5, slow=20):
        self.fast, self.slow = fast, slow

    def on_bar(self, eng):
        c = eng.closes()
        if len(c) < self.slow + 1 or eng.orders:
            return
        f = c[-self.fast:].mean()
        s = c[-self.slow:].mean()
        q = eng.pos_lots
        if f > s and q <= 0:
            eng.submit(Order(1, abs(q) + 1, note=self.label))
        elif f < s and q >= 0:
            eng.submit(Order(-1, abs(q) + 1, note=self.label))


class Donchian(Strategy):
    name, label = "donchian", "海龟 20 日突破 / 10 日通道止损"

    def __init__(self, n=20, exit_n=10, atr_n=20, k=2.0, units=1):
        self.n, self.exit_n, self.atr_n, self.k, self.units = n, exit_n, atr_n, k, units

    def on_bar(self, eng):
        if eng.i < self.n + 1 or eng.orders:
            return
        hi, lo = eng.highs(), eng.lows()
        c = float(eng.c[eng.i])
        up, dn = float(hi[-self.n - 1:-1].max()), float(lo[-self.n - 1:-1].min())
        q = eng.pos_lots
        if q == 0:
            if c > up:
                eng.submit(Order(1, self.units, note=self.label))
            elif c < dn:
                eng.submit(Order(-1, self.units, note=self.label))
            return
        # 止损：2N 反向
        n = eng.atr(self.atr_n)
        px = eng.entry_price
        if q > 0 and (c < eng.last_exit_low or c < px - self.k * n):
            eng.submit(Order(-1, abs(q), note="止损/通道"))
        elif q < 0 and (c > eng.last_exit_high or c > px + self.k * n):
            eng.submit(Order(1, abs(q), note="止损/通道"))


STRATS = {s.name: s for s in (Strategy(), MACross(), Donchian())}


class Engine:
    def __init__(self, symbol: str, period: str, bars: pd.DataFrame | None = None,
                 equity0: float = 1_000_000.0, fill: str = "next_open", strat: str = "none"):
        self.symbol = symbol
        self.period = period
        self.df = bars if bars is not None else D.load_bars(symbol, period)
        self.c = self.df["c"].to_numpy(float)
        self.o = self.df["o"].to_numpy(float)
        self.h = self.df["h"].to_numpy(float)
        self.l = self.df["l"].to_numpy(float)
        self.v = self.df["v"].to_numpy(float)
        self.dt = self.df["dt"].tolist()
        prod = "".join(ch for ch in symbol if ch.isalpha()).upper()
        sp = SPECS.loc[prod] if prod in SPECS.index else None
        self.prod = prod
        self.mult = float(sp["mult"]) if sp is not None else 10.0
        self.tick = float(sp["tick"]) if sp is not None else 1.0
        self.fee = float(sp["fee"]) if sp is not None else D.DEFAULT_FEE
        self.margin_rate = float(sp["margin"]) if sp is not None else D.DEFAULT_MARGIN
        self.name = str(sp["name"]) if sp is not None else prod
        self.i = -1
        self.eq0 = float(equity0)
        self.cash = float(equity0)
        self.pos = 0
        self.units = 0
        self.entry_price = 0.0
        self.realized = 0.0
        self.pending: Order | None = None
        self.orders: list[Order] = []
        self.trades: list[Trade] = []
        self.equity_curve: list[float] = []
        self.fill = fill
        self.seq = 0
        self.trade_from = 0
        self.order_log: list[Order] = []
        if hasattr(strat, "on_bar"):                 # 传进来的就是策略对象
            self.strategy = strat
        else:
            self.strategy = STRATS.get(strat, STRATS["none"])
        self.strategy.on_start(self)

    # ---------------- 状态
    @property
    def pos_lots(self) -> int:
        return self.pos

    def closes(self) -> np.ndarray:
        return self.c[: self.i + 1]

    def highs(self) -> np.ndarray:
        return self.h[: self.i + 1]

    def lows(self) -> np.ndarray:
        return self.l[: self.i + 1]

    @property
    def last_exit_high(self) -> float:
        n = 10
        return self.h[max(0, self.i - n): self.i + 1].max()

    @property
    def last_exit_low(self) -> float:
        n = 10
        return self.l[max(0, self.i - n): self.i + 1].min()

    def atr(self, n: int = 20) -> float:
        if self.i < n:
            return float(np.nan)
        h, l, c = self.h[self.i - n + 1: self.i + 1], self.l[self.i - n + 1: self.i + 1], self.c[self.i - n: self.i]
        tr = np.maximum(h - l, np.maximum(abs(h - c), abs(l - c)))
        return float(np.nanmean(tr))

    def price(self) -> float:
        return float(self.c[self.i]) if self.i >= 0 else float(self.c[0])

    def equity(self) -> float:
        px = self.price()
        return self.cash + self.pos * self.mult * (px - self.entry_price if self.pos else 0.0)

    def margin_used(self) -> float:
        return abs(self.pos) * self.mult * self.price() * self.margin_rate

    def stats(self) -> dict:
        eq = np.array(self.equity_curve) if self.equity_curve else np.array([self.eq0])
        peak = np.maximum.accumulate(eq)
        dd = float((eq / peak - 1).min() * 100) if len(eq) else 0.0
        closed = [t.pnl for t in self.trades if abs(t.pnl) > 1e-9]   # 只有平仓笔有盈亏
        wins = [x for x in closed if x > 0]
        loss = [x for x in closed if x < 0]
        eq = float(self.equity())
        unreal = float((self.price() - self.entry_price) * self.pos * self.mult) if self.pos else 0.0
        return dict(eq0=float(self.eq0), equity=eq, cash=float(self.cash),
                    realized=float(eq - self.eq0 - unreal),   # 口径统一：权益 − 本金 − 浮盈
                    unrealized=unreal, ret=float(eq / self.eq0 - 1),
                    mdd=dd, margin=float(self.margin_used()),
                    n_trade=len(self.trades), n_close=len(closed),
                    win_rate=float(len(wins) / max(1, len(closed)) * 100),
                    pf=float(sum(wins) / -sum(loss)) if loss and sum(loss) < 0 else float("nan"))

    def state(self, nbars: int = 300) -> dict:
        i = self.i
        lo = max(0, i - nbars + 1)
        bars = [[str(self.dt[k])[:19], float(self.o[k]), float(self.h[k]), float(self.l[k]),
                 float(self.c[k]), float(self.v[k])] for k in range(lo, i + 1)]
        return dict(symbol=self.symbol, name=self.name, prod=self.prod, period=self.period,
                    mult=self.mult, tick=self.tick, fee=self.fee, margin_rate=self.margin_rate,
                    i=i, total=len(self.c), bar=bars[-1] if bars else None, bars=bars,
                    pos=self.pos, entry_price=float(self.entry_price),
                    strategy=self.strategy.name, strategy_label=self.strategy.label, fill=self.fill,
                    orders=[dict(id=o.seq, dt=o.fill_dt, side=o.side, lots=o.lots,
                                 kind=o.kind, price=o.price, offset=o.offset,
                                 status=o.status, fill=o.fill_px, note=o.note)
                            for o in self.order_log[-60:]],
                    positions=self.positions(), max_open=self.max_open(),
                    pending=(None if not self.orders else
                             [dict(side=o.side, lots=o.lots, kind=o.kind, price=o.price, note=o.note)
                              for o in self.orders]),
                    trades=[dict(dt=t.dt, side=t.side, lots=t.lots, price=float(t.price),
                                 fee=float(t.fee), note=t.note, pnl=float(t.pnl))
                            for t in self.trades[-40:]],
                    **self.stats())

    # ---------------- 下单与撮合
    def submit(self, o: Order) -> None:
        if o.offset == "close":
            if self.pos == 0 or np.sign(self.pos) == np.sign(o.side):
                o.status = "rejected"
                self.seq += 1
                o.seq = self.seq
                self.order_log.append(o)
                return
            o.lots = min(o.lots, abs(self.pos))
        self.seq += 1
        o.seq = self.seq
        self.orders.append(o)
        self.order_log.append(o)

    def cancel(self, seq: int) -> bool:
        for o in list(self.orders):
            if o.seq == int(seq):
                o.status = "cancelled"
                self.orders.remove(o)
                return True
        return False

    def positions(self) -> list[dict]:
        if self.pos == 0:
            return []
        px = self.price()
        pnl = (px - self.entry_price) * self.pos * self.mult
        return [dict(symbol=self.symbol, name=self.name, lots=self.pos, avg=float(self.entry_price),
                     price=float(px), pnl=float(pnl), mult=self.mult,
                     margin=float(abs(self.pos) * self.mult * px * self.margin_rate),
                     pnl_pct=float(pnl / (abs(self.pos) * self.entry_price * self.mult) * 100))]

    def max_open(self) -> int:
        px = max(self.price(), 1e-9)
        per = px * self.mult * self.margin_rate
        if per <= 0:
            return 0
        avail = max(0.0, self.equity() - self.margin_used() - abs(self.pos) * 0)
        return int(max(0, min(avail * 0.85, self.cash * 0.9) // per))

    def _fill(self, o: Order, px: float, dt: str, note: str = "") -> None:
        o.status = "filled"
        o.fill_px = px
        o.fill_dt = dt
        sl = max(1, int(round(self.tick * 1.0 / max(self.tick, 1e-9)))) * self.tick
        fill = px + o.side * sl                       # 1 tick 滑点
        fee = self.fee * o.lots
        pnl = 0.0
        if self.pos != 0 and np.sign(self.pos) != np.sign(o.side):
            close_lots = min(abs(self.pos), o.lots)
            pnl = (fill - self.entry_price) * np.sign(self.pos) * close_lots * self.mult - fee
            self.realized += pnl
            newpos = self.pos + o.side * o.lots
            if np.sign(newpos) == np.sign(self.pos) and newpos != 0:
                pass
            elif newpos != 0:
                self.entry_price = fill
            self.pos = newpos
        else:
            if self.pos == 0:
                self.entry_price = fill
                self.units = 1
            else:                                      # 同向加仓：均价 + 单位数
                tot = abs(self.pos) + o.lots
                self.entry_price = (self.entry_price * abs(self.pos) + fill * o.lots) / tot
                self.units += 1
            self.pos += o.side * o.lots
        if self.pos == 0:
            self.units = 0
        self.cash -= fee
        self.trades.append(Trade(self.i, dt, self.symbol, o.side, o.lots, fill, fee,
                                 note or o.note, pnl))

    def step(self) -> bool:
        if self.i + 1 >= len(self.c):
            return False
        self.i += 1
        dt = str(self.dt[self.i])[:19]
        # 1) 撮合：市价单按本 bar 开盘；限价单看是否触价
        keep = []
        for o in self.orders:
            if o.kind == "market" or (o.kind == "close"):
                self._fill(o, float(self.o[self.i]), dt)
            elif o.kind == "limit" and o.price is not None:
                if o.side > 0 and self.l[self.i] <= o.price:
                    self._fill(o, min(float(self.o[self.i]), float(o.price)), dt)
                elif o.side < 0 and self.h[self.i] >= o.price:
                    self._fill(o, max(float(self.o[self.i]), float(o.price)), dt)
                else:
                    keep.append(o)
        self.orders = keep
        # 2) 盯市
        self.equity_curve.append(self.equity())
        # 3) 策略（arm 之前不交易）
        if self.i >= self.trade_from:
            self.strategy.on_bar(self)
        return True

    def reset(self, to: int = -1) -> None:
        """回到起点（to>=0 则快进到第 to 根，含策略）。"""
        self.i = -1
        self.cash = self.eq0
        self.pos = 0
        self.units = 0
        self.entry_price = 0.0
        self.realized = 0.0
        self.orders = []
        self.order_log = []
        self.trades = []
        self.equity_curve = []
        self.seq = 0
        self.trade_from = 0
        if to >= 0:
            for _ in range(to + 1):
                if not self.step():
                    break

    def arm(self, i: int) -> None:
        """把账户清零并「从第 i 根开始交易」（i 之前只走行情、不下单）。"""
        i = int(max(0, min(i, len(self.c) - 1)))
        self.i = i
        self.cash = self.eq0
        self.pos = 0
        self.units = 0
        self.entry_price = 0.0
        self.realized = 0.0
        self.orders = []
        self.order_log = []
        self.trades = []
        self.equity_curve = [self.eq0]
        self.seq = 0
        self.trade_from = i

    def run_to(self, i: int) -> None:
        while self.i < i and self.step():
            pass

    def reset_to(self, i: int) -> None:
        self.reset(int(max(-1, min(i, len(self.c) - 1))))

    def run(self, n: int) -> None:
        for _ in range(n):
            if not self.step():
                break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="AG0")
    ap.add_argument("--period", default="15m", choices=list(D.PERIOD_FILE))
    ap.add_argument("--strategy", default="donchian", choices=list(STRATS))
    ap.add_argument("--bars", type=int, default=800)
    ap.add_argument("--equity", type=float, default=1_000_000)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for r in D.catalog()[:60]:
            print(f"{r['period']:4s} {r['symbol']:10s} {r['bars']:6d}  {r['t0'][:16]} ~ {r['t1'][:16]}")
        return
    eng = Engine(a.symbol, a.period, equity0=a.equity, strat=a.strategy)
    eng.run(a.bars)
    st = eng.stats()
    print(json.dumps(dict(symbol=eng.symbol, period=eng.period, strategy=eng.strategy.label,
                          bars=len(eng.c), i=eng.i, **{k: round(v, 4) if isinstance(v, float) else v
                                                       for k, v in st.items()}), ensure_ascii=False, indent=1))
    for t in eng.trades[-8:]:
        print(f"  {t.dt} {'买' if t.side > 0 else '卖'}{t.lots} @{t.price:,.1f} fee {t.fee:.1f} "
              f"pnl {t.pnl:+,.0f}  {t.note}")


if __name__ == "__main__":
    main()
