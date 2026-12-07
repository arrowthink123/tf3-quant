"""多品种组合账户回放引擎（2026-12-07）：一条时间轴、N 个品种、一个账户。

与 `sim/engine.py`（单标的）的区别
    * **共享资金**：现金、保证金、权益只有一份；任意品种下单都扣同一个账户；
    * **一条时间轴**：把所有品种的 bar 时间取并集逐点推进，某品种当天没数据就沿用上一价；
    * **组合级统计**：组合净值曲线、风险度、跨品种浮盈/占用、逐日盯市；
    * **策略复用**：`sim/strategies.py` 的 8 个策略原样可用（给每个品种挂一个 LegView）。

策略看到的 `eng` 是 LegView：只有本品种的 K 线，但 `equity()` 给的是「组合权益 ÷ 品种数」
（等风险预算，避免每个品种都用全部权益去做仓位）。

用法
    python -m sim.multi --list
    python -m sim.multi --symbols AG0,RB0,CU0,MA0 --period 1d --strategy atrchan --params n=20,k=3,add=1 --bars 500
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sim import data as D
from sim.engine import Order, Trade

SPECS = D.products()

# 默认组合：趋势腿在跑的 20 个品种里挑流动性最好的 10 个
DEFAULT = ["AG0", "CU0", "AL0", "RB0", "I0", "MA0", "TA0", "P0", "Y0", "SR0"]


@dataclass
class Leg:
    symbol: str
    period: str
    df: pd.DataFrame
    name: str
    prod: str
    mult: float
    tick: float
    fee: float
    margin_rate: float
    o: np.ndarray = field(init=False)
    h: np.ndarray = field(init=False)
    l: np.ndarray = field(init=False)
    c: np.ndarray = field(init=False)
    v: np.ndarray = field(init=False)
    dt: list = field(init=False)
    i: int = -1
    lots: float = 0.0
    avg: float = 0.0
    units: int = 0
    orders: list = field(default_factory=list)
    strategy: object = None
    realized: float = 0.0

    def __post_init__(self):
        d = self.df
        self.o = d["o"].to_numpy(float)
        self.h = d["h"].to_numpy(float)
        self.l = d["l"].to_numpy(float)
        self.c = d["c"].to_numpy(float)
        self.v = d["v"].to_numpy(float)
        self.dt = d["dt"].tolist()

    # ---- 兼容 strategies.py 的接口
    @property
    def pos_lots(self) -> float:
        return self.lots

    @property
    def entry_price(self) -> float:
        return self.avg

    def closes(self):
        return self.c[: self.i + 1]

    def highs(self):
        return self.h[: self.i + 1]

    def lows(self):
        return self.l[: self.i + 1]

    @property
    def last_exit_high(self) -> float:
        n = 10
        return float(self.h[max(0, self.i - n): self.i + 1].max())

    @property
    def last_exit_low(self) -> float:
        n = 10
        return float(self.l[max(0, self.i - n): self.i + 1].min())

    def price(self) -> float:
        return float(self.c[self.i]) if self.i >= 0 else float(self.c[0])

    def atr(self, n: int = 20) -> float:
        if self.i < n:
            return float("nan")
        h, l, c = self.h[self.i - n + 1: self.i + 1], self.l[self.i - n + 1: self.i + 1], self.c[self.i - n: self.i]
        tr = np.maximum(h - l, np.maximum(abs(h - c), abs(l - c)))
        return float(np.nanmean(tr))

    def submit(self, o: Order) -> None:            # 由 MultiEngine 覆盖注入
        raise RuntimeError("LegView 未绑定账户")

    def equity(self) -> float:                     # 由 MultiEngine 覆盖注入
        raise RuntimeError("LegView 未绑定账户")


class MultiEngine:
    def __init__(self, symbols: list[str], period: str = "1d", equity0: float = 1_000_000.0,
                 strat: str = "none", params: dict | None = None, adj: bool = True,
                 max_margin: float = 0.85, frames: dict[str, pd.DataFrame] | None = None):
        self.equity0 = float(equity0)
        self.cash = float(equity0)
        self.period = period
        self.legs: dict[str, Leg] = {}
        self.curves: list[float] = []
        self.trades: list[Trade] = []
        self.order_log: list[Order] = []
        self.seq = 0
        self.t = -1
        self.trade_from = 0
        self.max_margin = float(max_margin)
        self._orders: list[tuple[Leg, Order]] = []
        self._last_i: dict[str, int] = {}

        loader = D.load_bars_adj if (adj and period == "1d") else D.load_bars
        for s in symbols:
            s = s.strip().upper()
            if not s:
                continue
            try:
                if frames is not None:                 # 测试 / 自带数据：直接给 DataFrame
                    df = frames[s]
                else:
                    df = loader(s, period) if adj else D.load_bars(s, period)
            except Exception as e:                                  # noqa: BLE001
                print(f"[multi] skip {s}: {e}")
                continue
            prod = "".join(ch for ch in s if ch.isalpha()).upper()
            sp = SPECS.loc[prod] if prod in SPECS.index else None
            leg = Leg(s, period, df,
                      str(sp["name"]) if sp is not None else prod, prod,
                      float(sp["mult"]) if sp is not None else 10.0,
                      float(sp["tick"]) if sp is not None else 1.0,
                      float(sp["fee"]) if sp is not None else D.DEFAULT_FEE,
                      float(sp["margin"]) if sp is not None else D.DEFAULT_MARGIN)
            leg.submit = lambda o, lg=leg: self.submit(lg, o)        # type: ignore[assignment]
            leg.equity = lambda lg=leg: self.equity() / max(1, len(self.legs) or 1)  # type: ignore[assignment]
            self.legs[s] = leg
        if not self.legs:
            raise SystemExit("没有可用的品种")
        # 统一时间轴
        allt = sorted({t for lg in self.legs.values() for t in lg.dt})
        self.time = pd.Index(pd.to_datetime(allt))
        self.T = len(self.time)
        for lg in self.legs.values():
            lg._pos = np.searchsorted(pd.DatetimeIndex(lg.dt).to_numpy(),
                                      self.time.to_numpy(), side="right") - 1
            lg.i = int(lg._pos[0]) if len(lg._pos) else -1
        self._last_i = {k: lg.i for k, lg in self.legs.items()}
        # 策略
        from sim import strategies as St
        from sim.engine import STRATS
        for lg in self.legs.values():
            if strat in St.REGISTRY:
                lg.strategy = St.make(strat, **(params or {}))
            else:                                  # "none" 等：退到空策略（不交易）
                lg.strategy = STRATS.get(strat, STRATS["none"])
        self.equity_curve = [self.equity0]

    # ------------------------------------------------------------ 账户
    def equity(self) -> float:
        eq = self.cash
        for lg in self.legs.values():
            if lg.lots and lg.i >= 0:
                eq += (lg.c[lg.i] - lg.avg) * lg.lots * lg.mult
        return float(eq)

    def margin(self) -> float:
        m = 0.0
        for lg in self.legs.values():
            if lg.lots and lg.i >= 0:
                m += abs(lg.lots) * lg.c[lg.i] * lg.mult * lg.margin_rate
        return float(m)

    def available(self) -> float:
        return float(self.equity() - self.margin())

    def unrealized(self) -> float:
        return float(sum((lg.c[lg.i] - lg.avg) * lg.lots * lg.mult
                         for lg in self.legs.values() if lg.lots and lg.i >= 0))

    # ------------------------------------------------------------ 下单
    def submit(self, leg: Leg, o: Order) -> None:
        if o.offset == "close":
            if not leg.lots or np.sign(leg.lots) == np.sign(o.side):
                o.status = "rejected"
                o.note = (o.note + " 无仓可平").strip()
                self.seq += 1
                o.seq = self.seq
                self.order_log.append(o)
                return
            o.lots = min(o.lots, abs(leg.lots))
        self.seq += 1
        o.seq = self.seq
        o.symbol = leg.symbol
        self._orders.append((leg, o))
        leg.orders.append(o)
        self.order_log.append(o)

    def cancel(self, seq: int) -> bool:
        for pair in list(self._orders):
            if pair[1].seq == int(seq):
                pair[1].status = "cancelled"
                self._orders.remove(pair)
                pair[0].orders[:] = [x for x in pair[0].orders if x.seq != int(seq)]
                return True
        return False

    def _fill(self, leg: Leg, o: Order, px: float) -> None:
        dt = str(leg.dt[leg.i])[:19]
        slip = leg.tick
        fill = px + o.side * slip
        fee = leg.fee * o.lots
        pnl = 0.0
        if leg.lots and np.sign(leg.lots) != np.sign(o.side):
            close_lots = min(abs(leg.lots), o.lots)
            pnl = (fill - leg.avg) * np.sign(leg.lots) * close_lots * leg.mult - fee
            leg.realized += pnl
            newlot = leg.lots + o.side * o.lots
            if newlot != 0 and np.sign(newlot) != np.sign(leg.lots):
                leg.avg = fill
            leg.lots = newlot
            if leg.lots == 0:
                leg.units = 0
                leg.avg = 0.0
        else:
            if leg.lots == 0:
                leg.avg = fill
                leg.units = 1
            else:
                tot = abs(leg.lots) + o.lots
                leg.avg = (leg.avg * abs(leg.lots) + fill * o.lots) / tot
                leg.units += 1
            leg.lots += o.side * o.lots
        self.cash -= fee
        o.status = "filled"
        o.fill_px = fill
        o.fill_dt = dt
        self.trades.append(Trade(self.t, dt, leg.symbol, o.side, int(o.lots), fill, fee,
                                 o.note, pnl))

    def _check_margin(self, leg: Leg, o: Order, px: float) -> bool:
        after = abs(leg.lots + o.side * o.lots) * px * leg.mult * leg.margin_rate
        now = abs(leg.lots) * px * leg.mult * leg.margin_rate
        add = after - now                                               # 正=多占用，负=释放
        if self.margin() + add > self.equity() * self.max_margin:
            o.status = "rejected"
            o.note = (o.note + " 保证金不足").strip()
            return False
        return True

    # ------------------------------------------------------------ 推进
    def step(self) -> bool:
        if self.t + 1 >= self.T:
            return False
        self.t += 1
        for leg in self.legs.values():
            newi = int(leg._pos[self.t])
            if newi < 0:
                continue
            fresh = newi != self._last_i[leg.symbol]
            leg.i = newi
            if fresh:
                # 先撮合上一根收盘挂的单（本根开盘）
                for o in list(leg.orders):
                    if o.kind in ("market", "close"):
                        if self._check_margin(leg, o, float(leg.o[newi])):
                            self._fill(leg, o, float(leg.o[newi]))
                        leg.orders.remove(o)
                    elif o.kind == "limit" and o.price is not None:
                        hit = (o.side > 0 and leg.l[newi] <= o.price) or \
                              (o.side < 0 and leg.h[newi] >= o.price)
                        if hit:
                            px = min(float(leg.o[newi]), float(o.price)) if o.side > 0 \
                                else max(float(leg.o[newi]), float(o.price))
                            if self._check_margin(leg, o, px):
                                self._fill(leg, o, px)
                            leg.orders.remove(o)
                if self.t >= self.trade_from and leg.strategy is not None:
                    leg.strategy.on_bar(leg)
                self._last_i[leg.symbol] = newi
        self.equity_curve.append(self.equity())
        return True

    def run_to(self, t: int) -> None:
        while self.t < t and self.step():
            pass

    def arm(self, t: int) -> None:
        """从第 t 个时间点开始交易（之前只跑行情）。"""
        t = int(max(0, min(t, self.T - 1)))
        self.t = -1
        self.cash = self.equity0
        self.trades.clear()
        self.order_log.clear()
        self._orders.clear()
        self.equity_curve = [self.equity0]
        for lg in self.legs.values():
            lg.lots = lg.avg = 0.0
            lg.units = 0
            lg.orders.clear()
            lg.realized = 0.0
            lg.i = int(lg._pos[0]) if len(lg._pos) else -1
        self._last_i = {k: lg.i for k, lg in self.legs.items()}
        self.trade_from = t
        while self.t + 1 < t and self.step():
            pass

    # ------------------------------------------------------------ 统计 / 状态
    def stats(self) -> dict:
        eq = pd.Series(self.equity_curve, dtype=float)
        peak = eq.cummax()
        dd = float((eq / peak - 1).min() * 100) if len(eq) else 0.0
        closed = [t.pnl for t in self.trades if abs(t.pnl) > 1e-9]
        wins = [x for x in closed if x > 0]
        loss = [x for x in closed if x < 0]
        cur = float(self.equity())
        return dict(eq0=self.equity0, equity=cur, cash=float(self.cash),
                    realized=float(cur - self.equity0 - self.unrealized()),
                    unrealized=self.unrealized(), ret=float(cur / self.equity0 - 1),
                    mdd=dd, margin=self.margin(), risk_deg=float(self.margin() / cur * 100) if cur else 0.0,
                    avail=self.available(), n_legs=len(self.legs),
                    n_trade=len(self.trades), n_close=len(closed),
                    win_rate=float(len(wins) / max(1, len(closed)) * 100),
                    pf=float(sum(wins) / -sum(loss)) if loss and sum(loss) < 0 else None)

    def positions(self) -> list[dict]:
        out = []
        for lg in self.legs.values():
            if not lg.lots or lg.i < 0:
                continue
            px = lg.c[lg.i]
            pnl = (px - lg.avg) * lg.lots * lg.mult
            out.append(dict(symbol=lg.symbol, name=lg.name, lots=float(lg.lots), avg=float(lg.avg),
                            price=float(px), pnl=float(pnl), mult=lg.mult,
                            margin=float(abs(lg.lots) * lg.mult * px * lg.margin_rate),
                            pnl_pct=float(pnl / (abs(lg.lots) * lg.avg * lg.mult) * 100) if lg.avg else 0.0))
        out.sort(key=lambda r: -abs(r["margin"]))
        return out

    def quotes(self) -> list[dict]:
        out = []
        for lg in self.legs.values():
            if lg.i < 0:
                continue
            px = float(lg.c[lg.i])
            prev = float(lg.c[lg.i - 1]) if lg.i > 0 else px
            out.append(dict(symbol=lg.symbol, name=lg.name, dt=str(lg.dt[lg.i])[:19],
                            last=px, chg=float((px / prev - 1) * 100) if prev else 0.0,
                            lots=float(lg.lots), avg=float(lg.avg),
                            pnl=float((px - lg.avg) * lg.lots * lg.mult) if lg.lots else 0.0,
                            strategy=lg.strategy.name if lg.strategy else "none"))
        return out

    def state(self, focus: str | None = None, nbars: int = 240) -> dict:
        focus = focus if focus in self.legs else next(iter(self.legs))
        lg = self.legs[focus]
        lo = max(0, lg.i - nbars + 1)
        bars = [[str(lg.dt[k])[:19], float(lg.o[k]), float(lg.h[k]), float(lg.l[k]),
                 float(lg.c[k]), float(lg.v[k])] for k in range(lo, lg.i + 1)]
        # 净值曲线：从「开始交易那一点」起（之前是热身，全部平线），最多 1000 点
        eq = pd.Series(self.equity_curve[1:], dtype=float,
                       index=self.time[: len(self.equity_curve) - 1])
        i0 = min(max(0, self.trade_from), max(0, len(eq) - 1))
        eq = eq.iloc[i0:]
        step = max(1, len(eq) // 1000)
        return dict(t=self.t, total=self.T, dt=str(self.time[min(self.t, self.T - 1)])[:19],
                    focus=focus, symbols=list(self.legs), period=self.period,
                    tick=lg.tick, mult=lg.mult, name=lg.name,
                    bar=bars[-1] if bars else None, bars=bars,
                    quotes=self.quotes(), positions=self.positions(),
                    orders=[dict(id=o.seq, symbol=getattr(o, "symbol", ""), dt=o.fill_dt,
                                 side=o.side, lots=int(o.lots), kind=o.kind, price=o.price,
                                 offset=o.offset, status=o.status, fill=o.fill_px, note=o.note)
                            for o in self.order_log[-80:]],
                    pending=[dict(id=o.seq, symbol=getattr(o, "symbol", ""), side=o.side,
                                  lots=int(o.lots), kind=o.kind, price=o.price, note=o.note)
                             for _, o in self._orders],
                    trades=[dict(dt=t.dt, symbol=t.symbol, side=t.side, lots=t.lots,
                                 price=float(t.price), fee=float(t.fee), note=t.note,
                                 pnl=float(t.pnl)) for t in self.trades[-50:]],
                    curve=[[str(d)[:10], round(float(v), 2)] for d, v in eq.iloc[::step].items()],
                    **self.stats())

    def max_open(self, symbol: str) -> int:
        lg = self.legs.get(symbol)
        if lg is None or lg.i < 0:
            return 0
        per = lg.c[lg.i] * lg.mult * lg.margin_rate
        if per <= 0:
            return 0
        return int(max(0, self.available() * 0.85 // per))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(DEFAULT))
    ap.add_argument("--period", default="1d")
    ap.add_argument("--strategy", default="atrchan")
    ap.add_argument("--params", default="")
    ap.add_argument("--equity", type=float, default=1_000_000)
    ap.add_argument("--bars", type=int, default=500)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for r in D.catalog():
            print(f"{r['period']:4s} {r['symbol']:10s} {r['bars']:6d}  {r['t0'][:10]} ~ {r['t1'][:10]}")
        return
    params = {}
    for kv in [x for x in a.params.split(",") if x.strip()]:
        k, v = kv.split("=")
        try:
            params[k.strip()] = float(v) if ("." in v or "e" in v.lower()) else int(v)
        except ValueError:
            params[k.strip()] = v
    me = MultiEngine(a.symbols.split(","), a.period, a.equity, a.strategy, params)
    me.arm(max(0, me.T - a.bars))
    print(f"时间轴 {me.T} 点（{me.time[0].date()} ~ {me.time[-1].date()}），{len(me.legs)} 个品种")
    while me.step():
        pass
    st = me.stats()
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()},
                     ensure_ascii=False, indent=1))
    for r in me.positions():
        print(f"  {r['symbol']:6s} {r['lots']:+5.0f} 手  均价 {r['avg']:9.1f}  现价 {r['price']:9.1f}  "
              f"浮盈 {r['pnl']:+10,.0f}  占用 {r['margin']:9,.0f}")
    print(f"成交 {len(me.trades)} 笔")


if __name__ == "__main__":
    main()
