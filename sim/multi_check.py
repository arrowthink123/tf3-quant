"""多品种组合账户：自检 + 对照（2026-12-07）。

三件事
    1. **一致性**：单标的引擎（sim/engine.py）与多品种引擎（sim/multi.py）在同一个品种上
       必须逐笔一致 —— 证明多品种只是「多了账户与时间轴」，没有偷偷改撮合；
    2. **对照**：10 个品种「各自 100 万、独立记账、等权合并」（12-07 扫描的口径）
       与「1000 万一个共享账户」的差异有多大；
    3. **性能与覆盖**：一次跑 2000+ 个交易日 × 10 品种要多久；15 分钟周期能不能跑。

产出：sim/out/multi_check.json（报告 sim/multi_report.py 读它）
用法：python -m sim.multi_check
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from sim import data as D                     # noqa: E402
from sim import strategies as St               # noqa: E402
from sim.engine import Engine                  # noqa: E402
from sim.multi import MultiEngine              # noqa: E402

OUT = BASE / "sim" / "out"
OUT.mkdir(parents=True, exist_ok=True)
SY10 = ["AG0", "CU0", "AL0", "ZN0", "AU0", "RB0", "I0", "M0", "P0", "SR0"]
RES: dict = {}


def say(*a):
    print(*a, flush=True)


def perf_from_curve(c: np.ndarray, eq0: float) -> dict:
    eq = pd.Series(c, dtype=float)
    yrs = len(eq) / 252
    tot = eq.iloc[-1] / eq0 - 1
    return dict(total=tot * 100, cagr=((1 + tot) ** (1 / yrs) - 1) * 100,
                mdd=float((eq / eq.cummax() - 1).min() * 100),
                vol=float(eq.pct_change().std() * np.sqrt(252) * 100))


# ---------------------------------------------------------------- 1) 一致性
def check_same() -> dict:
    out = {}
    for sym, add in (("RB0", 1), ("AG0", 0)):
        kw = dict(n=20, k=3, add=add)
        df = D.load_bars_adj(sym, "1d")
        e = Engine(sym, "1d", bars=df, equity0=1_000_000, strat=St.make("atrchan", **kw))
        e.arm(max(0, len(df) - 1900))
        while e.step():
            pass
        me = MultiEngine([sym], "1d", 1_000_000, "atrchan", kw)
        me.arm(max(0, me.T - 1900))
        while me.step():
            pass
        a = e.stats()
        b = me.stats()
        same = (abs(a["equity"] - b["equity"]) < 1e-6 and len(e.trades) == len(me.trades)
                and abs(a["mdd"] - b["mdd"]) < 1e-9)
        px = [(t.dt, t.side, t.lots, round(t.price, 6)) for t in e.trades[:200]]
        py = [(t.dt, t.side, t.lots, round(t.price, 6)) for t in me.trades[:200]]
        out[sym] = dict(add=add, bars=1900, single=dict(trades=len(e.trades), **{k: a[k] for k in
                    ("equity", "ret", "mdd", "win_rate", "realized", "unrealized")}),
                    multi=dict(trades=len(me.trades), **{k: b[k] for k in
                    ("equity", "ret", "mdd", "win_rate", "realized", "unrealized")}),
                    identical=bool(same and px == py))
        say(f"[1] {sym} add={add}: 单标的 {len(e.trades)} 笔 / 多品种 {len(me.trades)} 笔 → "
            f"{'逐笔完全一致' if out[sym]['identical'] else '不一致！'}")
    return out


# ---------------------------------------------------------------- 2) 独立 vs 共享
def compare_account() -> dict:
    out = {}
    for add in (0, 1):
        curves = {}
        for s in SY10:
            df = D.load_bars_adj(s, "1d")
            e = Engine(s, "1d", bars=df, equity0=1_000_000,
                       strat=St.make("atrchan", n=20, k=3, add=add))
            e.arm(max(0, len(df) - 2060))
            while e.step():
                pass
            n = len(e.equity_curve)
            idx = pd.DatetimeIndex(df["dt"].iloc[len(df) - n:])
            curves[s] = pd.Series(e.equity_curve, index=idx)
        C = pd.DataFrame(curves).dropna(how="all")
        eq = pd.Series(C.mean(axis=1).to_numpy(), index=C.index)
        t0 = time.time()
        me = MultiEngine(SY10, "1d", 10_000_000, "atrchan", dict(n=20, k=3, add=add))
        me.arm(max(0, me.T - 2060))
        while me.step():
            pass
        secs = time.time() - t0
        s = me.stats()
        out[add] = dict(
            separate=perf_from_curve(eq.to_numpy(), 1_000_000),
            shared=dict(total=s["ret"] * 100, mdd=s["mdd"],
                        cagr=((1 + s["ret"]) ** (252 / max(1, me.t + 1 - me.trade_from)) - 1) * 100,
                        vol=perf_from_curve(np.array(me.equity_curve), me.equity0)["vol"],
                        trades=s["n_trade"], risk_deg=s["risk_deg"], margin=s["margin"],
                        win_rate=s["win_rate"], pf=s["pf"]),
            days=int(me.t + 1 - me.trade_from), secs=round(secs, 1), per_day=round(len(SY10) / max(secs, 1e-9), 1))
        say(f"[2] add={add}: 独立账户 total {out[add]['separate']['total']:.2f}% "
            f"mdd {out[add]['separate']['mdd']:.2f}% ｜ 共享账户 total {out[add]['shared']['total']:.2f}% "
            f"mdd {out[add]['shared']['mdd']:.2f}% （{secs:.1f}s）")
    return out


# ---------------------------------------------------------------- 3) 15 分钟 / 性能
def check_15m() -> dict:
    t0 = time.time()
    me = MultiEngine(["AG0", "RB0", "CU0"], "15m", 1_000_000, "donchian", dict(n=20, add=1))
    me.arm(max(0, me.T - 1500))
    while me.step():
        pass
    s = me.stats()
    secs = time.time() - t0
    say(f"[3] 15m 三品种：时间轴 {me.T:,} 点，末段 1500 点用 {secs:.1f}s，"
        f"收益 {s['ret'] * 100:+.2f}% 回撤 {s['mdd']:.2f}% 成交 {s['n_trade']}")
    return dict(T=int(me.T), bars_run=1500, secs=round(secs, 1), ret=s["ret"] * 100,
                mdd=s["mdd"], trades=s["n_trade"],
                t0=str(me.time[0].date()), t1=str(me.time[-1].date()),
                legs={k: int(len(v.c)) for k, v in me.legs.items()})


def main() -> dict:
    RES["same"] = check_same()
    RES["account"] = compare_account()
    RES["m15"] = check_15m()
    RES["symbols10"] = SY10
    RES["generated"] = time.strftime("%Y-%m-%d %H:%M")
    (OUT / "multi_check.json").write_text(json.dumps(RES, ensure_ascii=False, indent=1, default=str),
                                          encoding="utf-8")
    say(f"-> {OUT / 'multi_check.json'}")
    return RES


if __name__ == "__main__":
    main()
