"""自动化交易：批量跑策略、可实时节奏运行、写日志与报告数据。

三种用法
    ① 区间回放（默认）：把某段历史「自动交易」一遍，产出净值/成交/统计
        python -m sim.autotrade run --symbol AG0 --period 1d --strategy donchian --from 2015-01-01
    ② 全策略扫描：多品种 × 多策略 × 参数，出排名表
        python -m sim.autotrade scan --period 1d --from 2015-01-01 --symbols AG,CU,AL,ZN,AU,RB,I,M,P,SR
    ③ 实时节奏（真·跑一段时间）：按 wall-clock 每 N 秒推进一根，追加日志
        python -m sim.autotrade live --symbol AG0 --period 15m --strategy donchian --pace 30 --minutes 60
产出
    sim/out/auto/<tag>/{summary.json, equity.csv, trades.csv, scan.csv}
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sim import data as D
from sim import strategies as St
from sim.engine import Engine

OUT = Path(__file__).parent / "out" / "auto"
OUT.mkdir(parents=True, exist_ok=True)


def daily_equity(eng: Engine) -> pd.Series:
    """把逐 bar 权益转成日频收益率。"""
    eq = pd.Series(eng.equity_curve, index=pd.to_datetime([str(x)[:19] for x in eng.dt[eng.trade_from:eng.i + 1]]))
    eq = eq[~eq.index.duplicated(keep="last")]
    day = eq.resample("1D").last().dropna()
    return day.pct_change().dropna()


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    if not len(r):
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else 0
    mdd = float((eq / eq.cummax() - 1).min())
    sd = float(r.std() * np.sqrt(252))
    return dict(days=len(r), cagr=cagr * 100, vol=sd * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=float(r.mean() / r.std() * np.sqrt(252)) if r.std() else np.nan,
                hit=float((r > 0).mean() * 100), total=float((eq.iloc[-1] - 1) * 100))


def run_range(symbol: str, period: str, strategy: str, params: dict, d0: str, d1: str,
              equity: float = 1e6, sizing: str = "risk", risk: float = 0.01) -> dict:
    # 日线用自建复权连续（消除换月跳空）；分钟线用原始合约
    df = D.load_bars_adj(symbol) if period == "1d" else D.load_bars(symbol, period)
    t0, t1 = pd.Timestamp(d0), pd.Timestamp(d1)
    idx = df.index[(df.dt >= t0) & (df.dt <= t1)]
    if len(idx) < 30:
        return dict(symbol=symbol, strategy=strategy, error="样本不足")
    i0, i1 = int(idx[0]), int(idx[-1])
    eng = Engine(symbol, period, bars=df, equity0=equity,
                 strat=St.make(strategy, sizing=sizing, risk=risk, **params))
    eng.arm(max(0, i0 - 1))
    eng.run_to(i1)
    r = daily_equity(eng)
    m = metrics(r)
    return dict(symbol=symbol, period=period, strategy=strategy, params=params,
                **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in m.items()},
                n_trade=len(eng.trades), n_close=eng.stats()["n_close"],
                win_rate=eng.stats()["win_rate"],
                pf=None if not np.isfinite(eng.stats()["pf"]) else eng.stats()["pf"],
                equity_curve={str(k.date()): float(v) for k, v in (1 + r).cumprod().items()},
                trades=[dict(dt=t.dt, side=t.side, lots=t.lots, price=t.price, pnl=t.pnl, note=t.note)
                        for t in eng.trades])


def portfolio(results: list[dict]) -> dict:
    """等权组合：每个品种的日收益取平均。"""
    rs = []
    for r in results:
        if "equity_curve" in r and not r.get("error"):
            s = pd.Series(r["equity_curve"])
            s.index = pd.to_datetime(s.index)
            rs.append(s.pct_change().dropna())
    if not rs:
        return {}
    R = pd.concat(rs, axis=1).fillna(0.0)
    p = R.mean(axis=1)
    return dict(metrics=metrics(p), n_symbols=len(rs),
                equity_curve={str(k.date()): float(v) for k, v in (1 + p).cumprod().items()},
                yearly={str(k): float(v * 100) for k, v in ((1 + p).groupby(p.index.year).prod() - 1).items()})


def cmd_run(a):
    tag = a.tag or f"{a.symbol}_{a.period}_{a.strategy}"
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    r = run_range(a.symbol, a.period, a.strategy, json.loads(a.params or "{}"), a.__dict__["from"], a.to,
                  a.equity, a.sizing, a.risk)
    (d / "summary.json").write_text(json.dumps({k: v for k, v in r.items() if k not in ("equity_curve", "trades")},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    pd.Series(r["equity_curve"]).to_csv(d / "equity.csv", header=["equity"])
    pd.DataFrame(r["trades"]).to_csv(d / "trades.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({k: v for k, v in r.items() if k not in ("equity_curve", "trades")}, ensure_ascii=False, indent=1))
    print(f"-> {d}")


def cmd_scan(a):
    tag = a.tag or f"scan_{a.period}_{a.__dict__['from']}_{a.to}"
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    syms = [s.strip() for s in a.symbols.split(",") if s.strip()]
    grid = St.default_grid()
    rows, per_strategy = [], {}
    for name, kw in grid:
        if a.period == "1d" and name == "orb":
            continue                       # 日线没有日内开盘区间，跳过
        res = []
        for sym in syms:
            try:
                r = run_range(sym, a.period, name, kw, a.__dict__["from"], a.to, a.equity, a.sizing, a.risk)
            except Exception as e:                                     # noqa: BLE001
                print(f"  [skip] {sym} {name} {kw}: {e}")
                continue
            if r.get("error"):
                continue
            res.append(r)
        if not res:
            continue
        P = portfolio(res)
        per_strategy[f"{name}{kw}"] = dict(params=kw, strategy=name, **P["metrics"],
                                           n_symbols=P["n_symbols"], per_symbol=[
                                               dict(symbol=x["symbol"], **{k: x[k] for k in
                                                    ("cagr", "mdd", "calmar", "n_trade", "win_rate", "pf")})
                                               for x in res])
        m = per_strategy[f"{name}{kw}"]
        rows.append(dict(strategy=name, params=json.dumps(kw, ensure_ascii=False), symbols=len(res),
                         cagr=m["cagr"], vol=m["vol"], mdd=m["mdd"], calmar=m["calmar"],
                         sharpe=m["sharpe"], hit=m["hit"], total=m.get("total", np.nan)))
        print(f"{name:9s} {str(kw):26s} 品种 {len(res):2d} 年化 {m['cagr']:6.2f}% "
              f"回撤 {m['mdd']:6.2f}% Calmar {m['calmar']:5.2f} 胜率 {m['hit']:.1f}%")
    S = pd.DataFrame(rows).sort_values("calmar", ascending=False)
    S.to_csv(d / "scan.csv", index=False, encoding="utf-8-sig")
    (d / "scan.json").write_text(json.dumps(per_strategy, ensure_ascii=False, indent=1, default=str),
                                 encoding="utf-8")
    print(f"-> {d}")


def cmd_live(a):
    """按真实节奏推进（每 pace 秒一根），把成交/权益追加到日志。"""
    tag = a.tag or f"live_{a.symbol}_{a.strategy}"
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    eng = Engine(a.symbol, a.period, equity0=a.equity, strat=St.make(a.strategy, **json.loads(a.params or "{}")))
    df = eng.df
    i0 = int(df.index[df.dt >= pd.Timestamp(a.__dict__["from"])][0]) if a.__dict__["from"] else 0
    eng.arm(i0)
    jl = (d / "journal.csv")
    if not jl.exists():
        jl.write_text("time,bar_dt,equity,pos,price\n", encoding="utf-8")
    t_end = time.time() + a.minutes * 60
    n = 0
    print(f"[live] {a.symbol} {a.period} {a.strategy} 每 {a.pace}s 一根，跑 {a.minutes} 分钟 → {jl}")
    while time.time() < t_end:
        if not eng.step():
            print("[live] 数据到底了"); break
        with open(jl, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{eng.dt[eng.i]},{eng.equity():.2f},{eng.pos},{eng.price():.4f}\n")
        n += 1
        if n % 10 == 0:
            s = eng.stats()
            print(f"  {str(eng.dt[eng.i])[:16]} 权益 {s['equity']:,.0f} 持仓 {eng.pos} 成交 {s['n_trade']}")
        time.sleep(a.pace)
    s = eng.stats()
    (d / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[live] 结束：权益 {s['equity']:,.0f} 收益 {s['ret'] * 100:+.2f}% 成交 {s['n_trade']} 笔 → {d}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "scan", "live"):
        p = sub.add_parser(name)
        p.add_argument("--symbol", default="AG0")
        p.add_argument("--symbols", default="AG0,CU0,AL0,ZN0,AU0,RB0,I0,M0,P0,SR0")
        p.add_argument("--period", default="1d")
        p.add_argument("--strategy", default="donchian")
        p.add_argument("--params", default="{}")
        p.add_argument("--from", dest="from", default="2015-01-01")
        p.add_argument("--to", default="2026-11-27")
        p.add_argument("--equity", type=float, default=1_000_000)
        p.add_argument("--sizing", default="risk", choices=["fixed", "risk"])
        p.add_argument("--risk", type=float, default=0.01)
        p.add_argument("--tag", default="")
        p.add_argument("--pace", type=float, default=30)
        p.add_argument("--minutes", type=float, default=60)
    a = ap.parse_args()
    {"run": cmd_run, "scan": cmd_scan, "live": cmd_live}[a.cmd](a)


if __name__ == "__main__":
    main()
