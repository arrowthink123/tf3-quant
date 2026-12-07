"""把严格套利账本接入每日订单票据 / 目标持仓。

套利腿是“组合单”：期权两腿 + 期货一腿，必须同向同步成交；CTP 没有原生期权组合单，
所以票据里标 `all_or_none=True`，由 OMS 逐腿报、失败则整单回滚。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config as C

ARB_TRADES = C.ROOT / "arb" / "out" / "trades_cr.csv"
LIVE = C.OUT / "live"


def load() -> pd.DataFrame:
    t = pd.read_csv(ARB_TRADES, parse_dates=["entry", "expiry"])
    return t


def legs_of(r) -> list[tuple[str, int]]:
    """返回 (合约, 数量)；期权数量按 n 手，期货 1 手。"""
    if r["kind"] == "conversion":
        return [(r["c_contract"], int(r["n"])), (r["p_contract"], -int(r["n"])),
                (r["fut_contract"], -1)]
    return [(r["c_contract"], -int(r["n"])), (r["p_contract"], int(r["n"])),
            (r["fut_contract"], +1)]


def tickets(date: str | pd.Timestamp) -> dict:
    d = pd.Timestamp(date)
    t = load()
    entries = t[t["entry"] == d]
    exits = t[t["expiry"] == d]
    active = t[(t["entry"] <= d) & (t["expiry"] >= d)]
    orders = []
    for r in entries.itertuples(index=False):
        orders.append(dict(
            book="arb", action="open", tid=int(r.tid), product=r.prod,
            kind=r.kind, entry=str(r.entry.date()), expiry=str(r.expiry.date()),
            K=r.K, edge=r.edge, net=r.net, margin0=r.margin0,
            legs="|".join(f"{c}:{q}" for c, q in legs_of(r._asdict() if hasattr(r, "_asdict") else r)),
            all_or_none=True,
            note="期权两腿+期货一腿；CTP 无原生组合单，逐腿报+失败回滚",
        ))
    for r in exits.itertuples(index=False):
        orders.append(dict(
            book="arb", action="close", tid=int(r.tid), product=r.prod,
            kind=r.kind, expiry=str(r.expiry.date()),
            legs="|".join(f"{c}:{-q}" for c, q in
                          legs_of(r._asdict() if hasattr(r, "_asdict") else r)),
            all_or_none=True, note="到期/了结：期权按内在价值现金交割，期货平仓",
        ))
    pos = []
    for r in active.itertuples(index=False):
        pos.append(dict(tid=int(r.tid), product=r.prod, kind=r.kind, K=r.K,
                        expiry=str(r.expiry.date()), legs=legs_of(r._asdict() if hasattr(r, "_asdict") else r),
                        margin0=r.margin0, edge=r.edge))
    return dict(date=str(d.date()), book="arb", orders=orders, positions=pos,
                n_active=len(pos), margin=float(sum(p["margin0"] for p in pos)))


def main(date: str) -> None:
    LIVE.mkdir(parents=True, exist_ok=True)
    t = tickets(date)
    p = LIVE / f"arb_targets_{pd.Timestamp(date):%Y%m%d}.json"
    p.write_text(json.dumps(t, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"{date} 套利：新开 {sum(o['action']=='open' for o in t['orders'])} / "
          f"平仓 {sum(o['action']=='close' for o in t['orders'])} / "
          f"在场 {t['n_active']} 包 / 保证金 {t['margin']/1e4:.0f} 万")
    print(p)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "2026-10-30")
