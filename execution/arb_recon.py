"""套利票据覆盖/对账：每笔 arb trade 必须有且仅有一次开仓、一次平仓票据。"""
from __future__ import annotations

import json

import pandas as pd

from . import arb_book, config as C

OUT = C.OUT / "live"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t = arb_book.load()
    opens = pd.Series(0, index=t["tid"])
    closes = pd.Series(0, index=t["tid"])
    leg_bad = 0
    for d in pd.DatetimeIndex(sorted(set(t["entry"]) | set(t["expiry"]))):
        j = arb_book.tickets(d)
        for o in j["orders"]:
            if o["action"] == "open":
                opens[o["tid"]] += 1
            elif o["action"] == "close":
                closes[o["tid"]] += 1
            if not o.get("legs"):
                leg_bad += 1
    s = dict(trades=int(len(t)), open_tickets=int(opens.sum()),
             close_tickets=int(closes.sum()),
             open_once=int((opens == 1).all()),
             close_once=int((closes == 1).all()),
             leg_bad=int(leg_bad),
             margin_total=float(t["margin0"].sum()),
             note="每笔套利包在 entry 日开仓、expiry 日平仓；CTP 逐腿报，all_or_none")
    (OUT / "arb_recon.json").write_text(json.dumps(s, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
