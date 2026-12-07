"""跑止盈止损/移仓四组对比。"""
from __future__ import annotations
from pathlib import Path

import pickle
import time

import pandas as pd

import gated
import eod_mtm

OUT = __import__("pathlib").Path(__file__).resolve().parents[1] / "integrated" / "out"
VARIANTS = {
    "base": dict(use_tpsl=False, time_stop=None, roll=False),
    "tpsl": dict(tp_credit=0.5, sl_credit=2.0, tp_debit=1.0, sl_debit=0.5,
                 time_stop=None, roll=False, cooldown=5),
    "tpsl_time": dict(tp_credit=0.5, sl_credit=2.0, tp_debit=1.0, sl_debit=0.5,
                      time_stop=21, roll=False, cooldown=5),
    "tpsl_roll": dict(tp_credit=0.5, sl_credit=2.0, tp_debit=1.0, sl_debit=0.5,
                      time_stop=21, roll=True, cooldown=5),
    "tp_only": dict(tp_credit=0.5, sl_credit=99, tp_debit=1.0, sl_debit=99,
                    time_stop=None, roll=False, cooldown=5),
    "hold5": dict(use_tpsl=False, max_hold=5, cooldown=5),
    "hold10": dict(use_tpsl=False, max_hold=10, cooldown=5),
    "hold20": dict(use_tpsl=False, max_hold=20, cooldown=5),
    "sl_only": dict(tp_credit=99, sl_credit=2.0, tp_debit=99, sl_debit=0.5,
                    time_stop=None, roll=False, cooldown=5),
    "tpsl_loose": dict(tp_credit=0.5, sl_credit=5.0, tp_debit=1.0, sl_debit=1.0,
                       time_stop=None, roll=False, cooldown=5),
}


def main():
    D = pickle.load(open(OUT / "gated_input.pkl", "rb"))
    for name, kw in VARIANTS.items():
        if (OUT / f"mtm_{name}.pkl").exists():
            print("skip", name, flush=True)
            continue
        t0 = time.time()
        daily, trades = {}, []
        for p in D["universe"]:
            ch, st = D["chain"][p], D["state"][p].copy()
            if ch.empty or st.empty:
                continue
            start = st["rv_iv_fc"].first_valid_index()
            if start is None:
                continue
            st = st[st.index >= start]
            st["rv_iv"] = st["rv_iv_fc"]
            st = st.dropna(subset=["rv_iv"]).reset_index()
            ch = ch[ch["date"].isin(st["date"])]
            if len(st) < 200:
                continue
            try:
                res = eod_mtm.run(eod_mtm.SLEEVES, ch, st, cfg=gated.REG[p], **kw)
            except Exception as e:                                     # noqa: BLE001
                print(f"  {p} FAIL {type(e).__name__}: {str(e)[:70]}", flush=True)
                continue
            for c in res["daily"].columns:
                daily[f"{p}|{c.split(' ')[0]}"] = res["daily"][c]
            if len(res["trades"]):
                trades.append(res["trades"].assign(product=p))
            print(f"  [{name}] {p} {len(res['trades']):4d} 笔 · {time.time()-t0:.0f}s", flush=True)
        P = pd.DataFrame(daily).fillna(0.0)
        T = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
        pickle.dump(dict(daily=P, trades=T), open(OUT / f"mtm_{name}.pkl", "wb"))
        print(f"[{name}] {P.shape} · 交易 {len(T)} · {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
