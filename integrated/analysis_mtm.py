"""止盈止损/移仓四组对比。"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as B
import data

OUT = Path(__file__).resolve().parents[1] / "integrated" / "out"
EQ = 10_000_000.0


def main():
    GA = pickle.load(open(OUT / "gated_analysis.pkl", "rb"))
    caps = GA["caps"]
    st = data.load_state()
    fcl = pd.read_parquet(OUT / "fc.parquet"); fcl["date"] = pd.to_datetime(fcl["date"])
    fcw = fcl.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
    rvl = (fcw / fcw.rolling(52, min_periods=20).median()).clip(0.2, 3)

    res = {}
    for name in ["base", "hold5", "hold10", "hold20", "tpsl", "tp_only", "sl_only", "tpsl_time", "tpsl_roll", "tpsl_loose"]:
        d = pickle.load(open(OUT / f"mtm_{name}.pkl", "rb"))
        D = d["daily"]
        cols = [c for c in D.columns if not c.split("|")[1].startswith("I")]
        D = D[cols]
        T = d["trades"]
        if len(T):
            T = T[T["sleeve"].str.split(" ").str[0].str.startswith("I") == False].copy()
        caps2 = caps.reindex(cols).fillna(EQ / 300)
        R = D.div(caps2, axis=1).fillna(0)
        W = B.build_weights(R, D, st, fcl, K=10, n_s=4, use_fc=True, w_v=0.5,
                            w_s=1.0, w_sv=0.0, w_ss=0.5, w_act=0.2)
        port = B.run(D, R, W, target_vol=0.08, derisk=True, dd_control=True, rvp=rvl)
        x = port["pnl"].loc["2022-01-03":]
        m = B.metric(x, EQ)
        yr = x.groupby(x.index.year).sum() / EQ
        # 交易统计
        T["code"] = T["sleeve"].str.split(" ").str[0]
        T["hold"] = (pd.to_datetime(T["exit"]) - pd.to_datetime(T["entry"])).dt.days
        reasons = T.groupby("reason").agg(n=("pnl", "size"), pnl=("pnl", "sum"),
                                          avg=("pnl", "mean"), win=("pnl", lambda s: (s > 0).mean()),
                                          worst=("pnl", "min"), best=("pnl", "max"),
                                          hold=("hold", "mean"))
        book = D.sum(axis=1) / caps2.sum()
        bm = dict(ann=float(book.mean()*252), vol=float(book.std()*np.sqrt(252)),
                  sharpe=float(book.mean()/book.std()*np.sqrt(252)) if book.std() else np.nan,
                  maxdd=float((book.cumsum()-book.cumsum().cummax()).min()))
        res[name] = dict(D=D, T=T, port=port, m=m, yr=yr, reasons=reasons, book=bm,
                         total=float(D.values.sum()),
                         n=len(T), win=float((T.pnl > 0).mean()),
                         avg=float(T.pnl.mean()), worst=float(T.pnl.min()),
                         best=float(T.pnl.max()), cost=float(T.cost.sum()),
                         p5=float(T.pnl.quantile(.05)), p95=float(T.pnl.quantile(.95)),
                         hold=float(T.hold.mean()))

    tab = pd.DataFrame({k: {**v["m"], **{f"book_{a}": b for a, b in v["book"].items()},
                            "total_pnl": v["total"], "trades": v["n"],
                            "win": v["win"], "avg": v["avg"], "worst": v["worst"],
                            "best": v["best"], "cost": v["cost"],
                            "p5": v["p5"], "hold": v["hold"]}
                        for k, v in res.items()}).T
    pickle.dump(dict(res=res, tab=tab), open(OUT / "mtm_analysis.pkl", "wb"))
    pd.set_option("display.width", 240)
    print(tab.round(2).to_string())
    for k, v in res.items():
        print("\n==", k, "reasons")
        print(v["reasons"].round(1).to_string())


if __name__ == "__main__":
    main()
