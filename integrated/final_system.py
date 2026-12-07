"""推荐系统：重构策略库 + 预测门控 + 熔断 + 组合配权 + derisk + 回撤控制 + 变化信号风控。

    python final_system.py
输出 out/final_system.pkl
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import backtest as B
import data

OUT = data.OUT
EQ = 10_000_000.0
ANN = 252


def run_system(P, R, W, rvp, chg, target=0.08, derisk=True, dd=True,
               chg_thr=None, chg_scale=0.7, chg_k=1.6, dd1=0.08, dd2=0.12,
               max_lev=3.0):
    dates = list(R.index)
    Wd = W.reindex(dates).ffill().fillna(0.0)
    Wprev = Wd.shift(1).fillna(0.0)
    reb = [d for d in W.index if d in R.index]
    scale = pd.Series(1.0, index=dates)
    for i, d in enumerate(reb):
        w = Wd.loc[d]
        if w.abs().sum() <= 0:
            continue
        nxt = reb[i + 1] if i + 1 < len(reb) else dates[-1]
        hist = R.loc[:d].tail(126)
        vol = (hist * w).sum(axis=1).std() * np.sqrt(ANN)
        s = float(np.clip(target / vol, 0.2, max_lev)) if vol > 0 else 1.0
        pwt = w[w > 0].groupby(lambda c: c.split("|")[0]).sum()
        if pwt.sum() > 0:
            if derisk:
                pr = rvp.loc[:d].iloc[-1].reindex(pwt.index)
                q = float((pr.fillna(1.0) * pwt).sum() / pwt.sum())
                if q > 1.30:
                    s *= 0.35
                elif q > 1.15:
                    s *= 0.6
            if chg_thr is not None:
                cr = chg.loc[:d].iloc[-1].reindex(pwt.index)
                v = float((cr.fillna(1.0) * pwt).sum() / pwt.sum())
                if v > chg_thr:
                    s *= chg_scale
        mask = (pd.Series(dates) > d) & (pd.Series(dates) <= nxt)
        scale.loc[np.array(dates)[mask.to_numpy()]] = s
    eq, peak, rows = 0.0, EQ, []
    for t in dates:
        s = float(scale.loc[t])
        acct = EQ + eq
        ddv = acct / peak - 1
        if dd:
            if ddv < -dd2:
                s *= 0.4
            elif ddv < -dd1:
                s *= 0.6
        v = EQ * s * float((Wprev.loc[t] * R.loc[t]).sum())
        eq += v
        peak = max(peak, EQ + eq)
        acct = EQ + eq
        rows.append(dict(date=t, pnl=v, scale=s, dd=acct / peak - 1))
    return pd.DataFrame(rows).set_index("date")


def main():
    A = pickle.load(open(OUT / "variants_analysis.pkl", "rb"))
    GA = pickle.load(open(OUT / "gated_analysis.pkl", "rb"))
    caps = GA["caps"]
    d = pickle.load(open(OUT / "var_v2_circuit.pkl", "rb"))
    D = d["daily"]
    D = D[[c for c in D.columns if c in caps.index]]
    R = D.div(caps[[c for c in D.columns if c in caps.index]], axis=1).fillna(0)

    st = data.load_state()
    fcl = pd.read_parquet(OUT / "fc.parquet")
    fcl["date"] = pd.to_datetime(fcl["date"])
    fcw = fcl.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
    ivw = st.pivot_table(index="date", columns="prod", values="iv").sort_index()
    rvw = st.pivot_table(index="date", columns="prod", values="rv20").sort_index()
    rvl = (fcw / fcw.rolling(52, min_periods=20).median()).clip(0.2, 3.0)
    chg = (fcw / rvw.reindex(fcw.index)).ffill()

    W = B.build_weights(R, D, st, fcl, K=10, n_s=4, use_fc=True, w_v=0.5,
                        w_s=1.0, w_sv=0.0, w_ss=0.5, w_act=0.2)
    res = {}
    for name, kw in [("base", {}),
                     ("chg1.05", dict(chg_thr=1.05)),
                     ("chg1.10", dict(chg_thr=1.10)),
                     ("chg1.15", dict(chg_thr=1.15))]:
        r = run_system(D, R, W, rvl, chg, **kw)
        x = r["pnl"].loc["2022-01-03":]
        m = B.metric(x, EQ)
        yr = x.groupby(x.index.year).sum() / EQ
        res[name] = dict(r=r, m=m, yr=yr)
        print(name, {k: round(v, 3) for k, v in m.items()}, "yr",
              {y: round(v, 3) for y, v in yr.items()})
    pickle.dump(dict(res=res, W=W, R=R, D=D, caps=caps, rvl=rvl, chg=chg),
                open(OUT / "final_system.pkl", "wb"))
    print("-> out/final_system.pkl")


if __name__ == "__main__":
    main()
