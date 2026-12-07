"""预测门控 A/B 分析：now（当期 RV 门控）vs fc（预测 RV 门控）。

    python gated_analysis.py
输出 out/gated_analysis.pkl
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import backtest as B
import data

ANN = 252
EQ = 10_000_000.0
OUT = data.OUT
AFFECTED = ["S1", "S5", "S12", "S18"]


def code(c):
    return c.split("|")[1]


def prod(c):
    return c.split("|")[0]


def metrics(pnl):
    return B.metric(pnl, EQ)


def main() -> None:
    now = pickle.load(open(OUT / "gated_now.pkl", "rb"))
    fc = pickle.load(open(OUT / "gated_fc.pkl", "rb"))
    Dn, Df = now["daily"], fc["daily"]
    Tn, Tf = now["trades"], fc["trades"]

    # 只保留两边都有的列
    cols = Dn.columns.intersection(Df.columns)
    Dn, Df = Dn[cols], Df[cols]

    # ---------------- 策略层
    tot = pd.DataFrame({
        "now": Dn.sum(), "fc": Df.sum()})
    tot["diff"] = tot["fc"] - tot["now"]
    by_sleeve = tot.groupby(lambda c: code(c)).sum()
    by_prod = tot.groupby(lambda c: prod(c)).sum()

    # 交易统计
    def trade_stat(T):
        T = T.copy()
        T["code"] = T["sleeve"].str.split(" ").str[0]
        return T.groupby("code").agg(n=("pnl", "size"), pnl=("pnl", "sum"),
                                     win=("pnl", lambda s: (s > 0).mean()),
                                     cost=("cost", "sum"))
    ts_n, ts_f = trade_stat(Tn), trade_stat(Tf)
    trade_cmp = ts_n.join(ts_f, lsuffix="_now", rsuffix="_fc", how="outer").fillna(0)

    # 受影响策略逐品种
    aff = []
    for p in sorted({prod(c) for c in cols}):
        for s in AFFECTED:
            k = f"{p}|{s}"
            if k in cols:
                aff.append(dict(prod=p, sleeve=s, now=Dn[k].sum(), fc=Df[k].sum()))
    aff = pd.DataFrame(aff)
    aff["diff"] = aff["fc"] - aff["now"]

    # ---------------- 门控翻转统计（用 state + fc 重算）
    st = data.load_state()
    fcl = pd.read_parquet(OUT / "fc.parquet")
    fcl["date"] = pd.to_datetime(fcl["date"])
    fcw = fcl.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
    ivw = st.pivot_table(index="date", columns="prod", values="iv").sort_index()
    rvw = st.pivot_table(index="date", columns="prod", values="rv20").sort_index()
    rv_now = (rvw / ivw).reindex(fcw.index)
    rv_fc = fcw / ivw.reindex(fcw.index)
    flips = {}
    for s, thr, op in [("S1", 1.00, "<="), ("S12", 1.00, "<="),
                       ("S18", 0.95, "<="), ("S5", 0.95, ">=")]:
        if op == "<=":
            a, b = rv_now <= thr, rv_fc <= thr
        else:
            a, b = rv_now >= thr, rv_fc >= thr
        flips[s] = dict(pass_now=float(a.stack().mean()), pass_fc=float(b.stack().mean()),
                        flip_off=float((a & ~b).stack().mean()),
                        flip_on=float((~a & b).stack().mean()),
                        n=int(a.notna().sum().sum()))
    flips = pd.DataFrame(flips).T

    # ---------------- 组合层（同一套配置）
    caps = (Tn.assign(code=Tn["sleeve"].str.split(" ").str[0])
              .groupby(["product", "code"])["margin"].median())
    caps.index = [f"{p}|{s}" for p, s in caps.index]
    caps = caps.reindex(cols).fillna(EQ / 300).clip(lower=EQ / 300)
    Rn = Dn.div(caps, axis=1)
    Rf = Df.div(caps, axis=1)

    grid = dict(K=10, n_s=4, use_fc=True, w_v=0.5, w_s=1.0,
                w_sv=0.0, w_ss=0.5, w_act=0.2)
    Wn = B.build_weights(Rn, Dn, st, fcl, **grid)
    Wf = B.build_weights(Rf, Df, st, fcl, **grid)
    rvlm = (fcw / fcw.rolling(52, min_periods=20).median()).clip(0.2, 3.0)
    port_n = B.run(Dn, Rn, Wn, target_vol=0.08, derisk=True, dd_control=True,
                   fcw=fcw, ivw=ivw, rvp=rvlm)
    port_f = B.run(Df, Rf, Wf, target_vol=0.08, derisk=True, dd_control=True,
                   fcw=fcw, ivw=ivw, rvp=rvlm)

    # 受影响 4 个策略的等权小组合（同 caps，目标 8%）
    aff_cols = [c for c in cols if code(c) in AFFECTED]
    Wa = pd.DataFrame(1 / len(aff_cols), index=Rn.index, columns=aff_cols)
    eq_n = B.run(Dn, Rn, Wa, target_vol=0.08, derisk=False, dd_control=False,
                 fcw=fcw, ivw=ivw, rvp=rvlm)
    eq_f = B.run(Df, Rf, Wa, target_vol=0.08, derisk=False, dd_control=False,
                 fcw=fcw, ivw=ivw, rvp=rvlm)

    def pack(r):
        x = r["pnl"].loc["2022-01-03":]
        m = metrics(x)
        yr = x.groupby(x.index.year).sum() / EQ
        return dict(m, **{f"y{y}": float(v) for y, v in yr.items()})
    port_tab = pd.DataFrame({"now": pack(port_n), "fc": pack(port_f)}).T
    aff_tab = pd.DataFrame({"now": pack(eq_n), "fc": pack(eq_f)}).T

    out = dict(cols=cols, by_sleeve=by_sleeve, by_prod=by_prod, trade_cmp=trade_cmp,
               aff=aff, flips=flips, port_n=port_n, port_f=port_f,
               eq_n=eq_n, eq_f=eq_f, port_tab=port_tab, aff_tab=aff_tab,
               daily_n=Dn, daily_f=Df, caps=caps,
               cost_now=float(Tn["cost"].sum()), cost_fc=float(Tf["cost"].sum()))
    pickle.dump(out, open(OUT / "gated_analysis.pkl", "wb"))

    print("=== 策略层（2021-02 ~ 2026-10，口径：元）")
    print(pd.DataFrame({"now": [Dn.values.sum()], "fc": [Df.values.sum()],
                        "diff": [Df.values.sum() - Dn.values.sum()]}).round(0).to_string())
    print("\n受影响策略：")
    print(aff.groupby("sleeve")[["now", "fc", "diff"]].sum().round(0).to_string())
    print("\n组合层：")
    print(port_tab.round(3).to_string())
    print("\n受影响策略小组合：")
    print(aff_tab.round(3).to_string())
    print("\n门控翻转：")
    print(flips.round(3).to_string())


if __name__ == "__main__":
    main()
