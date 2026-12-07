"""扩展历史：期权卖方 2021+、官方期权 2018+、期货 2021-09+、套利 2020+。"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from . import data as D

OUT = D.OUT
CAP = 10_000_000.0
SHORT = {"S1", "S2", "S3", "S4", "S11", "S12", "S15", "S18", "S21"}


def sv_ext() -> pd.Series:
    d = pickle.load(open(D.QQD / "multi18_results.pkl", "rb"))
    f = pickle.load(open(D.ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    daily, caps, W = d["daily"].astype(float), d["caps"], f["W"]
    cols = [c for c in daily.columns if c.split("|")[1].split(" ")[0] in SHORT]
    R = daily.div(caps.reindex(daily.columns), axis=1).fillna(0.0)
    # 2021（W 之前）用 60 日逆波动率权重；2022+ 用 W 重新归一
    vol = R[cols].rolling(60, min_periods=20).std()
    inv = 1 / vol.replace(0, np.nan)
    w_pre = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    Wa = W.reindex(daily.index, method="ffill").fillna(0.0)
    sub = Wa[cols]
    w_w = sub.div(sub.sum(axis=1), axis=0).fillna(0.0)
    w = w_pre.copy()
    w.loc[daily.index >= W.index.min()] = w_w.loc[daily.index >= W.index.min()]
    eq = pd.DataFrame(1 / len(cols), index=daily.index, columns=cols)
    zero = w.sum(axis=1) < 1e-9
    w.loc[zero] = eq.loc[zero]
    return (w * R[cols]).sum(axis=1) * CAP


def load_all() -> dict:
    f = pickle.load(open(D.ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    off = f["res"]["base"]["r"]["pnl"].rename("off")
    fut = pickle.load(open(D.QQD / "fut_results.pkl", "rb"))["41 品种 top25"]["bt"]["pnl_yuan"].rename("fut")
    arb = pd.read_parquet(D.ROOT / "arb" / "out" / "daily_cr_2020.parquet")["pnl"].rename("arb")
    sv = sv_ext().rename("sv")
    return dict(sv=sv, off=off, fut=fut, arb=arb)


def perf(x: pd.Series) -> dict:
    eq = CAP + x.cumsum()
    r = x / eq.shift(1).fillna(CAP)
    n = len(x)
    ann = (eq.iloc[-1] / CAP) ** (252 / n) - 1
    dd = (eq / eq.cummax() - 1).min()
    return dict(n=int(n), start=str(x.index.min().date()), end=str(x.index.max().date()),
                total=float(eq.iloc[-1] / CAP - 1), ann=float(ann),
                vol=float(r.std() * np.sqrt(252)),
                sharpe=float(r.mean() / r.std() * np.sqrt(252)),
                dd=float(dd), calmar=float(ann / abs(dd)) if dd < 0 else np.nan)


def main() -> None:
    d = load_all()
    j3 = pd.concat([d["sv"], d["fut"], d["arb"]], axis=1).dropna().loc["2021-09-28":"2026-10-30"]
    rows, daily = [], pd.DataFrame(index=j3.index)
    daily["sv"], daily["off"], daily["fut"], daily["arb"] = (
        d["sv"].reindex(j3.index), d["off"].reindex(j3.index), d["fut"], d["arb"].reindex(j3.index))
    # 3 腿扩展期
    for name, w in [("稳健版 50/35/15", (0.50, 0.35, 0.15)),
                    ("稳健版 55/30/15", (0.55, 0.30, 0.15)),
                    ("低回撤 50/30/20", (0.50, 0.30, 0.20)),
                    ("极低回撤 50/25/25", (0.50, 0.25, 0.25)),
                    ("平衡版 40/40/20", (0.40, 0.40, 0.20))]:
        p = w[0] * j3["sv"] + w[1] * j3["fut"] + w[2] * j3["arb"]
        daily[f"{name}|3leg"] = p
        rows.append(dict(区间="2021-09-28 ~ 2026-10-30", 组合=name, **perf(p)))
    # 官方期权账本 2022 年前为 0，不做长历史；套利可到 2020
    off22 = d["off"][(d["off"].index >= "2022-01-04") & (d["off"].index <= "2026-10-30")]
    rows.append(dict(区间="2022-01-04 ~ 2026-10-30", 组合="官方期权单腿", **perf(off22)))
    rows.append(dict(区间="2020-01-02 ~ 2026-10-30", 组合="严格套利单腿", **perf(d["arb"])))
    rows.append(dict(区间="2021-01-20 ~ 2026-10-30", 组合="期权卖方单腿（2021 逆波动率权重）",
                     **perf(d["sv"][d["sv"].index >= "2021-01-20"])))
    sm = pd.DataFrame(rows)
    sm.to_csv(OUT / "ext_summary.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUT / "ext_daily.csv", encoding="utf-8-sig")
    print(sm.round(4).to_string(index=False))

    # 分年（3 腿稳健版）
    p = 0.50 * j3["sv"] + 0.35 * j3["fut"] + 0.15 * j3["arb"]
    eq = CAP + p.cumsum()
    prev = CAP
    yr = []
    for y, g in eq.groupby(eq.index.year):
        yr.append(dict(year=int(y), ret=float(g.iloc[-1] / prev - 1),
                       dd=float((g / g.cummax() - 1).min())))
        prev = g.iloc[-1]
    pd.DataFrame(yr).to_csv(OUT / "ext_yearly.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(yr).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
