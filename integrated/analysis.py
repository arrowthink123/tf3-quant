"""整合策略：稳健性 / 归因 / 预测精度分析 -> out/analysis.pkl

    python analysis.py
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


def half_sharpe(pnl: pd.Series) -> tuple[float, float]:
    x = pnl.dropna()
    h = len(x) // 2
    def sh(s):
        r = s / EQ
        return float(r.mean() / r.std() * np.sqrt(ANN)) if r.std() else np.nan
    return sh(x.iloc[:h]), sh(x.iloc[h:])


def main() -> None:
    bt = pickle.load(open(OUT / "bt.pkl", "rb"))
    P, R, W = bt["P"], bt["R"], bt["W"]
    fc, st = bt["fc"], bt["state"]
    fcw = fc.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
    ivw = st.pivot_table(index="date", columns="prod", values="iv").sort_index()
    rvl = (fcw / fcw.rolling(52, min_periods=20).median()).clip(0.2, 3.0)

    # ---------------- 1. 分年 / 分半
    rows = []
    for name in ("ew", "erc", "trailonly", "model", "model_d", "model_dd"):
        r = bt[name]["pnl"].loc["2022-01-03":]
        m = B.metric(r)
        h1, h2 = half_sharpe(r)
        yr = r.groupby(r.index.year).sum() / EQ
        rows.append(dict(variant=name, **m, h1=h1, h2=h2,
                         **{f"y{y}": float(v) for y, v in yr.items()}))
    yearly = pd.DataFrame(rows)

    # ---------------- 2. 归因（Model+derisk+DD）
    res = bt["model_dd"]
    Wd = W.reindex(R.index).ffill().fillna(0.0)
    Wprev = Wd.shift(1).fillna(0.0)
    scale = res["scale"]
    contrib = Wprev.mul(R).mul(scale, axis=0) * EQ
    prod = pd.Series([c.split("|")[0] for c in R.columns], index=R.columns)
    arch = pd.Series([B.archetype(c) for c in R.columns], index=R.columns)
    attr_p = contrib.T.groupby(prod).sum().T.sum().sort_values(ascending=False)
    attr_a = contrib.T.groupby(arch).sum().T.sum().sort_values(ascending=False)
    attr_py = contrib.T.groupby(prod).sum().T.groupby(contrib.index.year).sum().T

    # 选中统计
    sel = (Wd > 0)
    sel_prod = sel.T.groupby(prod).sum().T
    sel_weeks = (sel_prod > 0).sum().sort_values(ascending=False)

    # 换手（每周）
    reb = list(W.index)
    turn = []
    for a, b in zip(reb[:-1], reb[1:]):
        wa, wb = W.loc[a], W.loc[b]
        turn.append(float((wb - wa).abs().sum() / 2))
    turnover = pd.Series(turn, index=reb[1:])

    # ---------------- 3. 预测精度
    rvw = st.pivot_table(index="date", columns="prod", values="rv20").sort_index()
    fwd = rvw.iloc[::-1].rolling(20, min_periods=10).mean().iloc[::-1].shift(-1)
    acc = []
    for p in fcw.columns:
        j = pd.concat([fcw[p].rename("hat"), fwd[p].rename("real"),
                       fc.loc[fc["prod"] == p].set_index("date")["rv_last"].rename("last")],
                      axis=1).dropna()
        if len(j) < 30:
            continue
        acc.append(dict(prod=p, n=len(j),
                        mae=float((j.hat - j.real).abs().mean()),
                        mae_last=float((j["last"] - j.real).abs().mean()),
                        corr=float(j.hat.corr(j.real)),
                        corr_last=float(j["last"].corr(j.real))))
    acc = pd.DataFrame(acc).set_index("prod")
    acc["gain"] = 1 - acc.mae / acc.mae_last

    # ---------------- 4. 参数敏感性
    def run_cfg(**kw):
        Wx = B.build_weights(R, P, st, fc, **kw)
        r = B.run(P, R, Wx, target_vol=0.08, derisk=True, dd_control=True,
                  fcw=fcw, ivw=ivw, rvp=rvl)
        return B.metric(r.pnl)

    base = dict(K=10, n_s=4, use_fc=True, w_v=0.5, w_s=1.0,
                w_sv=0.0, w_ss=0.5, w_act=0.2)
    sens = []
    for K in (6, 8, 10, 12, 14):
        sens.append(dict(param="K", value=K, **run_cfg(**dict(base, K=K))))
    for ns in (2, 3, 4, 6):
        sens.append(dict(param="n_s", value=ns, **run_cfg(**dict(base, n_s=ns))))
    for wv in (0.0, 0.5, 1.0, 1.5):
        sens.append(dict(param="w_v(预测权重)", value=wv, **run_cfg(**dict(base, w_v=wv))))
    for ws in (0.3, 0.6, 1.0):
        sens.append(dict(param="w_s(动量权重)", value=ws, **run_cfg(**dict(base, w_s=ws))))
    sens = pd.DataFrame(sens)

    # derisk / DD 阈值（复用 W）
    sens2 = []
    for k1, k2 in ((1.10, 1.25), (1.15, 1.30), (1.20, 1.40)):
        r = B.run(P, R, W, target_vol=0.08, derisk=True, dd_control=True,
                  derisk_k1=k1, derisk_k2=k2, fcw=fcw, ivw=ivw, rvp=rvl)
        sens2.append(dict(param="derisk 阈值", value=f"{k1}/{k2}", **B.metric(r.pnl)))
    for dd1, dd2 in ((0.06, 0.10), (0.08, 0.12), (0.10, 0.15)):
        r = B.run(P, R, W, target_vol=0.08, derisk=True, dd_control=True,
                  dd1=dd1, dd2=dd2, fcw=fcw, ivw=ivw, rvp=rvl)
        sens2.append(dict(param="DD 阈值", value=f"{dd1}/{dd2}", **B.metric(r.pnl)))
    sens2 = pd.DataFrame(sens2)

    # ---------------- 5. 暴露/杠杆
    expo = pd.DataFrame({
        "gross": Wd.sum(axis=1),
        "scale": res["scale"],
        "n_prod": sel_prod.gt(0).sum(axis=1),
        "n_sleeve": (Wd > 0).sum(axis=1),
    })

    out = dict(yearly=yearly, attr_p=attr_p, attr_a=attr_a, attr_py=attr_py,
               sel_weeks=sel_weeks, turnover=turnover, acc=acc,
               sens=sens, sens2=sens2, expo=expo)
    pickle.dump(out, open(OUT / "analysis.pkl", "wb"))

    print(yearly.round(4).to_string())
    print("\n归因(品种):\n", attr_p.round(0).to_string())
    print("\n归因(类型):\n", attr_a.round(0).to_string())
    print("\n预测精度(前5最差/最好):")
    print(acc.sort_values("gain").head(4).round(3).to_string())
    print(acc.sort_values("gain").tail(4).round(3).to_string())
    print("\n敏感性(节选):\n", sens.round(3).to_string())
    print("\n", sens2.round(3).to_string())
    print(f"\n-> {OUT/'analysis.pkl'}")


if __name__ == "__main__":
    main()
