"""8 项改进的逐项评估（统一口径）。

    python variants_analysis.py
输出 out/variants_analysis.pkl
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import backtest as B
import data

OUT = data.OUT
EQ = 10_000_000.0
AFFECTED = ["S1", "S5", "S12", "S18"]


def load(name):
    return pickle.load(open(OUT / name, "rb"))


def code(c):
    return c.split("|")[1]


def aff_cols(cols):
    return [c for c in cols if code(c) in AFFECTED]


def eval_book(D, caps, st, fcl, rvl, start="2021-02-01", end=None,
              slice_start="2022-01-03"):
    D = D.loc[start:end]
    R = D.div(caps, axis=1).fillna(0.0)
    cols = list(D.columns)
    # 受影响 4 策略等权
    ac = aff_cols(cols)
    Wa = pd.DataFrame(1 / len(ac), index=R.index, columns=ac)
    ea = B.run(D, R, Wa, target_vol=0.08, derisk=False, dd_control=False,
               fcw=None, ivw=None, rvp=None)
    # 全库（同一套配权）
    W = B.build_weights(R, D, st, fcl, K=10, n_s=4, use_fc=True, w_v=0.5,
                        w_s=1.0, w_sv=0.0, w_ss=0.5, w_act=0.2)
    ep = B.run(D, R, W, target_vol=0.08, derisk=True, dd_control=True,
               fcw=None, ivw=None, rvp=rvl)
    def pack(r):
        x = r["pnl"].loc[slice_start:] if slice_start else r["pnl"]
        m = B.metric(x)
        yr = x.groupby(x.index.year).sum() / EQ
        return dict(m, **{f"y{y}": float(v) for y, v in yr.items()})
    return dict(total=float(D.values.sum()), aff=pack(ea), port=pack(ep))


def main() -> None:
    GA = pickle.load(open(OUT / "gated_analysis.pkl", "rb"))
    caps = GA["caps"]
    st = data.load_state()
    fcl = pd.read_parquet(OUT / "fc.parquet")
    fcl["date"] = pd.to_datetime(fcl["date"])
    fcw = fcl.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
    rvl = (fcw / fcw.rolling(52, min_periods=20).median()).clip(0.2, 3.0)

    files = {
        "当期门控": "gated_now.pkl",
        "预测门控（基线）": "gated_fc.pkl",
        "① 软门控": "var_v1_soft.pkl",
        "② 熔断": "var_v2_circuit.pkl",
        "③ 扩散门控": "var_v3_extend.pkl",
        "④ h=40 预测": "var_v4_h40.pkl",
        "⑤ 预测变化信号": "var_v5_change.pkl",
        "⑦ 集成预测": "var_v7_ens.pkl",
        "⑨ 组合（熔断+扩散）": "var_v9_combo.pkl",
    }
    base_cols = load("gated_fc.pkl")["daily"].columns
    rows, curves = [], {}
    for name, f in files.items():
        try:
            d = load(f)
        except FileNotFoundError:
            print("缺失", f)
            continue
        D = d["daily"]
        cols = [c for c in D.columns if c in base_cols]
        D = D[cols]
        e = eval_book(D, caps[cols], st, fcl, rvl)
        rows.append(dict(方案=name, 累计盈亏=e["total"] / 1e4,
                         **{f"aff_{k}": v for k, v in e["aff"].items()},
                         **{f"port_{k}": v for k, v in e["port"].items()}))
        curves[name] = (D, e)
        print(name, "ok", flush=True)
    tab = pd.DataFrame(rows).set_index("方案")

    # ---------------- v8 扩大样本
    v8 = {}
    for k, f in [("当期门控", "var_now_4p.pkl"), ("预测门控", "var_fc_4p.pkl")]:
        d = load(f)
        D = d["daily"]
        e = eval_book(D, caps[[c for c in D.columns if c in caps.index]],
                      st, fcl, rvl, start="2018-08-01", end="2021-01-31",
                      slice_start=None)
        v8[k] = e
    # ---------------- v6 校准
    calib = []
    for tag, f in [("shift=0（基线）", "gated_fc.pkl"),
                   ("shift=+0.05", "var_v6_calib_s+0.05_8p.pkl"),
                   ("shift=+0.10", "var_v6_calib_s+0.10_8p.pkl")]:
        d = load(f)
        D = d["daily"]
        keep = [c for c in D.columns if c.split("|")[0] in
                ["MO", "IO", "AU", "AG", "CU", "SR", "MA", "SA"]]
        D = D[keep]
        caps2 = caps[[c for c in D.columns if c in caps.index]]
        e1 = eval_book(D, caps2, st, fcl, rvl, start="2021-02-01", end="2023-12-31")
        e2 = eval_book(D, caps2, st, fcl, rvl, start="2024-01-01", end="2026-10-31")
        e3 = eval_book(D, caps2, st, fcl, rvl, start="2021-02-01", end="2026-10-31")
        calib.append(dict(方案=tag, 前段夏普=e1["aff"]["sharpe"],
                          前段年化=e1["aff"]["ann"], 后段夏普=e2["aff"]["sharpe"],
                          后段年化=e2["aff"]["ann"], 全期夏普=e3["aff"]["sharpe"],
                          全期年化=e3["aff"]["ann"]))
    calib = pd.DataFrame(calib).set_index("方案")

    out = dict(tab=tab, curves={k: v[0] for k, v in curves.items()},
               evals={k: v[1] for k, v in curves.items()},
               v8=v8, calib=calib)
    pickle.dump(out, open(OUT / "variants_analysis.pkl", "wb"))
    print(tab.round(3).to_string())
    print("\nV8:", {k: (v["aff"]["sharpe"], v["total"]) for k, v in v8.items()})
    print("\n校准:\n", calib.round(3).to_string())


if __name__ == "__main__":
    main()
