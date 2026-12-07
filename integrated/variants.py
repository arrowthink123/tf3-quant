"""8 项改进的逐项实现（每一版只改一处，便于单独归因）。

    python variants.py --variant v1_soft
    python variants.py --variant v6_calib --shift 0.05 --only MO IO AU AG CU SR MA SA
    python variants.py --variant v8_early --mode now|fc

变体
    v1_soft    软门控：S1/S5/S12/S18 去掉 0/1 门槛，仓位按预测 VRP 缩放
    v2_circuit 熔断：入场规则不变，预测 RV 分位 >90% 时卖波动仓位 ×1/3
    v3_extend  扩散：给另外 10 个卖/买波动策略加 rv_iv_hat 条件
    v4_h40     预测周期 h=40（对齐 30~60 天持仓）
    v5_change  信号改成「预测变化」rv_hat / rv_now
    v6_calib   阈值分样本校准（shift 参数，2021-2023 选、2024-2026 验）
    v7_ens     预测集成：0.5×TimesFM + 0.5×EWMA
    v8_early   扩大样本：SR/CF/TA/MA 2017-2021（now vs fc）
"""
from __future__ import annotations

import argparse
import dataclasses
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import data
import gated
from eod_fast import SLEEVES, _needs, run

OUT = data.OUT
SHORT = {"S1", "S2", "S3", "S4", "S11", "S12", "S14", "S15", "S18",
         "S21", "S23", "S24", "I1", "I4"}


def by_code(code):
    return next(s for s in SLEEVES if s.name.startswith(code + " "))


def rep(code, **kw):
    s = by_code(code)
    return dataclasses.replace(s, **kw)


def clip01(x):
    return float(min(1.0, max(0.0, x)))


def size_short(s):
    v = s.get("rv_iv", np.nan)
    return clip01((1.0 - v) / 0.30) if np.isfinite(v) else 0.0


def size_long(s):
    v = s.get("rv_iv", np.nan)
    return clip01((v - 0.95) / 0.30) if np.isfinite(v) else 0.0


def size_circuit(s):
    v = s.get("rvp", np.nan)
    return 1.0 / 3.0 if np.isfinite(v) and v > 0.90 else 1.0


def make_sleeves(variant: str, shift: float = 0.0):
    # 默认：fc 的硬门控
    out = list(SLEEVES)
    if variant == "v1_soft":
        repl = {
            "S1": rep("S1", gate=lambda s: _needs(s, iv_pct=("ge", 0.80)),
                      size=size_short),
            "S12": rep("S12", gate=lambda s: _needs(s, iv_pct=("ge", 0.75)),
                       size=size_short),
            "S18": rep("S18", gate=lambda s: _needs(s, iv_pct=("ge", 0.65),
                                                    dte=("le", 25)),
                       size=size_short),
            "S5": rep("S5", gate=lambda s: _needs(s, iv_pct=("le", 0.20)),
                      size=size_long),
        }
        out = [repl.get(s.name.split(" ")[0], s) for s in out]
    elif variant == "v2_circuit":
        out = [rep(s.name.split(" ")[0], size=size_circuit)
               if s.name.split(" ")[0] in SHORT else s for s in out]
    elif variant == "v3_extend":
        short_add = {"S2", "S3", "S11", "S15", "S21", "S24"}
        long_add = {"S10", "S17", "S19", "S20"}
        new = []
        for s in out:
            c = s.name.split(" ")[0]
            g = s.gate
            if c in short_add:
                s = dataclasses.replace(
                    s, gate=lambda x, g=g: bool(g(x)) and _needs(x, rv_iv=("le", 1.05)))
            elif c in long_add:
                s = dataclasses.replace(
                    s, gate=lambda x, g=g: bool(g(x)) and _needs(x, rv_iv=("ge", 0.95)))
            new.append(s)
        out = new
    elif variant == "v9_combo":
        out = make_sleeves("v3_extend")
        out = [rep(s.name.split(" ")[0], size=size_circuit)
               if s.name.split(" ")[0] in SHORT else s for s in out]
        return out
    elif variant == "v6_calib":
        if abs(shift) > 1e-9:
            t_short, t_s18, t_long = 1.00 + shift, 0.95 + shift, 0.95 + shift
            repl = {
                "S1": rep("S1", gate=lambda s, t=t_short: _needs(
                    s, iv_pct=("ge", 0.80), rv_iv=("le", t))),
                "S12": rep("S12", gate=lambda s, t=t_short: _needs(
                    s, iv_pct=("ge", 0.75), rv_iv=("le", t))),
                "S18": rep("S18", gate=lambda s, t=t_s18: _needs(
                    s, iv_pct=("ge", 0.65), rv_iv=("le", t), dte=("le", 25))),
                "S5": rep("S5", gate=lambda s, t=t_long: _needs(
                    s, iv_pct=("le", 0.20), rv_iv=("ge", t))),
            }
            out = [repl.get(s.name.split(" ")[0], s) for s in out]
    return out


FIELD = {
    "now": "rv_iv_now", "fc": "rv_iv_fc", "v1_soft": "rv_iv_fc",
    "v2_circuit": "rv_iv_fc", "v3_extend": "rv_iv_fc", "v4_h40": "rv_iv_fc40",
    "v5_change": "rv_iv_chg", "v6_calib": "rv_iv_fc", "v7_ens": "rv_iv_ens",
    "v9_combo": "rv_iv_fc",
}


def run_variant(variant: str, only=None, shift: float = 0.0,
                inputs: str = "gated_input.pkl") -> None:
    t0 = time.time()
    D = pickle.load(open(OUT / inputs, "rb"))
    sleeves = make_sleeves(variant, shift)
    field = FIELD[variant]
    daily, trades = {}, []
    prods = only or D["universe"]
    for p in prods:
        if p not in D["chain"]:
            continue
        ch, st = D["chain"][p], D["state"][p].copy()
        if ch.empty or st.empty or field not in st:
            continue
        start = st["rv_iv_fc"].first_valid_index()
        if start is None:
            continue
        st = st[st.index >= start]
        st["rv_iv"] = st[field]
        st = st.dropna(subset=["rv_iv"]).reset_index()
        ch = ch[ch["date"].isin(st["date"])]
        if len(st) < 200:
            continue
        try:
            res = run(sleeves, ch, st, verbose=False, cfg=gated.REG[p])
        except Exception as e:                                     # noqa: BLE001
            print(f"  {p} FAIL {type(e).__name__}: {str(e)[:70]}", flush=True)
            continue
        for c in res.daily.columns:
            daily[f"{p}|{c.split(' ')[0]}"] = res.daily[c]
        t = pd.DataFrame([x.__dict__ for x in res.trades])
        if len(t):
            t["product"] = p
            trades.append(t)
        print(f"  [{variant}{'' if not shift else f' shift={shift}'}] {p} "
              f"{len(res.trades):4d} 笔 · {time.time()-t0:.0f}s", flush=True)
    P = pd.DataFrame(daily).fillna(0.0)
    T = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    tag = f"{variant}" + (f"_s{shift:+.2f}" if shift else "") + \
          (f"_{len(prods)}p" if only else "")
    pickle.dump(dict(daily=P, trades=T), open(OUT / f"var_{tag}.pkl", "wb"))
    print(f"[{variant}] {P.shape} · 交易 {len(T)} · {time.time()-t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--inputs", default="gated_input.pkl")
    args = ap.parse_args()
    run_variant(args.variant, only=args.only, shift=args.shift,
                inputs=args.inputs)


if __name__ == "__main__":
    main()
