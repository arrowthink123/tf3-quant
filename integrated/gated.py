"""预测门控实验：把 S1/S5/S12/S18 的 rv_iv 从「当期 RV/IV」换成「预测 RV/IV」，
重跑 18 品种 × 28 策略，并与原策略库（当期门控）对比。

    python gated.py build     # 构建 chain / state（缓存 out/gated_input.pkl）
    python gated.py run       # 两种门控各跑一遍 -> out/gated_now.pkl / gated_fc.pkl

说明
    · 策略代码直接复用 qiquan 的 mo.backtest.eod（结算价成交、含成本、到期了结）
    · 只改一个字段：state["rv_iv"]。now 模式 = rv20/IV；fc 模式 = TimesFM 预测 RV/IV
    · 预测是周频的：周一~周五只用上周五的预测（shift 1 天，避免前视）
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import data

QQ = Path(r"D:\qiquan\全部进度_20261031\03_代码")
sys.path.insert(0, str(QQ / "src"))
from eod_fast import SLEEVES, metrics, run                       # noqa: E402

OUT = data.OUT
PRODUCTS = ["MO", "IO", "HO", "CU", "AL", "ZN", "AU", "AG", "RB", "SC",
            "MA", "TA", "SA", "CF", "SR", "RM", "PK", "OI"]
DB = {"MO": "MO", "IO": "IO", "HO": "HO", "CU": "cu", "AL": "al", "ZN": "zn",
      "AU": "au", "AG": "ag", "RB": "rb", "SC": "sc", "MA": "MA", "TA": "TA",
      "SA": "SA", "CF": "CF", "SR": "SR", "RM": "RM", "PK": "PK", "OI": "OI"}
UNDER = {"MO": "IM", "IO": "IF", "HO": "IH"}
REG = {
    "MO": dict(mult=100, tick=0.2, fee=15.0, margin=0.12, min_vol=3000, min_dte=8),
    "IO": dict(mult=100, tick=0.2, fee=15.0, margin=0.12, min_vol=3000, min_dte=8),
    "HO": dict(mult=100, tick=0.2, fee=15.0, margin=0.12, min_vol=1500, min_dte=8),
    "CU": dict(mult=5, tick=10.0, fee=5.0, margin=0.12, min_vol=150, min_dte=5),
    "AL": dict(mult=5, tick=5.0, fee=3.0, margin=0.12, min_vol=120, min_dte=5),
    "ZN": dict(mult=5, tick=5.0, fee=3.0, margin=0.12, min_vol=100, min_dte=5),
    "AU": dict(mult=1000, tick=0.02, fee=2.0, margin=0.12, min_vol=100, min_dte=5),
    "AG": dict(mult=15, tick=1.0, fee=2.0, margin=0.15, min_vol=200, min_dte=5),
    "RB": dict(mult=10, tick=0.5, fee=3.0, margin=0.12, min_vol=120, min_dte=5),
    "SC": dict(mult=1000, tick=0.05, fee=5.0, margin=0.15, min_vol=80, min_dte=5),
    "MA": dict(mult=10, tick=0.5, fee=3.0, margin=0.12, min_vol=300, min_dte=5),
    "TA": dict(mult=5, tick=0.5, fee=3.0, margin=0.12, min_vol=300, min_dte=5),
    "SA": dict(mult=20, tick=1.0, fee=3.0, margin=0.12, min_vol=250, min_dte=5),
    "CF": dict(mult=5, tick=1.0, fee=3.0, margin=0.12, min_vol=200, min_dte=5),
    "SR": dict(mult=10, tick=0.5, fee=3.0, margin=0.12, min_vol=150, min_dte=5),
    "RM": dict(mult=10, tick=0.5, fee=3.0, margin=0.12, min_vol=120, min_dte=5),
    "PK": dict(mult=5, tick=2.0, fee=3.0, margin=0.12, min_vol=100, min_dte=5),
    "OI": dict(mult=10, tick=0.5, fee=3.0, margin=0.12, min_vol=80, min_dte=5),
}


# ---------------------------------------------------------------- 输入
def build_inputs() -> None:
    t0 = time.time()
    cols = ["date", "prod", "contract", "yyyymm", "expiry_date", "dte",
            "cp", "strike", "F", "open", "high", "low", "close", "settle",
            "volume", "oi", "iv", "delta"]
    O = pd.read_parquet(data.DB / "tables" / "options_daily.parquet", columns=cols)
    O["date"] = pd.to_datetime(O["date"])
    O = O[O["settle"] > 0]
    inv = {v: k for k, v in DB.items()}
    O["product"] = O["prod"].map(inv)
    O = O[O["product"].notna()]

    chain = {p: O[O["product"] == p].copy() for p in PRODUCTS}
    for p, c in chain.items():
        c["instrumentid"] = c["contract"]
        c["ym"] = c["yyyymm"].astype(str)
        c["expiry"] = pd.to_datetime(c["expiry_date"])
        c["T"] = c["dte"].clip(lower=1) / 365.0
        c["vol"] = c["volume"].fillna(0)
        c["oi"] = c["oi"].fillna(0)
        c["close"] = c["close"].fillna(c["settle"])
        c = c.drop_duplicates(["date", "instrumentid"], keep="last")
        chain[p] = c.sort_values(["date", "ym", "strike"]).reset_index(drop=True)
        print(f"  {p}: {len(c):,} 行 / {c['instrumentid'].nunique():,} 合约", flush=True)

    st = data.load_state()
    # 收益（趋势用）
    M = pd.read_parquet(data.DB / "tables" / "main_close.parquet",
                        columns=["date", "prod", "ret"])
    M["date"] = pd.to_datetime(M["date"])
    invm = {v: k for k, v in DB.items()}
    invm.update({"IF": "IF", "IH": "IH", "IM": "IM"})
    M["prod"] = M["prod"].map(invm)
    M = M[M["prod"].notna()]
    retw = M.pivot_table(index="date", columns="prod", values="ret").sort_index()

    def _fc(name):
        f = pd.read_parquet(OUT / name)
        f["date"] = pd.to_datetime(f["date"])
        w = f.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
        return w.reindex(retw.index).ffill().shift(1)

    fcw = _fc("fc.parquet")
    fc40 = _fc("fc_h40.parquet") if (OUT / "fc_h40.parquet").exists() else None
    fc_early = _fc("fc_early.parquet") if (OUT / "fc_early.parquet").exists() else None

    rvw = st.pivot_table(index="date", columns="prod", values="rv20").sort_index()
    ewma = rvw.ewm(alpha=0.06, adjust=False).mean()
    ens = 0.5 * fcw + 0.5 * ewma.reindex(fcw.index).ffill()
    chg = fcw / rvw.reindex(fcw.index)
    rvp = fcw.rolling(252, min_periods=60).rank(pct=True)

    states = {}
    for p in PRODUCTS:
        s = st[st["prod"] == p].sort_values("date").set_index("date")
        if s.empty:
            continue
        ret = retw[p] if p in retw else retw[UNDER.get(p, p)]
        idx = s.index
        s["iv"] = s["iv"].astype(float)
        s["iv_pct"] = s["iv"].rolling(250, min_periods=60).apply(
            lambda x: (x[-1] > x[:-1]).mean(), raw=True)
        s["skew_pct"] = s["skew"].rolling(250, min_periods=60).apply(
            lambda x: (x[-1] > x[:-1]).mean(), raw=True)
        s["term_slope"] = s["ts_slope"] / 100.0
        rv = s["rv20"]
        trend = ret.reindex(idx).fillna(0).rolling(20, min_periods=15).sum() / (
            rv / np.sqrt(252)).replace(0, np.nan)
        s["trend"] = trend
        s["dte"] = s["dte1"]
        s["F"] = s["F1"]
        s["rv_iv_now"] = rv / s["iv"]
        s["rv_iv_fc"] = fcw[p].reindex(idx).ffill() / s["iv"]
        s["rv_iv_fc40"] = (fc40[p].reindex(idx).ffill() / s["iv"]
                           if fc40 is not None and p in fc40 else np.nan)
        s["rv_iv_ens"] = ens[p].reindex(idx).ffill() / s["iv"]
        s["rv_iv_chg"] = chg[p].reindex(idx).ffill()
        s["rvp"] = rvp[p].reindex(idx).ffill()
        if fc_early is not None and p in fc_early:
            e = fc_early[p].reindex(idx).ffill() / s["iv"]
            s["rv_iv_fc"] = s["rv_iv_fc"].fillna(e)
        s["atm_iv"] = s["iv"] / 100.0
        s["rv20"] = rv
        states[p] = s.sort_index()
        # chain 只保留 state 覆盖的日期
        chain[p] = chain[p][chain[p]["date"].isin(idx)]

    pickle.dump(dict(chain=chain, state=states,
                     universe=PRODUCTS), open(OUT / "gated_input.pkl", "wb"))
    print(f"build 完成 {time.time()-t0:.0f}s -> {OUT/'gated_input.pkl'}")


# ---------------------------------------------------------------- 运行
def run_mode(mode: str) -> None:
    """mode: now / fc。只改 state['rv_iv']。"""
    t0 = time.time()
    D = pickle.load(open(OUT / "gated_input.pkl", "rb"))
    daily, trades, meta = {}, [], {}
    for p in D["universe"]:
        ch, st = D["chain"][p], D["state"][p].copy()
        if ch.empty or st.empty:
            continue
        start = st["rv_iv_fc"].first_valid_index()
        if start is None:
            continue
        st = st[st.index >= start].copy()          # 两种模式用同一段（预测可用之后）
        st["rv_iv"] = st["rv_iv_now" if mode == "now" else "rv_iv_fc"]
        st = st.dropna(subset=["rv_iv"]).reset_index()
        ch = ch[ch["date"].isin(st["date"])]
        if len(st) < 200:
            continue
        try:
            res = run(SLEEVES, ch, st, verbose=False, cfg=REG[p])
        except Exception as e:                                     # noqa: BLE001
            print(f"  {p} FAIL {type(e).__name__}: {str(e)[:80]}", flush=True)
            continue
        met = metrics(res)
        meta[p] = met
        for c in res.daily.columns:
            daily[f"{p}|{c.split(' ')[0]}"] = res.daily[c]
        t = pd.DataFrame([x.__dict__ for x in res.trades])
        if len(t):
            t["product"] = p
            trades.append(t)
        print(f"  [{mode}] {p} 交易 {len(res.trades):4d} 笔 · "
              f"{time.time()-t0:.0f}s", flush=True)
    P = pd.DataFrame(daily).fillna(0.0)
    T = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    pickle.dump(dict(daily=P, trades=T, meta=meta),
                open(OUT / f"gated_{mode}.pkl", "wb"))
    print(f"[{mode}] 完成 {P.shape} · 交易 {len(T)} · {time.time()-t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "run"])
    ap.add_argument("--mode", choices=["now", "fc", "both"], default="both")
    args = ap.parse_args()
    if args.what == "build":
        build_inputs()
        return
    modes = ["now", "fc"] if args.mode == "both" else [args.mode]
    for m in modes:
        run_mode(m)


if __name__ == "__main__":
    main()
