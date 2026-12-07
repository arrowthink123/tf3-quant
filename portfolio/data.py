"""三腿组合数据层：期权卖方、期货趋势、严格套利。

- 期权卖方（pure）：qiquan 18 品种 × 28 策略中只取卖方 sleeve，按 final_system.W 重新归一
- 期权多策略（official）：final_system base 日损益（以卖方为主）
- 期权卖方（execution）：execution/out/paper_c1（t+1 纸面回放，保守）
- 期货趋势：qiquan fut_results['41 品种 top25']['bt']['pnl_yuan']
- 严格套利：arb/out/daily_cr.parquet
"""
from __future__ import annotations
from pathlib import Path

import pickle
from functools import lru_cache

import numpy as np
import pandas as pd

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
QQ = ROOT.parent / "qiquan" / "全部进度_20261031"
QQD = QQ / "04_数据" / "data"
OUT = ROOT / "portfolio" / "out"
OUT.mkdir(parents=True, exist_ok=True)

SHORT = {"S1", "S2", "S3", "S4", "S11", "S12", "S15", "S18", "S21"}


@lru_cache(maxsize=1)
def load() -> pd.DataFrame:
    d = pickle.load(open(QQD / "multi18_results.pkl", "rb"))
    f = pickle.load(open(ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    daily, caps, W = d["daily"].astype(float), d["caps"], f["W"]
    Wa = W.reindex(daily.index, method="ffill").fillna(0.0)
    R = daily.div(caps.reindex(daily.columns), axis=1).fillna(0.0)
    cols = [c for c in daily.columns if c.split("|")[1].split(" ")[0] in SHORT]
    sub = Wa[cols]
    sw = sub.div(sub.sum(axis=1), axis=0).fillna(0.0)
    sv = (sw * R[cols]).sum(axis=1) * 1e7
    off = f["res"]["base"]["r"]["pnl"]
    sv_exec = pd.read_csv(ROOT / "execution" / "out" / "paper_c1" / "equity_daily.csv",
                          parse_dates=["date"]).set_index("date")["pnl"]
    fut_d = pickle.load(open(QQD / "fut_results.pkl", "rb"))
    fut = fut_d["41 品种 top25"]["bt"]["pnl_yuan"]
    arb = pd.read_parquet(ROOT / "arb" / "out" / "daily_cr.parquet")["pnl"]
    j = pd.concat([sv.rename("sv"), off.rename("off"), sv_exec.rename("sv_exec"),
                   fut.rename("fut"), arb.rename("arb")], axis=1, sort=True).dropna()
    j = j.loc["2022-01-04":"2026-10-30"]
    j.index.name = "date"
    return j


@lru_cache(maxsize=1)
def sv_products() -> pd.DataFrame:
    """期权卖方按品种的累计盈亏（万元）与风险贡献。"""
    d = pickle.load(open(QQD / "multi18_results.pkl", "rb"))
    f = pickle.load(open(ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    daily, caps, W = d["daily"].astype(float), d["caps"], f["W"]
    Wa = W.reindex(daily.index, method="ffill").fillna(0.0)
    R = daily.div(caps.reindex(daily.columns), axis=1).fillna(0.0)
    cols = [c for c in daily.columns if c.split("|")[1].split(" ")[0] in SHORT]
    sub = Wa[cols]
    sw = sub.div(sub.sum(axis=1), axis=0).fillna(0.0)
    contrib = sw * R[cols] * 1e7
    out = contrib.T.groupby(lambda c: c.split("|")[0]).sum().T
    out = out.loc["2022-01-04":"2026-10-30"]
    return out


@lru_cache(maxsize=1)
def fut_pools() -> pd.DataFrame:
    d = pickle.load(open(QQD / "fut_results.pkl", "rb"))
    rows = []
    for k, v in d.items():
        if not isinstance(v, dict) or "bt" not in v:
            continue
        bt = v["bt"]
        x = bt["pnl_yuan"]
        x = x[x.index >= "2022-01-04"]
        if len(x) < 500:
            continue
        eq = 1e7 + x.cumsum()
        r = x / eq.shift(1).fillna(1e7)
        ann = (eq.iloc[-1] / 1e7) ** (252 / len(x)) - 1
        dd = (eq / eq.cummax() - 1).min()
        rows.append(dict(name=k, days=len(x), ann=ann, vol=r.std() * np.sqrt(252),
                         sharpe=r.mean() / r.std() * np.sqrt(252), dd=dd,
                         calmar=ann / abs(dd) if dd < 0 else np.nan,
                         total=eq.iloc[-1] / 1e7 - 1))
    return pd.DataFrame(rows).sort_values("calmar", ascending=False)
