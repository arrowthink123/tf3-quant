"""绩效与对账指标。"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def perf(daily: pd.DataFrame, equity0: float) -> dict:
    if daily.empty:
        return {}
    eq = daily["equity"].astype(float)
    ret = daily["daily_ret"].astype(float).fillna(0.0)
    n = len(ret)
    total = eq.iloc[-1] / equity0 - 1
    ann = (eq.iloc[-1] / equity0) ** (ANN / n) - 1 if n else np.nan
    vol = ret.std() * np.sqrt(ANN)
    sharpe = ret.mean() / ret.std() * np.sqrt(ANN) if ret.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    calmar = ann / abs(dd) if dd < 0 else np.nan
    return dict(
        days=n, total_return=total, ann_return=ann, ann_vol=vol,
        sharpe=sharpe, max_drawdown=dd, calmar=calmar,
        win_days=float((ret > 0).mean()),
        best_day=float(ret.max()), worst_day=float(ret.min()),
        avg_margin_usage=float(daily["margin_usage"].mean()),
        max_margin_usage=float(daily["margin_usage"].max()),
        margin_breach_days=int((daily["margin_usage"] > 0.65).sum()),
        loss_stop_days=int(daily.get("loss_stop", pd.Series(0, index=daily.index)).sum()),
        total_pnl=float(daily["pnl"].sum()),
        total_fee=float(daily["fee"].sum()),
    )


def yearly(daily: pd.DataFrame, equity0: float) -> pd.DataFrame:
    eq = daily["equity"].astype(float)
    rows = []
    prev = equity0
    for y, g in eq.groupby(eq.index.year):
        rows.append(dict(year=int(y), ret=float(g.iloc[-1] / prev - 1),
                         pnl=float(g.iloc[-1] - prev),
                         max_dd=float((g / g.cummax() - 1).min())))
        prev = g.iloc[-1]
    return pd.DataFrame(rows)


def order_stats(orders: pd.DataFrame) -> dict:
    n = len(orders)
    if not n:
        return {}
    st = orders["status"].value_counts().to_dict()
    closed = orders[orders["status"].isin(["filled", "closed"])]
    pnl = closed["pnl"].dropna()
    return dict(
        intents=n, filled=int(st.get("filled", 0) + st.get("closed", 0)),
        rejected=int(st.get("rejected", 0)), pending=int(st.get("pending", 0)),
        fill_rate=float((st.get("filled", 0) + st.get("closed", 0)) / n),
        reject_rate=float(st.get("rejected", 0) / n),
        reject_reasons=orders[orders["status"] == "rejected"]["reason"].value_counts().to_dict(),
        avg_units=float(orders["units"].mean()),
        avg_entry_cost=float(closed["entry_cost"].mean()) if len(closed) else np.nan,
        trade_win=float((pnl > 0).mean()) if len(pnl) else np.nan,
        trade_pnl_mean=float(pnl.mean()) if len(pnl) else np.nan,
        trade_pnl_median=float(pnl.median()) if len(pnl) else np.nan,
    )


def reconcile(paper: pd.DataFrame, base: pd.DataFrame, by: str = "tid") -> pd.DataFrame:
    """逐笔对账：paper - benchmark（同配权/同成本/无延迟）。"""
    a = paper.set_index(by)[["pnl", "entry_cost", "units", "est_margin", "product",
                             "sleeve", "signal_date", "fill_date", "status"]]
    b = base.set_index(by)[["pnl", "entry_cost", "units"]]
    j = a.join(b, lsuffix="_p", rsuffix="_b", how="inner")
    j = j[j["status_p"].isin(["filled", "closed"])]
    j["diff"] = j["pnl_p"] - j["pnl_b"]
    j["diff_bps"] = j["diff"] / j["est_margin"].clip(lower=1.0) * 1e4
    return j
