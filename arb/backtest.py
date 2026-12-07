"""套利账本：逐日盯市、保证金、到期收敛。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from . import data as D

ANN = 252


@dataclass
class ArbResult:
    daily: pd.DataFrame
    trades: pd.DataFrame
    positions: pd.DataFrame


def _series(d: dict, key: str) -> pd.Series:
    s = d.get(key)
    return s if s is not None else pd.Series(dtype=float)


def run(trades: pd.DataFrame, cfg: C.ArbConfig) -> ArbResult:
    if trades.empty:
        return ArbResult(pd.DataFrame(), trades, pd.DataFrame())
    o = D.load_options()
    f = D.load_futures()
    days = pd.DatetimeIndex(sorted(set(o["date"]) | set(f["date"])))
    days = days[(days >= pd.Timestamp(cfg.start)) & (days <= pd.Timestamp(cfg.end))]
    op, fu = D.price_lookups()

    pnl_parts, marg_parts, pos_rows, tr_rows = [], [], [], []
    accepted: list = []
    for r in trades.itertuples(index=False):
        idx = days[(days >= r.entry) & (days <= r.expiry)]
        if len(idx) == 0:
            continue
        c = _series(op, r.c_contract).reindex(idx).ffill()
        p = _series(op, r.p_contract).reindex(idx).ffill()
        ft = _series(fu, r.fut_contract).reindex(idx).ffill()
        # 到期日一律用期货结算价重估期权内在价值（期权最后交易日可能早于到期日）
        if idx[-1] >= r.expiry:
            S = float(ft.iloc[-1])
            c.iloc[-1] = max(0.0, S - r.K)
            p.iloc[-1] = max(0.0, r.K - S)
        if c.isna().any() or p.isna().any() or ft.isna().any():
            continue
        sgn = r.sgn
        mult = C.OPT_MULT[r.prod]
        val = sgn * r.n * mult * ((c - p) - (r.c0 - r.p0) - (ft - r.f0)) - r.cost
        pnl = val.diff()
        pnl.iloc[0] = val.iloc[0]
        fmult = C.FUT_MULT[C.UNDER[r.prod]]
        if sgn > 0:      # 卖 put
            prem = p.to_numpy()
            otm = np.maximum(0.0, ft.to_numpy() - r.K)
        else:            # 卖 call
            prem = c.to_numpy()
            otm = np.maximum(0.0, r.K - ft.to_numpy())
        m_opt = prem * mult + np.maximum(cfg.margin_rate_opt * ft.to_numpy() - otm,
                                         cfg.margin_min_opt * ft.to_numpy()) * mult
        margin = r.n * m_opt + cfg.margin_rate_fut * ft.to_numpy() * fmult
        # 组合保证金上限：开仓时检查当前同时持仓（持有期不强制平仓，记录 breach）
        active_m0 = sum(t.margin0 for t in accepted
                        if t.entry <= r.entry <= t.expiry)
        if active_m0 + r.margin0 > cfg.max_margin_usage * cfg.capital:
            tr_rows.append(dict(**r._asdict(), accepted=0, reason="margin_cap",
                                pnl=0.0, margin_max=0.0))
            continue
        accepted.append(r)
        pnl_parts.append(pnl.rename(int(r.tid)))
        marg_parts.append(pd.Series(margin, index=idx).rename(int(r.tid)))
        pos_rows.append(pd.DataFrame({"date": idx, "tid": int(r.tid), "prod": r.prod,
                                      "kind": r.kind, "margin": margin}))
        tr_rows.append(dict(**r._asdict(), accepted=1, reason="",
                            pnl=float(val.iloc[-1]), margin_max=float(margin.max()),
                            exit=idx[-1]))

    if not pnl_parts:
        return ArbResult(pd.DataFrame(), pd.DataFrame(tr_rows), pd.DataFrame())
    pnl = pd.concat(pnl_parts, axis=1).reindex(days).fillna(0.0).sum(axis=1)
    margin = pd.concat(marg_parts, axis=1).reindex(days).fillna(0.0).sum(axis=1)
    equity = cfg.capital + pnl.cumsum()
    daily = pd.DataFrame({"pnl": pnl, "margin": margin, "equity": equity})
    daily["daily_ret"] = daily["pnl"] / daily["equity"].shift(1).fillna(cfg.capital)
    daily["margin_usage"] = daily["margin"] / daily["equity"].replace(0, np.nan)
    daily.index.name = "date"
    return ArbResult(daily, pd.DataFrame(tr_rows), pd.concat(pos_rows, ignore_index=True)
                     if pos_rows else pd.DataFrame())


def perf(daily: pd.DataFrame, capital: float) -> dict:
    if daily.empty:
        return {}
    r = daily["daily_ret"].fillna(0.0)
    eq = daily["equity"]
    n = len(r)
    ann = (eq.iloc[-1] / capital) ** (ANN / n) - 1 if n else np.nan
    vol = r.std() * np.sqrt(ANN)
    dd = (eq / eq.cummax() - 1).min()
    return dict(days=n, total_return=eq.iloc[-1] / capital - 1, ann_return=ann,
                ann_vol=vol, sharpe=r.mean() / r.std() * np.sqrt(ANN) if r.std() else np.nan,
                max_drawdown=dd, calmar=ann / abs(dd) if dd < 0 else np.nan,
                win_days=float((r > 0).mean()), total_pnl=float(daily["pnl"].sum()),
                avg_margin_usage=float(daily["margin_usage"].mean()),
                max_margin_usage=float(daily["margin_usage"].max()),
                margin_breach_days=int((daily["margin_usage"] > 0.65).sum()))
