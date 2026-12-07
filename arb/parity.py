"""转换/反转套利：期权合成远期 vs 同到期月期货。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data as D


def select_trades(groups: pd.DataFrame, cfg: C.ArbConfig) -> pd.DataFrame:
    """每个 (prod, expiry) 只在第一次满足阈值时开一笔，持有到期（无未来函数）。"""
    g = groups.sort_values("date")
    rows = []
    for (p, ym), x in g.groupby(["prod", "yyyymm"], sort=False):
        ok = x[(x["net"] >= cfg.min_net) & (x["ann"] >= cfg.min_ann) & (x["T"] > 0.01)]
        if ok.empty:
            continue
        r = ok.iloc[0]
        sgn = 1 if r["edge"] > 0 else -1     # +1 conversion / -1 reversal
        mult = C.OPT_MULT[p]
        fmult = C.FUT_MULT[C.UNDER[p]]
        fut = float(r["f0"])
        if sgn > 0:      # 卖 put
            otm = max(0.0, fut - float(r["K"]))
            pshort = float(r["p0"])
        else:            # 卖 call
            otm = max(0.0, float(r["K"]) - fut)
            pshort = float(r["c0"])
        m_opt = (pshort * mult
                 + max(cfg.margin_rate_opt * fut - otm, cfg.margin_min_opt * fut) * mult)
        margin0 = r["n"] * m_opt + cfg.margin_rate_fut * fut * fmult
        rows.append(dict(
            entry=r["date"], expiry=r["expiry"], prod=p, yyyymm=ym, T=r["T"],
            K=float(r["K"]), n=int(r["n"]), sgn=sgn,
            kind="conversion" if sgn > 0 else "reversal",
            c_contract=r["c_contract"], p_contract=r["p_contract"],
            fut_contract=r["fut_contract"], c0=float(r["c0"]), p0=float(r["p0"]),
            f0=fut, edge=float(r["edge"]), cost=float(r["cost"]),
            net=float(r["net"]), ann=float(r["ann"]), margin0=float(margin0),
            volC=float(r["volC"]), volP=float(r["volP"]),
        ))
    out = pd.DataFrame(rows).sort_values("entry").reset_index(drop=True)
    out["tid"] = np.arange(len(out))
    return out
