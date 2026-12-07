"""CFFEX 期权/期货数据与套利信号表。

核心：对每个 (date, prod, expiry) 用全部行权价的 C-P 拟合/中位数得到
期权隐含远期 F_syn，再与同到期月期货结算价 F_fut 比较：
    edge = F_fut - F_syn
    edge > 0 → conversion：买 C、卖 P、卖期货，锁定 edge
    edge < 0 → reversal  ：卖 C、买 P、买期货，锁定 -edge
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

OPTS = C.DATA / "options_cffex.parquet"
FUTS = C.DATA / "futures_cffex.parquet"
GROUPS = C.DATA / "groups.parquet"


def load_options(force: bool = False) -> pd.DataFrame:
    if OPTS.exists() and not force:
        return pd.read_parquet(OPTS)
    cols = ["date", "prod", "yyyymm", "expiry_date", "dte", "contract", "cp",
            "strike", "close", "settle", "volume", "oi", "mult"]
    o = pd.read_parquet(C.DB / "options_daily.parquet", columns=cols,
                        filters=[("prod", "in", ["IO", "HO", "MO"])])
    o["date"] = pd.to_datetime(o["date"])
    o["expiry_date"] = pd.to_datetime(o["expiry_date"])
    o["px"] = o["close"].where(o["close"] > 0, o["settle"])
    o = o[(o["px"] > 0) & (o["dte"] > 0)]
    o.to_parquet(OPTS, index=False)
    return o


def load_futures(force: bool = False) -> pd.DataFrame:
    if FUTS.exists() and not force:
        return pd.read_parquet(FUTS)
    cols = ["date", "prod", "yyyymm", "contract", "close", "settle", "volume", "mult"]
    f = pd.read_parquet(C.DB / "futures_daily.parquet", columns=cols,
                        filters=[("prod", "in", ["IF", "IH", "IM"])])
    f["date"] = pd.to_datetime(f["date"])
    f["px"] = f["close"].where(f["close"] > 0, f["settle"])
    f = f[f["px"] > 0]
    f.to_parquet(FUTS, index=False)
    return f


def build_groups(cfg: C.ArbConfig | None = None, force: bool = False) -> pd.DataFrame:
    """每个 (date, prod, expiry) 一行：F_syn、F_fut、edge、ATM 腿、成本、净收益。"""
    cfg = cfg or C.ArbConfig()
    if GROUPS.exists() and not force:
        return pd.read_parquet(GROUPS)

    o = load_options()
    o = o[(o["date"] >= pd.Timestamp(cfg.start)) & (o["date"] <= pd.Timestamp(cfg.end))]
    o["fprod"] = o["prod"].map(C.UNDER)
    f = load_futures()
    f = f[(f["date"] >= pd.Timestamp(cfg.start)) & (f["date"] <= pd.Timestamp(cfg.end))]
    f = f.rename(columns={"prod": "fprod", "px": "fut", "mult": "fmult",
                          "volume": "fvol", "contract": "fut_contract"})
    f["date"] = pd.to_datetime(f["date"])
    x = o.merge(f[["date", "fprod", "yyyymm", "fut", "fmult", "fvol", "fut_contract"]],
                on=["date", "yyyymm", "fprod"], how="inner")
    x = x[x["fvol"] > 0]

    rows = []
    for (d, p, ym), g in x.groupby(["date", "prod", "yyyymm"], sort=False):
        if g["strike"].nunique() < cfg.min_strikes:
            continue
        c = g.pivot_table(index="strike", columns="cp", values="px", aggfunc="last")
        v = g.pivot_table(index="strike", columns="cp", values="volume", aggfunc="last")
        oi = g.pivot_table(index="strike", columns="cp", values="oi", aggfunc="last")
        if not {"C", "P"}.issubset(c.columns):
            continue
        c = c.dropna(subset=["C", "P"])
        v = v.reindex(c.index)
        oi = oi.reindex(c.index)
        if len(c) < cfg.min_strikes:
            continue
        T = float(g["dte"].min()) / 365.0
        if T <= 0:
            continue
        DF = float(np.exp(-cfg.r * T))
        syn = float(np.median(c.index.to_numpy() + (c["C"] - c["P"]).to_numpy() / DF))
        fut = float(g["fut"].iloc[0])
        edge = fut - syn
        n = int(round(float(g["fmult"].iloc[0]) / float(g["mult"].iloc[0])))

        # 流动性过滤 + 选 ATM 附近的腿
        liquid = (v["C"].fillna(0) >= cfg.min_volume) & (v["P"].fillna(0) >= cfg.min_volume) \
                 & (oi["C"].fillna(0) >= cfg.min_oi) & (oi["P"].fillna(0) >= cfg.min_oi)
        cand = c[liquid]
        if cand.empty:
            continue
        K = float(cand.index[np.argmin(np.abs(cand.index.to_numpy() - syn))])
        cr = g[(g["strike"] == K) & (g["cp"] == "C")].iloc[0]
        pr = g[(g["strike"] == K) & (g["cp"] == "P")].iloc[0]
        # 用被选中的那一档 ATM 重算 edge（中位数只用于选 ATM，不能直接当交易边际）
        edge = fut - (K + (float(cr["px"]) - float(pr["px"])) / DF)
        cost = (n * (cfg.fee_opt + cfg.slip_opt * C.OPT_MULT[p])
                + cfg.fee_fut_bp * fut * C.FUT_MULT[C.UNDER[p]]
                + cfg.slip_fut * C.FUT_MULT[C.UNDER[p]]
                + n * cfg.fee_exercise + cfg.buffer)
        net = abs(edge) * n * C.OPT_MULT[p] - cost
        ann = net / (fut * n * C.OPT_MULT[p]) * 365.0 / T
        rows.append(dict(
            date=d, prod=p, yyyymm=int(ym), expiry=pd.Timestamp(cr["expiry_date"]),
            T=T, DF=DF, syn=syn, fut=fut, edge=edge, n=n,
            K=K, c_contract=cr["contract"], p_contract=pr["contract"],
            fut_contract=cr["fut_contract"], c0=float(cr["px"]), p0=float(pr["px"]),
            f0=fut, volC=float(cr["volume"]), volP=float(pr["volume"]),
            oiC=float(cr["oi"]), oiP=float(pr["oi"]),
            cost=cost, net=net, ann=ann,
        ))
    out = pd.DataFrame(rows).sort_values(["prod", "yyyymm", "date"]).reset_index(drop=True)
    out.to_parquet(GROUPS, index=False)
    return out


def price_lookups() -> tuple[dict, dict]:
    """contract -> 以 date 为索引的 settle 序列（用于逐日 MTM）。"""
    o = load_options()
    op = {c: g.set_index("date")["settle"].sort_index()
          for c, g in o.groupby("contract", sort=False)}
    f = load_futures()
    fu = {c: g.set_index("date")["settle"].sort_index()
          for c, g in f.groupby("contract", sort=False)}
    return op, fu


if __name__ == "__main__":
    g = build_groups(force=True)
    print(g.shape, g.groupby("prod").size().to_dict())
