"""扩展面板：对数收益/RV/OHLC-Range/成交量/持仓/IV/期限/偏斜。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(__file__).resolve().parents[1] / "db"
VL = Path(__file__).resolve().parents[1] / "volcheck" / "out"
OUT = Path(__file__).resolve().parents[1] / "enh" / "out"
OUT.mkdir(parents=True, exist_ok=True)
ANN = np.sqrt(252.0)


def main():
    P = pd.read_parquet(VL / "panel.parquet")
    P["date"] = pd.to_datetime(P["date"])
    M = pd.read_parquet(DB / "tables" / "main_adj.parquet",
                        columns=["date", "prod", "main_contract"])
    M["date"] = pd.to_datetime(M["date"])
    F = pd.read_parquet(DB / "tables" / "futures_daily.parquet",
                        columns=["date", "prod", "contract", "open", "high", "low",
                                 "close", "volume", "oi"])
    F["date"] = pd.to_datetime(F["date"])
    F = F.drop_duplicates(["date", "prod", "contract"])
    P = P.merge(M, on=["date", "prod"], how="left")
    P = P.merge(F.rename(columns={"contract": "main_contract"}),
                on=["date", "prod", "main_contract"], how="left", suffixes=("", "_f"))
    # 期权信息
    fr = pd.read_parquet(DB / "tables" / "opt_front.parquet",
                         columns=["date", "prod", "iv_atm_1", "ts_slope",
                                  "skew25_1", "oi_sum_1", "vol_sum_1", "dte1"])
    fr["date"] = pd.to_datetime(fr["date"])
    fr = fr.rename(columns={"iv_atm_1": "iv", "ts_slope": "ts", "skew25_1": "skew",
                            "oi_sum_1": "oi_opt", "vol_sum_1": "vol_opt"})
    P = P.merge(fr[["date", "prod", "iv", "ts", "skew", "oi_opt", "vol_opt", "dte1"]],
                on=["date", "prod"], how="left")
    P["iv"] = P["iv"] * 100

    # 连续 OHLC 的 Range 波动
    P = P.sort_values(["prod", "date"])
    for p, g in P.groupby("prod"):
        idx = g.index
        o, h, l, c = (g["open"].astype(float), g["high"].astype(float),
                      g["low"].astype(float), g["close_f"].astype(float))
        ok = (o > 0) & (h > 0) & (l > 0) & (c > 0)
        park = np.where(ok, (np.log(h / l)) ** 2 / (4 * np.log(2)), np.nan)
        gk = np.where(ok, 0.5 * (np.log(h / l)) ** 2
                      - (2 * np.log(2) - 1) * (np.log(c / o)) ** 2, np.nan)
        P.loc[idx, "park20"] = pd.Series(park, index=idx).rolling(20, min_periods=12).mean() ** .5 * ANN * 100
        P.loc[idx, "gk20"] = pd.Series(gk, index=idx).rolling(20, min_periods=12).mean() ** .5 * ANN * 100
        P.loc[idx, "vol_z"] = np.log1p(g["volume"]).rolling(60, min_periods=20).apply(
            lambda x: (x[-1] - x.mean()) / (x.std() + 1e-9), raw=True)
        P.loc[idx, "oi_chg"] = np.log1p(g["oi_f"]).diff(5)
        P.loc[idx, "rv60"] = g["ret"].rolling(60, min_periods=40).std() * ANN * 100
    P["vol_z"] = P["vol_z"].fillna(0)
    P["oi_chg"] = P["oi_chg"].fillna(0)
    # 预测目标已存在（fwd）
    P.to_parquet(OUT / "panel2.parquet", index=False)
    print(f"rows {len(P):,} prods {P['prod'].nunique()} "
          f"iv prods {P.loc[P.iv.notna(),'prod'].nunique()}")
    print(P[["rv20", "park20", "gk20", "iv", "vol_z"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
