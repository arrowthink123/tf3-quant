"""整合策略：数据层。

输入
    D:\\qiquan\\全部进度_20261031\\04_数据\\data\\multi18_results.pkl   策略库 P&L（18 品种 × 23~28 策略）
    D:\\tf3\\db\\tables\\opt_front.parquet                            ATM IV / 期限结构 / skew / OI
    D:\\tf3\\db\\tables\\main_close.parquet                           主力连续收益（算 RV，收盘价口径）
输出（内存）
    pnl / caps / R        策略库日损益、单策略运营资本、资本化收益
    state                 (date, prod) 面板：iv / rv20 / ts_slope / skew / oi / vol
    rv                    宽表（date × prod）用于 TimesFM 预测
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(__file__).resolve().parents[1] / "db"
QQ = Path(r"D:\qiquan\全部进度_20261031\04_数据\data")
OUT = Path(__file__).resolve().parents[1] / "integrated" / "out"
OUT.mkdir(parents=True, exist_ok=True)

PRODUCTS = ["AG", "AL", "AU", "CF", "CU", "HO", "IO", "MA", "MO", "OI",
            "PK", "RB", "RM", "SA", "SC", "SR", "TA", "ZN"]
# multi18 代码 -> 数据库 canonical
DBCODE = {p: p for p in PRODUCTS}
DBCODE.update({"AG": "ag", "AL": "al", "AU": "au", "CU": "cu",
               "RB": "rb", "SC": "sc", "ZN": "zn"})
# 股指期权的标的
UNDER = {"IO": "IF", "HO": "IH", "MO": "IM"}


def load_pnl():
    R = pickle.load(open(QQ / "multi18_results.pkl", "rb"))
    daily = R["daily"].astype(float).fillna(0.0)
    caps = R["caps"].astype(float)
    daily = daily.loc[:, caps.index]
    Rm = daily.div(caps, axis=1)
    return daily, caps, Rm, R["products"]


def _rv_from_returns(ret: pd.Series, win: int = 20) -> pd.Series:
    return ret.rolling(win, min_periods=max(10, win // 2)).std() * np.sqrt(252) * 100


def load_state() -> pd.DataFrame:
    """(date, prod) 面板。IV 用 opt_front（含 IO/HO/MO），RV 用标的/自身主连收益。"""
    fr = pd.read_parquet(DB / "tables" / "opt_front.parquet",
                         columns=["date", "prod", "dte1", "F1", "iv_atm_1",
                                  "skew25_1", "oi_sum_1", "vol_sum_1",
                                  "ts_slope", "exp1"])
    fr = fr.rename(columns={"iv_atm_1": "iv", "skew25_1": "skew",
                            "oi_sum_1": "oi", "vol_sum_1": "vol"})
    fr["iv"] = fr["iv"] * 100.0                      # 百分数
    fr["date"] = pd.to_datetime(fr["date"])
    # 数据库 canonical -> multi18 代码
    inv = {v: k for k, v in DBCODE.items()}
    fr["prod"] = fr["prod"].map(inv)
    fr = fr[fr["prod"].notna()]

    M = pd.read_parquet(DB / "tables" / "main_close.parquet",
                        columns=["date", "prod", "ret"])
    M["date"] = pd.to_datetime(M["date"])
    inv_m = {v: k for k, v in DBCODE.items()}
    inv_m.update({"IF": "IF", "IH": "IH", "IM": "IM"})
    M["prod"] = M["prod"].map(inv_m)
    M = M[M["prod"].notna()]
    M = M.sort_values(["prod", "date"])
    M["rv20"] = M.groupby("prod")["ret"].transform(_rv_from_returns)
    rv = M[["date", "prod", "rv20"]]

    st = fr.merge(rv, on=["date", "prod"], how="left")
    # 股指期权：用标的期货的 RV（IO->IF, HO->IH, MO->IM）
    for opt, und in UNDER.items():
        u = rv[rv["prod"] == und][["date", "rv20"]].rename(columns={"rv20": "rv_u"})
        m = st["prod"] == opt
        st.loc[m, "rv20"] = st.loc[m, "date"].map(u.set_index("date")["rv_u"])
    st["vrp"] = st["iv"] - st["rv20"]
    st = st.sort_values(["prod", "date"]).reset_index(drop=True)
    return st


def rv_wide(st: pd.DataFrame) -> pd.DataFrame:
    w = st.pivot_table(index="date", columns="prod", values="rv20", aggfunc="last")
    return w.sort_index().ffill()


if __name__ == "__main__":
    P, caps, R, prods = load_pnl()
    print("P&L", P.shape, P.index.min().date(), P.index.max().date(), "products", prods)
    st = load_state()
    print("state", st.shape, st.date.min().date(), st.date.max().date())
    print(st.groupby("prod").agg(n=("iv", "count"), d0=("date", "min"),
                                 d1=("date", "max")).to_string())
