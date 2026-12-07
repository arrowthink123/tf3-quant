"""派生表：连续合约 / ATM 期限结构 / VRP。

输入  tables/futures_daily.parquet, options_daily.parquet, main_vendor.parquet,
      opt_atm_cffex.parquet
输出  tables/main_adj.parquet      比率调整后的主力连续（可直接算收益）
      tables/opt_atm.parquet       每个 (日期, 品种, 到期月) 的 ATM / 25d / skew
      tables/opt_front.parquet     每个 (日期, 品种) 的近月 + 次月（期限结构）
      tables/vrp_daily.parquet     日频 VRP 面板（回测主表）
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from dbconfig import TABLES, canon_prod, say

t0 = time.time()
ANN = np.sqrt(252.0) * 100.0


def _save(df: pd.DataFrame, name: str) -> None:
    p = TABLES / f"{name}.parquet"
    df.to_parquet(p, index=False)
    say(f"  -> {p.name:<28} {len(df):>9,} 行  {p.stat().st_size/1e6:7.1f} MB")


# ---------------------------------------------------------------- 1. 主力连续
def build_main_adj() -> pd.DataFrame:
    say("[1] 主力连续（最大持仓 + 比率调整）...")
    F = pd.read_parquet(TABLES / "futures_daily.parquet")
    F["price"] = F["settle"].where(F["settle"] > 0, F["close"])
    F = F[F["price"] > 0]
    out = []
    for prod, g in F.groupby("prod", sort=False):
        g = g.dropna(subset=["price"])
        if g["date"].nunique() < 500:   # 历史太短的（只有最近新浪合约）改用供应商主连
            continue
        price = g.pivot_table(index="date", columns="contract", values="price",
                              aggfunc="last")
        oi = g.pivot_table(index="date", columns="contract", values="oi",
                           aggfunc="last").reindex_like(price)
        ymm = g.groupby("contract")["yyyymm"].first()
        dates = price.index
        cur_ym = dates.year * 100 + dates.month
        live = np.array([ymm.values[None, :] >= (cur_ym.values[:, None] - 1)])[0]

        pv = price.to_numpy()
        ov = oi.to_numpy()
        has_oi = np.isfinite(ov)
        score = np.where(has_oi, ov, -1.0)
        # 无持仓的品种：按最近到期月选（到期月越接近今天越好）
        near = np.where(live, -np.abs(ymm.values[None, :] - cur_ym.values[:, None]), -1e9)
        use_oi = has_oi.sum(axis=1) >= 3
        score = np.where(use_oi[:, None], score, near)
        score = np.where(live, score, -np.inf)
        score = np.where(np.isfinite(pv), score, -np.inf)
        pick = score.argmax(axis=1)
        cols = price.columns.to_numpy()

        ret = np.zeros(len(dates))
        main_c = np.empty(len(dates), dtype=object)
        status = np.empty(len(dates), dtype=object)
        pick_by = np.where(use_oi, "oi", "front").astype(object)
        prev_c, prev_p = None, np.nan
        for i in range(len(dates)):
            c = cols[pick[i]]
            main_c[i] = c
            p = pv[i, pick[i]]
            if not np.isfinite(p):
                ret[i] = 0.0
                status[i] = "no_price"
                continue
            if prev_c is None:
                ret[i] = 0.0
                status[i] = "first"
            elif c == prev_c:
                ret[i] = p / prev_p - 1.0 if prev_p > 0 else 0.0
                status[i] = "hold"
            else:
                j = list(cols).index(c)
                p_prev_new = pv[i - 1, j]          # 新合约昨日价（消除换月跳空）
                ret[i] = p / p_prev_new - 1.0 if p_prev_new > 0 else 0.0
                status[i] = "roll"
            prev_c, prev_p = c, p
        ret = np.clip(np.nan_to_num(ret, nan=0.0), -0.25, 0.25)
        adj = 1000.0 * np.cumprod(1.0 + ret)
        df = pd.DataFrame(dict(date=dates, prod=prod, main_contract=main_c,
                               price=pv[np.arange(len(dates)), pick],
                               ret=ret, adj_close=adj, oi=ov[np.arange(len(dates)), pick],
                               status=status, pick=pick_by))
        out.append(df)
    M = pd.concat(out, ignore_index=True)
    ex_map = F.groupby("prod")["exchange"].first().to_dict()
    M["exchange"] = M["prod"].map(ex_map)

    # 覆盖不足的品种：退回供应商主力连续（不做复权，标 source 区分）
    have = set(M["prod"].unique())
    V = pd.read_parquet(TABLES / "main_vendor.parquet")
    V["price"] = V["settle"].where(V["settle"] > 0, V["close"])
    V = V[V["price"] > 0]

    # 合约数据开始较晚的品种：前面拼供应商主连（status=vendor，未复权）
    # 目的：不让「本次补了大商所逐合约」反而丢掉 2005-2017 的长历史。
    start_map = M.groupby("prod")["date"].min()
    pre = []
    for prod, g in V.groupby("prod", sort=False):
        if prod not in have:
            continue
        g = g.sort_values("date")
        cstart = start_map.get(prod)
        if pd.isna(cstart) or (cstart - g["date"].min()).days < 365:
            continue
        v = g[g["date"] < cstart].copy()
        if len(v) < 100:
            continue
        v["ret"] = v["price"].pct_change().clip(-0.25, 0.25).fillna(0.0)
        adj = 1000.0 * np.cumprod(1.0 + v["ret"].to_numpy())
        v["adj_close"] = adj * (1000.0 / adj[-1])   # 与合约段起点 1000 对齐
        pre.append(v.assign(main_contract="", status="vendor", pick="vendor",
                          prod=prod, exchange=ex_map.get(prod, "")))
    if pre:
        M = pd.concat([M, pd.concat(pre, ignore_index=True)], ignore_index=True)
        say(f"    长历史拼接：{len(pre)} 个品种补回供应商主连")

    fb = []
    for prod, g in V.groupby("prod", sort=False):
        if prod in have:
            continue
        g = g.sort_values("date")
        g["ret"] = g["price"].pct_change().clip(-0.25, 0.25).fillna(0.0)
        g["adj_close"] = 1000.0 * np.cumprod(1.0 + g["ret"].to_numpy())
        fb.append(g.assign(main_contract="", status="vendor", pick="vendor", prod=prod))
    if fb:
        Fb = pd.concat(fb, ignore_index=True)
        vx = V.groupby("prod")["exchange"].first().to_dict()
        Fb["exchange"] = Fb["prod"].map(vx)
        M = pd.concat([M, Fb[["date", "prod", "main_contract", "price", "ret",
                              "adj_close", "oi", "status", "pick", "exchange"]]],
                      ignore_index=True)
    M = M.sort_values(["prod", "date"]).reset_index(drop=True)
    _save(M, "main_adj")
    return M


# ---------------------------------------------------------------- 2. ATM 面板
def build_opt_atm() -> pd.DataFrame:
    say("[2] 期权 ATM / 25d / skew ...")
    O = pd.read_parquet(TABLES / "options_daily.parquet",
                        columns=["date", "exchange", "prod", "yyyymm", "expiry_date",
                                 "dte", "cp", "strike", "F", "oi", "volume", "iv",
                                 "delta"])
    O = O[O["iv"].between(0.005, 3.0)]
    ad = O["delta"].abs()
    O["_atm"] = ad.between(0.35, 0.65)
    O["_c25"] = (O["cp"] == "C") & O["delta"].between(0.15, 0.40)
    O["_p25"] = (O["cp"] == "P") & O["delta"].between(-0.40, -0.15)
    O["_w"] = O["oi"].fillna(0.0) + 1.0
    for c in ("_atm", "_c25", "_p25"):
        O[c + "_iv"] = O["iv"].where(O[c])
        O[c + "_w"] = O["_w"].where(O[c])
    keys = ["date", "exchange", "prod", "yyyymm", "expiry_date", "dte"]
    A = O.groupby(keys, observed=True).agg(
        F=("F", "median"),
        n_strikes=("strike", "nunique"),
        oi_sum=("oi", "sum"),
        vol_sum=("volume", "sum"),
        iv_atm=("_atm_iv", "mean"),
        iv_c25=("_c25_iv", "mean"),
        iv_p25=("_p25_iv", "mean"),
    ).reset_index()
    # 用 OI 加权覆盖简单均值
    W = O.groupby(keys, observed=True).agg(
        w_atm=("_atm_w", "sum"), w_c25=("_c25_w", "sum"), w_p25=("_p25_w", "sum"),
    ).reset_index()
    num = O.assign(
        _n_atm=O["_atm_iv"] * O["_atm_w"],
        _n_c25=O["_c25_iv"] * O["_c25_w"],
        _n_p25=O["_p25_iv"] * O["_p25_w"],
    ).groupby(keys, observed=True)[["_n_atm", "_n_c25", "_n_p25"]].sum().reset_index()
    A = A.drop(columns=["iv_atm", "iv_c25", "iv_p25"]).merge(num, on=keys).merge(
        W[keys + ["w_atm", "w_c25", "w_p25"]], on=keys)
    for c, w in (("atm", "w_atm"), ("c25", "w_c25"), ("p25", "w_p25")):
        A[f"iv_{c}"] = (A[f"_n_{c}"] / A[w].replace(0, np.nan))
    A = A.drop(columns=["_n_atm", "_n_c25", "_n_p25", "w_atm", "w_c25", "w_p25"])
    A["skew25"] = (A["iv_p25"] - A["iv_c25"]) * 100.0
    A = A[A["n_strikes"] >= 4].reset_index(drop=True)

    # 并入 IO（中金所）
    C = pd.read_parquet(TABLES / "opt_atm_cffex.parquet")
    C = C.rename(columns={"S": "F"})
    C["n_strikes"] = C["n_strikes"].fillna(0).astype(int)
    C["oi_sum"] = np.nan
    C["vol_sum"] = np.nan
    C["iv_c25"] = np.nan
    C["iv_p25"] = np.nan
    A = pd.concat([A, C[A.columns]], ignore_index=True)
    A = (A.sort_values(["prod", "date", "yyyymm"])
          .drop_duplicates(["date", "prod", "yyyymm"], keep="last")
          .reset_index(drop=True))
    _save(A, "opt_atm")
    return A


# ---------------------------------------------------------------- 3. 近月期限结构
def build_front() -> pd.DataFrame:
    say("[3] 近月 + 次月（期限结构）...")
    A = pd.read_parquet(TABLES / "opt_atm.parquet")
    A = A[A["dte"] >= 5].sort_values(["date", "prod", "expiry_date"])
    A["_rk"] = A.groupby(["date", "prod"], sort=False).cumcount()
    keep = ["date", "prod", "yyyymm", "expiry_date", "dte", "F", "iv_atm",
            "iv_c25", "iv_p25", "skew25", "n_strikes", "oi_sum", "vol_sum"]
    a = A[A["_rk"] == 0][keep]
    b = A[A["_rk"] == 1][keep]
    Fr = a.merge(b, on=["date", "prod"], how="left", suffixes=("_1", "_2"))
    Fr["ts_slope"] = (Fr["F_1"] / Fr["F_2"] - 1.0) * 100.0
    Fr["ts_ann"] = Fr["ts_slope"] * 365.0 / (Fr["dte_2"] - Fr["dte_1"]).clip(lower=1)
    Fr["iv_slope"] = (Fr["iv_atm_2"] - Fr["iv_atm_1"]) * 100.0
    Fr = Fr.rename(columns={"yyyymm_1": "exp1", "yyyymm_2": "exp2",
                            "dte_1": "dte1", "dte_2": "dte2",
                            "F_1": "F1", "F_2": "F2",
                            "iv_atm_1": "iv_atm_1", "skew25_1": "skew25_1"})
    ex = A.groupby("prod")["exchange"].first()
    Fr["exchange"] = Fr["prod"].map(ex)
    Fr = Fr.sort_values(["prod", "date"]).reset_index(drop=True)
    _save(Fr, "opt_front")
    return Fr


# ---------------------------------------------------------------- 4. VRP 面板
def build_vrp() -> pd.DataFrame:
    say("[4] VRP 日频面板 ...")
    M = pd.read_parquet(TABLES / "main_adj.parquet",
                        columns=["date", "prod", "ret", "adj_close"])
    Fr = pd.read_parquet(TABLES / "opt_front.parquet")
    rows = []
    for prod, g in M.groupby("prod", sort=False):
        g = g.sort_values("date").copy()
        r = g["ret"].to_numpy()
        s = pd.Series(r, index=g["date"])
        g["rv20"] = s.rolling(20, min_periods=12).std().to_numpy() * ANN
        g["rv60"] = s.rolling(60, min_periods=30).std().to_numpy() * ANN
        g["rv_fwd5"] = s.rolling(5).std().shift(-5).to_numpy() * ANN
        g["rv_fwd20"] = s.rolling(20).std().shift(-20).to_numpy() * ANN
        rows.append(g)
    R = pd.concat(rows, ignore_index=True)
    V = R.merge(Fr.drop(columns=["exchange"]), on=["date", "prod"], how="left")
    V["iv_atm_pct"] = V["iv_atm_1"] * 100.0
    V["iv_c25_pct"] = V["iv_c25_1"] * 100.0
    V["iv_p25_pct"] = V["iv_p25_1"] * 100.0
    V["vrp"] = V["iv_atm_pct"] - V["rv20"]
    V["vrp_fwd"] = V["iv_atm_pct"] - V["rv_fwd20"]
    V["log_moneyness"] = np.log(V["F1"] / V["adj_close"])
    # 因果分位（过去 252 日）
    g = V.groupby("prod", sort=False)
    for col in ("vrp", "iv_atm_pct", "skew25_1"):
        if col not in V:
            continue
        V[col.replace("_pct", "") + "_pct252"] = g[col].transform(
            lambda x: x.rolling(252, min_periods=60).rank(pct=True))
    V = V.sort_values(["prod", "date"]).reset_index(drop=True)
    _save(V, "vrp_daily")
    return V


def main() -> None:
    say("=" * 78)
    say("派生表")
    say("=" * 78)
    for fn in (build_main_adj, build_opt_atm, build_front, build_vrp):
        t1 = time.time()
        fn()
        say(f"    ({time.time()-t1:.0f}s)")
    say(f"完成，用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
