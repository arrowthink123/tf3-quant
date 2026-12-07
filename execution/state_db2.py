"""门控状态（qiquan 版复刻）：直接从 `db/tables/options_daily` 重建曲面摘要。

为什么要重写
------------
`opt_front.parquet` 的 `skew25` 是「25Δ put − 25Δ call」；而 qiquan 的 `skew25`
实际是 **IV(95%F) − IV(105%F)**（固定 moneyness）。名字一样、定义不同 →
db 版 skew 与研究会话 corr ≈ 0，很多 sleeve 的 gate 因此对不上。

本模块按 qiquan `mo/data/products.py::build_surface_summary` + `build_state`
逐行复刻，只把数据源换成 db：
    * 每个 (date, expiry) 用 OTM 档位、成交过滤、log_m 线性插值
    * atm_iv = interp(0)、skew25 = interp(-0.05) - interp(0.05)
    * 近月 = dte >= 5 的最早到期月
    * ret = 当日成交量最大的到期月的 F 的对数收益（避免换月跳空）
    * rv20 / rv_iv / term_slope / 250 日分位 / trend 与 qiquan 一致

用法
    python -m execution.state_db2 --prods MA,CU,AG --check
    python -m execution.state_db2 --all            # 缓存到 execution/data/state_db2/{prod}.parquet
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

OUT = C.DATA / "state_db2"
OUT.mkdir(parents=True, exist_ok=True)
UNDER = {"IO": "IF", "HO": "IH", "MO": "IM"}
PRODS = ["MO", "IO", "HO", "CU", "AL", "ZN", "AU", "AG", "RB", "SC",
         "MA", "TA", "SA", "CF", "SR", "RM", "PK", "OI"]


def _db_prod(p: str) -> str:
    return UNDER.get(p, p)


def _iv_fallback(df: pd.DataFrame) -> pd.Series:
    """db 的 iv 缺失时，用 Black-76 从 settle 反解（近似）。"""
    from math import log, sqrt, erf  # noqa: PLC0415

    def nd(x):
        return 0.5 * (1 + erf(x / sqrt(2)))

    out = df["iv"].astype(float).copy()
    miss = ~np.isfinite(out)
    if not miss.any():
        return out
    f = df["F"].to_numpy(float); k = df["strike"].to_numpy(float)
    t = np.maximum(df["dte"].to_numpy(float) / 365.0, 1e-6)
    px = df["settle"].to_numpy(float)
    is_call = (df["cp"] == "C").to_numpy()
    for i in np.where(miss.to_numpy())[0]:
        if not (np.isfinite(f[i]) and np.isfinite(k[i]) and np.isfinite(px[i])) or px[i] <= 0:
            continue
        intrinsic = max(f[i] - k[i], 0) if is_call[i] else max(k[i] - f[i], 0)
        if px[i] <= intrinsic + 1e-9:
            continue
        lo, hi = 1e-3, 5.0
        for _ in range(60):
            v = (lo + hi) / 2
            d1 = (log(f[i] / k[i]) + 0.5 * v * v * t[i]) / (v * sqrt(t[i]))
            d2 = d1 - v * sqrt(t[i])
            p = f[i] * nd(d1) - k[i] * nd(d2) if is_call[i] else k[i] * nd(-d2) - f[i] * nd(-d1)
            if p > px[i]:
                hi = v
            else:
                lo = v
        out.iloc[i] = (lo + hi) / 2
    return out


def surface(prod: str, start: str = "2018-01-01") -> pd.DataFrame:
    p = prod  # 期权自身的 prod（IO/HO/MO），不能用标的期货代码
    cols = ["date", "prod", "expiry_date", "dte", "strike", "cp", "settle", "close",
            "volume", "oi", "iv", "F"]
    o = pd.read_parquet(C.DB / "options_daily.parquet", columns=cols,
                        filters=[("prod", "in", sorted({p.upper(), p.lower()}))])
    if o.empty:
        return pd.DataFrame()
    o["date"] = pd.to_datetime(o["date"])
    o = o[o["date"] >= pd.Timestamp(start)]
    o["expiry"] = pd.to_datetime(o["expiry_date"])
    o = o[(o["settle"] > 0) & (o["F"] > 0)].copy()
    o["iv"] = _iv_fallback(o)
    o = o[np.isfinite(o["iv"]) & (o["iv"] > 0.005) & (o["iv"] < 3.0)]
    o["log_m"] = np.log(o["strike"] / o["F"])
    o["otm"] = np.where(o["strike"] < o["F"], o["cp"].eq("P"), o["cp"].eq("C"))

    rows = []
    for (d, ym), g in o.groupby(["date", "expiry"], sort=True):
        if len(g) < 6:
            continue
        s = g[g["otm"]].copy()
        if len(s) < 4:
            continue
        f = float(g["F"].iloc[0]); T = float(g["dte"].iloc[0]) / 365.0
        liq = int((s["volume"] > 0).sum())
        if liq >= 6:
            s = s[(s["volume"] > 0) | (s["log_m"].abs() < 0.02)]
        s = s.sort_values("log_m")
        if len(s) < 4:
            continue
        x, y = s["log_m"].to_numpy(), s["iv"].to_numpy()
        atm = float(np.interp(0.0, x, y))
        if x.min() < -0.04 and x.max() > 0.04:
            skew = float(np.interp(-0.05, x, y) - np.interp(0.05, x, y))
        else:
            skew = np.nan
        k_atm = float(s.iloc[np.abs(x).argmin()]["strike"])
        rows.append(dict(date=d, ym=str(ym.date()), expiry=ym, T=T, F=f, atm_iv=atm,
                         atm_strike=k_atm, skew25=skew, n_strikes=int(len(s)),
                         vol=float(g["volume"].sum()), oi=float(g["oi"].sum())))
    return pd.DataFrame(rows)


def build_state(prod: str, start: str = "2018-01-01", window: int = 250) -> pd.DataFrame:
    surf = surface(prod, start)
    if surf.empty:
        return surf
    # 近月：dte>=5 的最早到期
    surf["dte"] = (surf["expiry"] - surf["date"]).dt.days
    valid = surf[surf["dte"] >= 5]
    front = (valid.sort_values("T").groupby("date").head(1)
             .sort_values("date").reset_index(drop=True))

    # ret：当日成交量最大的到期月的 F 对数收益
    px = surf.pivot_table(index="date", columns="ym", values="F", aggfunc="last").sort_index()
    volm = surf.pivot_table(index="date", columns="ym", values="vol", aggfunc="sum").reindex_like(px)
    rets = np.log(px / px.shift())
    score = volm.fillna(0).where(rets.notna())
    ok_rows = rets.notna().any(axis=1)
    pick = pd.Series(np.nan, index=rets.index, dtype=object)
    pick.loc[ok_rows] = score.loc[ok_rows].idxmax(axis=1)
    r = pd.Series(np.nan, index=rets.index)
    for d, c in pick.items():
        if isinstance(c, str) and c in rets.columns:
            r.loc[d] = rets.at[d, c]
    st = front.copy()
    st["ret"] = st["date"].map(r)
    st["rv20"] = np.sqrt(252 * st["ret"].pow(2).rolling(20, min_periods=12).mean())
    st["rv5"] = np.sqrt(252 * st["ret"].pow(2).rolling(5, min_periods=4).mean())
    st["rv_iv"] = st["rv20"] / st["atm_iv"]

    wide = surf.pivot_table(index="date", columns="ym", values="atm_iv", aggfunc="last").sort_index()
    wide = wide[sorted(wide.columns)]
    st["term_slope"] = st["date"].map(
        wide.apply(lambda row: np.nan if row.dropna().shape[0] < 2
                   else float(row.dropna().iloc[1] - row.dropna().iloc[0]), axis=1))

    for c in ("atm_iv", "skew25", "rv_iv"):
        st[c + "_pct"] = st[c].rolling(window, min_periods=60).apply(
            lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else np.nan, raw=True)
    st["iv_pct"] = st["atm_iv_pct"]
    st["skew_pct"] = st["skew25_pct"]
    st["trend"] = (st["ret"].rolling(20, min_periods=15).sum()
                   / (st["rv20"] / np.sqrt(252)).replace(0, np.nan))
    st["product"] = prod
    return st.dropna(subset=["atm_iv", "rv20"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prods", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    prods = PRODS if args.all else [x.strip() for x in args.prods.split(",") if x.strip()]
    if not prods:
        raise SystemExit("用 --prods MA,CU 或 --all")
    for p in prods:
        t0 = time.time()
        st = build_state(p)
        f = OUT / f"{p}.parquet"
        if st is None or len(st) == 0 or "date" not in st.columns:
            print(f"  {p:<3} 跳过（无数据）")
            continue
        st.to_parquet(f, index=False)
        print(f"  {p:<3} {len(st):>5} 天  {st['date'].min().date()} ~ {st['date'].max().date()}  "
              f"({time.time()-t0:.1f}s)")
        if args.check:
            import pickle
            q = pickle.load(open(C.QQ_DATA / "multi18_results.pkl", "rb"))["per_prod"]
            if p in q:
                qs = q[p]["state"].copy(); qs["date"] = pd.to_datetime(qs["date"])
                m = qs.merge(st, on="date", suffixes=("_q", "_d"))
                cs = {c: round(float(m[f"{c}_q"].corr(m[f"{c}_d"])), 3)
                      for c in ("atm_iv", "skew25", "rv20", "term_slope", "iv_pct", "skew_pct", "trend")
                      if f"{c}_q" in m and f"{c}_d" in m}
                print("      corr", cs)


if __name__ == "__main__":
    main()
