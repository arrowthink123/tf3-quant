"""Black-76 定价 / 反解 IV / 用 put-call parity 估 F。

全部向量化（numpy），无 scipy 依赖。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

def ncdf(x: np.ndarray) -> np.ndarray:
    """标准正态 CDF（Abramowitz-Stegun 近似，误差 < 1e-7，纯向量化）。"""
    x = np.asarray(x, float)
    t = 1.0 / (1.0 + 0.2316419 * np.abs(x))
    d = 0.3989422804014327 * np.exp(-0.5 * x * x)
    p = d * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 +
              t * (-1.821255978 + t * 1.330274429))))
    return np.where(x > 0, 1.0 - p, p)


def black76(F, K, T, sigma, cp, r=0.0):
    F, K, T, sigma = map(lambda a: np.asarray(a, float), (F, K, T, sigma))
    T = np.maximum(T, 1e-8)
    sT = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sT * sT) / sT
    d2 = d1 - sT
    disc = np.exp(-r * T)
    call = disc * (F * ncdf(d1) - K * ncdf(d2))
    put = disc * (K * ncdf(-d2) - F * ncdf(-d1))
    out = np.where(np.asarray(cp) == "C", call, put)
    return np.where((sT <= 0) | ~np.isfinite(out), np.nan, out)


def implied_vol(F, K, T, price, cp, lo=1e-4, hi=5.0, iters=56):
    """向量化二分法反解 IV。无解（价格<=内在价值）返回 NaN。"""
    F, K, T, price = map(lambda a: np.asarray(a, float), (F, K, T, price))
    cp = np.asarray(cp)
    ok = np.isfinite(F) & np.isfinite(K) & np.isfinite(T) & np.isfinite(price)
    ok &= (F > 0) & (K > 0) & (T > 0) & (price > 0)
    intrinsic = np.where(cp == "C", np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    ok &= price > intrinsic * 1.0001
    a = np.full_like(F, lo, dtype=float)
    b = np.full_like(F, hi, dtype=float)
    for _ in range(iters):
        m = 0.5 * (a + b)
        v = black76(F, K, T, m, cp)
        below = v < price
        a = np.where(below, m, a)
        b = np.where(below, b, m)
    iv = 0.5 * (a + b)
    iv = np.where(ok, iv, np.nan)
    return np.where((iv > lo * 1.01) & (iv < hi * 0.99), iv, np.nan)


def parity_F(df: pd.DataFrame, date_col="date", exp_col="yyyymm",
             cp_col="cp", k_col="strike", p_col="settle",
             tol=0.35) -> pd.DataFrame:
    """按 (date, prod, expiry) 用平值附近 call-put 差反推 F（r=0）。

    返回 [date, prod, yyyymm, F, parity_err]，可直接 merge。
    """
    c = df[df[cp_col] == "C"][[date_col, "prod", exp_col, k_col, p_col]]
    p = df[df[cp_col] == "P"][[date_col, "prod", exp_col, k_col, p_col]]
    m = c.merge(p, on=[date_col, "prod", exp_col, k_col], suffixes=("_c", "_p"))
    m["diff"] = m[p_col + "_c"] - m[p_col + "_p"]
    m["absdiff"] = m["diff"].abs()
    m = m.sort_values("absdiff").groupby([date_col, "prod", exp_col]).head(1)
    m["F"] = m[k_col] + m["diff"]
    # 只保留相对平值误差可接受的
    m["parity_err"] = m["absdiff"] / m["F"].abs()
    m = m[m["parity_err"] < tol]
    return m[[date_col, "prod", exp_col, "F", "parity_err"]].rename(
        columns={date_col: "date", exp_col: "yyyymm"})
