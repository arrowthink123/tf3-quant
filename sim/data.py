"""数据与合约规格（模拟交易系统）。"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DB = BASE / "db" / "tables"

# 手续费（元/手，单边，近似）与保证金率；缺省值保守
FEE = {"AG": 3.0, "AU": 10.0, "CU": 15.0, "AL": 3.0, "ZN": 3.0, "RB": 4.0, "HC": 4.0,
       "SC": 20.0, "MA": 3.0, "TA": 3.0, "P": 3.0, "Y": 3.0, "OI": 3.0, "RM": 1.5,
       "SR": 3.0, "CF": 4.3, "SA": 3.5, "FG": 6.0, "RU": 3.0, "BU": 2.0, "I": 0.01,
       "J": 0.01, "JM": 0.01, "LC": 6.0, "SI": 3.0, "AO": 3.0, "BR": 3.0}
MARGIN = {"AG": 0.15, "AU": 0.12, "SC": 0.15, "CU": 0.12}
DEFAULT_FEE, DEFAULT_MARGIN = 3.0, 0.12

PERIOD_FILE = {"1m": "futures_1m", "5m": "futures_5m", "15m": "futures_15m",
               "30m": "futures_30m", "60m": "futures_60m", "1d": "main_vendor"}


def products() -> pd.DataFrame:
    src = DB / "products.parquet"
    if not src.exists():                 # 没有合约规格表 → 退回默认值（乘数/跳动/保证金用手册默认）
        print(f"[data] {src} 缺失，退回默认合约规格")
        return pd.DataFrame(columns=["name", "mult", "tick", "fee", "margin", "exchange"])
    p = pd.read_parquet(src)
    p["prod"] = p["prod"].astype(str).str.upper()
    p = p.drop_duplicates("prod").set_index("prod")
    p["fee"] = [FEE.get(k, DEFAULT_FEE) for k in p.index]
    p["margin"] = [MARGIN.get(k, DEFAULT_MARGIN) for k in p.index]
    return p[["name", "mult", "tick", "fee", "margin", "exchange"]]


def _agg(df: pd.DataFrame, rule: str | None) -> pd.DataFrame:
    if rule is None:
        return df
    g = df.set_index("dt").resample(rule, label="right", closed="right")
    out = pd.DataFrame(dict(o=("o", "first"), h=("h", "max"), l=("l", "min"),
                            c=("c", "last"), v=("v", "sum"))).dropna()
    out = out.reset_index().rename(columns={"dt": "dt"})
    return out


def load_bars(symbol: str, period: str) -> pd.DataFrame:
    """返回 DataFrame[dt, o, h, l, c, v]。日线用主力连续（main_vendor）。"""
    if period == "1d":
        # main_adj 覆盖不全（部分品种只到 2017），默认用 main_vendor
        p_adj = DB / "main_adj.parquet"
        prod0 = symbol.upper().replace("0", "")
        use_adj = False
        if p_adj.exists() and os.environ.get("SIM_ADJ", "0") == "1":
            d = pd.read_parquet(p_adj, columns=["date", "prod", "open", "high", "low", "close",
                                                "adj_close", "volume"])
            d["prod"] = d["prod"].astype(str).str.upper()
            prod = symbol.upper().replace("0", "")
            d = d[d["prod"] == prod].copy()
            d = d[(d["close"] > 0) & d["adj_close"].notna()]
            fac = d["adj_close"] / d["close"]
            for c in ("open", "high", "low"):
                d[c] = d[c] * fac
            d["close"] = d["adj_close"]
            out = d.rename(columns={"date": "dt", "open": "o", "high": "h", "low": "l",
                                    "close": "c", "volume": "v"})
        else:
            d = pd.read_parquet(DB / "main_vendor.parquet",
                                columns=["date", "prod", "open", "high", "low", "close", "volume"])
            d["prod"] = d["prod"].astype(str).str.upper()
            prod = symbol.upper().replace("0", "")
            d = d[d["prod"] == prod]
            out = d.rename(columns={"date": "dt", "open": "o", "high": "h", "low": "l",
                                    "close": "c", "volume": "v"})
        out["dt"] = pd.to_datetime(out["dt"])
        out["v"] = out["v"].fillna(0.0)
        out = out.dropna(subset=["o", "h", "l", "c"])
        return out[["dt", "o", "h", "l", "c", "v"]].sort_values("dt").reset_index(drop=True)

    f = PERIOD_FILE.get(period)
    if f is None:
        raise ValueError(f"未知周期 {period}")
    d = pd.read_parquet(DB / f"{f}.parquet",
                        columns=["datetime", "symbol", "open", "high", "low", "close", "volume"])
    d["datetime"] = pd.to_datetime(d["datetime"])
    d = d[d["symbol"] == symbol]
    if not len(d):
        raise ValueError(f"{symbol} 在 {period} 没有数据")
    x = d.rename(columns={"datetime": "dt", "open": "o", "high": "h", "low": "l",
                          "close": "c", "volume": "v"})[["dt", "o", "h", "l", "c", "v"]]
    x["v"] = x["v"].fillna(0.0)          # 老数据 volume 缺失，按 0 处理（不影响 K 线）
    x = x.dropna(subset=["o", "h", "l", "c"]).drop_duplicates("dt")
    x = x.sort_values("dt").reset_index(drop=True)
    return x


def catalog() -> list[dict]:
    """给 UI 用的标的清单（每个周期下 bar 数最多的前 40 个）。"""
    out = []
    for period, f in PERIOD_FILE.items():
        if period == "1d":
            d = pd.read_parquet(DB / "main_vendor.parquet", columns=["date", "prod"])
            g = d.groupby("prod").size().sort_values(ascending=False).head(40)
            for prod, n in g.items():
                out.append(dict(symbol=f"{prod}0".upper(), prod=str(prod).upper(), period=period,
                                bars=int(n), t0="", t1="", name=str(prod).upper()))
            continue
        p = DB / f"{f}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["datetime", "symbol"])
        d["datetime"] = pd.to_datetime(d["datetime"])
        g = d.groupby("symbol").agg(n=("datetime", "size"), t0=("datetime", "min"), t1=("datetime", "max"))
        g = g.sort_values("n", ascending=False).head(40)
        for sym, r in g.iterrows():
            prod = "".join(ch for ch in str(sym) if ch.isalpha()).upper()
            out.append(dict(symbol=str(sym), prod=prod, period=period, bars=int(r["n"]),
                            t0=str(r["t0"]), t1=str(r["t1"]), name=prod))
    return out


# ---------------------------------------------------------------- 复权连续（自建）
_CACHE = BASE / "sim" / "out" / "cache"
_CACHE.mkdir(parents=True, exist_ok=True)


def load_bars_adj(symbol: str, period: str = "1d") -> pd.DataFrame:
    """用 futures_daily 全合约自建「主力连续 + 比例复权」日线，消除换月跳空。

    做法：每个交易日取成交量最大的合约为主力；换月时按 `新合约收盘 / 旧合约收盘`
    的比例累乘得到复权因子，对 OHLC 统一缩放（价格序列连续、收益率无跳空）。
    缓存到 sim/out/cache/adj_<PROD>.parquet。
    """
    prod = "".join(ch for ch in symbol if ch.isalpha()).upper()
    cpath = _CACHE / f"adj_{prod}.parquet"
    src = DB / "futures_daily.parquet"
    if not src.exists():                       # 没有逐合约数据（例如只抓了主连）→ 退回主连
        return load_bars(symbol, period)
    fresh = cpath.exists() and src.exists() and cpath.stat().st_mtime >= src.stat().st_mtime
    if fresh:
        d = pd.read_parquet(cpath)
    else:
        raw = pd.read_parquet(DB / "futures_daily.parquet",
                              columns=["date", "prod", "contract", "open", "high", "low",
                                       "close", "volume", "oi"])
        raw["prod"] = raw["prod"].astype(str).str.upper()
        x = raw[raw["prod"] == prod].copy()
        if not len(x):
            raise ValueError(f"{prod} 没有日线数据")
        x["date"] = pd.to_datetime(x["date"])
        x = x[x["close"] > 0]
        # 主力 = 当日成交量最大（量缺失用持仓量）
        x["score"] = x["volume"].fillna(x["oi"]).fillna(0)
        main = (x.sort_values(["date", "score"]).groupby("date").tail(1)
                 .sort_values("date").reset_index(drop=True))
        fac = np.ones(len(main))
        for i in range(1, len(main)):
            prev, cur = main.iloc[i - 1], main.iloc[i]
            if cur["contract"] != prev["contract"]:
                ratio = cur["close"] / prev["close"]
                fac[i] = fac[i - 1] * ratio
            else:
                fac[i] = fac[i - 1]
        out = pd.DataFrame(dict(
            dt=main["date"], o=main["open"] * fac, h=main["high"] * fac,
            l=main["low"] * fac, c=main["close"] * fac, v=main["volume"].fillna(0.0),
            raw_close=main["close"], contract=main["contract"]))
        out = out.dropna(subset=["o", "h", "l", "c"])
        out.to_parquet(cpath, index=False)
        d = out
    return d[["dt", "o", "h", "l", "c", "v"]].reset_index(drop=True)
