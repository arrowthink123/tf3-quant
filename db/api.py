"""回测常用读取接口（全部走本地 parquet，无网络）。

    from api import db
    db.main("rb")                       # 主力连续（复权）
    db.vrp("ag", "2023-01-01")          # 日频 VRP 面板
    db.chain("2024-05-10", "SR")        # 某日期权全链
    db.options("au", expiry="202406")   # 某到期月全历史

约定
    - 日期一律 datetime64[ns]；prod 用交易所原始大小写（rb / SR / IF / ag）。
    - 期权 iv 是小数（0.18 = 18%），iv_atm 在 VRP 表里同时给了百分数 iv_atm_pct。
    - 任何函数都只读，返回副本，随便改。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from dbconfig import TABLES, canon_prod


def _read(name: str, **kw) -> pd.DataFrame:
    p = TABLES / f"{name}.parquet"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} 不存在：先跑 `python build.py` 和 `python derive.py`")
    return pd.read_parquet(p, **kw)


def _clip(df: pd.DataFrame, start=None, end=None, col="date") -> pd.DataFrame:
    if start is not None:
        df = df[df[col] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df[col] <= pd.Timestamp(end)]
    return df


@lru_cache(maxsize=1)
def products() -> pd.DataFrame:
    return _read("products")


@lru_cache(maxsize=1)
def calendar() -> pd.DataFrame:
    return _read("calendar")


@lru_cache(maxsize=1)
def _main_all() -> pd.DataFrame:
    return _read("main_adj")


@lru_cache(maxsize=1)
def _vrp_all() -> pd.DataFrame:
    return _read("vrp_daily")


def main(prod: str | None = None, start=None, end=None,
         adjusted: bool = True) -> pd.DataFrame:
    """主力连续日线：date / prod / main_contract / price / ret / adj_close / oi / status。"""
    d = _main_all()
    if prod:
        d = d[d["prod"] == canon_prod(prod)]
    d = _clip(d, start, end)
    if not adjusted:
        d["adj_close"] = d["price"]
    return d.reset_index(drop=True)


@lru_cache(maxsize=1)
def _main_close_all() -> pd.DataFrame:
    return _read("main_close")


def main_close(prod: str | None = None, start=None, end=None,
               adjusted: bool = True) -> pd.DataFrame:
    """**收盘价口径**主力连续（与 main() 同一换月日程，只换价格）。

    为什么需要：main() 用结算价（≈当日 VWAP）链式复权，会人为制造正自相关
    （实测 lag1 结算 +0.13 / 收盘 −0.02），凡“因子 / 趋势 / 动量”类研究用它会被高估。
    字段同 main()，另加 settle / close_fallback（1 = 当日 close 缺失已退回结算价）。
    由 `python -m db.derive_close` 生成；逐品种体检见 tables/main_close_qa.csv。
    """
    d = _main_close_all()
    if prod:
        d = d[d["prod"] == canon_prod(prod)]
    d = _clip(d, start, end)
    if not adjusted:
        d["adj_close"] = d["price"]
    return d.reset_index(drop=True)


def futures(prod: str | None = None, yyyymm: int | None = None,
            start=None, end=None) -> pd.DataFrame:
    """逐合约日线（OHLC + settle + volume + oi）。"""
    d = _read("futures_daily")
    if prod:
        d = d[d["prod"] == canon_prod(prod)]
    if yyyymm:
        d = d[d["yyyymm"] == int(yyyymm)]
    return _clip(d, start, end).reset_index(drop=True)


def intraday(prod: str | None = None, period: int = 15,
             start=None, end=None) -> pd.DataFrame:
    """15/60 分钟行情（新浪 + 本地 1 分钟聚合）。period ∈ {15, 60}。"""
    p = TABLES / f"futures_{int(period)}m.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} 不存在：先跑 backfill_intraday.py")
    d = pd.read_parquet(p)
    if prod:
        d = d[d["prod"] == canon_prod(prod)]
    if start is not None:
        d = d[d["datetime"] >= pd.Timestamp(start)]
    if end is not None:
        d = d[d["datetime"] <= pd.Timestamp(end)]
    return d.reset_index(drop=True)


def options(prod: str | None = None, expiry: int | None = None,
            start=None, end=None) -> pd.DataFrame:
    """期权日线全链（contains iv / delta / oi / F / dte）。"""
    d = _read("options_daily")
    if prod:
        d = d[d["prod"] == canon_prod(prod)]
    if expiry:
        d = d[d["yyyymm"] == int(expiry)]
    return _clip(d, start, end).reset_index(drop=True)


def chain(date, prod: str) -> pd.DataFrame:
    """某日某品种完整期权链（按到期月 + 行权价排序）。"""
    d = options(prod)
    d = d[d["date"] == pd.Timestamp(date)]
    return d.sort_values(["yyyymm", "cp", "strike"]).reset_index(drop=True)


def atm(prod: str | None = None, start=None, end=None) -> pd.DataFrame:
    """每个 (日期, 到期月) 的 ATM IV / 25d / skew。"""
    d = _read("opt_atm")
    if prod:
        d = d[d["prod"] == canon_prod(prod)]
    return _clip(d, start, end).reset_index(drop=True)


def front(prod: str | None = None, start=None, end=None) -> pd.DataFrame:
    """每个 (日期, 品种) 的近月 + 次月期限结构（ts_slope / iv_slope）。"""
    d = _read("opt_front")
    if prod:
        d = d[d["prod"] == canon_prod(prod)]
    return _clip(d, start, end).reset_index(drop=True)


def vrp(prod: str | None = None, start=None, end=None) -> pd.DataFrame:
    """回测主表：收益 + RV + IV + VRP + 期限结构 + 因果分位。"""
    d = _vrp_all()
    if prod:
        d = d[d["prod"] == canon_prod(prod)]
    return _clip(d, start, end).reset_index(drop=True)


def vendor_main(prod: str | None = None, start=None, end=None) -> pd.DataFrame:
    d = _read("main_vendor")
    if prod:
        d = d[d["prod"] == canon_prod(prod)]
    return _clip(d, start, end).reset_index(drop=True)


def option_products() -> list[str]:
    p = products()
    return sorted(p.loc[p["has_option"], "prod"].unique().tolist())


def coverage() -> pd.DataFrame:
    p = products().copy()
    return p[["prod", "exchange", "name", "mult", "has_option", "fut_first",
              "fut_last", "opt_first", "opt_last", "n_fut_days", "n_opt_days"]]


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    print("表：", sorted(p.stem for p in (TABLES).glob("*.parquet")))
    print("\n品种覆盖：")
    print(coverage().to_string(index=False))
