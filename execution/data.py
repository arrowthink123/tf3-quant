"""数据层：历史信号流（研究回测的逐笔交易）+ 逐腿行情 + 推荐系统权重。

只读，不改动研究目录。所有缓存写入 execution/data/。
"""
from __future__ import annotations

import pickle
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from . import config as C

LEG_RE = re.compile(r"^([A-Za-z]+)(\d{3,6})-?([CP])-?([\d.]+)$")
DB_CONTRACT_RE = re.compile(r"^([A-Za-z]+)(\d{6})([CP])([\d.]+)$")


# ---------------------------------------------------------------- 信号流
def load_trades() -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    """返回 (逐笔交易, caps, 研究日历)。

    trades 列：sleeve/entry/exit/legs/entry_px/exit_px/pnl/cost/margin/product
    新增：sleeve_code（S1/I1...）、key（MO|S1）
    """
    d = pickle.load(open(C.QQ_DATA / "multi18_results.pkl", "rb"))
    t = d["trades"].copy()
    t["entry"] = pd.to_datetime(t["entry"])
    t["exit"] = pd.to_datetime(t["exit"])
    t["sleeve_code"] = t["sleeve"].astype(str).str.split(" ").str[0]
    t["key"] = t["product"].astype(str) + "|" + t["sleeve_code"]
    t["is_intraday"] = t["entry"] == t["exit"]
    caps = d["caps"].astype(float)
    cal = pd.DatetimeIndex(pd.to_datetime(d["daily"].index)).sort_values()
    return t, caps, cal


def load_weights() -> tuple[pd.DataFrame, pd.Series]:
    """推荐系统（final_system.py）的周频权重 W 与单策略占用资金 caps。"""
    f = pickle.load(open(C.ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    W = f["W"].astype(float).sort_index()
    caps = f["caps"].astype(float)
    return W, caps


# ---------------------------------------------------------------- 合约代码
def _yyyymm(y: str) -> str:
    """把 209 / 2209 统一成 202209。CZCE 三位：首位是年份个位（2020+）。"""
    if len(y) == 4:
        return f"20{y[:2]}{y[2:]}"
    if len(y) == 3:
        return f"{2020 + int(y[0])}{y[1:].zfill(2)}"
    raise ValueError(f"无法识别的年月 {y!r}")


def _parse_leg(sid: str) -> tuple[str, str, str, float]:
    m = LEG_RE.match(str(sid))
    if not m:
        raise ValueError(f"无法解析腿代码 {sid!r}")
    p, y, cp, k = m.groups()
    return p.lower(), _yyyymm(y), cp, float(k)


@lru_cache(maxsize=1)
def load_contract_map() -> dict[tuple[str, str, str, float], str]:
    """(品种小写, YYYYMM, C/P, 行权价) -> 数据库合约代码。"""
    path = C.DATA / "contract_map.parquet"
    if path.exists():
        m = pd.read_parquet(path)
    else:
        cols = ["prod", "contract", "strike", "cp"]
        db = pd.read_parquet(C.DB / "options_daily.parquet", columns=cols)
        db = db[db["prod"].str.lower().isin([p.lower() for p in C.REG])]
        db = db.drop_duplicates(["prod", "contract"])
        rows = []
        for r in db.itertuples(index=False):
            mm = DB_CONTRACT_RE.match(str(r.contract))
            if not mm:
                continue
            _, y, cp, k = mm.groups()
            rows.append((r.prod.lower(), y, cp, float(k), str(r.contract)))
        m = pd.DataFrame(rows, columns=["pl", "yyyymm", "cp", "strike", "contract"])
        m.to_parquet(path, index=False)
    return {(r.pl, r.yyyymm, r.cp, float(r.strike)): r.contract
            for r in m.itertuples(index=False)}


def resolve_legs(trades: pd.DataFrame) -> pd.DataFrame:
    """把每笔交易的 legs 展开成 (trade_id, contract, qty, prod, moneyness_strike)。"""
    cmap = load_contract_map()
    rows = []
    for ti, row in enumerate(trades.itertuples(index=False)):
        for sid, q in row.legs:
            pl, y, cp, k = _parse_leg(sid)
            c = cmap.get((pl, y, cp, k))
            if c is None:
                raise KeyError(f"数据库找不到腿 {sid} -> ({pl},{y},{cp},{k})")
            rows.append((ti, c, int(q), C.prod_of(pl), k))
    return pd.DataFrame(rows, columns=["trade_id", "contract", "qty", "pl", "strike"])


# ---------------------------------------------------------------- 逐腿行情
def build_leg_prices(force: bool = False) -> pd.DataFrame:
    """只保留交易里出现过的合约；列：date/contract/open/close/settle/volume/F。"""
    path = C.DATA / "leg_prices.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)
    _, _, cal = load_trades()
    t, _, _ = load_trades()
    legs = resolve_legs(t)
    contracts = set(legs["contract"].unique())
    dataset = ds.dataset(C.DB / "options_daily.parquet", format="parquet")
    flt = pc.field("contract").isin(pd.array(sorted(contracts)))
    tab = dataset.to_table(
        columns=["date", "prod", "contract", "open", "close", "settle",
                 "volume", "oi", "delta", "F", "strike", "cp", "dte"],
        filter=flt,
    )
    df = tab.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"].between(cal.min(), cal.max() + pd.Timedelta(days=10))]
    df = df.sort_values(["contract", "date"]).reset_index(drop=True)
    df.to_parquet(path, index=False)
    return df


def db_quote_last(contracts: list[str]) -> dict[str, dict]:
    """从 db 直接取每个合约的最新报价（新合约不在 leg_prices 缓存里，用它兜底）。

    返回 {contract: dict(date, close, settle, F, mult, delta, dte, volume)}
    """
    cs = [c for c in dict.fromkeys(contracts) if c]
    if not cs:
        return {}
    try:
        d = pd.read_parquet(
            C.DB / "options_daily.parquet",
            columns=["date", "contract", "close", "settle", "F", "mult",
                     "delta", "dte", "volume"],
            filters=[("contract", "in", cs)],
        )
    except Exception:
        return {}
    if d.empty:
        return {}
    d["date"] = pd.to_datetime(d["date"])
    # 收盘后当天的行可能还没有价格（只有持仓量），先剔掉再用最后一条有效报价
    ok = (pd.to_numeric(d["settle"], errors="coerce").fillna(0) > 0) |          (pd.to_numeric(d["close"], errors="coerce").fillna(0) > 0)
    d = d[ok]
    if d.empty:
        return {}
    d = d.sort_values("date").groupby("contract").tail(1)
    out = {}
    for r in d.itertuples(index=False):
        out[str(r.contract)] = dict(date=str(pd.Timestamp(r.date).date()),
                                    close=r.close, settle=r.settle, F=r.F,
                                    mult=r.mult, delta=r.delta, dte=r.dte,
                                    volume=r.volume)
    return out


@lru_cache(maxsize=1)
def price_by_contract() -> dict[str, pd.DataFrame]:
    """contract -> 以 date 为索引的行情表（只含用得到的列）。"""
    df = build_leg_prices()
    keep = ["open", "close", "settle", "volume", "F"]
    out = {}
    for c, g in df.groupby("contract", sort=False):
        out[str(c)] = g.set_index("date")[keep].sort_index()
    return out


@lru_cache(maxsize=1)
def calendar() -> pd.DatetimeIndex:
    """研究日历 ∪ db 日历。

    研究 pkl 的日历截止到研究日，db 日更会继续往后。只用研究日历的话，
    超过截止日的信号会因为「找不到下一交易日」被 targets 全部丢掉（2026-11-16 实测 0 笔）。
    """
    df = build_leg_prices()
    t, _, cal = load_trades()
    days = set(cal) | set(df["date"].unique())
    try:
        dbcal = pd.read_parquet(C.DB / "calendar.parquet", columns=["date", "has_opt"])
        dbcal = dbcal[dbcal["has_opt"].astype(bool)]
        days |= set(pd.to_datetime(dbcal["date"]))
    except Exception:
        pass
    end = max(days)
    # 收盘出「下一交易日」的单时，日历必须向后多看几天：
    # 否则 11-18 的信号找不到 11-19，会被 targets 全部当成「找不到成交日」丢掉。
    extra = []
    d = end
    while len(extra) < 5:
        d = d + pd.Timedelta(days=1)
        if d.weekday() < 5:
            extra.append(d)
    days |= set(extra)
    end = max(days)
    return pd.DatetimeIndex(sorted(d for d in days if cal.min() <= d <= end))


# ---------------------------------------------------------------- 权重
def weight_asof(W: pd.DataFrame, date: pd.Timestamp, key: str) -> float:
    i = W.index.searchsorted(date, side="right") - 1
    if i < 0 or key not in W.columns:
        return 0.0
    return float(W.iloc[i][key])


@lru_cache(maxsize=1)
def settle_ffill() -> dict[str, pd.Series]:
    """contract -> 结算价序列（最多前向填充 5 个交易日，和回测一致）。"""
    return {c: g["settle"].ffill(limit=5) for c, g in price_by_contract().items()}


@lru_cache(maxsize=1)
def fwd_ffill() -> dict[str, pd.Series]:
    return {c: g["F"].ffill(limit=5) for c, g in price_by_contract().items()}
