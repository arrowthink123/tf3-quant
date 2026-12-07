"""期权策略族回测引擎（tf3 版）：直接用 `db/tables` 重算，双口径输出。

为什么需要它
------------
1. **P3 缺口**：现在所有卖方信号来自 qiquan 预计算 pkl（`multi18_results.pkl`，
   截止 2026-10-30），db 补到 2026-11-17 也出不来新单。本引擎只读 tf3 自己的 db，
   数据日更到哪天就能算到哪天 → `execution/daily_signals.py` 的地基。
2. **P1 需求**：改结构（窄铁鹰 25Δ/15Δ）必须能在全样本上重跑，并且同时给出
   「研究口径 / 可执行口径」两个数字（审计结论：两者差 ~1.7 倍，决策只认可执行口径）。

两种口径（同一个引擎，两套价格/成本）
--------------------------------------
research（研究口径）
    t 日收盘决策 → t 日**结算价**成交 → 逐日结算价 MTM → 合约最后有效日结算价了结
    成本：入场手续费 + 入场滑点 + 到期行权费（与 qiquan eod.py 完全一致）
exec（可执行口径）
    t 日收盘决策 → **t+1 收盘价**成交（db 里期权 open 价缺失率 100%，只能用收盘价，
                   与原 `execution/paper` 的 t+1 口径一致）→ 逐日收盘价 MTM
    → 合约最后有效日收盘价了结
    成本：进出手续费 + 进出滑点（不加行权费，因为到期前平掉了）

约定
----
* 一个 sleeve 同一时间只持一笔（与 qiquan 一致，样本不重叠）
* sleeve 键 = `prod|S1`，与 `integrated/out/final_system.pkl` 的 W / caps 对齐
* 每天只允许用 t 日及以前的信息（门控状态由以前数据滚动算出）

用法
----
    :: 对账：用 db 重算一遍，和 qiquan 研究结果比（基线可信才敢改结构）
    .venv\\Scripts\\python.exe -m execution.sleeve_engine --validate --prods MO,cu,MA

    :: 全样本跑某结构（研究口径 + 可执行口径）
    .venv\\Scripts\\python.exe -m execution.sleeve_engine --run --structure base
    .venv\\Scripts\\python.exe -m execution.sleeve_engine --run --structure narrow

    :: 出某一天的信号（下一步交给 run_daily --signals）
    .venv\\Scripts\\python.exe -m execution.sleeve_engine --signals --date 2026-11-17
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .sleeves import SHORT_SIDS, Sleeve, get_sleeves, sane_legs

DB = C.DB
CACHE = C.DATA / "chain_cache"
CACHE.mkdir(parents=True, exist_ok=True)

PRODS = ["MO", "IO", "HO", "CU", "AL", "ZN", "AU", "AG", "RB", "SC",
         "MA", "TA", "SA", "CF", "SR", "RM", "PK", "OI"]
# 期权品种 → 标的期货代码（CFFEX 股指期权标的是 IA/IF/IH 期货，其余同名）
UNDERLYING = {"MO": "IM", "IO": "IF", "HO": "IH"}
EQUITY = 10_000_000.0
ANN = 252
FEE_EXERCISE = 2.0          # 到期行权/交割费（元/手）
PCT_WINDOW = 250
PCT_MIN = 60


# ------------------------------------------------------------------ 品种参数
def reg_cfg(prod: str) -> dict:
    ex, name, mult, tick, fee, margin, min_vol, min_dte = C.REG[prod]
    return dict(exchange=ex, mult=float(mult), tick=float(tick), fee=float(fee),
                margin=float(margin), min_vol=float(min_vol), min_dte=int(min_dte))


def _cands(prod: str) -> list[str]:
    """db 里品种大小写不统一（CFFEX 大写 MO，SHFE 小写 cu）→ 两个都试。"""
    return list(dict.fromkeys([prod.upper(), prod.lower()]))


def slip_ticks(strike: float, fwd: float) -> int:
    """按 moneyness 的滑点跳数（与 qiquan 回测同一套）。"""
    if not (fwd and fwd > 0 and strike and strike > 0):
        return 2
    m = abs(np.log(strike / fwd))
    return 1 if m < 0.02 else (2 if m < 0.05 else 4)


# ------------------------------------------------------------------ 数据
def load_chain(prod: str, start: str = "2019-01-01", use_cache: bool = True) -> pd.DataFrame:
    """db 期权链 → eod 引擎需要的形状（每行一个合约 × 一天）。"""
    cp = CACHE / f"chain_{prod}.parquet"
    if use_cache and cp.exists():
        # 缓存自动失效：options_daily 比缓存新（每天补数/重建后）就重新生成，
        # 否则会出现「数据已到 11-18、信号却永远停在 11-16」的静默过期。
        try:
            fresh = cp.stat().st_mtime >= (DB / "options_daily.parquet").stat().st_mtime
        except Exception:
            fresh = True
        if fresh:
            d = pd.read_parquet(cp)
            return d[d["date"] >= pd.Timestamp(start)].reset_index(drop=True)

    cols = ["date", "prod", "yyyymm", "expiry_date", "dte", "contract", "cp", "strike",
            "F", "open", "close", "settle", "volume", "oi", "delta"]
    d = pd.read_parquet(DB / "options_daily.parquet", columns=cols,
                        filters=[("prod", "in", _cands(prod))])
    if d.empty:
        raise SystemExit(f"db 里没有 {prod} 的期权数据")
    d["date"] = pd.to_datetime(d["date"])
    d["expiry"] = pd.to_datetime(d["expiry_date"])
    d["ym"] = d["yyyymm"].astype(str)
    d["instrumentid"] = d["contract"].astype(str)
    d["vol"] = d["volume"].fillna(0.0).astype(float)
    d["settle"] = pd.to_numeric(d["settle"], errors="coerce")
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    # settle/close 互为兜底：SHFE 只有结算价，部分 CZCE 走 dx_panel 只有结算价
    d["settle"] = d["settle"].where(d["settle"] > 0, d["close"])
    d["close"] = d["close"].where(d["close"] > 0, d["settle"])
    d["dte"] = d["dte"].fillna((d["expiry"] - d["date"]).dt.days)
    d["T"] = d["dte"].clip(lower=0) / 365.0
    d["DF"] = np.exp(-0.02 * d["T"])
    d["product"] = prod
    d = d[(d["settle"] > 0) & (d["close"] > 0) & (d["strike"] > 0)
          & d["expiry"].notna() & d["date"].notna()]
    d = d[["date", "instrumentid", "ym", "expiry", "T", "strike", "cp", "settle", "open",
           "close", "vol", "oi", "delta", "dte", "F", "DF", "product"]]
    d = d.sort_values(["date", "instrumentid"]).reset_index(drop=True)
    d.to_parquet(cp, index=False)
    return d[d["date"] >= pd.Timestamp(start)].reset_index(drop=True)


def load_state_research(prod: str) -> pd.DataFrame:
    """研究口径的门控状态（qiquan multi18_results 里 per_prod[prod]['state']）。

    用在「改结构对比」上：门控日期/阈值与研究完全一致，唯一变量就是结构，
    这样 narrow vs base 的差才能归因到「翼」。db 重算的 state 只用于 2026-10-30 之后。
    """
    cands = list(Path(r"D:\qiquan").glob("*/04_*/data/multi18_results.pkl"))
    if not cands:
        raise SystemExit("找不到 multi18_results.pkl（研究状态）")
    d = pickle.load(open(cands[0], "rb"))["per_prod"]
    if prod not in d:
        raise SystemExit(f"研究状态里没有 {prod}")
    st = d[prod]["state"].copy()
    st["date"] = pd.to_datetime(st["date"])
    return st


def load_state_db(prod: str, start: str = "2019-01-01") -> pd.DataFrame:
    """门控状态：近月 IV/偏斜/期限斜率/已实现波动/趋势 + 250 日滚动分位。

    与 qiquan `mo/features/panel.py::build_state` 的定义逐项对齐：
        rv_iv      = rv20 / atm_iv
        term_slope = iv(次月) - iv(近月)
        iv_pct     = 近月 IV 的 250 日滚动分位（只用 t 及以前）
        trend      = 20 日累计收益 / (rv20/√252)
    """
    cols = ["date", "prod", "iv_atm_1", "iv_atm_2", "skew25_1", "dte1", "F1"]
    f = pd.read_parquet(DB / "opt_front.parquet", columns=cols,
                        filters=[("prod", "in", _cands(prod))])
    if f.empty:
        raise SystemExit(f"db 里没有 {prod} 的曲面摘要")
    f["date"] = pd.to_datetime(f["date"])
    f = f.sort_values("date").drop_duplicates("date")

    m = pd.read_parquet(DB / "main_adj.parquet", columns=["date", "prod", "ret"],
                        filters=[("prod", "in", _cands(UNDERLYING.get(prod, prod)))])
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values("date").drop_duplicates("date")[["date", "ret"]]

    st = f.merge(m, on="date", how="left")
    st["atm_iv"] = st["iv_atm_1"]
    st["skew25"] = st["skew25_1"]
    st["F"] = st["F1"]
    st["dte"] = st["dte1"]
    st["rv20"] = np.sqrt(ANN * st["ret"].pow(2).rolling(20, min_periods=12).mean())
    st["rv_iv"] = st["rv20"] / st["atm_iv"]
    st["term_slope"] = st["iv_atm_2"] - st["iv_atm_1"]
    for c in ("atm_iv", "skew25"):
        st[c + "_pct"] = st[c].rolling(PCT_WINDOW, min_periods=PCT_MIN).apply(
            lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else np.nan, raw=True)
    st["iv_pct"] = st["atm_iv_pct"]
    st["skew_pct"] = st["skew25_pct"]
    st["trend"] = (st["ret"].rolling(20, min_periods=15).sum()
                   / (st["rv20"] / np.sqrt(ANN)).replace(0, np.nan))
    st = st.dropna(subset=["atm_iv", "rv20"]).reset_index(drop=True)
    return st[st["date"] >= pd.Timestamp(start)].reset_index(drop=True)


def load_state(prod: str, start: str = "2019-01-01", source: str = "db") -> pd.DataFrame:
    if source == "hybrid":
        f = Path(__file__).resolve().parent / "data" / "state_hybrid" / f"{prod.upper()}.parquet"
        if not f.exists():
            from .state_hybrid import build  # noqa: PLC0415
            build(prod.upper())
        d = pd.read_parquet(f)
        d["date"] = pd.to_datetime(d["date"])
        return d[d["date"] >= pd.Timestamp(start)].reset_index(drop=True)
    if source == "db2":
        from .state_db2 import build_state, OUT as S2  # noqa: PLC0415
        f = S2 / f"{prod.upper()}.parquet" if prod.upper() in PRODS else S2 / f"{prod}.parquet"
        d = pd.read_parquet(f) if f.exists() else build_state(prod.upper() if prod.upper() in PRODS else prod)
        d["date"] = pd.to_datetime(d["date"])
        return d[d["date"] >= pd.Timestamp(start)].reset_index(drop=True)
    if source == "research":
        return load_state_research(prod)
    return load_state_db(prod, start)


# ------------------------------------------------------------------ 回测
@dataclass
class Result:
    daily: pd.DataFrame        # index=date, columns=sleeve sid
    trades: pd.DataFrame
    caliber: str
    structure: str


def _pivot(chain: pd.DataFrame, field: str) -> pd.DataFrame:
    p = chain.pivot_table(index="date", columns="instrumentid", values=field, aggfunc="last")
    return p.sort_index()


def run_sleeves(sleeves: list[Sleeve], chain: pd.DataFrame, state: pd.DataFrame,
                cfg: dict, caliber: str = "research",
                max_retry: int = 2, verbose: bool = True,
                stop_credit: float = 0.0, stop_exclude=()) -> Result:
    """事件驱动回测：一个 sleeve 同时只持一笔。caliber = research / exec。"""
    research = caliber == "research"
    # exec_settle：t+1 收盘成交（与 paper 一致），但逐日盯市/了结用结算价（paper 的 MTM 口径）
    mark_f = "settle" if (research or caliber == "exec_settle") else "close"
    entry_f = "settle" if research else "close"
    delay = 0 if research else 1

    px_mark = _pivot(chain, mark_f).ffill(limit=5)
    px_entry = _pivot(chain, entry_f)
    px_vol = _pivot(chain, "vol")
    kmap = (chain.drop_duplicates("instrumentid").set_index("instrumentid")["strike"]
            .astype(float).to_dict())
    last_day = {c: px_mark[c].last_valid_index() for c in px_mark.columns}
    by_date = {d: g for d, g in chain.groupby("date")}
    cal = pd.DatetimeIndex(sorted(chain["date"].unique()))

    dates = [d for d in pd.to_datetime(state["date"]) if d in by_date]
    if not dates:
        raise SystemExit("chain 与 state 的日期没有交集")
    st_map = state.set_index("date")
    di = {d: i for i, d in enumerate(dates)}
    n = len(dates)
    daily = {s.sid: np.zeros(n) for s in sleeves}
    trades: list[dict] = []
    open_pos: dict[str, dict] = {}
    pending: dict[str, dict] = {}
    mult, tick, fee, mr = cfg["mult"], cfg["tick"], cfg["fee"], cfg["margin"]

    def cost_of(legs, fwd) -> float:
        return sum(abs(q) * (fee + slip_ticks(kmap.get(sid, 0.0), fwd) * tick * mult)
                   for sid, q in legs)

    def margin_of(entry: dict, legs, fwd) -> float:
        m = 0.0
        for sid, q in legs:
            p = float(entry.get(sid, 0.0))
            m += (abs(q) * (p * mult + mr * fwd * mult) if q < 0 else abs(q) * p * mult)
        return m

    for d in dates:
        i = di[d]
        c = by_date.get(d)
        st = st_map.loc[d] if d in st_map.index else None
        for s in sleeves:
            name = s.sid
            # ---- 1) 待入场（可执行口径：t+1 收盘成交，失败顺延 max_retry 天）
            pend = pending.get(name)
            if pend is not None and d >= pend["when"]:
                legs = pend["legs"]
                entry = {}
                ok = True
                for sid, _ in legs:
                    p = px_entry.at[d, sid] if sid in px_entry.columns else np.nan
                    v = px_vol.at[d, sid] if sid in px_vol.columns else 0.0
                    if not (np.isfinite(p) and p > 0) or not (v > 0):
                        ok = False
                        break
                    entry[sid] = float(p)
                if ok:
                    fwd = float(pend["fwd"])
                    ce = cost_of(legs, fwd)
                    daily[name][i] -= ce
                    credit = -sum(q * entry[sid] for sid, q in legs) * mult
                    open_pos[name] = dict(legs=legs, entry_date=d, entry=entry,
                                          last=dict(entry), cur=dict(entry),
                                          cost_entry=ce, fwd=fwd, credit=credit,
                                          margin=margin_of(entry, legs, fwd))
                    pending.pop(name, None)
                else:
                    pend["tries"] += 1
                    if pend["tries"] > max_retry:
                        pending.pop(name, None)         # 放弃，不裸腿
                    else:
                        j = i + 1
                        pend["when"] = dates[j] if j < n else d
                continue

            # ---- 2) 已有仓位：盯市 + 到期了结
            pos = open_pos.get(name)
            if pos is not None:
                if pos["entry_date"] != d:
                    mv = 0.0
                    for sid, q in pos["legs"]:
                        p = px_mark.at[d, sid] if sid in px_mark.columns else np.nan
                        if not np.isfinite(p):
                            p = pos["last"].get(sid, pos["entry"].get(sid, 0.0))
                        mv += q * (p - pos["last"].get(sid, pos["entry"][sid]))
                        pos["last"][sid] = p
                        pos["cur"][sid] = p
                    daily[name][i] += mv * mult
                # ---- 单品种止损：亏损 >= stop_credit × 入场权利金 → 当日平仓
                if stop_credit > 0 and name.split("|")[0].upper() not in stop_exclude:
                    unreal = sum(q * (pos["cur"][sid] - pos["entry"][sid])
                                 for sid, q in pos["legs"]) * mult
                    if pos.get("credit", 0) > 0 and unreal <= -stop_credit * pos["credit"]:
                        gross = unreal
                        cost = cost_of(pos["legs"], float(pos["fwd"]))
                        daily[name][i] -= cost
                        trades.append(dict(sleeve=name, entry=pos["entry_date"], exit=d,
                                           legs=pos["legs"], entry_px=pos["entry"],
                                           exit_px=dict(pos["cur"]),
                                           pnl=gross - cost - pos["cost_entry"],
                                           cost=cost + pos["cost_entry"],
                                           fwd_entry=pos["fwd"],
                                           fwd_exit=float(st["F"]) if st is not None else np.nan,
                                           margin=pos["margin"], caliber=caliber,
                                           stopped=True))
                        open_pos.pop(name, None)
                        continue
                expired = any(d >= last_day.get(sid, d) for sid, _ in pos["legs"])
                if expired:
                    gross = sum(q * (pos["cur"][sid] - pos["entry"][sid])
                                for sid, q in pos["legs"]) * mult
                    if research:
                        cost = sum(abs(q) * FEE_EXERCISE for _, q in pos["legs"])
                    else:
                        cost = cost_of(pos["legs"], float(pos["fwd"]))
                    # 逐日 MTM 已经把 gross 计入 daily，这里只补「平仓成本」
                    daily[name][i] -= cost
                    trades.append(dict(sleeve=name, entry=pos["entry_date"], exit=d,
                                       legs=pos["legs"], entry_px=pos["entry"],
                                       exit_px=dict(pos["cur"]),
                                       pnl=gross - cost - pos["cost_entry"],
                                       cost=cost + pos["cost_entry"],
                                       fwd_entry=pos["fwd"],
                                       fwd_exit=float(st["F"]) if st is not None else np.nan,
                                       margin=pos["margin"], caliber=caliber))
                    open_pos.pop(name, None)
                continue

            # ---- 3) 空仓：门控通过则开新仓（研究口径当日结算价成交）
            if c is None or st is None:
                continue
            if s.intraday:            # 日内族在日频数据上没有可执行路径（open 价缺失）
                continue
            try:
                if not s.gate(st):
                    continue
                legs = s.build(c, st, cfg)
            except Exception:         # noqa: BLE001
                legs = None
            if not legs or not sane_legs(legs, c, float(st["F"])):
                continue
            fwd = float(st["F"])
            if research:
                entry = {}
                ok = True
                for sid, _ in legs:
                    p = px_entry.at[d, sid] if sid in px_entry.columns else np.nan
                    if not (np.isfinite(p) and p > 0):
                        ok = False
                        break
                    entry[sid] = float(p)
                if not ok:
                    continue
                ce = cost_of(legs, fwd)
                daily[name][i] -= ce
                credit = -sum(q * entry[sid] for sid, q in legs) * mult
                open_pos[name] = dict(legs=legs, entry_date=d, entry=entry,
                                      last=dict(entry), cur=dict(entry),
                                      cost_entry=ce, fwd=fwd, credit=credit,
                                      margin=margin_of(entry, legs, fwd))
            else:
                j = i + delay
                if j >= n:
                    continue
                pending[name] = dict(legs=legs, when=dates[j], tries=0, fwd=fwd)

    t = pd.DataFrame(trades)
    daily_df = pd.DataFrame(daily, index=pd.DatetimeIndex(dates))
    if verbose:
        print(f"[{caliber}/{cfg['exchange']}] {len(t)} 笔 · {len(dates)} 天")
    return Result(daily_df, t, caliber, "")


# ------------------------------------------------------------------ 指标
def perf(x: pd.Series, cap: float = EQUITY) -> dict:
    x = x.dropna()
    if x.empty:
        return {}
    eq = cap + x.cumsum()
    r = x / eq.shift(1).fillna(cap)
    ann_r = (eq.iloc[-1] / cap) ** (ANN / len(x)) - 1
    dd = float((eq / eq.cummax() - 1).min())
    sd = float(r.std())
    return dict(days=int(len(x)), total=float(eq.iloc[-1] / cap - 1), ann=float(ann_r),
                vol=float(sd * np.sqrt(ANN)),
                sharpe=float(r.mean() / sd * np.sqrt(ANN)) if sd > 0 else np.nan,
                dd=dd, calmar=float(ann_r / abs(dd)) if dd < 0 else np.nan,
                win_days=float((r > 0).mean()))


def metrics(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in daily.columns:
        q = perf(daily[c])
        if q:
            rows.append(dict(sleeve=c, **q))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 批量跑
def run_universe(structure: str = "base", wing: float = 0.15, calibers=("research", "exec"),
                 prods: list[str] | None = None, start: str = "2022-01-01",
                 save: bool = True, use_cache: bool = True,
                 state_source: str = "db",
                 stop_credit: float = 0.0, stop_exclude=(),
                 structure_map: dict | None = None, tag: str | None = None) -> dict:
    """18 品种 × 28 sleeve，两种口径各跑一遍。返回 {caliber: (daily, trades, caps)}。"""
    prods = prods or PRODS
    structure_map = {str(k).upper(): v for k, v in (structure_map or {}).items()}
    sleeves_by = {structure: get_sleeves(structure, wing)}
    for v in set(structure_map.values()):
        sleeves_by[v] = get_sleeves(v, wing)
    out: dict[str, dict] = {}
    for caliber in calibers:
        daily_all, trades_all = {}, []
        for p in prods:
            t0 = time.time()
            ch = load_chain(p, start, use_cache)
            st = load_state(p, start, state_source)
            cfg = reg_cfg(p)
            sv = sleeves_by.get(structure_map.get(p.upper(), structure), sleeves_by[structure])
            try:
                res = run_sleeves(sv, ch, st, cfg, caliber, verbose=False,
                                  stop_credit=stop_credit, stop_exclude=stop_exclude)
            except SystemExit as e:
                print(f"   跳过 {p}: {e}")
                continue
            for c in res.daily.columns:
                daily_all[f"{p}|{c}"] = res.daily[c]
            if len(res.trades):
                tt = res.trades.copy()
                tt["product"] = p
                trades_all.append(tt)
            print(f"   [{caliber}] {p:<3} 交易 {len(res.trades):>4} 笔 "
                  f"({time.time() - t0:.1f}s)", flush=True)
        daily = pd.DataFrame(daily_all).fillna(0.0)
        trades = pd.concat(trades_all, ignore_index=True) if trades_all else pd.DataFrame()
        out[caliber] = dict(daily=daily, trades=trades, caps=_caps(trades))
    if save:
        tag = tag or (f"{structure}_w{wing:.2f}" if structure != "base" else structure)
        f = C.OUT / f"sleeves_{tag}.pkl"
        pickle.dump(out, open(f, "wb"))
        print(f"-> {f}")
    return out


def _caps(trades: pd.DataFrame) -> pd.Series:
    """每个资产（prod|sleeve）的运营资本：单笔保证金中位数，下限 1e7/300。"""
    if trades.empty:
        return pd.Series(dtype=float)
    caps = trades.groupby(["product", "sleeve"])["margin"].median().reset_index()
    caps["key"] = caps["product"] + "|" + caps["sleeve"]
    caps = caps.set_index("key")["margin"].clip(lower=EQUITY / 300)
    return caps


# ------------------------------------------------------------------ 校验
def validate(prods: list[str], start: str = "2022-01-01",
             state_source: str = "research") -> pd.DataFrame:
    """用 db 重算 vs qiquan 研究结果（multi18_results.pkl）逐资产比。"""
    qq = Path(r"D:\qiquan") 
    cands = list(qq.glob("*/04_*/data/multi18_results.pkl"))
    if not cands:
        print("[validate] 找不到 qiquan 的 multi18_results.pkl，跳过对照")
        return pd.DataFrame()
    ref = pickle.load(open(cands[0], "rb"))
    ref_daily = ref["daily"].astype(float)
    res = run_universe("base", prods=prods, start=start, calibers=("research",),
                       save=False, use_cache=True, state_source=state_source)
    mine = res["research"]["daily"]
    rows = []
    for c in sorted(set(mine.columns) & set(ref_daily.columns)):
        a = mine[c].loc[start:]
        b = ref_daily[c].reindex(a.index).fillna(0.0)
        if a.std() == 0 and b.std() == 0:
            continue
        rows.append(dict(asset=c, mine=a.sum(), ref=b.sum(),
                         corr=a.corr(b) if a.std() > 0 and b.std() > 0 else np.nan,
                         same_sign=float((np.sign(a) == np.sign(b)).mean())))
    df = pd.DataFrame(rows)
    if len(df):
        df["ratio"] = df["mine"] / df["ref"].replace(0, np.nan)
    return df


# ------------------------------------------------------------------ 单日信号
def current_signals(date: str, structure: str = "base", wing: float = 0.15,
                    min_dte: int | None = None, state_source: str = "db") -> pd.DataFrame:
    """某一天所有 gate 通过的 sleeve → 具体腿（可直接喂 run_daily --signals）。"""
    d = pd.Timestamp(date)
    sleeves = get_sleeves(structure, wing)
    rows = []
    for p in PRODS:
        try:
            ch = load_chain(p, "2024-01-01")
            st = load_state(p, "2024-01-01", state_source)
        except SystemExit:
            continue
        st = st[st["date"] <= d]
        if st.empty:
            continue
        cday = ch[ch["date"] == d]
        if cday.empty:
            # 当日无数据（非交易日/未更新）→ 用最近一个交易日
            last = ch["date"].max()
            if last > d or last < d - pd.Timedelta(days=7):
                continue
            cday = ch[ch["date"] == last]
            d = last if d == last else d
        strow = st.iloc[-1]
        if strow["date"] != cday["date"].iloc[0]:
            strow = st[st["date"] <= cday["date"].iloc[0]].iloc[-1]
        cfg = reg_cfg(p)
        for s in sleeves:
            if s.intraday:
                continue
            try:
                if not s.gate(strow):
                    continue
                legs = s.build(cday, strow, cfg)
            except Exception:     # noqa: BLE001
                continue
            if not legs or not sane_legs(legs, cday, float(strow["F"])):
                continue
            if min_dte is not None:
                dte = cday.set_index("instrumentid")["dte"]
                if min(dte.get(sid, 999) for sid, _ in legs) <= min_dte:
                    continue
            rows.append(dict(product=p, sleeve=s.sid, sid=s.sid, date=cday["date"].iloc[0],
                             legs="|".join(f"{sid}:{q}" for sid, q in legs),
                             gate=json.dumps(s.gate_spec),
                             F=float(strow["F"]), iv=float(strow["atm_iv"]),
                             iv_pct=float(strow["iv_pct"]) if np.isfinite(strow["iv_pct"]) else np.nan,
                             dte=int(cday.set_index("instrumentid")["dte"].get(legs[0][0], 0))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="tf3 期权策略族回测引擎")
    ap.add_argument("--run", action="store_true", help="全样本跑 18 品种")
    ap.add_argument("--validate", action="store_true", help="与 qiquan 研究结果对账")
    ap.add_argument("--signals", action="store_true", help="出某一天信号")
    ap.add_argument("--date", default=None)
    ap.add_argument("--prods", default=None)
    ap.add_argument("--structure", default="base", choices=["base", "narrow"])
    ap.add_argument("--wing", type=float, default=0.15)
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--calibers", default="research,exec")
    ap.add_argument("--stop-credit", type=float, default=0.0, help="亏损>=N×权利金止损（0=关）")
    ap.add_argument("--stop-exclude", default="", help="不止损的品种，逗号分隔（如 CU）")
    ap.add_argument("--structure-map", default="", help="按品种换结构，如 CU=narrow")
    ap.add_argument("--tag", default=None, help="输出 pkl 名称")
    ap.add_argument("--state", default="db", choices=["db", "db2", "hybrid", "research"],
                    help="门控来源：db=日更 / db2=db 曲面复刻 / research=qiquan 存量（对账）")
    args = ap.parse_args()

    prods = [x.strip().upper() for x in args.prods.split(",")] if args.prods else None

    if args.validate:
        df = validate(prods or ["MO", "IO", "CU", "RB", "MA"], args.start, args.state)
        if len(df):
            df = df.sort_values("asset")
            out = C.OUT / "validate_db_vs_qiquan.csv"
            df.to_csv(out, index=False, encoding="utf-8-sig")
            print(df.round(3).to_string(index=False))
            print(f"\n合计: mine={df['mine'].sum():,.0f} ref={df['ref'].sum():,.0f} "
                  f"中位相关={df['corr'].median():.3f}")
            print(f"-> {out}")
        return

    if args.signals:
        date = args.date or str(pd.Timestamp.today().date())
        df = current_signals(date, args.structure, args.wing, state_source=args.state)
        out = C.OUT / f"signals_{pd.Timestamp(date):%Y%m%d}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(df.to_string(index=False) if len(df) else f"{date} 无信号")
        print(f"-> {out}")
        return

    if args.run:
        cals = tuple(x.strip() for x in args.calibers.split(",") if x.strip())
        smap = {}
        for kv in (args.structure_map or "").split(","):
            if "=" in kv:
                k, v = kv.split("=", 1); smap[k.strip().upper()] = v.strip()
        out = run_universe(args.structure, args.wing, cals, prods, args.start,
                           state_source=args.state,
                           stop_credit=args.stop_credit,
                           stop_exclude={x.strip().upper() for x in args.stop_exclude.split(",") if x.strip()},
                           structure_map=smap, tag=args.tag)
        for cal, v in out.items():
            m = metrics(v["daily"])
            m["structure"] = args.structure
            m["caliber"] = cal
            f = C.OUT / f"metrics_{args.structure}_{cal}.csv"
            m.to_csv(f, index=False, encoding="utf-8-sig")
            print(f"\n== {cal} 卖方 sleeve 前 10（按 sharpe）")
            print(m[m["sleeve"].str.split("|").str[1].isin(SHORT_SIDS)]
                  .sort_values("sharpe", ascending=False)
                  .head(10)[["sleeve", "ann", "vol", "sharpe", "dd", "calmar"]]
                  .round(4).to_string(index=False))
            print(f"-> {f}")
        return

    ap.print_help()


if __name__ == "__main__":
    main()
