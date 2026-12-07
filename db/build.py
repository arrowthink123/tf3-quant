"""本地存量数据 -> 标准化 parquet 表（不联网）。

输入（只读）
    D:\duanxian\out\odh\futures.parquet   期货逐合约结算价
    D:\duanxian\out\odh\panel.parquet     期权全链（含 IV / delta）
    D:\duanxian\data\contracts2\*.csv     851 个逐合约 OHLCV+OI
    D:\duanxian\data\screen\*.csv         48 品种主力连续（2005+）
    D:\qiquan\第六个报告\fut_cont.parquet  DCE/GFEX 主力连续（2005+）
    D:\gamma_quant\data\if_main_daily.parquet
    D:\gamma_quant\data\io_chain_daily.parquet + iv_panel.parquet

输出
    db/tables/futures_daily.parquet   逐合约日线（OHLC + settle + vol + oi）
    db/tables/options_daily.parquet   期权全链（含 IV / delta）
    db/tables/main_vendor.parquet     供应商主力连续（新浪/期货公司口径）
    db/tables/opt_atm_cffex.parquet   IO 期权 ATM 面板（来自 gamma_quant）
    db/tables/products.parquet        品种元数据 + 覆盖
    db/tables/calendar.parquet        交易日历
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import pricer
from dbconfig import (DB, DX, GQ, ODH, OPTION_PRODS, QQ, RAW, TABLES,
                      canon_prod, contract_name, exchange_of, mult, name_of, say, tick,
                      yyyymm_from_expiry)

t0 = time.time()


def _save(df: pd.DataFrame, name: str) -> None:
    p = TABLES / f"{name}.parquet"
    df.to_parquet(p, index=False)
    say(f"  -> {p.name:<28} {len(df):>9,} 行  {p.stat().st_size/1e6:7.1f} MB")


# ---------------------------------------------------------------- 1. 期货逐合约
def build_futures() -> pd.DataFrame:
    say("[1] 期货逐合约 ...")

    # 1a. 交易所结算价（duanxian futures.parquet）
    f = pd.read_parquet(ODH / "futures.parquet")
    f["date"] = pd.to_datetime(f["date"])
    f["prod"] = f["prod"].map(canon_prod)
    f = f[f["prod"] != "sc_tas"]          # 原油 TAS 合约，不是独立品种
    raw = f["expiry"].astype(str)
    # 3 位=郑商所 YMM；6 位=上期/能源 带前缀；4 位=YYMM
    ym = yyyymm_from_expiry("", raw, f["date"])
    f["yyyymm"] = ym
    f["contract"] = [contract_name(p, y) for p, y in zip(f["prod"], f["yyyymm"])]
    f = f.rename(columns={"F": "settle"})
    f = f[["date", "prod", "contract", "yyyymm", "settle"]].drop_duplicates(
        ["date", "prod", "contract"])
    say(f"    duanxian 结算: {len(f):,} 行 / {f['prod'].nunique()} 品种 "
        f"{f.date.min().date()} ~ {f.date.max().date()}")

    # 1b. 逐合约 OHLCV+OI（duanxian/data/contracts2/*.csv）
    rows = []
    for p in sorted((DX / "contracts2").glob("*.csv")):
        stem = p.stem                     # 例 AG1906 / SR2401
        m = "".join(ch for ch in stem if ch.isalpha())
        ymd = "".join(ch for ch in stem if ch.isdigit())
        if len(ymd) != 4:
            continue
        d = pd.read_csv(p)
        d["prod"] = canon_prod(m)
        d["yyyymm"] = 2000 * 100 + int(ymd)
        d["contract"] = contract_name(d["prod"].iloc[0], d["yyyymm"].iloc[0])
        rows.append(d)
    c = pd.concat(rows, ignore_index=True)
    c["date"] = pd.to_datetime(c["date"])
    c = c.drop_duplicates(["date", "prod", "contract"])
    say(f"    contracts2 OHLC: {len(c):,} 行 / {c['prod'].nunique()} 品种 "
        f"{c.date.min().date()} ~ {c.date.max().date()}")

    # 1c. 合并
    out = f.merge(c, on=["date", "prod", "contract", "yyyymm"], how="outer",
                  suffixes=("", "_c"))
    out["settle"] = out["settle"].fillna(out["close"])
    out["exchange"] = out["prod"].map(exchange_of)
    out["mult"] = out["prod"].map(mult)
    out["source"] = np.where(out["open"].notna(), "dx_contract", "dx_settle")
    for extra in [RAW / "futures_extra_cffex.parquet",
                  RAW / "futures_extra_sina.parquet",
                  RAW / "futures_extra.parquet"]:
        if not extra.exists():
            continue
        e = pd.read_parquet(extra)
        e["date"] = pd.to_datetime(e["date"])
        e["prod"] = e["prod"].map(canon_prod)
        e["exchange"] = e["prod"].map(exchange_of)
        e["mult"] = e["prod"].map(mult)
        e["contract"] = [f"{p}{int(y)}" for p, y in zip(e["prod"], e["yyyymm"])]
        say(f"    补录 {extra.name}: {len(e):,} 行 / {e['prod'].nunique()} 品种")
        out = pd.concat([e, out], ignore_index=True).drop_duplicates(
            ["date", "prod", "contract"], keep="first")
    out = out[out["prod"] != "sc_tas"]
    out = out.sort_values(["prod", "contract", "date"]).reset_index(drop=True)
    cols = ["date", "exchange", "prod", "yyyymm", "contract", "open", "high", "low",
            "close", "settle", "volume", "oi", "mult", "source"]
    _save(out[cols], "futures_daily")
    return out


# ---------------------------------------------------------------- 2. 期权全链
def build_options() -> pd.DataFrame:
    say("[2] 期权全链 ...")
    use = ["date", "prod", "expiry", "expiry_date", "dte", "F", "strike", "cp",
           "settle", "iv", "delta", "oi", "vol"]
    o = pd.read_parquet(ODH / "panel.parquet", columns=use)
    o["date"] = pd.to_datetime(o["date"])
    o["expiry_date"] = pd.to_datetime(o["expiry_date"])
    o["prod"] = o["prod"].map(canon_prod)
    o["yyyymm"] = yyyymm_from_expiry("", o["expiry"].astype(str), o["date"])
    o["contract"] = [f"{p}{y}{cp}{k:g}" for p, y, cp, k in
                     zip(o["prod"], o["yyyymm"], o["cp"], o["strike"])]
    o["exchange"] = o["prod"].map(exchange_of)
    o["mult"] = o["prod"].map(mult)
    o["source"] = "dx_panel"
    o = o.rename(columns={"vol": "volume"})
    say(f"    商品期权: {len(o):,} 行 / {o['prod'].nunique()} 品种 "
        f"{o.date.min().date()} ~ {o.date.max().date()}")

    # IO（中金所股指期权，无 IV/delta，后续可补算）
    io = pd.read_parquet(GQ / "io_chain_daily.parquet")
    io["date"] = pd.to_datetime(io["date"])
    io["expiry_date"] = pd.to_datetime(io["expiry"])
    io["prod"] = "IO"
    io["yyyymm"] = io["expiry_date"].dt.year * 100 + io["expiry_date"].dt.month
    io["cp"] = io["type"].str[0].str.upper()
    io["contract"] = [f"IO{y}{cp}{k:g}" for y, cp, k in
                      zip(io["yyyymm"], io["cp"], io["strike"])]
    io["settle"] = io["close"]
    io["exchange"] = "cffex"
    io["mult"] = 100.0
    io["volume"] = io["volume"].astype(float)
    io["oi"] = np.nan
    io["iv"] = np.nan
    io["delta"] = np.nan
    io["F"] = np.nan
    io["source"] = "gq_io"
    io = io.rename(columns={"dte": "dte"})

    parts = [o, io]
    extras = sorted(RAW.glob("options_extra_*.parquet"))
    for f in extras:
        e = pd.read_parquet(f)
        e["date"] = pd.to_datetime(e["date"])
        e["expiry_date"] = pd.to_datetime(e["expiry_date"])
        e["prod"] = e["prod"].map(canon_prod)
        e["exchange"] = e["prod"].map(exchange_of)
        e["mult"] = e["prod"].map(mult)
        e["contract"] = [f"{p}{y}{cp}{k:g}" for p, y, cp, k in
                         zip(e["prod"], e["yyyymm"], e["cp"], e["strike"])]
        parts.append(e)
        say(f"    补录 {f.name}: {len(e):,} 行 / {e['prod'].nunique()} 品种")
    out = pd.concat(parts, ignore_index=True)
    cols = ["date", "exchange", "prod", "yyyymm", "expiry_date", "dte", "contract",
            "cp", "strike", "F", "open", "high", "low", "close", "settle",
            "volume", "oi", "iv", "delta", "mult", "source"]
    for c_ in cols:
        if c_ not in out.columns:
            out[c_] = np.nan
    out = out[cols]
    # 本地全链优先，补录数据只填空缺
    out = out.drop_duplicates(["date", "prod", "contract"], keep="first")
    out = out.sort_values(["prod", "date", "yyyymm", "cp", "strike"]).reset_index(drop=True)

    # --- 中金所：用交易所文件补 IO 的 OI / delta（gamma_quant 原表缺 OI）
    ce = RAW / "options_extra_cffex.parquet"
    if ce.exists():
        c = pd.read_parquet(ce)
        c["date"] = pd.to_datetime(c["date"])
        c["prod"] = c["prod"].map(canon_prod)
        c["contract"] = [f"{p}{y}{cp}{k:g}" for p, y, cp, k in
                         zip(c["prod"], c["yyyymm"], c["cp"], c["strike"])]
        c = (c[["date", "prod", "contract", "oi", "delta", "settle"]]
             .drop_duplicates(["date", "prod", "contract"]))
        before = int(out["oi"].notna().sum())
        out = out.merge(c, on=["date", "prod", "contract"], how="left",
                        suffixes=("", "_cx"))
        for col in ("oi", "delta", "settle"):
            out[col] = out[col].fillna(out[col + "_cx"])
        out = out.drop(columns=["oi_cx", "delta_cx", "settle_cx"])
        say(f"    中金所补 OI: +{int(out['oi'].notna().sum() - before):,} 行")

    # --- 用 put-call parity 补 F（补录数据没有 F）
    miss = out["F"].isna()
    if miss.any():
        say(f"    parity 补 F: {int(miss.sum()):,} 行缺 F")
        P = pricer.parity_F(out[miss].dropna(subset=["settle"]))
        out = out.merge(P.rename(columns={"F": "_F2"}), on=["date", "prod", "yyyymm"],
                        how="left")
        out["F"] = out["F"].fillna(out["_F2"])
        out = out.drop(columns=["_F2", "parity_err"])
        say(f"      补上 {int(out['F'].notna().sum() - (~miss).sum()):,} 行")

    # --- 用 Black-76 补 IV（上期所 / 广期所 / IO 历史）
    need = out["iv"].isna() & out["F"].notna() & (out["settle"] > 0)
    if need.any():
        say(f"    Black-76 补 IV: {int(need.sum()):,} 行 ...")
        T = (out.loc[need, "dte"].clip(lower=1).to_numpy() / 365.0)
        out.loc[need, "iv"] = pricer.implied_vol(
            out.loc[need, "F"].to_numpy(), out.loc[need, "strike"].to_numpy(),
            T, out.loc[need, "settle"].to_numpy(),
            out.loc[need, "cp"].to_numpy())
        say(f"      成功 {int(out.loc[need, 'iv'].notna().sum()):,} 行")

    # --- 清洗：越界 IV 置空、delta 夹到 [-1,1]
    bad_iv = ~out["iv"].between(0.005, 3.0) & out["iv"].notna()
    out.loc[bad_iv, "iv"] = np.nan
    out["delta"] = out["delta"].clip(-1, 1)
    say(f"    清洗 IV: {int(bad_iv.sum()):,} 条越界置空")
    _save(out, "options_daily")
    return out


# ---------------------------------------------------------------- 3. 主力连续（供应商口径）
def build_main_vendor() -> pd.DataFrame:
    say("[3] 主力连续（新浪 / qiquan）...")
    rows = []
    for p in sorted((DX / "screen").glob("*.csv")):
        d = pd.read_csv(p)
        d["prod"] = canon_prod(p.stem)
        d["source"] = "sina_main"
        rows.append(d)
    s = pd.concat(rows, ignore_index=True)
    s["date"] = pd.to_datetime(s["date"])

    q = pd.read_parquet(QQ / "fut_cont.parquet")
    q["date"] = pd.to_datetime(q["date"])
    q["prod"] = q["prod"].map(canon_prod)
    q = q.rename(columns={"settle": "close", "vol": "volume"})
    q["source"] = "qiquan_main"
    for c_ in ("open", "high", "low"):
        q[c_] = np.nan

    g = pd.read_parquet(GQ / "if_main_daily.parquet")
    g["date"] = pd.to_datetime(g["date"])
    g["prod"] = "IF"
    g = g.rename(columns={"hold": "oi"})
    g["settle"] = g["settle"].where(g["settle"] > 0, g["close"])
    g["source"] = "gq_if"

    parts = [s, q, g]
    extra = RAW / "main_sina.parquet"
    if extra.exists():
        e = pd.read_parquet(extra)
        e["date"] = pd.to_datetime(e["date"])
        e["prod"] = e["prod"].map(canon_prod)
        parts.append(e)
        say(f"    补录新浪主连: {len(e):,} 行 / {e['prod'].nunique()} 品种")
    out = pd.concat(parts, ignore_index=True)
    out["exchange"] = out["prod"].map(exchange_of)
    out["mult"] = out["prod"].map(mult)
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]
    # 同一 (date, prod) 优先 sina -> qiquan -> gq
    pri = {"sina_main": 0, "qiquan_main": 1, "gq_if": 2}
    out["_pri"] = out["source"].map(pri)
    out = (out.sort_values(["prod", "date", "_pri"])
              .drop_duplicates(["date", "prod"], keep="first").drop(columns="_pri"))
    cols = ["date", "exchange", "prod", "open", "high", "low", "close", "settle",
            "volume", "oi", "mult", "source"]
    out = out[cols].sort_values(["prod", "date"]).reset_index(drop=True)
    _save(out, "main_vendor")
    return out


# ---------------------------------------------------------------- 4. IO ATM 面板
def build_opt_atm_cffex() -> None:
    say("[4] IO 期权 ATM 面板（gamma_quant）...")
    iv = pd.read_parquet(GQ / "iv_panel.parquet")
    iv["date"] = pd.to_datetime(iv["date"])
    iv["expiry_date"] = pd.to_datetime(iv["expiry"])
    iv["prod"] = "IO"
    iv["exchange"] = "cffex"
    iv["yyyymm"] = iv["expiry_date"].dt.year * 100 + iv["expiry_date"].dt.month
    iv["skew25"] = iv["skew25"] * 100          # 与商品口径一致：波动率点
    cols = ["date", "exchange", "prod", "yyyymm", "expiry_date", "dte", "S", "T",
            "iv_atm", "iv_near", "k_near", "skew25", "curv", "n_strikes"]
    _save(iv[cols].sort_values(["prod", "date", "yyyymm"]), "opt_atm_cffex")


# ---------------------------------------------------------------- 5. 元数据 + 日历
def build_meta(fut: pd.DataFrame, opt: pd.DataFrame, mv: pd.DataFrame) -> None:
    say("[5] 品种元数据 + 交易日历 ...")
    rows = []
    allp = pd.concat([fut[["date", "prod"]], mv[["date", "prod"]], opt[["date", "prod"]]])
    for p, g in allp.groupby("prod"):
        og = opt[opt["prod"] == p]
        rows.append(dict(
            prod=p, exchange=exchange_of(p), name=name_of(p), mult=mult(p),
            tick=tick(p), has_option=bool(len(og) > 0),
            fut_first=g["date"].min(), fut_last=g["date"].max(),
            opt_first=og["date"].min() if len(og) else pd.NaT,
            opt_last=og["date"].max() if len(og) else pd.NaT,
            n_fut_days=g["date"].nunique(), n_opt_days=og["date"].nunique() if len(og) else 0,
        ))
    P = pd.DataFrame(rows).sort_values(["exchange", "prod"]).reset_index(drop=True)
    P["is_option_prod"] = P["prod"].isin(OPTION_PRODS)
    _save(P, "products")

    cal = pd.DataFrame({"date": pd.Index(
        pd.concat([fut["date"], opt["date"], mv["date"]]).unique()).sort_values()})
    cal["weekday"] = cal["date"].dt.day_of_week
    cal["has_fut"] = cal["date"].isin(fut["date"])
    cal["has_opt"] = cal["date"].isin(opt["date"])
    _save(cal, "calendar")


def main() -> None:
    say("=" * 78)
    say("构建本地数据库（不联网）")
    say("=" * 78)
    fut = build_futures()
    opt = build_options()
    mv = build_main_vendor()
    build_opt_atm_cffex()
    build_meta(fut, opt, mv)

    meta = dict(
        built_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        elapsed_sec=round(time.time() - t0, 1),
        rows=dict(futures_daily=len(fut), options_daily=len(opt),
                  main_vendor=len(mv)),
        prods=dict(futures=sorted(fut["prod"].unique().tolist()),
                   options=sorted(opt["prod"].unique().tolist()),
                   main=sorted(mv["prod"].unique().tolist())),
    )
    (DB / "build_meta.json").write_text(json.dumps(meta, ensure_ascii=False,
                                                   indent=1, default=str),
                                        encoding="utf-8")
    say(f"完成，用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
