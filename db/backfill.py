"""联网补录（用系统 Python 3.12 跑，它已装 akshare）。

    python backfill.py main                     # 83 个品种主力连续（2005+）
    python backfill.py opt --ex all --from 2017-04-19 --to 2020-12-31
    python backfill.py opt --ex shfe --from 2018-09-01 --to 2018-09-30
    python backfill.py opt --ex all --days 10   # 只补最近 10 个交易日

抓取结果缓存到 db/raw/，之后跑 `python build.py && python derive.py` 重建派生表。
来源
    上期所/能源中心  https://www.shfe.com.cn/data/tradedata/option/dailydata/kxYYYYMMDD.dat
    郑商所          http://www.czce.com.cn/cn/DFSStaticFiles/Option/YYYY/YYYYMMDD/OptionDataDaily.txt
    广期所          http://www.gfex.com.cn/u/interfacesWebTiDayQuotes/loadList (POST)
    新浪            akshare.futures_zh_daily_sina (主力连续)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from dbconfig import (EXCHANGE, GQ, ODH, RAW, TABLES, canon_prod, mult,
                      parse_czce_ym, say)
import pricer

HEAD = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/120.0.0.0 Safari/537.36"}
PAT = re.compile(r"^([A-Za-z]{1,2})(\d{3,4})[-]?([CP])[-]?(\d+(?:\.\d+)?)$")

SHFE_NAME = {
    "铜期权": "cu", "铝期权": "al", "锌期权": "zn", "铅期权": "pb",
    "螺纹钢期权": "rb", "镍期权": "ni", "锡期权": "sn", "氧化铝期权": "ao",
    "黄金期权": "au", "白银期权": "ag", "丁二烯橡胶期权": "br", "天胶期权": "ru",
    "原油期权": "sc", "铸造铝合金期权": "ad", "胶版印刷纸期权": "op",
}


def _req(method, url, **kw):
    import requests
    last = None
    for k in range(4):
        try:
            r = requests.request(method, url, headers=HEAD, timeout=30, **kw)
            if r.status_code == 200:
                return r
            if r.status_code == 404:       # 该日期还没有这个品种的期权
                return None
            last = f"HTTP {r.status_code}"
        except Exception as e:                                    # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
        time.sleep(1.2 * (k + 1))
    raise RuntimeError(f"{url} 失败: {last}")


# ---------------------------------------------------------------- 交易日
def trading_days(d0: str, d1: str) -> list[str]:
    """日历内用真实交易日；日历之后（最新更新时）用工作日兜底。"""
    cal = pd.read_parquet(TABLES / "calendar.parquet")
    lo, hi = pd.Timestamp(d0), pd.Timestamp(d1)
    d = set(cal.loc[(cal["date"] >= lo) & (cal["date"] <= hi), "date"])
    d |= set(pd.bdate_range(lo, hi))          # 覆盖日历末尾之后的新日期
    return [x.strftime("%Y%m%d") for x in sorted(d)]


# ---------------------------------------------------------------- 解析
def _norm(df: pd.DataFrame, exchange: str, source: str) -> pd.DataFrame:
    """统一成 options_daily 的列（contract/yyyymm/cp/strike/settle/...）。"""
    if df.empty:
        return df
    d = df.copy()
    d["prod"] = d["prod"].map(canon_prod)
    d["exchange"] = exchange
    d["mult"] = d["prod"].map(mult)
    d["source"] = source
    d["contract"] = [f"{p}{y}{c}{k:g}" for p, y, c, k in
                     zip(d["prod"], d["yyyymm"], d["cp"], d["strike"])]
    # 到期日近似：交割月 1 号 - 15 天（只用于 dte / IV 计算）
    first = pd.to_datetime(d["yyyymm"].astype(str) + "01", format="%Y%m%d")
    d["expiry_date"] = first - pd.Timedelta(days=15)
    d["dte"] = (d["expiry_date"] - d["date"]).dt.days.clip(lower=1)
    return d


def parse_shfe(d: str) -> pd.DataFrame:
    p = RAW / "shfe" / f"kx{d}.dat"
    if not p.exists():
        r = _req("GET", "https://www.shfe.com.cn/data/tradedata/option/"
                        f"dailydata/kx{d}.dat")
        p.write_bytes(r.content if r is not None else b"")
    j = json.loads(p.read_bytes().decode("utf-8", "ignore"))
    rows = [x for x in j.get("o_curinstrument", [])
            if PAT.match(str(x.get("INSTRUMENTID", "")).strip())]
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    t["instrument"] = t["INSTRUMENTID"].astype(str).str.strip()
    t = t[t["instrument"].str.match(PAT)]
    t["prod"] = t["PRODUCTNAME"].astype(str).str.strip().map(SHFE_NAME)
    t.loc[t["prod"].isna(), "prod"] = t.loc[t["prod"].isna(), "instrument"].str.extract(
        r"^([A-Za-z]{1,2})")[0]
    parsed = t["instrument"].str.extract(PAT)
    t["yyyymm"] = 2000 * 100 + parsed[1].astype(int)
    t["cp"] = parsed[2]
    t["strike"] = parsed[3].astype(float)
    t["settle"] = pd.to_numeric(t["SETTLEMENTPRICE"], errors="coerce")
    t["close"] = pd.to_numeric(t["CLOSEPRICE"], errors="coerce")
    t["volume"] = pd.to_numeric(t["VOLUME"], errors="coerce")
    t["oi"] = pd.to_numeric(t["OPENINTEREST"], errors="coerce")
    t["delta"] = pd.to_numeric(t["DELTA"], errors="coerce")
    t["iv"] = np.nan
    t["date"] = pd.Timestamp(d)
    return _norm(t[["date", "prod", "yyyymm", "cp", "strike", "settle", "close",
                    "volume", "oi", "delta", "iv"]], "shfe", "shfe_bulk")


def parse_czce(d: str) -> pd.DataFrame:
    p = RAW / "czce" / f"{d}.txt"
    if not p.exists():
        r = _req("GET", "http://www.czce.com.cn/cn/DFSStaticFiles/Option/"
                        f"{d[:4]}/{d}/OptionDataDaily.txt")
        p.write_text(r.text if r is not None else "", encoding="utf-8")
    lines = [ln.split("|") for ln in p.read_text(encoding="utf-8",
                                                 errors="ignore").splitlines()
             if "|" in ln]
    rows = [ln for ln in lines if PAT.match(ln[0].strip()) and len(ln) >= 16]
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame([r[:16] for r in rows])
    t.columns = ["code", "pre_settle", "open", "high", "low", "close", "settle",
                 "chg1", "chg2", "volume", "oi", "oi_chg", "turnover", "delta",
                 "iv", "exec"]
    parsed = t["code"].str.strip().str.extract(PAT)
    t["prod"] = parsed[0].str.upper().map(canon_prod)
    ref = pd.Series([pd.Timestamp(d)] * len(t))
    t["yyyymm"] = parse_czce_ym(parsed[1], ref)
    t["cp"] = parsed[2]
    t["strike"] = parsed[3].astype(float)
    for c in ("settle", "close", "volume", "oi", "delta", "iv"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["iv"] = t["iv"] / 100.0
    t["date"] = pd.Timestamp(d)
    return _norm(t[["date", "prod", "yyyymm", "cp", "strike", "settle", "close",
                    "volume", "oi", "delta", "iv"]], "czce", "czce_bulk")


def parse_gfex(d: str) -> pd.DataFrame:
    p = RAW / "gfex" / f"{d}.json"
    if not p.exists():
        r = _req("POST", "http://www.gfex.com.cn/u/interfacesWebTiDayQuotes/loadList",
                 data={"trade_date": d, "trade_type": "1"})
        p.write_bytes(r.content if r is not None else b"{}")
    j = json.loads(p.read_bytes().decode("utf-8", "ignore"))
    if not j.get("data"):
        return pd.DataFrame()
    t = pd.DataFrame(j["data"])
    t = t[t["delivMonth"].astype(str).str.contains("-")]
    parsed = t["delivMonth"].astype(str).str.extract(r"^([A-Za-z]{1,2})(\d{4})-([CP])-(\d+(?:\.\d+)?)$")
    t = t[parsed[0].notna()]
    parsed = parsed[parsed[0].notna()]
    t["prod"] = parsed[0].map(canon_prod)
    t["yyyymm"] = 2000 * 100 + parsed[1].astype(int)
    t["cp"] = parsed[2]
    t["strike"] = parsed[3].astype(float)
    t["settle"] = pd.to_numeric(t["clearPrice"], errors="coerce")
    t["close"] = pd.to_numeric(t["close"], errors="coerce")
    t["volume"] = pd.to_numeric(t["volumn"], errors="coerce")
    t["oi"] = pd.to_numeric(t["openInterest"], errors="coerce")
    t["delta"] = pd.to_numeric(t["delta"], errors="coerce")
    if "impliedVolatility" in t.columns:
        t["iv"] = pd.to_numeric(t["impliedVolatility"], errors="coerce") / 100.0
    else:
        t["iv"] = np.nan          # 广期所日行情不含 IV，build.py 里用 Black-76 补
    t["date"] = pd.Timestamp(d)
    return _norm(t[["date", "prod", "yyyymm", "cp", "strike", "settle", "close",
                    "volume", "oi", "delta", "iv"]], "gfex", "gfex_bulk")



# ---------------------------------------------------------------- 期货逐合约
def _norm_fut(df: pd.DataFrame, source: str) -> pd.DataFrame:
    d = df.copy()
    d["prod"] = d["prod"].map(canon_prod)
    d["exchange"] = d["prod"].map(lambda p: EXCHANGE.get(p, ""))
    d["mult"] = d["prod"].map(mult)
    d["contract"] = [f"{p}{int(y)}" for p, y in zip(d["prod"], d["yyyymm"])]
    d["source"] = source
    return d[["date", "exchange", "prod", "yyyymm", "contract", "open", "high",
              "low", "close", "settle", "volume", "oi", "mult", "source"]]


def parse_fut_czce(d: str) -> pd.DataFrame:
    p = RAW / "fut_czce" / f"{d}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        r = _req("GET", "http://www.czce.com.cn/cn/DFSStaticFiles/Future/"
                        f"{d[:4]}/{d}/FutureDataDaily.txt")
        p.write_text(r.text if r is not None else "", encoding="utf-8")
    lines = [ln.split("|") for ln in p.read_text(encoding="utf-8",
                                                 errors="ignore").splitlines()
             if "|" in ln]
    rows = [ln for ln in lines
            if re.match(r"^[A-Za-z]{1,2}\d{3}$", ln[0].strip()) and len(ln) >= 14]
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame([r[:14] for r in rows])
    t.columns = ["code", "pre_settle", "open", "high", "low", "close", "settle",
                 "chg1", "chg2", "volume", "oi", "oi_chg", "turnover", "deliv"]
    parsed = t["code"].str.strip().str.extract(r"^([A-Za-z]{1,2})(\d{3})$")
    t["prod"] = parsed[0].str.upper().map(canon_prod)
    ref = pd.Series([pd.Timestamp(d)] * len(t))
    t["yyyymm"] = parse_czce_ym(parsed[1], ref)
    for c in ("open", "high", "low", "close", "settle", "volume", "oi"):
        t[c] = pd.to_numeric(t[c].astype(str).str.replace(",", ""), errors="coerce")
    t["date"] = pd.Timestamp(d)
    return _norm_fut(t, "czce_bulk")


def parse_fut_shfe(d: str, ex: str = "shfe") -> pd.DataFrame:
    p = RAW / f"fut_{ex}" / f"{d}.dat"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        host = "www.shfe.com.cn" if ex == "shfe" else "www.ine.cn"
        r = _req("GET", f"https://{host}/data/tradedata/future/dailydata/kx{d}.dat")
        p.write_bytes(r.content if r is not None else b"{}")
    j = json.loads(p.read_bytes().decode("utf-8", "ignore"))
    rows = j.get("o_curinstrument", [])
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    t = t[t["DELIVERYMONTH"].astype(str).str.fullmatch(r"\d{4}")]
    t["prod"] = t["PRODUCTID"].astype(str).str.strip().str.replace("_f", "").map(canon_prod)
    t["yyyymm"] = 2000 * 100 + t["DELIVERYMONTH"].astype(int)
    for c, src in [("open", "OPENPRICE"), ("high", "HIGHESTPRICE"),
                   ("low", "LOWESTPRICE"), ("close", "CLOSEPRICE"),
                   ("settle", "SETTLEMENTPRICE"), ("volume", "VOLUME"),
                   ("oi", "OPENINTEREST")]:
        t[c] = pd.to_numeric(t[src], errors="coerce")
    t["date"] = pd.Timestamp(d)
    return _norm_fut(t, f"{ex}_bulk")


def fetch_fut(ex: str, d0: str, d1: str, limit: int | None = None,
              sleep: float = 0.3) -> None:
    days = trading_days(d0, d1)
    if limit:
        days = days[:limit]
    say(f"[fut] {ex}: {len(days)} 个交易日 {days[0] if days else '-'} ~ "
        f"{days[-1] if days else '-'}")
    fn = {"czce": parse_fut_czce,
          "shfe": lambda d: parse_fut_shfe(d, "shfe"),
          "ine": lambda d: parse_fut_shfe(d, "ine")}[ex]
    out = []
    for i, d in enumerate(days, 1):
        try:
            df = fn(d)
            if not df.empty:
                out.append(df)
        except Exception as e:                                    # noqa: BLE001
            say(f"  {d} FAIL {type(e).__name__}: {str(e)[:80]}")
        if i % 50 == 0:
            say(f"  {i}/{len(days)} ok={len(out)}")
        time.sleep(sleep)
    if not out:
        say("  无数据")
        return
    df = pd.concat(out, ignore_index=True)
    df = df.drop_duplicates(["date", "prod", "contract"], keep="last")
    f = RAW / "futures_extra.parquet"
    if f.exists():
        old = pd.read_parquet(f)
        df = pd.concat([old, df], ignore_index=True).drop_duplicates(
            ["date", "prod", "contract"], keep="last")
    df.to_parquet(f, index=False)
    say(f"  -> {f.name} 累计 {len(df):,} 行 / {df['prod'].nunique()} 品种 "
        f"{df.date.min().date()} ~ {df.date.max().date()}")



# ---------------------------------------------------------------- 大商所逐合约（新浪）
DCE_NAMES = {
    "A": ["豆一"], "B": ["豆二"], "M": ["豆粕"], "Y": ["豆油"],
    "P": ["棕榈油", "棕榈"], "C": ["玉米"], "CS": ["玉米淀粉"],
    "I": ["铁矿石"], "J": ["焦炭"], "JM": ["焦煤"], "JD": ["鸡蛋"],
    "L": ["塑料"], "V": ["PVC"], "PP": ["聚丙烯", "PP"],
    "EG": ["乙二醇"], "EB": ["苯乙烯"], "PG": ["液化石油气"],
    "LH": ["生猪"], "RR": ["粳米"], "LG": ["原木"], "BZ": ["纯苯"],
    "FB": ["纤维板"],
}


def fetch_fut_sina(days: int = 240) -> None:
    """用新浪逐合约接口补大商所（交易所官网被反爬，只能走新浪）。"""
    import akshare as ak
    out, miss = [], []
    for prod, names in DCE_NAMES.items():
        rt = None
        for nm in names:
            try:
                rt = ak.futures_zh_realtime(symbol=nm)
                break
            except Exception:                                     # noqa: BLE001
                continue
        if rt is None:
            miss.append(prod)
            continue
        syms = [x for x in rt["symbol"].tolist()
                if re.match(r"^[A-Za-z]{1,2}\d{3,4}$", str(x))]
        got = 0
        for sym in syms:
            try:
                d = ak.futures_zh_daily_sina(symbol=sym)
            except Exception:                                     # noqa: BLE001
                continue
            if d is None or len(d) < 10:
                continue
            d = d.tail(days).copy()
            d["date"] = pd.to_datetime(d["date"])
            dig = re.sub(r"\D", "", sym)
            d["prod"] = canon_prod(re.sub(r"[^A-Za-z]", "", sym))
            d["yyyymm"] = 2000 * 100 + int(dig) if len(dig) == 4 else -1
            d["contract"] = [f"{p}{int(y)}" for p, y in zip(d["prod"], d["yyyymm"])]
            d = d.rename(columns={"hold": "oi", "volume": "volume"})
            d["source"] = "sina_contract"
            out.append(d[["date", "prod", "yyyymm", "contract", "open", "high",
                          "low", "close", "settle", "volume", "oi", "source"]])
            got += 1
        say(f"  {prod}: {got} 个合约")
    if miss:
        say(f"  未取到: {miss}")
    if not out:
        return
    m = pd.concat(out, ignore_index=True)
    m = m.drop_duplicates(["date", "prod", "contract"], keep="last")
    f = RAW / "futures_extra_sina.parquet"
    if f.exists():
        old = pd.read_parquet(f)
        m = pd.concat([old, m], ignore_index=True).drop_duplicates(
            ["date", "prod", "contract"], keep="last")
    m.to_parquet(f, index=False)
    say(f"  -> {f.name} 累计 {len(m):,} 行 / {m['prod'].nunique()} 品种 "
        f"{m.date.min().date()} ~ {m.date.max().date()}")



# ---------------------------------------------------------------- 中金所（股指期权 + 股指/国债期货）
CFFEX_OPT = re.compile(r"^([A-Za-z]{2})(\d{4})-([CP])-(\d+(?:\.\d+)?)$")
CFFEX_FUT = re.compile(r"^([A-Za-z]{1,2})(\d{4})$")
TAG = re.compile(r"<(\w+)>([^<]*)</\w+>")


def _cffex_blocks(txt: str) -> list[dict]:
    out = []
    for b in re.findall(r"<dailydata>(.*?)</dailydata>", txt, re.S):
        d = {k: v.strip() for k, v in TAG.findall(b)}
        if d.get("instrumentid"):
            out.append(d)
    return out


def _save_cffex(opts: list, futs: list) -> None:
    """把一批中金所记录并入 raw/options_extra_cffex.parquet / futures_extra_cffex.parquet。"""
    if opts:
        o = pd.DataFrame(opts)
        o["exchange"] = "cffex"
        o["mult"] = 100.0
        o["iv"] = np.nan
        o["F"] = np.nan
        o["source"] = "cffex_bulk"
        o["contract"] = [f"{p}{y}{c}{k:g}" for p, y, c, k in
                         zip(o["prod"], o["yyyymm"], o["cp"], o["strike"])]
        # 中金所股指期权到期日 = 合约月第三个周五
        first = pd.to_datetime(o["yyyymm"].astype(str) + "01", format="%Y%m%d")
        o["expiry_date"] = (first
                            + pd.to_timedelta((4 - first.dt.dayofweek) % 7, unit="D")
                            + pd.Timedelta(days=14))
        o["dte"] = (o["expiry_date"] - o["date"]).dt.days.clip(lower=1)
        f = RAW / "options_extra_cffex.parquet"
        if f.exists():
            o = pd.concat([pd.read_parquet(f), o], ignore_index=True)
        o = o.drop_duplicates(["date", "prod", "contract"], keep="last")
        o.to_parquet(f, index=False)
        say(f"  -> {f.name} {len(o):,} 行 / {o['prod'].nunique()} 品种 "
            f"{o.date.min().date()} ~ {o.date.max().date()}")

    if futs:
        m = pd.DataFrame(futs)
        m["exchange"] = "cffex"
        mult_map = {"IF": 300.0, "IH": 300.0, "IC": 200.0, "IM": 200.0,
                    "T": 10000.0, "TF": 10000.0, "TL": 10000.0, "TS": 20000.0}
        m["mult"] = m["prod"].map(mult_map).fillna(100.0)
        m["source"] = "cffex_bulk"
        m["contract"] = [f"{p}{int(y)}" for p, y in zip(m["prod"], m["yyyymm"])]
        f = RAW / "futures_extra_cffex.parquet"
        if f.exists():
            m = pd.concat([pd.read_parquet(f), m], ignore_index=True)
        m = m.drop_duplicates(["date", "prod", "contract"], keep="last")
        m.to_parquet(f, index=False)
        say(f"  -> {f.name} {len(m):,} 行 / {m['prod'].nunique()} 品种 "
            f"{m.date.min().date()} ~ {m.date.max().date()}")


def _cffex_row(row: dict) -> tuple[dict | None, dict | None]:
    """一条 XML 记录 -> (期权, 期货)。"""
    iid = row["instrumentid"]
    base = dict(date=None,
                open=pd.to_numeric(row.get("openprice"), errors="coerce"),
                high=pd.to_numeric(row.get("highestprice"), errors="coerce"),
                low=pd.to_numeric(row.get("lowestprice"), errors="coerce"),
                close=pd.to_numeric(row.get("closeprice"), errors="coerce"),
                settle=pd.to_numeric(row.get("settlementprice"), errors="coerce"),
                volume=pd.to_numeric(row.get("volume"), errors="coerce"),
                oi=pd.to_numeric(row.get("openinterest"), errors="coerce"))
    mo = CFFEX_OPT.match(iid)
    if mo:
        return dict(base, prod=mo[1].upper(), yyyymm=2000 * 100 + int(mo[2]),
                    cp=mo[3], strike=float(mo[4]),
                    delta=pd.to_numeric(row.get("delta"), errors="coerce")), None
    mf = CFFEX_FUT.match(iid)
    if mf:
        return None, dict(base, prod=mf[1].upper(),
                          yyyymm=2000 * 100 + int(mf[2]))
    return None, None


def _absorb_cffex(txt: str, d: str, opts: list, futs: list) -> None:
    for row in _cffex_blocks(txt):
        o, f = _cffex_row(row)
        if o:
            o["date"] = pd.Timestamp(d)
            opts.append(o)
        elif f:
            f["date"] = pd.Timestamp(d)
            futs.append(f)


def fetch_cffex(d0: str, d1: str, limit: int | None = None,
                sleep: float = 0.35) -> None:
    """中金所 index.xml 一天一个文件，含期权 + 期货 + 国债。"""
    days = trading_days(d0, d1)
    if limit:
        days = days[:limit]
    say(f"[cffex] {len(days)} 个交易日 {days[0] if days else '-'} ~ "
        f"{days[-1] if days else '-'}")
    opts, futs = [], []
    for i, d in enumerate(days, 1):
        p = RAW / "cffex" / f"{d}.xml"
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            r = _req("GET", "http://www.cffex.com.cn/sj/hqsj/rtj/"
                            f"{d[:6]}/{d[6:]}/index.xml")
            p.write_bytes(r.content if r is not None else b"")
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if txt:
            _absorb_cffex(txt, d, opts, futs)
        if i % 20 == 0:
            say(f"  {i}/{len(days)}")
        if i % 100 == 0:          # 长区间补历史时定期落盘
            _save_cffex(opts, futs)
            opts.clear()
            futs.clear()
        time.sleep(sleep)
    _save_cffex(opts, futs)



# ---------------------------------------------------------------- 抓取
def fetch_opt(ex: str, d0: str, d1: str, limit: int | None = None,
              sleep: float = 0.35) -> None:
    days = trading_days(d0, d1)
    if limit:
        days = days[:limit]
    say(f"[opt] {ex}: {len(days)} 个交易日 {days[0] if days else '-'} ~ "
        f"{days[-1] if days else '-'}")
    fn = {"shfe": parse_shfe, "czce": parse_czce, "gfex": parse_gfex}[ex]
    out, ok, empty = [], 0, 0
    for i, d in enumerate(days, 1):
        try:
            df = fn(d)
            if df.empty:
                empty += 1
            else:
                out.append(df)
                ok += 1
        except Exception as e:                                    # noqa: BLE001
            say(f"  {d} FAIL {type(e).__name__}: {str(e)[:90]}")
        if i % 50 == 0:
            say(f"  {i}/{len(days)} ok={ok} empty={empty}")
        time.sleep(sleep)
    if not out:
        say("  无数据")
        return
    df = pd.concat(out, ignore_index=True)
    df = df.sort_values(["date", "prod", "yyyymm", "cp", "strike"])
    df = df.drop_duplicates(["date", "prod", "contract"], keep="last")
    # 与已有缓存合并（增量）
    f = RAW / f"options_extra_{ex}.parquet"
    if f.exists():
        old = pd.read_parquet(f)
        df = pd.concat([old, df], ignore_index=True).drop_duplicates(
            ["date", "prod", "contract"], keep="last")
    df.to_parquet(f, index=False)
    say(f"  -> {f.name} 累计 {len(df):,} 行 / {df['prod'].nunique()} 品种 "
        f"{df.date.min().date()} ~ {df.date.max().date()}")


def fetch_main() -> None:
    import akshare as ak
    lst = ak.futures_display_main_sina()
    say(f"[main] 新浪主力连续 {len(lst)} 个品种")
    out = []
    for i, r in enumerate(lst.itertuples(), 1):
        sym = r.symbol
        prod = canon_prod("".join(ch for ch in sym if ch.isalpha()))
        try:
            d = ak.futures_zh_daily_sina(symbol=sym)
        except Exception as e:                                    # noqa: BLE001
            say(f"  {sym} FAIL {str(e)[:60]}")
            continue
        if d is None or len(d) < 100:
            continue
        d = d.rename(columns={"hold": "oi", "volume": "volume"})
        d["date"] = pd.to_datetime(d["date"])
        d["prod"] = prod
        d["source"] = "sina_main"
        out.append(d[["date", "prod", "open", "high", "low", "close", "settle",
                      "volume", "oi", "source"]])
        if i % 20 == 0:
            say(f"  {i}/{len(lst)}")
        time.sleep(0.2)
    m = pd.concat(out, ignore_index=True)
    m = m.drop_duplicates(["date", "prod"], keep="last")
    m.to_parquet(RAW / "main_sina.parquet", index=False)
    say(f"  -> main_sina.parquet {len(m):,} 行 / {m['prod'].nunique()} 品种 "
        f"{m.date.min().date()} ~ {m.date.max().date()}")


def merge_cache_opt(ex: str) -> None:
    """把 raw/<ex>/ 里已缓存的原始文件合并成 options_extra_<ex>.parquet（不联网）。"""
    fn = {"shfe": parse_shfe, "czce": parse_czce, "gfex": parse_gfex}[ex]
    files = sorted((RAW / ex).glob("*"))
    out = []
    for i, f in enumerate(files, 1):
        d = f.stem.replace("kx", "")
        try:
            df = fn(d)
            if not df.empty:
                out.append(df)
        except Exception as e:                                    # noqa: BLE001
            say(f"  {d} FAIL {str(e)[:60]}")
        if i % 200 == 0:
            say(f"  {i}/{len(files)}")
    if not out:
        return
    df = pd.concat(out, ignore_index=True)
    df["prod"] = df["prod"].map(canon_prod)
    df = df.drop_duplicates(["date", "prod", "contract"], keep="last")
    f = RAW / f"options_extra_{ex}.parquet"
    if f.exists():
        old = pd.read_parquet(f)
        df = pd.concat([old, df], ignore_index=True).drop_duplicates(
            ["date", "prod", "contract"], keep="last")
    df.to_parquet(f, index=False)
    say(f"  [merge] {f.name} {len(df):,} 行 / {df['prod'].nunique()} 品种 "
        f"{df.date.min().date()} ~ {df.date.max().date()}")


def merge_cache_fut(ex: str) -> None:
    fn = {"czce": parse_fut_czce,
          "shfe": lambda d: parse_fut_shfe(d, "shfe"),
          "ine": lambda d: parse_fut_shfe(d, "ine")}[ex]
    files = sorted((RAW / f"fut_{ex}").glob("*"))
    out = []
    for i, f in enumerate(files, 1):
        d = f.stem.replace("kx", "")
        try:
            df = fn(d)
            if not df.empty:
                out.append(df)
        except Exception as e:                                    # noqa: BLE001
            say(f"  {d} FAIL {str(e)[:60]}")
        if i % 200 == 0:
            say(f"  {i}/{len(files)}")
    if not out:
        return
    df = pd.concat(out, ignore_index=True)
    df["prod"] = df["prod"].map(canon_prod)
    df["contract"] = [f"{p}{int(y)}" for p, y in zip(df["prod"], df["yyyymm"])]
    df = df.drop_duplicates(["date", "prod", "contract"], keep="last")
    f = RAW / "futures_extra.parquet"
    if f.exists():
        old = pd.read_parquet(f)
        df = pd.concat([old, df], ignore_index=True).drop_duplicates(
            ["date", "prod", "contract"], keep="last")
    df.to_parquet(f, index=False)
    say(f"  [merge] futures_extra.parquet {len(df):,} 行 / {df['prod'].nunique()} 品种 "
        f"{df.date.min().date()} ~ {df.date.max().date()}")


def merge_cache_cffex() -> None:
    opts, futs = [], []
    files = sorted((RAW / "cffex").glob("*.xml"))
    say(f"[merge-cffex] {len(files)} 个文件")
    for i, p in enumerate(files, 1):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        d = p.stem
        for row in _cffex_blocks(txt):
            iid = row["instrumentid"]
            mo = CFFEX_OPT.match(iid)
            mf = CFFEX_FUT.match(iid)
            base = dict(date=pd.Timestamp(d),
                        open=pd.to_numeric(row.get("openprice"), errors="coerce"),
                        high=pd.to_numeric(row.get("highestprice"), errors="coerce"),
                        low=pd.to_numeric(row.get("lowestprice"), errors="coerce"),
                        close=pd.to_numeric(row.get("closeprice"), errors="coerce"),
                        settle=pd.to_numeric(row.get("settlementprice"), errors="coerce"),
                        volume=pd.to_numeric(row.get("volume"), errors="coerce"),
                        oi=pd.to_numeric(row.get("openinterest"), errors="coerce"))
            if mo:
                opts.append(dict(base, prod=mo[1].upper(),
                                 yyyymm=2000 * 100 + int(mo[2]), cp=mo[3],
                                 strike=float(mo[4]),
                                 delta=pd.to_numeric(row.get("delta"), errors="coerce")))
            elif mf:
                futs.append(dict(base, prod=mf[1].upper(),
                                 yyyymm=2000 * 100 + int(mf[2])))
        if i % 500 == 0:
            say(f"  {i}/{len(files)}")
    _save_cffex(opts, futs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["main", "opt", "fut", "fut-sina", "cffex",
                                     "merge-opt", "merge-fut", "merge-cffex"])
    ap.add_argument("--ex", nargs="+", default=["all"],
                    choices=["all", "shfe", "czce", "gfex", "ine"])
    ap.add_argument("--from", dest="d0", default="2017-01-01")
    ap.add_argument("--to", dest="d1", default=str(date.today()))
    ap.add_argument("--days", type=int, default=None,
                    help="只补最近 N 个交易日（覆盖 --from）")
    ap.add_argument("--limit", type=int, default=None, help="调试：只跑前 N 天")
    args = ap.parse_args()

    if args.what == "main":
        fetch_main()
        return

    if args.what == "fut-sina":
        fetch_fut_sina()
        return

    if args.what == "cffex":
        if args.days:
            bd = pd.bdate_range(end=pd.Timestamp(date.today()), periods=args.days)
            d0, d1 = bd[0].strftime("%Y-%m-%d"), bd[-1].strftime("%Y-%m-%d")
        else:
            d0, d1 = args.d0, args.d1
        fetch_cffex(d0, d1, limit=args.limit)
        return
    d1 = args.d1 if args.d1 else str(date.today())
    if args.days:
        days = pd.bdate_range(end=pd.Timestamp(date.today()), periods=args.days)
        d0, d1 = days[0].strftime("%Y-%m-%d"), days[-1].strftime("%Y-%m-%d")
    else:
        d0 = args.d0
    if args.what == "merge-cffex":
        merge_cache_cffex()
        return

    if args.what in ("merge-opt", "merge-fut"):
        exs = ["shfe", "czce", "gfex"] if "all" in args.ex else args.ex
        fn = merge_cache_opt if args.what == "merge-opt" else merge_cache_fut
        for ex in exs:
            fn(ex)
        return

    if args.what == "fut":
        exs = ["czce", "shfe", "ine"] if "all" in args.ex else args.ex
        for ex in exs:
            fetch_fut(ex, d0, d1, limit=args.limit)
        return
    exs = ["shfe", "czce", "gfex"] if "all" in args.ex else args.ex
    for ex in exs:
        fetch_opt(ex, d0, d1, limit=args.limit)


if __name__ == "__main__":
    main()
