"""新浪 A 股日线抓取（自写，比 akshare 快，避开 V8 线程崩溃）。

单只股票只需 3 个请求：
    klc_kl.js      OHLC + 成交量 + 成交额（不复权）
    ShareAmount    流通股本（万股）
    hfq.js         后复权因子

V8（py_mini_racer）不是线程安全的 -> 网络并发下载、解码在主线程串行（用锁）。
"""
from __future__ import annotations

import json
import threading
import time

import pandas as pd
import requests

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
     "Referer": "https://finance.sina.com.cn"}

_KLC = "https://finance.sina.com.cn/realstock/company/{}/hisdata/klc_kl.js"
_AMT = ("https://stock.finance.sina.com.cn/stock/api/jsonp.php/"
        "var%20KKE_ShareAmount_{}=/StockService.getAmountBySymbol?_=20&symbol={}")
_HFQ = "https://finance.sina.com.cn/realstock/company/{}/hfq.js"

_LOCK = threading.Lock()
_V8 = None


def _naive(s: pd.Series) -> pd.Series:
    """转成不带时区的 datetime64。"""
    x = pd.to_datetime(s, errors="coerce")
    try:
        if x.dt.tz is not None:
            x = x.dt.tz_localize(None)
    except Exception:                                            # noqa: BLE001
        pass
    return x


def _v8():
    global _V8
    if _V8 is None:
        from akshare.stock.cons import hk_js_decode
        import py_mini_racer
        _V8 = py_mini_racer.MiniRacer()
        _V8.eval(hk_js_decode)
    return _V8


def _get(url, tries=3, timeout=15):
    for k in range(tries):
        try:
            r = requests.get(url, headers=H, timeout=timeout)
            if r.status_code == 200:
                return r
        except Exception:                                        # noqa: BLE001
            pass
        time.sleep(0.8 * (k + 1))
    return None


def fetch_raw(sym: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """下载（可多线程调用，不碰 V8）。返回 (klc_js_text, amount_df)。"""
    r1 = _get(_KLC.format(sym))
    if r1 is None or len(r1.text) < 200:
        return None, None
    r2 = _get(_AMT.format(sym, sym))
    amt = None
    if r2 is not None:
        t = r2.text
        i, j = t.find("["), t.rfind("]")
        if i >= 0 and j > i:
            try:
                amt = pd.DataFrame(json.loads(t[i:j + 1]))
                amt.columns = ["date", "outstanding_share"]
                amt["date"] = _naive(amt["date"])
                amt["outstanding_share"] = pd.to_numeric(
                    amt["outstanding_share"], errors="coerce") * 1e4
                amt = amt.set_index("date")["outstanding_share"]
                amt = amt[~amt.index.duplicated(keep="last")].sort_index()
            except Exception:                                    # noqa: BLE001
                amt = None
    r3 = _get(_HFQ.format(sym))
    fac = None
    if r3 is not None and "=" in r3.text:
        try:
            d = eval(r3.text.split("=", 1)[1].split("\n")[0])["data"]   # noqa: S307
            fac = pd.DataFrame([{"date": x.get("d", x.get("date")),
                                 "factor": x.get("f", x.get("factor"))} for x in d])
            fac["date"] = _naive(fac["date"])
            fac["factor"] = pd.to_numeric(fac["factor"], errors="coerce")
            fac = fac.dropna().set_index("date")["factor"]
            fac = fac.groupby(level=0).last().sort_index()
            fac = fac if len(fac) else None
        except Exception:                                        # noqa: BLE001
            fac = None
    return (r1.text, amt, fac)


def decode(klc_text: str) -> pd.DataFrame:
    body = klc_text.split("=", 1)[1].split(";")[0].replace('"', "")
    with _LOCK:
        rows = _v8().call("d", body)
    df = pd.DataFrame(rows)
    df.index = _naive(df["date"])
    df = df[[c for c in ["open", "high", "low", "close", "volume", "amount"]
             if c in df.columns]].astype(float)
    df = df[~df.index.isna()]
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_one(code: str, start="2020-01-01", end="2026-11-18") -> pd.DataFrame | None:
    sym = ("sh" if code[0] == "6" else "sz") + code
    klc, amt, fac = fetch_raw(sym)
    if klc is None:
        return None
    try:
        d = decode(klc)
    except Exception:                                            # noqa: BLE001
        return None
    if amt is not None:
        d["outstanding_share"] = amt.reindex(d.index, method="ffill")
    for c in ["open", "high", "low", "close"]:
        if c in d:
            d[c + "_raw"] = d[c]
    if fac is not None and len(fac) > 0:
        f = fac.reindex(d.index, method="ffill").bfill()
        for c in ["open", "high", "low", "close"]:
            if c in d:
                d[c] = d[c] * f
    else:                       # 没有分红事件 -> 复权价=原价
        for c in ["open", "high", "low", "close"]:
            if c in d:
                d[c] = d[c + "_raw"]
    d = d.loc[start:end]
    d.index.name = "date"
    if "close" in d:
        d = d[d["close"] > 0]
    return d.reset_index() if len(d) else None
