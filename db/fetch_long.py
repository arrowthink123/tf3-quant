"""补历史数据：A股全宇宙长历史 / 指数ETF / 期货主力连续 / 东财另类（2026-12-05）。

为什么单独写一个
    现有 cs1000 的 px 缓存是 START=2020-01-01 抓的（1666 天），
    但新浪 klc_kl 接口本身能给到 2000 年 —— 等于白白丢了 20 年。

子命令
    a      A股全历史（2000-01-01 起）× 全部 A 股 → cs1000/out/px_long/{code}.parquet
           另出宽表 close_hfq_long.parquet / mcap_long.parquet / amount_long.parquet
    fut    期货主力连续全历史（新浪 getDailyKLine，按品种）→ db/raw/fut_sina_daily.parquet
    idx    指数 / ETF 日线（新浪 klc_kl 对 ETF 同样适用）→ db/raw/index_etf_daily.parquet
    em     东财另类（融资融券、北向持股、龙虎榜）→ db/raw/em_*.parquet
    qa     汇总覆盖情况 → db/raw/long_qa.json + 打印

用法
    python -X utf8 -m db.fetch_long a          # 需要系统 Python（有 akshare + py_mini_racer）
    .venv\\Scripts\\python.exe -X utf8 -m db.fetch_long fut
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "db" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
CS = BASE / "cs1000" / "out"
PXL = CS / "px_long"
PXL.mkdir(parents=True, exist_ok=True)

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
     "Referer": "https://finance.sina.com.cn"}
START = "2000-01-01"


def say(*a):
    print(*a, flush=True)


def _get(url, tries=3, timeout=15, headers=None):
    for k in range(tries):
        try:
            r = requests.get(url, headers=headers or H, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 30:
                return r
        except Exception:                                            # noqa: BLE001
            pass
        time.sleep(0.6 * (k + 1))
    return None


# ------------------------------------------------------------------ A股
def a_share(codes=None, workers=8, start=START):
    """全量 A 股长历史（新浪 klc_kl + 流通股本 + 后复权因子）。"""
    from cs1000 import sina

    sl = pd.read_parquet(CS / "astock_list.parquet")
    allc = sl["code"].astype(str).tolist() if codes is None else list(codes)
    todo = [c for c in allc if not (PXL / f"{c}.parquet").exists()]
    say(f"A股长历史：共 {len(allc)} 只，待抓 {len(todo)}（已有 {len(allc)-len(todo)}）")
    t0, ok, fail = time.time(), 0, []

    def one(code):
        for k in range(3):
            try:
                d = sina.fetch_one(code, start, "2030-01-01")
                if d is not None and len(d) > 100:
                    return d
            except Exception:                                        # noqa: BLE001
                pass
            time.sleep(0.8)
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, c): c for c in todo}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            try:
                d = f.result()
            except Exception:                                        # noqa: BLE001
                d = None
            if d is None:
                fail.append(c)
            else:
                d.to_parquet(PXL / f"{c}.parquet", index=False)
                ok += 1
            if i % 200 == 0:
                el = time.time() - t0
                say(f"  {i}/{len(todo)} ok={ok} fail={len(fail)} {el:.0f}s "
                    f"预计剩余 {el / i * (len(todo) - i) / 60:.1f} 分钟")
    say(f"A股完成：成功 {ok}，失败 {len(fail)}，用时 {(time.time()-t0)/60:.1f} 分钟")
    if fail:
        (RAW / "px_long_fail.txt").write_text("\n".join(fail), encoding="utf-8")
    build_wide()


def build_wide():
    files = sorted(PXL.glob("*.parquet"))
    say(f"宽表：{len(files)} 只")
    cl, mc, am = {}, {}, {}
    for f in files:
        d = pd.read_parquet(f)
        if len(d) < 100:
            continue
        d["date"] = pd.to_datetime(d["date"])
        d = d.drop_duplicates("date").set_index("date")
        c = f.stem
        cl[c] = d["close"]
        if "outstanding_share" in d and "close_raw" in d:
            mc[c] = d["outstanding_share"] * d["close_raw"]
    C = pd.DataFrame(cl).sort_index()
    M = pd.DataFrame(mc).sort_index()
    A = C * 0  # 占位：成交额在 volume 里（手），需要另算
    C.to_parquet(CS / "close_hfq_long.parquet")
    M.to_parquet(CS / "mcap_long.parquet")
    say(f"  close_hfq_long {C.shape}  {C.index.min().date()}~{C.index.max().date()}")
    say(f"  mcap_long      {M.shape}")


# ------------------------------------------------------------------ 期货主力连续
def fut_main():
    prods = pd.read_parquet(BASE / "db" / "tables" / "products.parquet", columns=["prod"])
    prods["prod"] = prods["prod"].str.upper()
    syms = sorted(set(prods["prod"]))
    # 新浪主力连续代码：上期/大商/能源/广期 = XX0；郑商所 = XX0（大小写均可，试两种）
    rows, meta = [], []
    t0 = time.time()
    for i, p in enumerate(syms, 1):
        got = None
        for sym in (f"{p}0", f"{p.lower()}0"):
            u = ("https://stock2.finance.sina.com.cn/futures/api/jsonp.php/"
                 f"var%20_{sym}=/InnerFuturesNewService.getDailyKLine?symbol={sym}")
            r = _get(u)
            if r is None:
                continue
            t = r.text
            a, b = t.find("(["), t.rfind("])")
            if a < 0 or b <= 0:
                continue
            try:
                js = json.loads(t[a + 1:b + 1])
            except Exception:                                        # noqa: BLE001
                continue
            if isinstance(js, list) and len(js) > 50:
                got = pd.DataFrame(js)
                got["prod"] = p
                break
        if got is None:
            meta.append(dict(prod=p, ok=False))
            continue
        got["date"] = pd.to_datetime(got["d"])
        for c in ("o", "h", "l", "c", "v"):
            if c in got:
                got[c] = pd.to_numeric(got[c], errors="coerce")
        rows.append(got.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
                       [["date", "prod", "open", "high", "low", "close", "volume"]])
        meta.append(dict(prod=p, ok=True, n=len(got), d0=str(got["date"].min().date()),
                         d1=str(got["date"].max().date())))
        if i % 20 == 0:
            say(f"  {i}/{len(syms)}  {time.time()-t0:.0f}s")
    if rows:
        D = pd.concat(rows).sort_values(["prod", "date"])
        D.to_parquet(RAW / "fut_sina_daily.parquet")
        say(f"期货主力连续：{D['prod'].nunique()} 品种 / {len(D):,} 行 / "
            f"{D['date'].min().date()}~{D['date'].max().date()}")
    (RAW / "fut_sina_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")


# ------------------------------------------------------------------ 指数 / ETF
def _fetch_sym(sym: str, start="2004-01-01"):
    """按完整符号（sh000001 / sz159915）抓日线：不走 fetch_one 的「代码→市场」推断。"""
    sys.path.insert(0, str(BASE))
    from cs1000 import sina

    out = sina.fetch_raw(sym)
    if out is None or len(out) < 3:
        return None
    klc, amt, fac = out
    if klc is None:
        return None
    d = sina.decode(klc)
    if d is None or len(d) == 0:
        return None
    if amt is not None:
        d["outstanding_share"] = amt.reindex(d.index, method="ffill")
    for c in ["open", "high", "low", "close"]:
        if c in d:
            d[c + "_raw"] = d[c]
    if fac is not None and len(fac):
        f = fac.reindex(d.index, method="ffill").bfill()
        for c in ["open", "high", "low", "close"]:
            if c in d:
                d[c] = d[c] * f
    d.index.name = "date"
    d = d[d["close"] > 0]
    d = d.loc[start:]
    return d.reset_index() if len(d) else None


def idx_etf():
    """指数与 ETF 日线（新浪 klc_kl 对指数/ETF 同样可用）。"""

    # 指数：宽基 + 中证行业 + 上证/深证主要指数
    idx = ["sh000001", "sh000300", "sh000905", "sh000852", "sh000016", "sh000688", "sz399001",
           "sz399006", "sz399303", "sh000906", "sh000985", "sh000922", "sh000932", "sh000933",
           "sh000934", "sh000935", "sh000936", "sh000037", "sh000038", "sh000039", "sh000040",
           "sh000041", "sh000042", "sh000043", "sh000044", "sh000045", "sh000046", "sh000047",
           "sh000048", "sh000049", "sh000050", "sh000051", "sh000052", "sh000053", "sh000054"]
    # ETF：主要宽基/行业 ETF（sh5xxxxx / sz159xxx）
    etf = ["sh510050", "sh510300", "sh510500", "sh512100", "sh588000", "sh510880", "sh511010",
           "sh511260", "sh518880", "sh513100", "sh513500", "sh512880", "sh512480", "sh512660",
           "sh512690", "sh512010", "sh515790", "sh516160", "sh512170", "sh159915", "sz159919",
           "sz159922", "sz159845", "sz159633", "sz159901", "sz159949", "sz159995", "sz159806",
           "sz159865", "sz159766", "sz159869", "sz159981", "sz159985", "sz159980", "sz159981"]
    rows = []
    for sym in idx + etf:
        try:
            d = _fetch_sym(sym)
        except Exception:                                            # noqa: BLE001
            d = None
        if d is None or len(d) < 50:
            say(f"  [skip] {sym}")
            continue
        d["symbol"] = sym
        rows.append(d[["date", "symbol", "open", "high", "low", "close", "volume", "close_raw"]])
    if rows:
        D = pd.concat(rows)
        D.to_parquet(RAW / "index_etf_daily.parquet")
        say(f"指数/ETF：{D['symbol'].nunique()} 个 / {len(D):,} 行")


def etf_all(workers=4):
    """全部 ETF 日线（新浪 ETF 列表 → klc_kl）。"""
    syms = []
    for page in range(1, 16):
        u = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
             f"Market_Center.getHQNodeData?page={page}&num=100&sort=symbol&asc=1&node=etf_hq_fund")
        r = _get(u)
        if r is None:
            break
        try:
            js = r.json()
        except Exception:                                            # noqa: BLE001
            break
        if not js:
            break
        syms += [x["symbol"] for x in js if str(x.get("symbol", "")).startswith(("sh", "sz"))]
        time.sleep(0.3)
    syms = sorted(set(syms))
    say(f"ETF 候选 {len(syms)} 只")
    out = RAW / "etf_daily.parquet"
    done = set()
    if out.exists():
        done = set(pd.read_parquet(out, columns=["symbol"])["symbol"].unique())
        say(f"  已有 {len(done)} 只，续抓")
    todo = [x for x in syms if x not in done]
    rows, ok, fail = [], 0, []

    def one(sym):
        try:
            return _fetch_sym(sym)
        except Exception:                                            # noqa: BLE001
            return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, x): x for x in todo}
        for i, f in enumerate(as_completed(futs), 1):
            sym = futs[f]
            d = f.result()
            if d is None or len(d) < 50:
                fail.append(sym)
            else:
                d["symbol"] = sym
                rows.append(d[["date", "symbol", "open", "high", "low", "close", "volume"]])
                ok += 1
            if i % 100 == 0:
                say(f"  {i}/{len(todo)} ok={ok} fail={len(fail)}")
                if rows:
                    pd.concat(rows).to_parquet(out)
                    rows = []
    if rows:
        pd.concat(rows).to_parquet(out)
    D = pd.read_parquet(out)
    say(f"ETF：{D['symbol'].nunique()} 只 / {len(D):,} 行 / "
        f"{D['date'].min().date()}~{D['date'].max().date()}")


def _tx(sym: str, fq="qfq", n=8000):
    """腾讯日线（港股/美股），sym 形如 hk00700 / usSPY。"""
    u = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,,,{n},{fq}"
    r = _get(u, headers={"User-Agent": H["User-Agent"], "Referer": "https://stockapp.finance.qq.com/"})
    if r is None:
        return None
    try:
        j = r.json()
    except Exception:                                                # noqa: BLE001
        return None
    d = (j.get("data") or {}).get(sym) or {}
    arr = d.get(f"{fq}day") or d.get("day") or []
    if len(arr) < 50:
        return None
    df = pd.DataFrame([x[:6] for x in arr], columns=["date", "open", "close", "high", "low", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    for c in ("open", "close", "high", "low", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["symbol"] = sym
    return df


def extra():
    """可转债（新浪）+ 港股/美股主要指数与 ETF（腾讯）。"""
    rows = []
    # --- 可转债
    syms = []
    for page in (1, 2, 3, 4, 5, 6):
        u = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
             f"Market_Center.getHQNodeData?page={page}&num=100&sort=symbol&asc=1&node=hskzz_z")
        r = _get(u)
        if r is None:
            break
        try:
            js = r.json()
        except Exception:                                            # noqa: BLE001
            break
        if not js:
            break
        syms += [x["symbol"] for x in js if str(x.get("symbol", "")).startswith(("sh", "sz"))]
        time.sleep(0.3)
    syms = sorted(set(syms))
    say(f"  可转债候选 {len(syms)} 只")
    for i, sym in enumerate(syms, 1):
        d = _fetch_sym(sym)
        if d is not None and len(d) >= 100:
            d["symbol"] = sym
            rows.append(d[["date", "symbol", "open", "high", "low", "close", "volume"]])
        if i % 100 == 0:
            say(f"    转债 {i}/{len(syms)} 成功 {len(rows)}")
            time.sleep(0.5)
    # --- 港股 / 美股
    gsym = ["hkHSI", "hkHSCEI", "hk00700", "hk09988", "hk03690", "hk01810", "hk02318", "hk00941",
            "hk00388", "hk01299", "hk09618", "hk02020", "hk00883", "hk00005", "hk01398"]
    usym = ["usSPY", "usQQQ", "usIWM", "usDIA", "usTLT", "usIEF", "usGLD", "usSLV", "usUSO",
            "usDBC", "usEEM", "usFXI", "usHYG", "usXLF", "usXLK", "usXLE", "usXLV", "usVNQ",
            "usAAPL", "usMSFT", "usNVDA", "usTSLA", "usAMZN", "usGOOGL", "usMETA", "usJPM"]
    for sym in gsym + usym:
        d = _tx(sym)
        if d is not None:
            rows.append(d[["date", "symbol", "open", "high", "low", "close", "volume"]])
        else:
            say(f"    [skip] {sym}")
        time.sleep(0.2)
    if rows:
        D = pd.concat(rows).sort_values(["symbol", "date"])
        D.to_parquet(RAW / "extra_daily.parquet")
        say(f"转债+港美：{D['symbol'].nunique()} 个 / {len(D):,} 行 / "
            f"{D['date'].min().date()}~{D['date'].max().date()}")


# ------------------------------------------------------------------ 东财另类
EM = "https://datacenter-web.eastmoney.com/api/data/v1/get"


def em(report: str, cols="ALL", flt="", page_size=500, max_pages=400, extra=None):
    out, page = [], 1
    while page <= max_pages:
        u = (f"{EM}?reportName={report}&columns={cols}&pageSize={page_size}"
             f"&pageNumber={page}&filter={requests.utils.quote(flt)}&sortColumns=&sortTypes=")
        if extra:
            u += "&" + extra
        r = _get(u, headers={"User-Agent": H["User-Agent"], "Referer": "https://data.eastmoney.com/"})
        if r is None:
            break
        try:
            j = r.json()
        except Exception:                                            # noqa: BLE001
            break
        res = j.get("result") or {}
        data = res.get("data") or []
        if not data:
            break
        out += data
        if page >= (res.get("pages") or 1):
            break
        page += 1
        time.sleep(0.25)
    return pd.DataFrame(out)


def alt():
    jobs = {
        "em_margin": ("RPT_MARGIN_DAILY", "MARGIN_TRADE_TYPE=\"融资\""),
        "em_north": ("RPT_MUTUAL_STOCK_NORTHSTA", ""),
        "em_lhb": ("RPT_DAILYBILLBOARD_DETAILSNEW", ""),
    }
    for name, (rep, flt) in jobs.items():
        try:
            d = em(rep, flt=flt, max_pages=6)
            if len(d):
                d.to_parquet(RAW / f"{name}.parquet")
                say(f"  {name}: {len(d):,} 行")
            else:
                say(f"  {name}: 空")
        except Exception as e:                                       # noqa: BLE001
            say(f"  {name} 失败 {type(e).__name__}: {e}")


# ------------------------------------------------------------------ QA
def qa():
    out = {}
    p = CS / "close_hfq_long.parquet"
    if p.exists():
        C = pd.read_parquet(p)
        n = C.notna().sum()
        out["a_share_long"] = dict(shape=list(C.shape), d0=str(C.index.min().date()),
                                   d1=str(C.index.max().date()),
                                   stocks=int(C.shape[1]), median_days=int(n.median()))
    p = RAW / "fut_sina_daily.parquet"
    if p.exists():
        D = pd.read_parquet(p)
        out["fut_main"] = dict(prods=int(D["prod"].nunique()), rows=int(len(D)),
                               d0=str(D["date"].min().date()), d1=str(D["date"].max().date()))
    p = RAW / "index_etf_daily.parquet"
    if p.exists():
        D = pd.read_parquet(p)
        out["index_etf"] = dict(syms=int(D["symbol"].nunique()), rows=int(len(D)),
                                d0=str(D["date"].min().date()), d1=str(D["date"].max().date()))
    (RAW / "long_qa.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    say(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "qa"
    if what == "a":
        a_share()
    elif what == "fut":
        fut_main()
    elif what == "idx":
        idx_etf()
    elif what == "etf":
        etf_all()
    elif what == "extra":
        extra()
    elif what == "em":
        alt()
    else:
        qa()
