"""cs1000 数据层：抓中证1000 相关数据（全部免费源，无需 token）。

用法（用系统 Python，装了 requests/xlrd）：
    python -m cs1000.data all          # 全量：快照+指数+官方成分权重+全A日线
    python -m cs1000.data snapshot     # 全A 快照（代码/名称/流通市值）
    python -m cs1000.data index        # 000852 + H00852 官方日线
    python -m cs1000.data cons         # 官方成分 + 最新权重
    python -m cs1000.data prices       # 全A 后复权日线（腾讯，多线程，断点续传）

产出（cs1000/out/）：
    astock_list.parquet   全A 快照：code,name,total_mv,float_mv,price
    index_daily.parquet   官方指数：date,close,close_tr,amount,cons
    cons_latest.parquet   官方最新成分
    weight_latest.parquet 官方最新权重（%）
    px/<code>.parquet     单只日线：date,open,high,low,close(后复权),*_raw,volume,outstanding_share
    close_hfq.parquet     宽表（日期×代码）后复权收盘
    mcap.parquet          宽表 流通市值（VWAP×流通股本，历史真实口径）
    volume.parquet        宽表 成交量（手）
    px_meta.json          抓取统计
"""
from __future__ import annotations

import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
RAW = OUT / "raw"
PX = OUT / "px"
for _p in (OUT, RAW, PX):
    _p.mkdir(parents=True, exist_ok=True)

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
START = "2020-01-01"            # 数据起点（含 512 根上下文预热）
END = "2026-11-18"


def say(*a):
    print(*a, flush=True)


def get(url, timeout=25, tries=5, sleep=1.0, **kw):
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, headers=H, timeout=timeout, **kw)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
        except Exception as e:                                   # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
        time.sleep(sleep * (k + 1))
    say(f"  [fail] {url[:90]} -> {last}")
    return None


# ---------------------------------------------------------------- 全A 快照
def snapshot_all_a() -> pd.DataFrame:
    """全A 快照（代码/名称/总市值/流通市值）。

    主源：新浪 hs_a 节点（实测稳，5579 只，mktcap/nmc 单位万元）；
    备源：东财 clist（本机 http 时通时断）。
    """
    rows = []
    for page in range(1, 70):
        u = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php"
             f"/Market_Center.getHQNodeData?page={page}&num=100&sort=symbol&asc=1"
             "&node=hs_a&symbol=&_s_r_a=page")
        r = get(u, tries=4)
        if r is None:
            break
        try:
            batch = r.json() or []
        except Exception:                                        # noqa: BLE001
            break
        if not batch:
            break
        rows += [(d.get("code"), d.get("name"), d.get("mktcap"), d.get("nmc"),
                  d.get("trade")) for d in batch]
        if len(batch) < 100:
            break
    df = pd.DataFrame(rows, columns=["code", "name", "total_mv", "float_mv", "price"])
    df["total_mv"] = pd.to_numeric(df["total_mv"], errors="coerce") * 1e4   # 万元 -> 元
    df["float_mv"] = pd.to_numeric(df["float_mv"], errors="coerce") * 1e4
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.drop_duplicates("code")
    # 只要沪深个股（60/00/30/68），剔除北交所与 B 股
    df = df[df["code"].astype(str).str[:1].isin(["6", "0", "3"])].copy()
    for c in ["total_mv", "float_mv", "price"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["float_mv"]).reset_index(drop=True)
    df.to_parquet(OUT / "astock_list.parquet")
    say(f"全A 快照: {len(df)} 只 -> astock_list.parquet")
    return df


# ---------------------------------------------------------------- 官方指数
def index_daily() -> pd.DataFrame:
    def perf(code):
        u = ("https://www.csindex.com.cn/csindex-home/perf/index-perf"
             f"?indexCode={code}&startDate=20200101&endDate=20261118")
        r = get(u, timeout=30)
        if r is None:
            return None
        d = pd.DataFrame(r.json()["data"])
        d["date"] = pd.to_datetime(d["tradeDate"], format="%Y%m%d")
        for c in ["close", "tradingValue", "consNumber", "changePct"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        return d[["date", "close", "tradingValue", "consNumber", "changePct"]].set_index("date")

    p, tr = perf("000852"), perf("H00852")
    if p is None or tr is None:
        raise RuntimeError("指数抓取失败")
    df = pd.DataFrame({"close": p["close"], "amount": p["tradingValue"],
                       "cons": p["consNumber"], "close_tr": tr["close"]})
    df = df.dropna(subset=["close"])
    df["div"] = df["close_tr"].pct_change() - df["close"].pct_change()
    df.index.name = "date"
    df.to_parquet(OUT / "index_daily.parquet")
    say(f"官方指数: {len(df)} 行 {df.index.min().date()} → {df.index.max().date()} "
        f"(年化股息 {df['div'].mean() * 244 * 100:.2f}%)")
    return df


# ---------------------------------------------------------------- 官方成分/权重
def csindex_cons() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = ("https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file"
            "/autofile")
    cons = weight = None
    for _ in range(3):
        r = get(f"{base}/cons/000852cons.xls", timeout=45, tries=4)
        if r is not None and len(r.content) > 5000:
            cons = pd.read_excel(io.BytesIO(r.content))
            break
    for _ in range(3):
        r = get(f"{base}/closeweight/000852closeweight.xls", timeout=45, tries=4)
        if r is not None and len(r.content) > 5000:
            weight = pd.read_excel(io.BytesIO(r.content))
            break
    if cons is None or weight is None:
        raise RuntimeError("官方成分/权重抓取失败（多试几次）")
    cons.columns = ["date", "idx", "name", "name_en", "code", "cname", "cname_en",
                    "ex", "ex_en"]
    weight.columns = ["date", "idx", "name", "name_en", "code", "cname", "cname_en",
                      "ex", "ex_en", "w"]
    for d in (cons, weight):
        d["code"] = d["code"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    cons.to_parquet(OUT / "cons_latest.parquet")
    weight.to_parquet(OUT / "weight_latest.parquet")
    say(f"官方成分 {len(cons)} 只（{cons['date'].iloc[0]}）；"
        f"官方权重 {len(weight)} 行（{weight['date'].iloc[0]}，和 {weight['w'].sum():.2f}%）")
    return cons, weight


# ---------------------------------------------------------------- 个股日线（新浪，akshare）
def _sym(code: str) -> str:
    return ("sh" if code[0] == "6" else "sz") + code


def fetch_code(code: str, start: str = START, end: str = END) -> pd.DataFrame | None:
    """新浪全历史日线（自写 sina.py）：OHLC(后复权 + 原价) + 成交量 + 历史流通股本。

    - close  = 后复权（含分红再投），用于收益
    - close_raw * outstanding_share = 历史**流通市值**（真实历史口径，不是今天的近似）
    """
    from cs1000 import sina
    for k in range(3):
        try:
            d = sina.fetch_one(code, start, end)
            if d is not None and len(d) >= 30:
                return d
        except Exception:                                        # noqa: BLE001
            pass
        time.sleep(1.0 + k)
    return None


def prices(workers: int = 6, start: str = START, end: str = END) -> pd.DataFrame:
    sl = pd.read_parquet(OUT / "astock_list.parquet")
    codes = sl["code"].astype(str).tolist()
    todo = [c for c in codes if not (PX / f"{c}.parquet").exists()]
    say(f"日线抓取：共 {len(codes)} 只，待抓 {len(todo)} 只（缓存 {len(codes)-len(todo)}）")
    t0, ok, fail = time.time(), 0, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_code, c, start, end): c for c in todo}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            try:
                d = f.result()
            except Exception:                                    # noqa: BLE001
                d = None
            if d is None or len(d) < 30:
                fail.append(c)
            else:
                d.to_parquet(PX / f"{c}.parquet", index=False)
                ok += 1
            if i % 200 == 0:
                el = time.time() - t0
                say(f"  {i}/{len(todo)} ok={ok} fail={len(fail)} {el:.0f}s "
                    f"(预计剩余 {el / i * (len(todo) - i) / 60:.1f} 分钟)")
    say(f"日线完成：成功 {ok}，失败 {len(fail)}，耗时 {(time.time()-t0)/60:.1f} 分钟")
    if fail:
        (OUT / "px_fail.txt").write_text("\n".join(fail), encoding="utf-8")
    build_wide()
    return pd.DataFrame({"ok": [ok], "fail": [len(fail)]})


def build_wide() -> pd.DataFrame:
    """单只 parquet -> 三张宽表：收盘(后复权)、流通市值、成交额。"""
    files = sorted(PX.glob("*.parquet"))
    close, mcap, amt = {}, {}, {}
    dates = None
    for f in files:
        d = pd.read_parquet(f).set_index("date")
        dates = d.index if dates is None else dates.union(d.index)
        close[f.stem] = d["close"]
        if "outstanding_share" in d and "close_raw" in d:
            mcap[f.stem] = d["close_raw"] * d["outstanding_share"]
        if "volume" in d:
            amt[f.stem] = d["volume"]
    dates = dates.sort_values()
    def wide(dd):
        w = pd.DataFrame({k: v.reindex(dates) for k, v in dd.items()}, index=dates)
        w.index.name = "date"
        return w
    c = wide(close)
    c.to_parquet(OUT / "close_hfq.parquet")
    wide(mcap).to_parquet(OUT / "mcap.parquet")
    wide(amt).to_parquet(OUT / "volume.parquet")
    meta = {"codes": len(files), "rows": int(len(c)),
            "first": str(c.index.min().date()), "last": str(c.index.max().date()),
            "coverage": float(c.notna().mean().mean())}
    (OUT / "px_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    say(f"宽表 close_hfq: {c.shape[0]} 行 × {c.shape[1]} 列，覆盖率 {meta['coverage']*100:.1f}%")
    return c


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    steps = sys.argv[1:] or ["all"]
    if "all" in steps or "snapshot" in steps:
        snapshot_all_a()
    if "all" in steps or "index" in steps:
        index_daily()
    if "all" in steps or "cons" in steps:
        csindex_cons()
    if "all" in steps or "prices" in steps:
        prices()
    elif "wide" in steps:
        build_wide()
    say("done")
