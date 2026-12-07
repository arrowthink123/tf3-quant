"""全网可得分钟数据的统一采集器（新浪期货接口，1/5/15/30/60 分钟）

背景
----
免费 HTTP 源里，唯有新浪 `InnerFuturesNewService.getFewMinLine` 能稳定给到
**1023 根**分钟 K 线；其它源更短：

| 源 | 1m | 15m | 说明 |
|---|---|---|---|
| 新浪 getFewMinLine | 1023 根 (~4 天) | 1023 根 (~41 天) | 本脚本使用 |
| 东财 push2his klt=1/15 | ~240 根 | ~491 根 | 到期合约查不到 |
| 腾讯 mkline | ~320 根 | ~320 根 | |

通达信协议（pytdx）在本机只能连上服务器、bars 接口返回空；天勤免费版 8964 根
需要账号；米筐/聚宽/掘金/Wind/Choice/iFinD 均需付费账号。**因此长历史分钟只有两条路**：
① 每天跑本脚本把 1023 根滚动窗口接起来；② 上付费源/自录 tick。

覆盖（一次全量抓取）
--------------------
- 84 个品种的**主力连续**（`RB0` / `MA0` / `IF0`）→ 连续、但有换月跳空
- 84 个品种的**当前主力合约**（`RB2701`）→ 无换月跳空、可做日内研究

用法
----
    .venv\\Scripts\\python.exe -m db.minute_collect --periods 1,5,15,30,60
    .venv\\Scripts\\python.exe -m db.minute_collect --periods 15 --scope main
    .venv\\Scripts\\python.exe -m db.minute_collect --stat

输出
----
    db/tables/minute_{p}m.parquet        规范表：datetime/symbol/prod/kind/period/OHLCV/oi/source
    db/tables/minute_coverage.parquet    每个 (period, symbol, kind) 的首末时间、根数、品种
    db/tables/web_minute_{p}m.parquet    兼容旧表（并集，保留历史）

日常：收盘后 15:35 + 夜盘后 23:35 各跑一次（1023 根只装 4 天 1m，漏一天丢一天）。
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "db" / "tables"
URL = ("https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_=/"
       "InnerFuturesNewService.getFewMinLine?symbol={sym}&type={per}")
CAP = 1023
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
      "Referer": "https://finance.sina.com.cn/futures/quotes/RB0.shtml"}

COLS = ["datetime", "symbol", "prod", "kind", "period",
        "open", "high", "low", "close", "volume", "oi", "source"]


def fetch_one(sym: str, per: int, retries: int = 3) -> pd.DataFrame | None:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(URL.format(sym=sym, per=per), headers=UA)
            raw = urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "ignore")
            m = re.search(r"\(\s*(\[.*\])\s*\)", raw, re.S)
            if not m:
                return None
            rows = json.loads(m.group(1))
            if not rows:
                return None
            d = pd.DataFrame(rows).rename(columns={
                "d": "datetime", "o": "open", "h": "high", "l": "low",
                "c": "close", "v": "volume", "p": "oi"})
            d["datetime"] = pd.to_datetime(d["datetime"])
            for c in ("open", "high", "low", "close", "volume", "oi"):
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d = d.dropna(subset=["open", "high", "low", "close"])
            # 新浪会追加一个「下一交易日 00:00」的合成 bar（周一 00:00 无夜盘）→ 丢掉
            _t = d.datetime.dt.strftime("%H:%M")
            _wd = d.datetime.dt.weekday
            d = d[~(((_wd == 0) & (_t == "00:00"))          # 周一 00:00 合成 bar
                    | ((_wd == 5) & (_t > "02:30"))          # 周六 02:30 之后
                    | (_wd == 6))]                          # 周日
            if d.empty:
                return None
            return d[["datetime", "open", "high", "low", "close", "volume", "oi"]]
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.0 * (k + 1))
    print(f"  [warn] {sym} {per}m 失败: {type(last).__name__} {str(last)[:70]}", flush=True)
    return None


def prod_of(sym: str) -> str:
    return "".join(ch for ch in sym if ch.isalpha()).upper()


def main_symbols() -> pd.DataFrame:
    """新浪主力连续代码 = 品种 + '0'（接口大小写不敏感，实测 rb0/RB0/MA0/IF0 均可）。"""
    p = pd.read_parquet(TABLES / "products.parquet", columns=["prod", "n_fut_days"])
    p = p[p.n_fut_days > 0].copy()
    p["symbol"] = p["prod"].str.upper() + "0"
    p["kind"] = "main"
    return p[["symbol", "prod", "kind"]].drop_duplicates("symbol")


def contract_symbols() -> pd.DataFrame:
    """每个品种最新交易日成交量最大的合约（即当前主力合约）。

    注意：db 里 `contract` 是 `RB202701` 这种 6 位年月，新浪分钟接口要 4 位 `RB2701`。
    """
    fd = pd.read_parquet(TABLES / "futures_daily.parquet",
                         columns=["date", "prod", "contract", "volume"])
    fd["date"] = pd.to_datetime(fd["date"])
    fd = fd[fd.date >= fd.date.max() - pd.Timedelta(days=10)]
    latest = (fd.sort_values(["prod", "date", "volume"])
                .groupby("prod").tail(1).copy())
    yymm = latest["contract"].str.extract(r"(\d{6})$")[0].str[-4:]
    latest["symbol"] = latest["prod"].str.upper() + yymm
    latest["kind"] = "contract"
    p = pd.read_parquet(TABLES / "products.parquet", columns=["prod"])
    cmap = {x.upper(): x for x in p["prod"]}
    latest["prod"] = latest["prod"].str.upper().map(lambda x: cmap.get(x, x))
    return latest[["symbol", "prod", "kind"]]


def load_existing(per: int) -> pd.DataFrame | None:
    for name in (f"minute_{per}m", f"web_minute_{per}m"):
        f = TABLES / f"{name}.parquet"
        if f.exists():
            d = pd.read_parquet(f)
            if "period" not in d.columns:
                d["period"] = per
            if "kind" not in d.columns:
                d["kind"] = "contract"
            if "prod" not in d.columns:
                d["prod"] = d["symbol"].map(prod_of)
            if "source" not in d.columns:
                d["source"] = "sina"
            return d[[c for c in COLS if c in d.columns]]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", default="1,5,15,30,60")
    ap.add_argument("--scope", default="all", choices=["all", "main", "contract"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stat", action="store_true")
    args = ap.parse_args()

    if args.stat:
        for per in (1, 5, 15, 30, 60):
            f = TABLES / f"minute_{per}m.parquet"
            if not f.exists():
                print(f"{per}m: 无")
                continue
            d = pd.read_parquet(f)
            print(f"{per}m: {len(d):,} 行 | {d.symbol.nunique()} 合约 | "
                  f"{d['prod'].nunique()} 品种 | {d.datetime.min()} ~ {d.datetime.max()}")
        return

    periods = [int(x) for x in args.periods.split(",")]
    frames = []
    if args.scope in ("all", "main"):
        frames.append(main_symbols())
    if args.scope in ("all", "contract"):
        frames.append(contract_symbols())
    syms = (pd.concat(frames, ignore_index=True)
              .drop_duplicates(["symbol", "kind"]))
    print(f"目标：{len(syms)} 个代码 × {periods} 个周期 = {len(syms)*len(periods)} 次请求")

    for per in periods:
        tasks = [(r.symbol, r.prod, r.kind, per) for r in syms.itertuples()]
        got = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(fetch_one, s, p): (s, pr, k) for s, pr, k, p in tasks}
            for i, fu in enumerate(as_completed(futs), 1):
                s, pr, k = futs[fu]
                d = fu.result()
                if d is not None and len(d):
                    d["symbol"], d["prod"], d["kind"] = s, pr, k
                    d["period"], d["source"] = per, "sina"
                    got.append(d[COLS])
                if i % 40 == 0:
                    print(f"  {per}m {i}/{len(tasks)}", flush=True)
        if not got:
            print(f"  {per}m: 一根都没拿到")
            continue
        new = pd.concat(got, ignore_index=True)
        old = load_existing(per)
        allx = new if old is None else pd.concat([old, new], ignore_index=True)
        allx["datetime"] = pd.to_datetime(allx["datetime"])
        allx = (allx.drop_duplicates(["symbol", "datetime", "period"], keep="last")
                    .sort_values(["symbol", "datetime"]))
        allx.to_parquet(TABLES / f"minute_{per}m.parquet", index=False)
        # 兼容旧脚本：web_minute_{p}m 只保留 contract 口径 + 旧数据
        legacy = allx[allx.kind == "contract"].drop(
            columns=["prod", "kind", "source"], errors="ignore")
        legacy.to_parquet(TABLES / f"web_minute_{per}m.parquet", index=False)
        print(f"  -> minute_{per}m.parquet {len(allx):,} 行 / "
              f"{allx.symbol.nunique()} 代码 / {allx['prod'].nunique()} 品种  "
              f"{allx.datetime.min()} ~ {allx.datetime.max()}", flush=True)

    # 覆盖表
    rows = []
    for per in (1, 5, 15, 30, 60):
        f = TABLES / f"minute_{per}m.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        for (sym, prod, kind), g in d.groupby(["symbol", "prod", "kind"]):
            rows.append({"period": per, "symbol": sym, "prod": prod, "kind": kind,
                         "bars": len(g), "d0": g.datetime.min(), "d1": g.datetime.max(),
                         "days": g.datetime.dt.normalize().nunique()})
    if rows:
        pd.DataFrame(rows).sort_values(["period", "kind", "prod"]).to_parquet(
            TABLES / "minute_coverage.parquet", index=False)
        print("覆盖表 -> minute_coverage.parquet")


if __name__ == "__main__":
    main()
