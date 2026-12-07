"""新浪分钟线抓取（1/5/15/30/60 分钟），补齐数据库缺的日内数据。

背景
----
`db/tables/bars1m_all.parquet` 只有 CTP 实盘采集到的 2~3 天、40 个合约、且多为
下午时段，**不能用于研究**。本脚本从新浪免费接口按合约抓分钟线：

    https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_=/
        InnerFuturesNewService.getFewMinLine?symbol=RB2701&type=1

接口硬限制：**每次最多 1023 根**。折算成覆盖天数（含夜盘）：

| period | 1023 根 ≈ | 说明 |
|---|---|---|
| 1m  | 3~4 个交易日 | 每天 1 次快照才不会丢，需日更累积 |
| 5m  | 15~16 个交易日 | |
| 15m | 46 个交易日 | |
| 30m | 65~87 个交易日 | 品种是否有夜盘而异 |
| 60m | 170+ 个交易日 | |

合约代码格式：`品种大写 + YYMM`（`RB2701` / `MA2701` / `AG2702`）。
郑商所也是 4 位 yy + mm（`SA2701`）；`SA701`、`RB202701` 都返回空。
主连用 `品种+0`（`RB0`），但主连有换月跳空，研究请用具体合约。

用法
----
    :: 热门 30 品种（按近 20 日成交量），抓 1m/5m/15m
    .venv\\Scripts\\python.exe -m db.sina_minute --hot 30 --periods 1,5,15

    :: 指定合约
    .venv\\Scripts\\python.exe -m db.sina_minute --symbols RB2701,MA2701,SA2701 --periods 1,5

    :: 只看已有覆盖
    .venv\\Scripts\\python.exe -m db.sina_minute --stat

输出
----
    db/tables/web_minute_{p}m.parquet   # 合并、按 (symbol, datetime) 去重
    db/tables/web_minute_coverage.parquet

每天跑一次（建议收盘后 15:30 + 夜盘后 23:30 各一次）即可把 1m 数据逐日累积，
因为 1023 根只装得下 3~4 天，漏跑一天就永久丢一天。
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "db" / "tables"
URL = ("https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_=/"
       "InnerFuturesNewService.getFewMinLine?symbol={sym}&type={per}")
CAP = 1023  # 接口硬上限
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def fetch_one(sym: str, per: int, retries: int = 3) -> pd.DataFrame | None:
    """抓单个合约单周期；失败返回 None。"""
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
            d = pd.DataFrame(rows)
            d = d.rename(columns={"d": "datetime", "o": "open", "h": "high",
                                  "l": "low", "c": "close", "v": "volume", "p": "oi"})
            d["datetime"] = pd.to_datetime(d["datetime"])
            for c in ("open", "high", "low", "close", "volume", "oi"):
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d["symbol"] = sym
            d["period"] = per
            return d[["datetime", "symbol", "period", "open", "high", "low", "close", "volume", "oi"]]
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (k + 1))
    print(f"  [warn] {sym} {per}m 失败: {type(last).__name__} {str(last)[:80]}", flush=True)
    return None


def hot_symbols(n: int, include_fin: bool = False) -> list[str]:
    """按近 30 日成交量挑热门品种，映射到当前主力合约代码（默认排除股指/国债）。"""
    main = pd.read_parquet(TABLES / "main_sina.parquet", columns=["date", "volume", "prod"])
    main["date"] = pd.to_datetime(main["date"])
    r = main[main.date >= main.date.max() - pd.Timedelta(days=30)]
    vol = r.groupby("prod")["volume"].sum().sort_values(ascending=False)

    prod_meta = pd.read_parquet(TABLES / "products.parquet",
                                columns=["prod", "exchange"])
    prod_meta["prod"] = prod_meta["prod"].str.upper()
    fin = set(prod_meta.loc[prod_meta.exchange == "cffex", "prod"])

    # 主力合约：每个品种最后一个交易日里成交量最大的那个合约
    # 注意 prod 大小写不统一（郑商所大写 MA，上期所/大商所小写 rb/ag）
    fd = pd.read_parquet(TABLES / "futures_daily.parquet",
                         columns=["date", "prod", "contract", "volume"])
    fd["date"] = pd.to_datetime(fd["date"])
    fd = fd[fd.date >= fd.date.max() - pd.Timedelta(days=20)].copy()
    fd["prod"] = fd["prod"].str.upper()
    fd = fd.sort_values(["prod", "date", "volume"])
    latest = fd.groupby("prod").tail(1).set_index("prod")["contract"]

    out = []
    for prod, _ in vol.items():
        prod = str(prod).upper()
        if not include_fin and prod in fin:
            continue
        c = latest.get(prod)
        if not isinstance(c, str) or not re.search(r"\d{6}$", c):
            continue
        yyyymm = re.sub(r"\D", "", c)[-6:]
        out.append(prod + yyyymm[2:])  # RB202701 → RB2701
        if len(out) >= n:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hot", type=int, default=0, help="自动挑近 30 日成交量前 N 个品种")
    ap.add_argument("--fin", action="store_true", help="热门里带上股指/国债")
    ap.add_argument("--symbols", default="", help="逗号分隔，如 RB2701,MA2701")
    ap.add_argument("--periods", default="1,5,15")
    ap.add_argument("--stat", action="store_true")
    args = ap.parse_args()

    if args.stat:
        f = TABLES / "web_minute_coverage.parquet"
        if not f.exists():
            print("还没有数据，先跑一次抓取")
            return
        cov = pd.read_parquet(f)
        pd.set_option("display.width", 200)
        print(cov.groupby("period").agg(
            symbols=("symbol", "nunique"), bars=("bars", "sum"),
            days_med=("days", "median"), d0=("d0", "min"), d1=("d1", "max")
        ).to_string())
        print()
        print(cov.sort_values(["period", "bars"], ascending=[True, False]).to_string(index=False))
        return

    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if not syms:
        if not args.hot:
            ap.error("要么 --hot N，要么 --symbols")
        syms = hot_symbols(args.hot, include_fin=args.fin)
        print(f"热门品种 {len(syms)}: {' '.join(syms)}", flush=True)

    periods = [int(p) for p in args.periods.split(",") if p.strip()]
    cov_rows = []
    for per in periods:
        frames = []
        for i, sym in enumerate(syms, 1):
            d = fetch_one(sym, per)
            if d is not None and len(d):
                frames.append(d)
                cov_rows.append({
                    "period": per, "symbol": sym, "bars": len(d),
                    "days": d.datetime.dt.date.nunique(),
                    "d0": d.datetime.min(), "d1": d.datetime.max(),
                    "volume": float(d.volume.sum()),
                })
            if i % 10 == 0:
                print(f"  {per}m {i}/{len(syms)}", flush=True)
            time.sleep(0.15)
        if not frames:
            print(f"{per}m 全部失败", flush=True)
            continue
        new = pd.concat(frames, ignore_index=True)
        out = TABLES / f"web_minute_{per}m.parquet"
        if out.exists():
            old = pd.read_parquet(out)
            before = len(old)
            new = pd.concat([old, new], ignore_index=True)
            new = new.drop_duplicates(["symbol", "datetime"], keep="last")
            print(f"{per}m 合并: 旧 {before} + 新 {sum(len(f) for f in frames)} → {len(new)}", flush=True)
        new = new.sort_values(["symbol", "datetime"]).reset_index(drop=True)
        new.to_parquet(out, index=False)
        print(f"{per}m 写入 {out.name}: {len(new):,} 行 · {new.symbol.nunique()} 合约", flush=True)

    if cov_rows:
        c = pd.DataFrame(cov_rows)
        f = TABLES / "web_minute_coverage.parquet"
        if f.exists():
            old = pd.read_parquet(f)
            c = pd.concat([old, c], ignore_index=True).drop_duplicates(
                ["period", "symbol"], keep="last")
        c = c.sort_values(["period", "symbol"])
        c.to_parquet(f, index=False)
        print(f"覆盖表 {f.name}: {len(c)} 行 · 更新于 {datetime.now():%Y-%m-%d %H:%M}", flush=True)


if __name__ == "__main__":
    main()
