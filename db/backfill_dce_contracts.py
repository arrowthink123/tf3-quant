"""补大商所逐合约日线（2019-01 起，新浪历史合约接口）

背景：DCE 官网瑞数反爬，现有逐合约只有 2025-11 之后（新浪 240 天窗口）+ 13 个品种
2018+（本地 contracts2）。实测新浪 `futures_zh_daily_sina` 对**已到期合约**保留约 5 年
（2019-01 起可取），因此可以按「品种 + YYMM」逐个合约补齐。

用法：
    python db/backfill_dce_contracts.py                 # 全部 DCE 品种，2019-01 ~ 2027-12
    python db/backfill_dce_contracts.py --prods A,I,M   # 指定品种
    python db/backfill_dce_contracts.py --workers 4

输出：追加到 db/raw/futures_extra_sina.parquet（build.py 会自动合并）
补完记得重建：.venv\\Scripts\\python.exe db/build.py && derive.py && qa.py
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "db" / "raw"
TABLES = ROOT / "db" / "tables"


def fetch(sym: str) -> pd.DataFrame | None:
    import akshare as ak
    for k in range(3):
        try:
            d = ak.futures_zh_daily_sina(symbol=sym)
            if d is not None and len(d) > 10:
                return d
            return None
        except Exception:  # noqa: BLE001
            time.sleep(0.8 * (k + 1))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prods", default="")
    ap.add_argument("--y0", type=int, default=2019)
    ap.add_argument("--y1", type=int, default=2027)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    p = pd.read_parquet(TABLES / "products.parquet", columns=["prod", "exchange", "mult"])
    prods = p[p.exchange == "dce"]["prod"].str.upper().tolist()
    if args.prods:
        want = {x.strip().upper() for x in args.prods.split(",")}
        prods = [x for x in prods if x in want]
    mult = p.set_index(p["prod"].str.upper())["mult"].to_dict()

    syms = [(pr, f"{pr}{y % 100:02d}{m:02d}", y * 100 + m)
            for pr in prods for y in range(args.y0, args.y1 + 1) for m in range(1, 13)]
    print(f"{len(prods)} 个 DCE 品种，{len(syms)} 个候选合约，{args.workers} 线程")

    out = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, s): (pr, s, ym) for pr, s, ym in syms}
        for i, fu in enumerate(as_completed(futs), 1):
            pr, s, ym = futs[fu]
            d = fu.result()
            if d is None:
                continue
            d = d.rename(columns={"hold": "oi"})
            d["date"] = pd.to_datetime(d["date"])
            for c in ("open", "high", "low", "close", "settle", "volume", "oi"):
                if c not in d.columns:
                    d[c] = float("nan")
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d["settle"] = d["settle"].fillna(d["close"])
            d["prod"] = pr
            d["yyyymm"] = ym
            d["contract"] = f"{pr}{ym}"
            d["mult"] = mult.get(pr, float("nan"))
            d["source"] = "sina_contract"
            out.append(d[["date", "prod", "yyyymm", "contract", "open", "high", "low",
                          "close", "settle", "volume", "oi", "mult", "source"]])
            if i % 100 == 0:
                print(f"  {i}/{len(syms)} 已成功 {len(out)}", flush=True)

    if not out:
        raise SystemExit("一个都没拿到")
    new = pd.concat(out, ignore_index=True)
    print(f"拿到 {len(new):,} 行 / {new.contract.nunique()} 合约 / "
          f"{new.date.min()} ~ {new.date.max()}")

    f = RAW / "futures_extra_sina.parquet"
    old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    old["date"] = pd.to_datetime(old["date"])
    allx = pd.concat([old, new], ignore_index=True)
    allx = (allx.drop_duplicates(["date", "contract"], keep="last")
                .sort_values(["date", "contract"]))
    allx.to_parquet(f, index=False)
    print(f"写入 {f.name}: {len(allx):,} 行 / {allx.contract.nunique()} 合约")


if __name__ == "__main__":
    main()
