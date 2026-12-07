"""抓一份最小可跑的样例数据（免费源，无需 API key）。

写入
    db/tables/main_vendor.parquet   主力连续日线（date/prod/open/high/low/close/volume）
    db/tables/products.parquet      合约规格（仓库已带，若缺失则从 akshare 补）
这样 `python -m sim.multi ...` / `sim/run.bat` / `examples/` 就能直接跑。

注意
    * 只抓「主力连续」，不抓逐合约、不抓期权（期权数据体积大且各源质量不一）；
      `sim/data.load_bars_adj` 在没有 `futures_daily.parquet` 时会自动退回主力连续。
    * 免费源会回填历史，抓到的数值可能与你上次抓的不同；研究结论请固定一份数据快照。

用法
    python scripts/fetch_sample.py                  # 默认 10 个品种
    python scripts/fetch_sample.py --prods AG,RB,CU --start 2018-01-01
    python scripts/fetch_sample.py --list           # 看看能抓哪些
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

DB = ROOT / "db" / "tables"
DEFAULT = ["AG", "CU", "AL", "ZN", "AU", "RB", "I", "M", "P", "SR"]


def fetch_one(prod: str, start: str) -> pd.DataFrame | None:
    """新浪主力连续日线（经 akshare）。返回标准列，失败返回 None。"""
    import akshare as ak

    for sym in (f"{prod}0", f"{prod}2612", f"{prod}M"):
        try:
            d = ak.futures_zh_daily_sina(symbol=sym)
        except Exception:                                  # noqa: BLE001
            continue
        if d is None or not len(d):
            continue
        d = d.rename(columns={"date": "date", "open": "open", "high": "high", "low": "low",
                              "close": "close", "volume": "volume"})
        d["date"] = pd.to_datetime(d["date"])
        d = d[d["date"] >= pd.Timestamp(start)]
        if not len(d):
            continue
        d["prod"] = prod
        d["settle"] = d.get("settle", d["close"])
        print(f"  {prod:3s} {len(d):6d} 行  {d['date'].min().date()} ~ {d['date'].max().date()}")
        return d[["date", "prod", "open", "high", "low", "close", "volume", "settle"]]
    print(f"  {prod:3s} 抓取失败（网络/限流/没有这个品种）")
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prods", default=",".join(DEFAULT))
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--list", action="store_true", help="列出 akshare 支持的品种（打印前 40 个）")
    a = ap.parse_args()
    if a.list:
        import akshare as ak
        print(ak.futures_symbol_mark().head(40).to_string())
        return

    DB.mkdir(parents=True, exist_ok=True)
    prods = [p.strip().upper() for p in a.prods.split(",") if p.strip()]
    print(f"抓取 {len(prods)} 个品种的主力连续日线（akshare / 新浪）…")
    frames = [d for d in (fetch_one(p, a.start) for p in prods) if d is not None]
    if not frames:
        raise SystemExit("一个品种都没抓到：检查网络，或换几个品种试试（--prods AG,RB,CU）")
    out = pd.concat(frames, ignore_index=True).dropna(subset=["open", "high", "low", "close"])
    out = out.sort_values(["prod", "date"])
    p = DB / "main_vendor.parquet"
    out.to_parquet(p, index=False)
    print(f"\n-> {p}  {len(out):,} 行 / {out['prod'].nunique()} 品种 / "
          f"{out['date'].min().date()} ~ {out['date'].max().date()}")

    prod_p = DB / "products.parquet"
    if not prod_p.exists():
        print("[warn] db/tables/products.parquet 缺失（合约乘数/最小变动），sim 会退回默认值")
    print("\n下一步：\n"
          "  python -m sim.multi --symbols AG0,CU0,RB0 --period 1d --strategy donchian --bars 800\n"
          "  python -m sim.multi_server --port 8766   # 然后开 127.0.0.1:8766")


if __name__ == "__main__":
    main()
