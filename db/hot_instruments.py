"""输出热门主力合约的 **CTP 合约代码**（逗号分隔），供行情采集/报单直接喂。

CTP 合约代码大小写/月份格式各交易所不同，踩过的坑：

| 交易所 | 代码示例 | 规则 |
|---|---|---|
| 上期所 SHFE | rb2701 | 小写 + YYMM |
| 能源 INE | sc2701 | 小写 + YYMM |
| 大商所 DCE | m2701 | 小写 + YYMM |
| 广期所 GFEX | lc2701 | 小写 + YYMM |
| 郑商所 CZCE | MA701 / SA701 | **大写 + Y + MM 三位**（2027-01 → 701） |
| 中金所 CFFEX | IF2612 | 大写 + YYMM |

用法
----
    :: 近 30 日成交量前 45 个主力合约
    .venv\\Scripts\\python.exe -m db.hot_instruments
    .venv\\Scripts\\python.exe -m db.hot_instruments --n 60 --format sina

    :: 批处理里取用
    for /f %%i in ('... python.exe -m db.hot_instruments') do set INST=%%i
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "db" / "tables"


def _yyyymm(contract: str) -> str:
    m = re.search(r"(\d{6})$", contract)
    if not m:
        raise ValueError(f"合约代码无法解析: {contract}")
    return m.group(1)


def ctp_code(prod: str, yyyymm: str, exchange: str) -> str:
    yyyymm = yyyymm[-6:]
    ex = (exchange or "").lower()
    if ex == "czce":
        # 2027-01 → 701（年份只留最后一位）
        return f"{prod.upper()}{yyyymm[3]}{yyyymm[4:]}"
    if ex == "cffex":
        return f"{prod.upper()}{yyyymm[2:]}"
    return f"{prod.lower()}{yyyymm[2:]}"


def sina_code(prod: str, yyyymm: str) -> str:
    return f"{prod.upper()}{yyyymm[2:]}"


def hot(n: int = 45) -> pd.DataFrame:
    main = pd.read_parquet(TABLES / "main_sina.parquet", columns=["date", "volume", "prod"])
    main["date"] = pd.to_datetime(main["date"])
    r = main[main["date"] >= main["date"].max() - pd.Timedelta(days=30)]
    vol = r.groupby(main["prod"].str.upper())["volume"].sum().sort_values(ascending=False)

    fd = pd.read_parquet(TABLES / "futures_daily.parquet",
                         columns=["date", "prod", "contract", "volume"])
    fd["date"] = pd.to_datetime(fd["date"])
    fd = fd[fd["date"] >= fd["date"].max() - pd.Timedelta(days=20)].copy()
    fd["prod"] = fd["prod"].str.upper()
    latest = (fd.sort_values(["prod", "date", "volume"])
                .groupby("prod").tail(1).set_index("prod")["contract"])

    spec = pd.read_parquet(TABLES / "products.parquet", columns=["prod", "exchange", "name"])
    spec["prod"] = spec["prod"].str.upper()
    spec = spec.set_index("prod")

    rows = []
    for prod, v in vol.items():
        if prod not in latest.index or prod not in spec.index:
            continue
        if spec.loc[prod, "exchange"] == "cffex":
            continue
        c = latest[prod]
        y = _yyyymm(c)
        rows.append({"prod": prod, "name": spec.loc[prod, "name"],
                     "exchange": spec.loc[prod, "exchange"],
                     "ctp": ctp_code(prod, y, spec.loc[prod, "exchange"]),
                     "sina": sina_code(prod, y), "vol30": int(v)})
        if len(rows) >= n:
            break
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=45)
    ap.add_argument("--format", choices=["ctp", "sina", "table"], default="ctp")
    args = ap.parse_args()
    d = hot(args.n)
    if args.format == "table":
        pd.set_option("display.width", 200)
        print(d.to_string(index=False))
    else:
        print(",".join(d[args.format].tolist()))


if __name__ == "__main__":
    main()
