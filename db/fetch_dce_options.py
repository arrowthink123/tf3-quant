"""补录大商所期权日频（新浪，当前挂牌合约历史）。"""
from __future__ import annotations

import time
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "db" / "raw" / "dce_options"
TAB = ROOT / "db" / "tables"
RAW.mkdir(parents=True, exist_ok=True)

PRODUCTS = {
    "豆粕期权": "m", "玉米期权": "c", "铁矿石期权": "i", "液化石油气期权": "pg",
    "聚乙烯期权": "l", "聚氯乙烯期权": "v", "聚丙烯期权": "pp", "棕榈油期权": "p",
    "黄大豆1号期权": "a", "黄大豆2号期权": "b", "豆油期权": "y", "乙二醇期权": "eg",
    "苯乙烯期权": "eb", "鸡蛋期权": "jd", "玉米淀粉期权": "cs", "生猪期权": "lh",
    "原木期权": "lg",
}


def fetch(sym: str, retries: int = 2) -> bool:
    p = RAW / f"{sym}.parquet"
    if p.exists() and p.stat().st_size > 0:
        return True
    for _ in range(retries):
        try:
            d = ak.option_commodity_hist_sina(symbol=sym)
            if d is None or d.empty:
                return False
            d["date"] = pd.to_datetime(d["date"])
            d["contract"] = sym
            d["cp"] = "C" if "C" in sym.split(".")[0] else "P"
            d["prod"] = "".join(ch for ch in sym if ch.isalpha()).replace("C", "").replace("P", "")
            d["strike"] = float("".join(ch for ch in sym.split("C")[0].split("P")[0] if ch.isdigit())[4:] or 0)
            d.to_parquet(p, index=False)
            return True
        except Exception as e:  # noqa: BLE001
            time.sleep(0.5)
    return False


def main() -> None:
    all_rows, ok, fail = [], 0, []
    for cn, code in PRODUCTS.items():
        try:
            contracts = ak.option_commodity_contract_sina(symbol=cn)
        except Exception as e:  # noqa: BLE001
            print(f"[{code}] list FAIL {type(e).__name__}", flush=True)
            fail.append(code)
            continue
        print(f"[{code}] contracts {contracts['合约'].tolist()}", flush=True)
        for c in contracts["合约"].tolist():
            try:
                t = ak.option_commodity_contract_table_sina(symbol=cn, contract=c)
            except Exception:  # noqa: BLE001
                continue
            for col_sym, cp in [(8, "C"), (16, "P")]:
                if t.shape[1] <= col_sym:
                    continue
                sym = str(t.iloc[0, col_sym])
                if not sym or sym == "nan":
                    continue
                if fetch(sym):
                    d = pd.read_parquet(RAW / f"{sym}.parquet")
                    d["prod"] = code
                    d["cp"] = cp
                    d["strike"] = float(t.iloc[0, 7])
                    all_rows.append(d[["date", "prod", "contract", "cp", "strike",
                                       "open", "high", "low", "close", "volume"]])
                    ok += 1
                else:
                    fail.append(sym)
                time.sleep(0.18)
        print(f"  {code}: ok={ok} fail={len(fail)}", flush=True)
    if all_rows:
        out = pd.concat(all_rows, ignore_index=True)
        out["oi"] = float("nan")
        out["source"] = "sina_dce"
        out = out.sort_values(["date", "prod", "contract"]).reset_index(drop=True)
        out.to_parquet(TAB / "dce_options_daily.parquet", index=False)
        print("saved", TAB / "dce_options_daily.parquet", out.shape,
              out.date.min(), out.date.max(), out.prod.nunique())
    print("ok", ok, "fail", len(fail), fail[:10])


if __name__ == "__main__":
    main()
