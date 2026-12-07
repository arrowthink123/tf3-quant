"""混合门控状态：历史用 qiquan 研究 state（保证对账一致），10-30 之后用 db2 现算。

用法
    python -m execution.state_hybrid --prods MA,CU,AG
    python -m execution.state_hybrid --all
输出
    execution/data/state_hybrid/{prod}.parquet
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from . import config as C

OUT = C.DATA / "state_hybrid"
OUT.mkdir(parents=True, exist_ok=True)
S2 = C.DATA / "state_db2"
PRODS = ["MO", "IO", "HO", "CU", "AL", "ZN", "AU", "AG", "RB", "SC",
         "MA", "TA", "SA", "CF", "SR", "RM", "PK", "OI"]


def build(prod: str) -> pd.DataFrame:
    q = pickle.load(open(C.QQ_DATA / "multi18_results.pkl", "rb"))["per_prod"][prod]["state"].copy()
    q["date"] = pd.to_datetime(q["date"])
    d2f = S2 / f"{prod}.parquet"
    if not d2f.exists():
        from .state_db2 import build_state  # noqa: PLC0415
        d2 = build_state(prod)
        d2.to_parquet(d2f, index=False)
    else:
        d2 = pd.read_parquet(d2f)
    d2["date"] = pd.to_datetime(d2["date"])
    last = q["date"].max()
    new = d2[d2["date"] > last].copy()
    cols = [c for c in q.columns if c in new.columns]
    h = pd.concat([q[cols], new[cols]], ignore_index=True).sort_values("date")
    h = h.drop_duplicates("date", keep="last").reset_index(drop=True)
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prods", default="")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    prods = PRODS if args.all else [x.strip().upper() for x in args.prods.split(",") if x.strip()]
    for p in prods:
        h = build(p)
        h.to_parquet(OUT / f"{p}.parquet", index=False)
        print(f"  {p:<3} {len(h)} 天  {h['date'].min().date()} ~ {h['date'].max().date()}")


if __name__ == "__main__":
    main()
