"""对照基线打分：纯反转 / 纯动量 / 随机（不跑模型，秒级）。

用法：
    python -m cs1000.baselines --only-dates-with-model   # 只对已有模型打分的期做（公平对比）
    python -m cs1000.baselines                           # 全部调仓期

产出 cs1000/out/scores_<kind>/<date>.parquet，schema 与 scores/ 一致。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-dates-with-model", action="store_true")
    a = ap.parse_args()

    px = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    rebal = pd.read_parquet(OUT / "rebal.parquet")
    dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
    if a.only_dates_with_model:
        dates = [d for d in dates if (OUT / "scores" / f"{d.date()}.parquet").exists()]
    for kind in ["rev", "mom", "rand"]:
        (OUT / f"scores_{kind}").mkdir(exist_ok=True)

    rng = np.random.default_rng(0)
    n = 0
    for d in dates:
        codes = rebal.loc[rebal["date"] == d, "code"].tolist()
        p = px.loc[d, [c for c in codes if c in px.columns]]
        prev = px.loc[px.index[px.index <= d][-21]]
        past20 = (p / prev.reindex(p.index) - 1).dropna()
        if len(past20) < 100:
            continue
        base = {"rev": -past20, "mom": past20,
                "rand": pd.Series(rng.standard_normal(len(past20)), index=past20.index)}
        for kind, sc in base.items():
            z = (sc - sc.mean()) / (sc.std() + 1e-12)
            df = pd.DataFrame({"code": sc.index, "pred_lr": np.nan,
                               "sigma": np.nan, "score": sc.values,
                               "z": z.values,
                               "rank": sc.rank(pct=True).values})
            df["date"] = d
            df.to_parquet(OUT / f"scores_{kind}" / f"{d.date()}.parquet", index=False)
        n += 1
    print(f"基线打分完成：{n} 期 × 3 种（rev/mom/rand）")


if __name__ == "__main__":
    main()
