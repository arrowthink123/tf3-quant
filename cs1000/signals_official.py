"""对**官方中证1000 全部 1000 只**（doc/1000.xls 名单）打分，用于"官方权重配仓"的实盘组合。

与 signals.py 的区别：宇宙取官方名单（不是复刻名单），把官方名单里未被复刻宇宙覆盖的
约 350 只也补上打分，输出到 out/scores_off/。

用法（必须用 .venv 的 Python）：
    .venv\\Scripts\\python.exe -m cs1000.signals_official --dates 2026-10-30,2026-11-18
    .venv\\Scripts\\python.exe -m cs1000.signals_official --all      # 52 期全量（约 2 小时）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from cs1000 import signals as S
from cs1000.backtest_official import load_official_weight

OUT = Path(__file__).resolve().parents[1] / "cs1000" / "out"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--h", type=int, default=20)
    ap.add_argument("--dates", default="2026-10-30,2026-11-18")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()

    w = load_official_weight()
    print(f"官方名单 {len(w)} 只")

    if a.all:
        rebal = pd.read_parquet(OUT / "rebal.parquet")
        dates = sorted(pd.Timestamp(x).date().isoformat() for x in rebal["date"].unique())
    else:
        dates = [x.strip() for x in a.dates.split(",") if x.strip()]

    S.SC = OUT / "scores_off"
    S.SC.mkdir(exist_ok=True)
    S.init(a.ctx, a.h)
    # 用官方名单替换宇宙（每期都是这 1000 只）
    rows = [{"date": pd.Timestamp(d), "code": c} for d in dates for c in w.index]
    S._G["rebal"] = pd.DataFrame(rows)

    todo = [d for d in dates
            if not (S.SC / f"{d}.parquet").exists() or True]  # 官方宇宙需重算
    for d in todo:
        print(S.work(d))


if __name__ == "__main__":
    main()
