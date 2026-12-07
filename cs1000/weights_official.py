"""把 doc/1000.xls（官方中证1000 closeweight）解析并缓存成 parquet。

产出 out/weight_official.parquet（code, w），供 venv 里没装 xlrd 时使用。

用法：python -m cs1000.weights_official
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from cs1000.backtest_official import load_official_weight

OUT = Path(__file__).resolve().parents[1] / "cs1000" / "out"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    w = load_official_weight()
    pd.DataFrame({"code": w.index, "w": w.values}).to_parquet(
        OUT / "weight_official.parquet", index=False)
    print(f"官方权重 {len(w)} 只，合计 {w.sum():.6f}，"
          f"最大 {w.max()*100:.3f}%，中位 {w.median()*100:.3f}%")
    print("-> ", OUT / "weight_official.parquet")


if __name__ == "__main__":
    main()
