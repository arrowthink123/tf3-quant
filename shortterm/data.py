"""短线数据/规格/成本 公共层。

数据：`db/tables/web_minute_{1,5,15}m.parquet`（新浪，57 个合约 × 1023 根）
      由 `db/sina_minute.py` 抓取。1m 只有 3~4 天，**研究用 5m/15m**。
规格：`db/tables/products.parquet`（mult / tick / exchange）

成本口径：往返 2.5 tick（1 跳滑点 × 2 边 + 0.5 tick 手续费），折算成 bp：
          cost_bp = 2.5 × tick / price × 1e4
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "db" / "tables"


def specs() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    p = pd.read_parquet(TABLES / "products.parquet",
                        columns=["prod", "name", "mult", "tick", "exchange"])
    p["prod"] = p["prod"].str.upper()
    p = p.set_index("prod")
    return p, p["tick"], p["mult"]


def load(period: int) -> pd.DataFrame:
    f = TABLES / f"web_minute_{period}m.parquet"
    if not f.exists():
        raise SystemExit(f"{f.name} 不存在，先跑 python -m db.sina_minute")
    d = pd.read_parquet(f).sort_values(["symbol", "datetime"]).reset_index(drop=True)
    d["prod"] = d["symbol"].str.replace(r"\d+$", "", regex=True).str.upper()
    d["day"] = d["datetime"].dt.date
    return d


def cost_bp(price: np.ndarray, tick: float, ticks: float = 2.5) -> np.ndarray:
    """往返成本（bp）。"""
    return ticks * tick / np.asarray(price, dtype=float) * 1e4


def session_of(dt: pd.Series) -> pd.Series:
    """交易时段标签（日盘 / 夜盘），用于「不留隔夜」测试。"""
    h = dt.dt.hour
    night = (h >= 21) | (h < 3)
    return np.where(night, "night", "day")
