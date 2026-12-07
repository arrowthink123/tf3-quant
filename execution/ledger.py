"""SQLite + CSV 账本。表：orders / fills / positions_daily / equity_daily。"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from . import config as C


def write(result, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    frames = {
        "orders": result.orders,
        "fills": result.fills,
        "positions_daily": result.positions,
        "equity_daily": result.daily.reset_index(),
    }
    for name, df in frames.items():
        p = out_dir / f"{name}.csv"
        df.to_csv(p, index=False, encoding="utf-8-sig")
        paths[name] = p

    db = out_dir / "ledger.db"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    for name, df in frames.items():
        d = df.copy()
        for c in d.columns:
            if pd.api.types.is_datetime64_any_dtype(d[c]):
                d[c] = d[c].astype(str)
        d.to_sql(name, con, index=False)
    con.execute("CREATE INDEX IF NOT EXISTS ix_orders_tid ON orders(tid)")
    con.execute("CREATE INDEX IF NOT EXISTS ix_pos_date ON positions_daily(date)")
    con.commit()
    con.close()
    paths["db"] = db
    return paths
