"""选股腿日常刷新检查：新调仓日是否有打分、行情是否到位。

用法
    python -m cs1000.refresh           # 只检查并打印要跑的命令
    python -m cs1000.refresh --run     # 自动补打分 + 重跑 buf80 回测
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cs1000" / "out"
SC = OUT / "scores"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    r = pd.read_parquet(OUT / "rebal.parquet")
    dates = sorted(pd.to_datetime(r["date"]).dt.normalize().unique())
    miss = [d for d in dates if not (SC / f"{d:%Y-%m-%d}.parquet").exists()]
    last_reb = pd.Timestamp(dates[-1])
    px = pd.read_parquet(OUT / "px" / "000001.parquet")
    px_last = pd.Timestamp(px.index[-1]) if isinstance(px.index, pd.DatetimeIndex) else None
    print(f"调仓日 {len(dates)} 个，最后 {last_reb.date()}；缺打分 {len(miss)} 个")
    if miss:
        print("  缺:", [str(d.date()) for d in miss][:10])
    if px_last is not None:
        print(f"行情最后 {px_last.date()}；{'落后调仓日' if px_last < last_reb else '已覆盖'}")
    if a.run and miss:
        for d in miss:
            subprocess.run([sys.executable, "-m", "cs1000.signals", "--from", str(d.date()),
                            "--to", str(d.date())], check=False, cwd=ROOT)
    subprocess.run([sys.executable, "-m", "cs1000.improve", "--one", "buf80"],
                   check=False, cwd=ROOT)
    print("-> cs1000/out/bt_daily_imp_buf80.parquet")


if __name__ == "__main__":
    main()
