"""期货分钟线全量补齐（2026-12-06，第二轮）：主连 + 全量当前主力合约 + 每品种 top5 合约。

背景：新浪 `getFewMinLine` 每次最多 1023 根（1m≈4 天 / 5m≈16 天 / 15m≈46 天 / 30m≈65~87 天 / 60m≈170 天），
没有别的免费源能更长（东财被墙、腾讯 DNS 不通、通达信接口空）。所以「补全」= **尽可能把所有标的的窗口都抓一遍并累积**。

本轮抓
    ① 84 个主连（品种+0）× 1/5/15/30/60
    ② 每个品种按持仓量取 **前 3 个当前合约** × 1/5/15/30/60
    ③ 每个品种按持仓量取 **前 5 个当前合约** × 15/60（覆盖更早的窗口）

产出（增量合并、断点续跑）
    db/raw/intraday/{period}/{symbol}.parquet
    db/tables/futures_{p}m.parquet（合并后）
    db/tables/intraday_coverage.json
用法（系统 Python，akshare 在那边）
    python -X utf8 -m db.fetch_intraday_all2
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from db.fetch_intraday_all import fetch, merge, RAW, TAB  # noqa: E402

PERIODS_A = ("1", "5", "15", "30", "60")
PERIODS_B = ("15", "60")


def say(*a):
    print(*a, flush=True)


def current_contracts(top: int) -> list[str]:
    F = pd.read_parquet(TAB / "futures_daily.parquet",
                        columns=["date", "prod", "yyyymm", "volume", "oi"])
    last = F["date"].max()
    cur = F[(F["date"] == last) & (F["volume"].fillna(0) > 0)].copy()
    cur["oi"] = cur["oi"].fillna(0)
    picks = cur.sort_values(["prod", "oi"], ascending=[True, False]).groupby("prod").head(top)
    return sorted({f"{p.upper()}{int(y) % 10000:04d}" for p, y in zip(picks["prod"], picks["yyyymm"])})


def main() -> None:
    import akshare as ak
    mains = [str(s) for s in ak.futures_display_main_sina()["symbol"]]
    say(f"[主连] {len(mains)} × {len(PERIODS_A)} 个周期")
    ok = 0
    for i, s in enumerate(mains, 1):
        for p in PERIODS_A:
            ok += 1 if fetch(s, p) else 0
            time.sleep(0.10)
        if i % 20 == 0:
            say(f"  {i}/{len(mains)} ok={ok}")
    say(f"[主连] 完成 ok={ok}")

    for top, periods in ((3, PERIODS_A), (5, PERIODS_B)):
        syms = current_contracts(top)
        say(f"[合约 top{top}] {len(syms)} 个 × {len(periods)} 个周期")
        ok2 = 0
        for i, s in enumerate(syms, 1):
            for p in periods:
                ok2 += 1 if fetch(s, p) else 0
                time.sleep(0.10)
            if i % 50 == 0:
                say(f"  {i}/{len(syms)} ok={ok2}")
        say(f"[合约 top{top}] 完成 ok={ok2}")

    merge()
    say("done")


if __name__ == "__main__":
    main()
