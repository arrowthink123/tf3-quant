"""每日总入口：卖方波动 + 严格套利，分别出票据后合并。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import config as C

LIVE = C.OUT / "live"


def main() -> None:
    date = sys.argv[1] if len(sys.argv) > 1 else "2026-10-30"
    LIVE.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    subprocess.run([py, "-m", "execution.arb_book", date], check=False)

    # 卖方信号：从 db 现算（研究 pkl 截止 2026-10-30，直接用会永远 0 组）
    sig = LIVE / f"signals_sv_{pd.Timestamp(date):%Y%m%d}.csv"
    r = subprocess.run([py, "-m", "execution.daily_signals", "--date", date], check=False)
    args = [py, "-m", "execution.run_daily", "--date", date]
    if r.returncode == 0 and sig.exists() and sig.stat().st_size > 200:
        args += ["--signals", str(sig)]
        print(f"[signals] 用 db 现算的卖方信号 {sig.name}")
    else:
        print("[signals] db 信号不可用，退回研究 pkl（可能 0 组）")
    subprocess.run(args, check=False)
    d = pd.Timestamp(date)
    merged = dict(date=date, books={}, orders=[], margin=0.0)
    for tag, fn in [("arb", LIVE / f"arb_targets_{d:%Y%m%d}.json"),
                    ("sv", LIVE / f"targets_{d:%Y%m%d}.json")]:
        if not fn.exists():
            continue
        j = json.loads(fn.read_text(encoding="utf-8"))
        merged["books"][tag] = j
        if tag == "arb":
            for o in j.get("orders", []):
                merged["orders"].append(o)
            merged["margin"] += j.get("margin", 0.0)
        else:
            for o in j.get("orders", []):
                merged["orders"].append(dict(book="sv", **o))
            merged["margin"] += sum(float(o.get("est_margin", 0)) for o in j.get("orders", []))
    p = LIVE / f"all_targets_{d:%Y%m%d}.json"
    p.write_text(json.dumps(merged, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    rows = []
    for o in merged["orders"]:
        rows.append(dict(book=o.get("book"), action=o.get("action", "open"),
                         product=o.get("product"), kind=o.get("kind", o.get("sleeve")),
                         legs=o.get("legs", ""), all_or_none=o.get("all_or_none", True),
                         margin=o.get("margin0", o.get("est_margin", 0))))
    pd.DataFrame(rows).to_csv(LIVE / f"all_tickets_{d:%Y%m%d}.csv",
                              index=False, encoding="utf-8-sig")
    print(f"总票据 {len(rows)} 笔 / 预估保证金 {merged['margin']/1e4:.0f} 万 -> {p}")


if __name__ == "__main__":
    main()
