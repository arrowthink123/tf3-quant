"""历史回放：把研究信号流灌进纸面撮合引擎，产出账本与对账文件。

用法
----
    cd /d D:\\tf3
    .venv\\Scripts\\python.exe -m execution.replay --delay 1 --tag paper
    .venv\\Scripts\\python.exe -m execution.replay --delay 0 --tag benchmark --benchmark
    .venv\\Scripts\\python.exe -m execution.replay --delay 1 --slip-mult 2 --tag stress

输出
----
    execution/out/<tag>/{orders,fills,positions_daily,equity_daily}.csv + ledger.db
    execution/out/<tag>/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import ledger, paper, stats, targets


def build(cfg: C.ReplayConfig) -> tuple[list[targets.Intent], pd.DataFrame]:
    trades, _, cal = D.load_trades()
    trades = trades.reset_index(drop=True)
    trades["orig_tid"] = np.arange(len(trades))
    trades = trades[(trades["entry"] >= pd.Timestamp(cfg.start))
                    & (trades["entry"] <= pd.Timestamp(cfg.end))].reset_index(drop=True)
    legs = D.resolve_legs(trades)
    trades = targets.attach_legs(trades, legs)
    W, caps = D.load_weights()
    intents = targets.build_intents(trades, W, caps, cal, cfg)
    return intents, trades


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01-04")
    ap.add_argument("--end", default="2026-10-30")
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--slip-mult", type=float, default=1.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--benchmark", action="store_true",
                    help="无延迟基准：信号日结算价成交（同配权/同成本）")
    ap.add_argument("--fill-field", default=None, choices=["open", "close", "settle"],
                    help="指定成交价来源（默认 open->close->settle 降级）")
    ap.add_argument("--fill-order", default=None,
                    help="成交价优先级，逗号分隔，如 close,settle")
    ap.add_argument("--no-weights", action="store_true", help="每笔固定 1 手（调试）")
    ap.add_argument("--scale", type=float, default=1.0, help="全局手数倍数")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 笔（调试）")
    args = ap.parse_args()

    cfg = C.ReplayConfig(start=args.start, end=args.end)
    cfg.account = C.Account()
    if args.benchmark:
        cfg.fill = C.FillModel(delay=0, price_order=("settle",), max_retry_days=0)
        tag = args.tag or "benchmark"
    else:
        if args.fill_order:
            order = tuple(x.strip() for x in args.fill_order.split(",") if x.strip())
        elif args.fill_field:
            order = (args.fill_field,)
        else:
            order = ("open", "close", "settle")
        cfg.fill = C.FillModel(delay=args.delay, price_order=order,
                               slip_mult=args.slip_mult)
        tag = args.tag or f"paper_d{args.delay}_{args.fill_field or 'auto'}_s{args.slip_mult:g}"
    cfg.use_weights = not args.no_weights
    cfg.scale = args.scale

    t0 = time.time()
    intents, trades = build(cfg)
    if args.limit:
        intents = intents[: args.limit]
    print(f"信号 {len(intents):,} 笔 · 品种 {trades['product'].nunique()} · "
          f"{cfg.start} ~ {cfg.end} · delay={cfg.fill.delay} · slip×{cfg.fill.slip_mult:g}")
    res = paper.run(intents, cfg)
    out = C.OUT / tag
    paths = ledger.write(res, out)
    perf = stats.perf(res.daily, cfg.account.equity0)
    ost = stats.order_stats(res.orders)
    summary = dict(tag=tag, start=cfg.start, end=cfg.end, delay=cfg.fill.delay,
                   slip_mult=cfg.fill.slip_mult, use_weights=cfg.use_weights,
                   scale=cfg.scale,
                   perf=perf, orders=ost,
                   run_seconds=round(time.time() - t0, 1))
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                 default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print("账本:", paths["db"])


if __name__ == "__main__":
    main()
