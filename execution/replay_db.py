"""用 db 现算的卖方信号，跑 paper 的成交约束（t+1 收盘、成交量>0、顺延 2 日、保证金 65%）。

与 `execution.replay` 的区别：信号不再来自 qiquan pkl，而是来自
`execution/out/sleeves_base.pkl`（sleeve_engine 用 db/tables 重算）。成交/成本/保证金
完全复用 `execution/paper.py` + `targets.py`，因此与旧 paper_c1 可比。

用法
    .venv\\Scripts\\python.exe -m execution.replay_db --start 2022-01-04 --end 2026-11-27
输出
    execution/out/paper_db/{equity_daily.csv,fills.csv,positions_daily.csv,summary.json}
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from . import config as C
from . import data as D
from . import paper, targets


def _strike(contract: str) -> float:
    m = re.search(r"([CP])(\d+(?:\.\d+)?)$", str(contract))
    return float(m.group(2)) if m else np.nan


def load_engine_trades(start: str, end: str, pkl: str = "sleeves_base.pkl") -> pd.DataFrame:
    o = pickle.load(open(C.OUT / pkl, "rb"))
    t = o["research"]["trades"].copy()
    t["entry"] = pd.to_datetime(t["entry"]); t["exit"] = pd.to_datetime(t["exit"])
    t = t[(t["entry"] >= pd.Timestamp(start)) & (t["entry"] <= pd.Timestamp(end))]
    t = t.reset_index(drop=True)
    legs = t["legs"].map(lambda x: list(x))
    t["orig_tid"] = np.arange(len(t))
    t["key"] = t["product"].astype(str) + "|" + t["sleeve"].astype(str)
    t["is_intraday"] = False
    t["legs_contract"] = legs.map(lambda L: [c for c, _ in L])
    t["legs_qty"] = legs.map(lambda L: [int(q) for _, q in L])
    t["legs_prod"] = legs.map(lambda L: [t.loc[0, "product"]] * len(L))
    t["legs_prod"] = [[p] * len(L) for p, L in zip(t["product"], legs)]
    t["legs_strike"] = t["legs_contract"].map(lambda L: [_strike(c) for c in L])
    return t


def build_prices(contracts: list[str]) -> tuple[dict, pd.DatetimeIndex]:
    dataset = ds.dataset(C.DB / "options_daily.parquet", format="parquet")
    flt = ds.field("contract").isin(pd.array(sorted(set(contracts))))
    tab = dataset.to_table(columns=["date", "contract", "open", "close", "settle",
                                    "volume", "F"], filter=flt)
    df = tab.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["contract", "date"])
    px = {c: g.set_index("date")[["open", "close", "settle", "volume", "F"]].sort_index()
          for c, g in df.groupby("contract", sort=False)}
    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    return px, cal


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01-04")
    ap.add_argument("--end", default="2026-11-27")
    ap.add_argument("--tag", default="paper_db")
    ap.add_argument("--pkl", default="sleeves_base.pkl")
    args = ap.parse_args()

    trades = load_engine_trades(args.start, args.end, args.pkl)
    print(f"信号 {len(trades):,} 笔 / {trades['product'].nunique()} 品种 / "
          f"{trades['sleeve'].nunique()} sleeve")

    contracts = sorted({c for L in trades["legs_contract"] for c in L})
    px, cal = build_prices(contracts)
    print(f"价格面板 {len(px):,} 合约 / {len(cal):,} 天 {cal.min().date()} ~ {cal.max().date()}")

    # 用 db 价格面板替换 data 层的行情（paper.run 内部调用）
    D.price_by_contract = lambda: px
    D.settle_ffill = lambda: {c: g["settle"].ffill(limit=5) for c, g in px.items()}
    D.fwd_ffill = lambda: {c: g["F"].ffill(limit=5) for c, g in px.items()}
    D.calendar = lambda: cal

    W, caps = D.load_weights()
    cfg = C.ReplayConfig(start=args.start, end=args.end,
                         account=C.Account(), fill=C.FillModel(delay=1), costs=C.Costs())
    intents = targets.build_intents(trades, W, caps, cal, cfg)
    print(f"订单 {len(intents):,} 张（W=0 已过滤）")

    res = paper.run(intents, cfg)
    out = C.OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    d0 = res.daily.copy(); d0.index.name = "date"
    d0.to_csv(out / "equity_daily.csv", index=True, encoding="utf-8-sig")
    res.positions.to_csv(out / "positions_daily.csv", index=False, encoding="utf-8-sig")
    res.fills.to_csv(out / "fills.csv", index=False, encoding="utf-8-sig")

    d = res.daily.set_index("date") if "date" in res.daily.columns else res.daily
    pnl = d["pnl"] if "pnl" in d.columns else d.iloc[:, 0]
    nav = (1 + pnl / 1e7).cumprod()
    ann = nav.iloc[-1] ** (244 / len(pnl)) - 1
    dd = (nav / nav.cummax() - 1).min()
    summary = {"range": [str(cal.min().date()), str(cal.max().date())],
               "trades": int(len(trades)), "intents": int(len(intents)),
               "annual": round(float(ann) * 100, 2), "mdd": round(float(dd) * 100, 2),
               "calmar": round(float(ann / abs(dd)), 2), "days": int(len(pnl)),
               "fills": int(len(res.fills))}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
