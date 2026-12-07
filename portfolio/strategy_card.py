"""生成最新交易策略卡：三腿权重、期货 top25、期权品种权重、套利在场包。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QQ = Path(r"D:\qiquan\全部进度_20261031") / "04_数据" / "data"


def main(date: str = "2026-10-30") -> None:
    d = pd.Timestamp(date)
    # 期货 top25
    f = pd.read_parquet(QQ / "fut_factors_core.parquet")
    hist = f.groupby("prod")["date"].nunique()
    keep = set(hist[hist >= 450].index)          # 上市/数据不足的品种不交易
    f = f[(f["date"] == d) & f["prod"].isin(keep)].dropna(subset=["mom60", "vol20"])
    f = f[(f["oi"] >= 50_000) & (f["vol"] >= 20_000)]
    f["score"] = f["mom60"].abs()
    top = f.nlargest(25, "score").copy()
    top["dir"] = np.where(top["mom60"] > 0, "long", "short")
    raw = (1 / top["vol20"]) / (1 / top["vol20"]).sum()
    top["w"] = raw * np.sign(top["mom60"])
    fut = top[["prod", "dir", "w", "mom60", "vol20"]].round(4).to_dict(orient="records")

    # 期权卖方品种权重（最新 W）
    import pickle
    D = pickle.load(open(QQ / "multi18_results.pkl", "rb"))
    F = pickle.load(open(ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    W = F["W"]
    short = {"S1", "S2", "S3", "S4", "S11", "S12", "S15", "S18", "S21"}
    w = W.iloc[-1]
    w = w[[c for c in w.index if c.split("|")[1].split(" ")[0] in short]]
    by = w.groupby(lambda c: c.split("|")[0]).sum().sort_values(ascending=False)
    by = by / by.sum()
    # 单品种 20% 上限，迭代再分配
    for _ in range(8):
        over = by[by > 0.20]
        if over.empty:
            break
        excess = (over - 0.20).sum()
        by[over.index] = 0.20
        rest = by[by < 0.20]
        by[rest.index] = rest + excess * rest / rest.sum()
    by = by.round(4)

    # 套利在场
    t = pd.read_csv(ROOT / "arb" / "out" / "trades_cr.csv", parse_dates=["entry", "expiry"])
    act = t[(t["entry"] <= d) & (t["expiry"] >= d)]
    arb_scale = 0.15
    card = dict(
        date=str(d.date()), capital=10_000_000,
        weights={"option_sell": 0.50, "futures_trend": 0.35, "arbitrage": arb_scale},
        risk={"target_vol": 0.045, "max_dd_throttle": -0.03, "max_dd_half": -0.05,
              "product_cap": 0.20, "arb_margin_cap": 0.65},
        futures_top25=fut,
        option_sell_product_weights=by.to_dict(),
        arbitrage_target=dict(
            full_book_packages=int(len(act)),
            full_book_margin=float(act["margin0"].sum()),
            target_packages=max(1, int(round(arb_scale * len(act)))),
            target_margin=float(arb_scale * act["margin0"].sum()),
            note="权重是 1× 账本的缩放系数；0.15× 套利 ≈ 2 包，不是把全部在场包都拿上"),
        margin_estimate={"option_sell": 0.50 * 6_000_000,
                         "futures_trend": 0.35 * 2_000_000,
                         "arbitrage": arb_scale * float(act["margin0"].sum())},
        rules=["季度再平衡三腿；月度重排期货 top25",
               "组合回撤>-3% 时期货降至 70%、期权降至 80%；>-5% 时各 50%",
               "单品种风险贡献≤20%；套利单包≤3 手，期货先报/期权后报，30 秒回滚"],
    )
    out = ROOT / "portfolio" / "out" / f"strategy_card_{d:%Y%m%d}.json"
    out.write_text(json.dumps(card, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(fut)
    print(by.head(8).to_string())
    print(card["arbitrage_active"]["n"], card["arbitrage_active"]["margin"])
    print(out)


if __name__ == "__main__":
    main()
