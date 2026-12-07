"""卖方尾部监控：按「2 步减仓」检查 paper_db 的持仓。

规则（研究结论见 报告归档_20261125d）
    * 亏损 ≥ 0.5 × 入场权利金 → 砍半
    * 亏损 ≥ 1.0 × 入场权利金 → 清仓
输出
    execution/out/paper_db/tail_control.csv    每个持仓的当前亏损/权利金/建议动作
用法
    python -m execution.tail_control [--asof 2026-11-27]
"""
from __future__ import annotations

import argparse

import pandas as pd

from . import config as C


def credit_by_tid() -> pd.Series:
    f = pd.read_csv(C.OUT / "paper_db" / "fills.csv", parse_dates=["date"])
    f["mult"] = f["product"].map(lambda p: C.REG.get(str(p).upper(), (None, None, 1, None, None, None))[2]
                                 if str(p).upper() in C.REG else 1)
    f["signed"] = -f["qty"] * f["fill_px"] * f["mult"]      # 卖出为正（收权利金）
    cr = f.groupby("tid")["signed"].sum() / f.groupby("tid")["units"].first()
    return cr.clip(lower=0.0)                               # 每份净权利金


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None)
    a = ap.parse_args()
    pos = pd.read_csv(C.OUT / "paper_db" / "positions_daily.csv", parse_dates=["date"])
    if a.asof:
        pos = pos[pos["date"] <= pd.Timestamp(a.asof)]
    last = pos["date"].max()
    cur = pos[pos["date"] == last].copy()
    cr = credit_by_tid()
    cur["credit"] = cur["tid"].map(cr) * cur["units"]
    cur["loss_ratio"] = (-cur["pnl_cum"] / cur["credit"].where(cur["credit"] > 0)).astype(float)
    cur["action"] = "持有"
    cur.loc[cur["loss_ratio"] >= 0.5, "action"] = "砍半"
    cur.loc[cur["loss_ratio"] >= 1.0, "action"] = "清仓"
    out = cur[["date", "tid", "product", "sleeve", "units", "margin", "pnl_cum",
               "credit", "loss_ratio", "action"]].sort_values("loss_ratio", ascending=False)
    out.to_csv(C.OUT / "paper_db" / "tail_control.csv", index=False, encoding="utf-8-sig")
    print(out.head(15).round(2).to_string(index=False))
    print(f"asof {last.date()}  持仓 {len(out)}  砍半 {int((out.action=='砍半').sum())}  "
          f"清仓 {int((out.action=='清仓').sum())}")


if __name__ == "__main__":
    main()
