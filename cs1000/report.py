"""汇总报告：模型 vs 基线（反转/动量/随机）+ 净值图。

用法：
    python -m cs1000.report          # 需先跑过 backtest（model/rev/mom/rand）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
BEST = OUT / "bt_best"


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "report.md"))
    a = ap.parse_args()

    rows, navs = [], {}
    for k in ["model", "rev", "mom", "rand"]:
        p = OUT / f"bt_metrics_{k}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        bt = pd.read_parquet(OUT / f"bt_daily_{k}.parquet")
        nav = (1 + bt["r_tot"]).cumprod()
        navs[k] = nav
        rows.append({
            "打分源": k,
            "期数": r["periods"],
            "多头累计%": round(r["long"]["total"] * 100, 2),
            "多头年化%": round(r["long"]["annual"] * 100, 2),
            "多空累计%": round(r["hedged"]["total"] * 100, 2),
            "多空年化%": round(r["hedged"]["annual"] * 100, 2),
            "Sharpe": round(r["hedged"]["sharpe"], 2),
            "最大回撤%": round(r["hedged"]["mdd"] * 100, 2),
            "RankIC": round(r["ic"]["mean"], 4),
            "ICIR": round(r["ic"]["icir"], 2),
            "选股α%": round(r["attribution"]["alpha_vs_replica"] * 100, 2),
        })
    df = pd.DataFrame(rows)
    bench = pd.read_parquet(OUT / "index_daily.parquet")
    rep = pd.read_parquet(OUT / "replica_ret.parquet")["rep"]
    lines = ["# 中证1000 时序预测选股 + IM 对冲 回测报告", ""]
    lines += ["## 一、横向对比（同一批调仓日、同一套配仓与对冲口径）", "",
              df.to_markdown(index=False), ""]

    # 图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.6), dpi=130)
        for k, v in navs.items():
            ax.plot(v.index, v.values, label=k, lw=1.3)
        idx = bench["close"].reindex(navs[list(navs)[0]].index).ffill()
        ii = idx / idx.dropna().iloc[0]
        ax.plot(ii.index, ii.values, label="000852", color="k", ls="--", lw=1.1)
        rr = (1 + rep.reindex(navs[list(navs)[0]].index).fillna(0)).cumprod()
        ax.plot(rr.index, rr.values, label="复刻指数", color="gray", ls=":", lw=1.2)
        ax.set_title("hedged NAV (same periods)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / "nav.png")
        lines += ["## 二、净值曲线", "", f"![nav]({OUT / 'nav.png'})", ""]
    except Exception as e:                                       # noqa: BLE001
        say("画图失败:", e)

    (Path(a.out)).write_text("\n".join(lines), encoding="utf-8")
    say("\n".join(lines))


if __name__ == "__main__":
    main()
