"""推荐档影子账本：每天跑一次，追加一行到 reconcile_log.csv（并行对账用）。

背景（2026-12-05）
    推荐配比 60/15/10/15（卖方/套利/选股/趋势），资金 k=2.00。要上线前先与实盘并行
    对账 1 个月：每天记录「影子净值 / 回撤 / 各腿权重与风险贡献」，与实盘持仓逐日比。

用法
    python -m portfolio.shadow_rec              :: 跑一遍 + 追加日志
    python -m portfolio.shadow_rec --asof 2026-12-31

产出
    portfolio/out/shadow_rec/{daily.csv, summary.json, report.md, fig_shadow.png}
    portfolio/out/shadow_rec/reconcile_log.csv   (date_run, data_end, equity, mdd, calmar, ...)
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
CFG = BASE / "portfolio" / "shadow_rec.json"
OUT = BASE / "portfolio" / "out" / "shadow_rec"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None)
    a = ap.parse_args()
    from portfolio import shadow  # noqa: PLC0415

    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    L = shadow.load_legs(cfg)
    L, _ = shadow.apply_cfg(L, cfg)
    D = shadow.simulate(L, cfg, a.asof)
    m = shadow.metrics(D, list(cfg["weights"]), cfg)
    rec = shadow.reconcile(D, L, cfg)

    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "daily.csv", encoding="utf-8-sig", float_format="%.6g")
    (OUT / "summary.json").write_text(
        json.dumps({"metrics": m, "reconcile": rec, "config": cfg}, ensure_ascii=False, indent=1),
        "utf-8")
    shadow.write_report(D, m, rec, cfg, OUT / "report.md")
    try:
        shadow.chart(D, rec, cfg, L, OUT / "fig_shadow.png")
    except Exception as e:                                        # noqa: BLE001
        print(f"[warn] 画图失败：{e}")

    row = {"date_run": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "data_end": m["end"], "days": m["days"], "equity_wan": round(m["end_value"] / 1e4, 1),
           "cagr_pct": m["cagr_pct"], "vol_pct": m["vol_pct"], "mdd_pct": m["mdd_pct"],
           "calmar": m["calmar"], "alerts": len(m["alerts"]),
           **{f"w_{k}": round(v, 2) for k, v in m["weight_now"].items()}}
    log = OUT / "reconcile_log.csv"
    pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False,
                               encoding="utf-8-sig")
    print(f"影子 {cfg['name']}")
    print(f"  数据到 {m['end']}  净值 {row['equity_wan']} 万  年化 {m['cagr_pct']}%  "
          f"回撤 {m['mdd_pct']}%  Calmar {m['calmar']}")
    print(f"  告警 {m['alerts']} 条；日志 -> {log}")


if __name__ == "__main__":
    main()
