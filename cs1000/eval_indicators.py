"""评估排序指标：IC + 回测（复刻权重、月度、前 35%、IM 对冲）→ 年化/回撤/Calmar。

对象：
    价格类指标 out/scores_<ind>/（13 个，52 期全宇宙）
    TimesFM v2（logprice / logret，抽样 300 只 × 24 期）out/scores_v2/<transform>/

用法：python -m cs1000.eval_indicators [--v2]
产出：cs1000/out/eval_indicators.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cs1000.backtest_official import load
from cs1000 import improve

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
IND = ["rev5", "rev20", "rev60", "rev120", "rel_rev20", "vol20", "vol60",
       "maxret20", "skew20", "dist_high60", "ma_gap20", "beta60", "amihud20"]


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return np.nan
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))


def ic_stats(sdir: Path, d: dict, h: int = 20):
    px, rebal = d["px"], d["rebal"]
    dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
    days = list(px.index)
    ics = []
    for dt in dates:
        f = sdir / f"{dt.date()}.parquet"
        if not f.exists():
            continue
        sc = pd.read_parquet(f).set_index("code")["score"]
        i = days.index(dt)
        j = min(i + h, len(days) - 1)
        if j - i < 1:
            continue
        fwd = (px.iloc[j] / px.iloc[i] - 1).reindex(sc.index)
        ics.append(spearman(sc.values, fwd.values))
    a = np.array([x for x in ics if np.isfinite(x)])
    if len(a) == 0:
        return {}
    return {"ic": float(a.mean()), "icir": float(a.mean() / a.std()) if a.std() > 0 else np.nan,
            "hit": float((a > 0).mean()), "periods": int(len(a))}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--sample-uni", action="store_true",
                    help="v2 抽样宇宙回测（与 v2 打分同一个抽样范围）")
    a = ap.parse_args()
    d = load()
    res = {}

    for name in IND:
        sdir = OUT / f"scores_{name}"
        if not sdir.exists():
            continue
        r = ic_stats(sdir, d)
        bt = improve.run(w="replica", score_dir=sdir)
        r.update({"annual": bt["hedged"]["annual"], "mdd": bt["hedged"]["mdd"],
                  "sharpe": bt["hedged"]["sharpe"], "calmar": bt["hedged"]["calmar"],
                  "turnover": bt["turnover_on_rebal"], "n_sel": bt["n_sel_avg"]})
        res[name] = r
        print(f"{name:12s} IC {r['ic']:+.4f} ICIR {r['icir']:+.2f} | "
              f"年化 {r['annual']*100:6.2f}% 回撤 {r['mdd']*100:6.2f}% "
              f"Sharpe {r['sharpe']:5.2f} Calmar {r['calmar']:5.2f} 换手 {r['turnover']*100:3.0f}%")

    if a.v2:
        for t in ["logprice", "logret"]:
            sdir = OUT / "scores_v2" / t
            if not sdir.exists():
                continue
            r = ic_stats(sdir, d)
            res[f"v2_{t}"] = r
            print(f"v2_{t:10s} IC {r['ic']:+.4f} ICIR {r['icir']:+.2f} "
                  f"(periods {r['periods']})")

    (OUT / "eval_indicators.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                              encoding="utf-8")
    print("->", OUT / "eval_indicators.json")


if __name__ == "__main__":
    main()
