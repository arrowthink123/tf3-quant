"""评估 v2 打分：输入变换（logprice/logret）× 排序指标（端点/斜率/区间/单调性）。

同一批股票、同一批期（24 期 × 约 300 只），所以各口径可直接比较。
用法：python -m cs1000.eval_v2
产出：cs1000/out/eval_v2.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cs1000 import improve
from cs1000.backtest_official import load

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"

# 指标名 -> 从 parquet 列派生
DEFS = {
    "end_riskadj": lambda d: d["pred_lr"] / (d["sigma"] * np.sqrt(20)),   # 当前做法
    "end_raw": lambda d: d["pred_lr"],                                     # 不做风险调整
    "slope_riskadj": lambda d: d["slope20"] / (d["sigma"] * np.sqrt(20)),  # 斜率
    "slope_raw": lambda d: d["slope20"],
    "curv": lambda d: d["curv"] / (d["sigma"] * np.sqrt(20)),              # 末段加速
    "mono_x_end": lambda d: (d["mono"] - 0.5) * 2 * d["pred_lr"] / (d["sigma"] * np.sqrt(20)),
    "end_over_iw": lambda d: d["pred_lr"] / (d["iw"].abs() + 1e-6),        # 置信度加权
    "end_over_iw_risk": lambda d: d["pred_lr"] / (d["iw"].abs() + 1e-6) / d["sigma"],
    "low_iw": lambda d: -d["iw"].abs(),                                    # 低不确定性
    "curv_only": lambda d: d["curv"],
}


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return np.nan
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))


def eval_dir(sdir: Path, d: dict, h: int = 20):
    px = d["px"]
    days = list(px.index)
    out = {}
    files = sorted(sdir.glob("*.parquet"))
    if not files:
        return out
    for name, fn in DEFS.items():
        ics = []
        for f in files:
            df = pd.read_parquet(f)
            if not {"pred_lr", "sigma"} <= set(df.columns):
                continue
            s = fn(df).values
            dt = pd.Timestamp(f.stem)
            i = days.index(dt)
            j = min(i + h, len(days) - 1)
            fwd = (px.iloc[j] / px.iloc[i] - 1).reindex(df["code"].values)
            ics.append(spearman(s, fwd.values))
        a = np.array([x for x in ics if np.isfinite(x)])
        if len(a) == 0:
            continue
        out[name] = {"ic": float(a.mean()),
                     "icir": float(a.mean() / a.std()) if a.std() > 0 else np.nan,
                     "hit": float((a > 0).mean()), "n_periods": int(len(a))}
    return out


def to_score_dir(sdir: Path, name: str, fn) -> Path:
    """把某个派生指标写成 score 目录，供回测引擎使用。"""
    od = OUT / f"scores_v2_{sdir.name}_{name}"
    od.mkdir(exist_ok=True)
    for f in sorted(sdir.glob("*.parquet")):
        df = pd.read_parquet(f)
        s = pd.Series(fn(df).values, index=df["code"].values).replace(
            [np.inf, -np.inf], np.nan).dropna()
        if len(s) < 50:
            continue
        pd.DataFrame({"code": s.index, "score": s.values}).to_parquet(
            od / f.name, index=False)
    return od


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = load()
    res = {}
    for t in ["logprice", "logret", "relprice"]:
        sdir = OUT / "scores_v2" / t
        if not sdir.exists() or len(list(sdir.glob("*.parquet"))) < 5:
            print(f"[skip] {t}")
            continue
        r = eval_dir(sdir, d)
        res[t] = r
        print(f"== {t}（{len(list(sdir.glob('*.parquet')))} 期）")
        for k, v in sorted(r.items(), key=lambda x: -x[1]["ic"]):
            print(f"   {k:16s} IC {v['ic']:+.4f}  ICIR {v['icir']:+.2f}  胜率 {v['hit']*100:3.0f}%")

    # 回测：每个变换 × {end_riskadj, slope_riskadj, end_over_iw}
    print("\n== 回测（同一样本宇宙，月度、前 35%、复刻权重、IM 对冲）")
    bt = {}
    for t in ["logprice", "logret", "relprice"]:
        sdir = OUT / "scores_v2" / t
        if not sdir.exists() or len(list(sdir.glob("*.parquet"))) < 5:
            continue
        for name in ["end_riskadj", "slope_riskadj", "end_over_iw", "end_raw"]:
            od = to_score_dir(sdir, name, DEFS[name])
            for buf in (None, 0.7):
                r = improve.run(score_dir=od, buffer=buf)
                h = r["hedged"]
                key = f"{t}_{name}{'_buf70' if buf else ''}"
                bt[key] = {"annual": h["annual"], "mdd": h["mdd"],
                           "sharpe": h["sharpe"], "calmar": h["calmar"],
                           "turnover": r["turnover_on_rebal"]}
                print(f"{key:34s} 年化 {h['annual']*100:6.2f}% 回撤 {h['mdd']*100:6.2f}% "
                      f"Sharpe {h['sharpe']:5.2f} Calmar {h['calmar']:5.2f} "
                      f"换手 {r['turnover_on_rebal']*100:3.0f}%")
    res["backtest"] = bt
    (OUT / "eval_v2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                      encoding="utf-8")
    print("->", OUT / "eval_v2.json")


if __name__ == "__main__":
    main()
