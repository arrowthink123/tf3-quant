"""隔夜仓位缩放：用「预测波动」缩放趋势腿的持仓（2026-12-07）。

思路
    趋势腿（`legs5_all.parquet` 的 trend 列）是隔夜持仓策略，收益里含跳空风险。
    若能在头一天收盘前知道「明天波动会变大」，就可以按 1/预测波动 缩小隔夜仓位。
    三个波动源：上次微调（rvD_d87）/ 零样本 / 本次微调（rv15x s2）。
做法
    V_t = 当日各品种预测波动的中位数（三个源各自）
    factor_t = clip(median(V) / V_{t-1}, 0.4, 2.0)   ← 用 t-1 的预测决定 t 的仓位（因果）
    r_scaled_t = r_trend_t × factor_t
评估
    年化 / 波动 / 最大回撤 / Calmar / Sharpe，以及「波动预测对第二天|收益|的 IC」
用法
    .venv\\Scripts\\python.exe -X utf8 portfolio\\overnight_scale.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "portfolio" / "out"
TF = BASE / "tf_leg_lab" / "out" / "rv15_s"
W0, W1 = "2026-01-02", "2026-12-04"
CAP = (0.4, 2.0)


def say(*a):
    print(*a, flush=True)


def perf(r: pd.Series, name: str = "") -> dict:
    r = r.dropna()
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std() * np.sqrt(252)
    return dict(name=name, n=len(r), cagr=cagr * 100, vol=sd * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=r.mean() / r.std() * np.sqrt(252) if r.std() else np.nan,
                hit=float((r > 0).mean() * 100))


def vol_index() -> dict:
    out = {}
    fc = pd.read_parquet(BASE / "tf_leg_lab" / "out" / "fc_panel.parquet")
    for tag in ("base", "ft"):
        v = (fc[fc["model"] == tag]
             .groupby("date")["rv_hat20"].median() / np.sqrt(252))
        out["rvD" if tag == "ft" else "zero"] = v
    p = TF / "fc_daily_s2.csv"
    if p.exists():
        d = pd.read_csv(p, parse_dates=["date"])
        # 每-bar → 日波动（×√23），再按日取中位数；水平无所谓，只需相对变化
        d["vd"] = d["rv_hat"] * np.sqrt(23.0)
        out["rv15x"] = d.groupby("date")["vd"].median()
    return out


def main() -> None:
    legs = pd.read_parquet(OUT / "legs5_all.parquet")
    r0 = legs["trend"].loc[W0:W1].dropna()
    V = {k: v.reindex(r0.index.union(v.index)).ffill().reindex(r0.index)
         for k, v in vol_index().items()}
    say(f"[trend] {len(r0)} 天；原始：{json.dumps({k: round(v, 2) for k, v in perf(r0).items() if isinstance(v, float)}, ensure_ascii=False)}")

    rows = []
    for k, v in V.items():
        v = v.dropna()
        if len(v) < 40:
            continue
        idx = v.index.intersection(r0.index)
        base = perf(r0.loc[idx], f"原始 · {k} 窗口")
        f = (v.median() / v).clip(*CAP).shift(1).reindex(idx).fillna(1.0)
        sc = perf(r0.loc[idx] * f, f"缩放 · {k}")
        ic = float(np.corrcoef(np.log(v.loc[idx].iloc[:-1].clip(lower=1e-6)),
                               np.log(r0.loc[idx].abs().iloc[1:].clip(lower=1e-9)))[0, 1])
        rows += [base, sc]
        say(f"[{k}] 窗口 {idx.min().date()}~{idx.max().date()} {len(idx)} 天；"
            f"factor 中位 {float(f.median()):.2f} 区间 {float(f.min()):.2f}~{float(f.max()):.2f}；"
            f"IC(预测波动, 次日|收益|) {ic:+.3f}")

    # 共同窗口（三个源都有数据的日期）
    common = None
    for v in V.values():
        idx = v.dropna().index
        common = idx if common is None else common.intersection(idx)
    if common is not None and len(common) > 40:
        rows.append(perf(r0.loc[common], f"原始 · 共同窗口"))
        for k, v in V.items():
            f = (v.median() / v).clip(*CAP).shift(1).reindex(common).fillna(1.0)
            rows.append(perf(r0.loc[common] * f, f"缩放 · {k}（共同窗口）"))
        say(f"[共同窗口] {common.min().date()}~{common.max().date()} {len(common)} 天")

    S = pd.DataFrame(rows)
    S.to_csv(OUT / "overnight_scale.csv", index=False, encoding="utf-8-sig")
    say(S.round(2).to_string(index=False))

    # 只做「减仓」的版本（f<=1）
    rows2 = []
    for k, v in V.items():
        v = v.dropna()
        if len(v) < 40:
            continue
        idx = v.index.intersection(r0.index)
        rows2.append(perf(r0.loc[idx], f"原始 · {k}"))
        f = (v.median() / v).clip(0.4, 1.0).shift(1).reindex(idx).fillna(1.0)
        rows2.append(perf(r0.loc[idx] * f, f"只减仓 · {k}"))
    S2 = pd.DataFrame(rows2)
    S2.to_csv(OUT / "overnight_scale_cutonly.csv", index=False, encoding="utf-8-sig")
    say(S2.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
