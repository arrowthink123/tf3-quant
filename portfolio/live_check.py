"""多腿组合「历史净值 + 实盘衰减」体检（2026-12-07）。

回答四个问题
    ① 帕累托前沿（Calmar 3.2~3.5）算不算好 → 对比公开基准 + 样本长度；
    ② 实盘一般掉多少 → 分腿打折（已验证腿少打、paper 腿多打）；
    ③ 历史净值曲线长什么样 → 分年 / 回撤 / 滚动 12 个月；
    ④ 资金用到合理水平，年化能到多少 → 三档 × 三种打折情景。
产出
    portfolio/out/live_check/*.csv|json|png
用法
    .venv\\Scripts\\python.exe -X utf8 portfolio\\live_check.py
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
F = OUT / "live_check"
F.mkdir(parents=True, exist_ok=True)
ANN = 252
D = pd.concat([pd.read_parquet(OUT / "legs5_all.parquet"),
               pd.read_parquet(OUT / "spread_legs.parquet")[["T-TS"]]], axis=1, sort=True)
MARG = {"sv": 0.25, "arb": 0.29, "cs": 1.14, "trend": 0.12, "volL": 0.0, "T-TS": 0.05}
CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "中证1000", "trend": "商品趋势",
      "volL": "买跨式", "T-TS": "国债价差"}
PORT = {
    "终版六腿 55/10/10/10/10/5": dict(sv=0.55, arb=0.10, cs=0.10, trend=0.10, volL=0.10, **{"T-TS": 0.05}),
    "四腿最优 60/20/10/10": dict(sv=0.60, arb=0.20, cs=0.10, trend=0.10),
    "均衡+价差 45/25/10/15/5": dict(sv=0.45, arb=0.25, cs=0.10, trend=0.15, **{"T-TS": 0.05}),
}
# 实盘打折（保守）：已验证多年的少打，paper 腿多打
HAIRCUT = {
    "mild": dict(sv=0.85, arb=0.70, cs=0.80, trend=0.85, volL=0.70, **{"T-TS": 0.70}),
    "base": dict(sv=0.70, arb=0.50, cs=0.65, trend=0.75, volL=0.50, **{"T-TS": 0.50}),
    "harsh": dict(sv=0.50, arb=0.30, cs=0.45, trend=0.60, volL=0.30, **{"T-TS": 0.30}),
}


def say(*a):
    print(*a, flush=True)


def perf(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    sd = float(r.std() * np.sqrt(ANN))
    return dict(n=len(r), cagr=cagr * 100, vol=sd * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=r.mean() / r.std() * np.sqrt(ANN), worst_day=float(r.min() * 100),
                hit=float((r > 0).mean() * 100))


def k_of(w: dict, vol1: float) -> tuple[float, float, str]:
    u = sum(w[k] * MARG[k] for k in w)
    caps = {"vol": 0.06 / (vol1 / 100), "tgt": 0.70 / u, "hard": 0.75 / u}
    if w.get("sv", 0):
        caps["sv"] = 0.30 / (w["sv"] * MARG["sv"])
    if w.get("arb", 0):
        caps["arb"] = 0.65 / (w["arb"] * MARG["arb"])
    return min(caps.values()), u, min(caps, key=caps.get)


def main() -> None:
    rows, curves = [], {}
    for nm, w in PORT.items():
        r1 = sum(w[k] * D[k] for k in w).dropna()
        p = perf(r1)
        k, u, bind = k_of(w, p["vol"])
        for sc in ("none", "mild", "base", "harsh"):
            h = dict.fromkeys(w, 1.0) if sc == "none" else HAIRCUT[sc]
            r = sum(w[k] * h.get(k, 1.0) * D[k] for k in w).dropna()
            rk = r * k
            q = perf(rk)
            rows.append(dict(port=nm, scenario=sc, k=k, usage=k * u * 100, bind=bind,
                             cagr_1x=p["cagr"], **{f"k_{kk}": vv for kk, vv in q.items()},
                             mdd_1x=p["mdd"] * k, vol_1x=p["vol"] * k))
            if sc in ("none", "base"):
                curves[(nm, sc)] = (1 + rk).cumprod()
    T = pd.DataFrame(rows)
    T.to_csv(F / "scenarios.csv", index=False, encoding="utf-8-sig")
    say(T[["port", "scenario", "k", "usage", "cagr_1x", "k_cagr", "k_vol", "k_mdd", "k_calmar", "k_sharpe"]]
        .assign(k_cagr=lambda d: d.k_cagr.round(2), k_vol=lambda d: d.k_vol.round(2),
                k_mdd=lambda d: d.k_mdd.round(2), k_calmar=lambda d: d.k_calmar.round(2),
                k_sharpe=lambda d: d.k_sharpe.round(2), usage=lambda d: d.usage.round(1)).to_string(index=False))

    # 分年 / 回撤细节（终版六腿，无打折 & base 打折）
    w = PORT["终版六腿 55/10/10/10/10/5"]
    r1 = sum(w[k] * D[k] for k in w).dropna()
    k, u, _ = k_of(w, perf(r1)["vol"])
    det = []
    for sc in ("none", "base"):
        h = dict.fromkeys(w, 1.0) if sc == "none" else HAIRCUT[sc]
        r = (sum(w[k] * h.get(k, 1.0) * D[k] for k in w).dropna()) * k
        yr = (1 + r).groupby(r.index.year).prod() - 1
        mth = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
        eq = (1 + r).cumprod()
        dd = eq / eq.cummax() - 1
        roll = (1 + r).rolling(252).apply(np.prod, raw=True) - 1
        det.append(dict(scenario=sc, k=k, years={int(i): float(v * 100) for i, v in yr.items()},
                        worst_month=float(mth.min() * 100), best_month=float(mth.max() * 100),
                        worst_day=float(r.min() * 100), pos_months=float((mth > 0).mean() * 100),
                        mdd=float(dd.min() * 100), mdd_date=str(dd.idxmin().date()),
                        roll_min=float(roll.min() * 100), roll_p5=float(roll.quantile(0.05) * 100),
                        roll_med=float(roll.median() * 100), roll_max=float(roll.max() * 100)))
        curves[(("终版六腿", sc))] = eq
    (F / "detail.json").write_text(json.dumps(det, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for d in det:
        say(f"\n[{d['scenario']}] k={d['k']:.2f} 分年 " +
            " ".join(f"{y}:{v:+.1f}%" for y, v in d["years"].items()))
        say(f"  最差月 {d['worst_month']:.2f}% 正月占比 {d['pos_months']:.0f}% 最大回撤 {d['mdd']:.2f}% "
            f"({d['mdd_date']}) 滚动12月 最差 {d['roll_min']:.1f}% / P5 {d['roll_p5']:.1f}% / 中位 {d['roll_med']:.1f}%")

    # 逐年明细（终版六腿，含 6 条腿各自的 1x 收益）
    yr = (1 + D).groupby(D.index.year).prod() - 1
    yr.to_csv(F / "legs_yearly.csv", encoding="utf-8-sig")
    say("\n[各腿分年 1x]")
    say((yr * 100).round(2).to_string())

    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), gridspec_kw=dict(height_ratios=[2, 1]))
    for nm, sc, c, lw in (("终版六腿", "none", "#1d4ed8", 1.6), ("终版六腿", "base", "#c0392b", 1.6),
                          ("四腿最优 60/20/10/10", "none", "#0f766e", 1.1)):
        kk = ("终版六腿", sc) if nm == "终版六腿" else (nm, "none")
        e = curves[kk]
        ax[0].plot(e.index, e.to_numpy(), lw=lw, color=c,
                   label=f"{nm} · 打折 {sc}" if nm == "终版六腿" else nm)
        ax[1].plot(e.index, (e / e.cummax() - 1).to_numpy() * 100, lw=1.0, color=c)
    ax[0].set_title("多腿组合净值（k 后，2022-09~2026-11）", fontsize=11)
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[1].set_title("回撤（%）", fontsize=10); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(F / "equity.png", dpi=150)
    fig.savefig(BASE / "live_check_equity.png", dpi=150)
    say(f"-> {F}")


if __name__ == "__main__":
    main()
