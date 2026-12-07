"""终版组合：把六条腿拼成一本可以交付的账（2026-12-05）。

腿与来源
    sv     期权卖方        portfolio/out/legs5_all.parquet['sv']（真账本 sv_exec）
    arb    期权套利        legs5_all['arb']（arb/out/daily_cr.parquet）
    cs     中证1000增强    legs5_all['cs']（buf80 时点成分 + IM β 对冲）
    trend  商品趋势        **板块等风险**（portfolio.sector_trend.build(mode="sector")）
    volL   买跨式          portfolio/out/vol_long_full_daily.parquet['iv09']（归一到 2.2% 波动）
    spread 国债价差 T-TS   portfolio/out/spread_legs.parquet['T-TS']

资金层
    k = min(6%/组合1x波动, 70%/1x占用, 卖方30%上限, 套利65%上限, 75%硬顶)
    闲置现金按 1.5%/年
产出
    portfolio/out/final/*.csv|json
用法
    python -X utf8 -m portfolio.final_portfolio
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portfolio.trend_top10 import load as trend_load, marks_of  # noqa: E402
from portfolio.sector_trend import build as sector_build  # noqa: E402

OUT = BASE / "portfolio" / "out"
F = OUT / "final"
F.mkdir(parents=True, exist_ok=True)
ANN = 252

WEIGHTS = {"sv": 0.55, "arb": 0.10, "cs": 0.10, "trend": 0.10, "volL": 0.10, "spread": 0.05}
MARGIN = {"sv": 0.25, "arb": 0.29, "cs": 1.14, "trend": 0.12, "volL": 0.00, "spread": 0.05}
CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "中证1000增强", "trend": "商品趋势",
      "volL": "买跨式保险", "spread": "国债价差"}
VOC = {"sv": 0.30, "arb": 0.65, "cs": 0.00, "trend": 0.00, "volL": 0.00, "spread": 0.00}
VOLCAP, TARGET, HARD, SVCAP, ARBCAP, CASH = 0.06, 0.70, 0.75, 0.30, 0.65, 0.015
CAPITAL = 11_000_000


def say(*a):
    print(*a, flush=True)


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna().astype(float)
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    vol = float(r.std() * np.sqrt(ANN))
    yr = (1 + r).groupby(r.index.year).prod() - 1
    wk = (1 + r).groupby([r.index.year, r.index.isocalendar().week]).prod() - 1
    mon = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd < 0 else np.nan,
                sharpe=cagr / vol if vol > 0 else np.nan,
                win_day=float((r > 0).mean() * 100),
                win_month=float((mon > 0).mean() * 100),
                worst_day=float(r.min() * 100), best_day=float(r.max() * 100),
                yearly={int(k): float(v * 100) for k, v in yr.items()},
                days=int(len(r)))


def main() -> None:
    L5 = pd.read_parquet(OUT / "legs5_all.parquet")
    L5.index = pd.to_datetime(L5.index)
    idx = L5.index

    pnl, px, _ = trend_load()
    marks = [d for d in marks_of(pnl.index) if d >= pd.Timestamp("2022-01-01")]
    trend = sector_build(pnl, px, marks, mode="sector").reindex(idx)
    trend.to_frame("trend").to_parquet(OUT / "legs_trend_sector.parquet")

    raw = pd.read_parquet(OUT / "vol_long_full_daily.parquet")["iv09"].reindex(idx).fillna(0.0)
    volL = raw * (L5["volL"].std() / raw.std())
    spread = pd.read_parquet(OUT / "spread_legs.parquet")["T-TS"].reindex(idx).fillna(0.0)

    X = pd.DataFrame({"sv": L5["sv"], "arb": L5["arb"], "cs": L5["cs"],
                      "trend": trend, "volL": volL, "spread": spread}).dropna()
    X.to_parquet(F / "legs_final.parquet")
    say(f"[legs] {X.shape} {X.index.min().date()}~{X.index.max().date()}")

    w = pd.Series(WEIGHTS, dtype=float)
    r1 = sum(X[k] * w[k] for k in w.index)                      # 1x 组合
    vol1 = float(r1.std() * np.sqrt(ANN))
    occ1 = float(sum(WEIGHTS[k] * MARGIN[k] for k in WEIGHTS))
    k = min(VOLCAP / vol1, TARGET / occ1,
            SVCAP / (WEIGHTS["sv"] * MARGIN["sv"]),
            ARBCAP / (WEIGHTS["arb"] * MARGIN["arb"]), HARD / occ1)
    occ = k * occ1
    rk = r1 * k + (1 - min(occ, 1)) * CASH / ANN
    eq = (1 + rk).cumprod() * CAPITAL

    # 风险贡献（Euler）
    rc = {}
    for leg in w.index:
        rc[leg] = float(np.cov(X[leg], r1)[0, 1] * w[leg])
    tot = sum(rc.values())
    rc = {k2: v / tot * 100 for k2, v in rc.items()}

    # 保证金明细（按资金）
    marg = {leg: WEIGHTS[leg] * MARGIN[leg] for leg in w.index}

    # 各腿单独指标（1x）
    legstat = {leg: perf(X[leg]) for leg in w.index}
    corr = X.corr()

    # 逐年/逐月
    yearly = (1 + rk).groupby(rk.index.year).prod() - 1
    monthly = (1 + rk).groupby([rk.index.year, rk.index.month]).prod() - 1
    roll12 = (1 + rk).rolling(252).apply(np.prod, raw=True) - 1

    # 回撤水线
    nav = (1 + rk).cumprod()
    dd = nav / nav.cummax() - 1
    ddm = dd.min()
    ddm_date = dd.idxmin()
    peak_date = nav.loc[:ddm_date].idxmax()

    out = dict(
        weights=WEIGHTS, margin_rate=MARGIN, risk_contrib=rc, margin_use=marg,
        k=round(k, 3), occ1=round(occ1 * 100, 2), occ=round(occ * 100, 2),
        vol1=round(vol1 * 100, 2), cash_yield=CASH,
        capital=CAPITAL, end_value=float(eq.iloc[-1]),
        window=[str(X.index.min().date()), str(X.index.max().date())],
        portfolio=perf(rk), legs=legstat,
        corr=corr.round(3).to_dict(),
        yearly={int(k2): round(float(v) * 100, 2) for k2, v in yearly.items()},
        monthly={f"{y}-{m:02d}": round(float(v) * 100, 2) for (y, m), v in monthly.items()},
        roll12_min=round(float(roll12.min()) * 100, 2), roll12_max=round(float(roll12.max()) * 100, 2),
        roll12_last=round(float(roll12.iloc[-1]) * 100, 2),
        dd=dict(min=round(float(ddm) * 100, 2), date=str(ddm_date.date()), peak=str(peak_date.date())),
        constraints=dict(vol_cap=VOLCAP, target=TARGET, hard=HARD, sv_cap=SVCAP, arb_cap=ARBCAP,
                         binding=("卖方30%" if k == SVCAP / (WEIGHTS["sv"] * MARGIN["sv"]) else
                                  "占用70%" if k == TARGET / occ1 else "波动6%")),
    )
    (F / "final_portfolio.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    X.to_csv(F / "legs_final.csv", encoding="utf-8-sig")
    pd.DataFrame({"ret": rk, "nav": nav, "dd": dd}).to_csv(F / "portfolio_daily.csv", encoding="utf-8-sig")

    say(f"[1x] 波动 {vol1 * 100:.2f}%  占用 {occ1 * 100:.1f}%")
    say(f"[k] {k:.3f}（受限：{out['constraints']['binding']}）  占用 {occ * 100:.1f}%")
    p = out["portfolio"]
    say(f"[组合] 年化 {p['cagr']:.2f}%  波动 {p['vol']:.2f}%  MDD {p['mdd']:.2f}%  Calmar {p['calmar']:.2f}  "
        f"Sharpe {p['sharpe']:.2f}  月胜率 {p['win_month']:.1f}%")
    say(f"[资金] {CAPITAL/1e4:.0f} 万 → {eq.iloc[-1]/1e4:.1f} 万")
    say(f"[风险贡献] " + " / ".join(f"{CN[k2]} {v:.1f}%" for k2, v in sorted(rc.items(), key=lambda x: -x[1])))
    say(f"[逐年] {out['yearly']}")
    say(f"-> {F}")


if __name__ == "__main__":
    main()
