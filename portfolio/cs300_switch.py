"""四腿组合重算：把 cs 腿换成「沪深300 + dslope5」（2026-12-06）。

四腿 = 期权卖方 sv / 期权套利 arb / 股指对冲 cs / 商品趋势 trend
    对照 A：cs = 旧版（中证1000 buf80 + IM 对冲，legs5_all['cs']）
    对照 B：cs = 新版（沪深300 + dslope5 + IF 对冲，月度）
    对照 C：cs = 新版（同上，触发式 −0.5%）
    另外给「六腿终版」里替换 cs 的结果做参考。

口径
    · 四腿权重：60/15/10/15（终版推荐的四腿配比）与 45/20/10/25（旧版现行）；
    · 样本：2024-07-29~2026-11-18（新版 cs 只有这段），1x 与资金层 k 都算；
    · 资金层：k = min(6%/1x波动, 70%/1x占用, 30%/(卖方权重×25%), 75%/1x占用)，现金 1.5%/年。
产出
    portfolio/out/cs300_switch/*.csv|json
用法
    python -X utf8 -m portfolio.cs300_switch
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
F = OUT / "cs300_switch"
F.mkdir(parents=True, exist_ok=True)
ANN = 252
MARGIN = {"sv": 0.25, "arb": 0.29, "cs": 1.14, "trend": 0.12, "volL": 0.0, "spread": 0.05}
VOLCAP, TARGET, HARD, SVCAP, CASH = 0.06, 0.70, 0.75, 0.30, 0.015


def say(*a):
    print(*a, flush=True)


def perf(r) -> dict:
    r = pd.Series(r).dropna().astype(float)
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    vol = float(r.std() * np.sqrt(ANN))
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd < 0 else np.nan,
                sharpe=cagr / vol if vol > 0 else np.nan,
                yearly={int(k): round(float(v) * 100, 2) for k, v in yr.items()}, days=len(r))


def capital(r: pd.Series, w: dict) -> dict:
    vol = float(r.std() * np.sqrt(ANN))
    occ = sum(w[k] * MARGIN[k] for k in w)
    k = min(VOLCAP / vol, TARGET / occ, SVCAP / (w.get("sv", 0) * MARGIN["sv"]), HARD / occ)
    rr = r * k + (1 - min(k * occ, 1)) * CASH / ANN
    p = perf(rr)
    p.update(k=k, occ=occ * k * 100, occ1=occ * 100)
    return p


def risk_share(R: pd.DataFrame, w: dict) -> dict:
    r = sum(R[k] * w[k] for k in w)
    c = {k: float(np.cov(R[k], r)[0, 1] * w[k]) for k in w}
    t = sum(c.values())
    return {k: round(v / t * 100, 1) for k, v in sorted(c.items(), key=lambda x: -x[1])}


def main() -> None:
    L = pd.read_parquet(OUT / "legs5_all.parquet")
    L.index = pd.to_datetime(L.index)
    trend = pd.read_parquet(OUT / "legs_trend_sector.parquet")["trend"]
    trend.index = pd.to_datetime(trend.index)
    volL = pd.read_parquet(OUT / "vol_long_full_daily.parquet")["iv09"]
    volL.index = pd.to_datetime(volL.index)

    cs = {}
    for m in ("M", "T"):
        d = pd.read_csv(BASE / "cs500/out" / f"cs300_{m}_daily.csv", index_col=0, parse_dates=True)
        cs[f"新·300 dslope5（{'月度' if m == 'M' else '触发'}）"] = d["total"]

    X = pd.DataFrame({"sv": L["sv"], "arb": L["arb"], "cs_old": L["cs"], "trend": trend})
    for k, v in cs.items():
        X[k] = v.reindex(X.index)
    win = X.index[X["新·300 dslope5（月度）"].notna()]
    Xw = X.loc[win].copy()
    say(f"[窗口] {win.min().date()} 至 {win.max().date()}  共 {len(win)} 天")

    combos = {}
    W4 = {"sv": 0.60, "arb": 0.15, "cs": 0.10, "trend": 0.15}
    W4b = {"sv": 0.45, "arb": 0.20, "cs": 0.10, "trend": 0.25}
    for wname, w in (("四腿 60/15/10/15", W4), ("四腿 45/20/10/25", W4b)):
        for cname in ["cs_old"] + list(cs.keys()):
            R = pd.DataFrame({"sv": Xw["sv"], "arb": Xw["arb"], "trend": Xw["trend"],
                              "cs": Xw[cname]}).dropna()
            r1 = sum(R[k] * w[k] for k in w)
            key = f"{wname}｜{cname}"
            combos[key] = dict(weights=w, cs=cname, one_x=perf(r1), cap=capital(r1, w),
                               risk=risk_share(R, w), corr_cs_sv=round(float(R["cs"].corr(R["sv"])), 3))
            p = combos[key]["cap"]
            say(f"[{key}] 1x 年化 {combos[key]['one_x']['cagr']:.2f}% / MDD {combos[key]['one_x']['mdd']:.2f}%"
                f" | k={p['k']:.2f} 占用 {p['occ']:.1f}% 资金 {p['cagr']:.2f}% / {p['mdd']:.2f}%"
                f" / Calmar {p['calmar']:.2f}")

    # 六腿终版：把 cs 换掉
    six = {"sv": 0.55, "arb": 0.10, "cs": 0.10, "trend": 0.10, "volL": 0.10, "spread": 0.05}
    sp = pd.read_parquet(OUT / "spread_legs.parquet")["T-TS"]
    sp.index = pd.to_datetime(sp.index)
    X6 = pd.DataFrame({"sv": Xw["sv"], "arb": Xw["arb"], "trend": Xw["trend"], "volL": volL.reindex(Xw.index),
                       "spread": sp.reindex(Xw.index).fillna(0.0)})
    sixs = {}
    for cname in ["cs_old"] + list(cs.keys()):
        R = X6.copy()
        R["cs"] = Xw[cname]
        R = R.dropna(subset=["cs"])
        r1 = sum(R[k] * six[k] for k in six)
        sixs[cname] = dict(one_x=perf(r1), cap=capital(r1, six), risk=risk_share(R, six))
        p = sixs[cname]["cap"]
        say(f"[六腿｜{cname}] 资金 {p['cagr']:.2f}% / MDD {p['mdd']:.2f}% / Calmar {p['calmar']:.2f}")

    # 净值
    navs = {}
    for key, v in combos.items():
        R = pd.DataFrame({"sv": Xw["sv"], "arb": Xw["arb"], "trend": Xw["trend"], "cs": Xw[v["cs"]]}).dropna()
        r1 = sum(R[k] * v["weights"][k] for k in v["weights"])
        navs[key] = (1 + r1 * v["cap"]["k"] + (1 - min(v["cap"]["occ"] / 100, 1)) * CASH / ANN).cumprod()
    pd.DataFrame(navs).to_csv(F / "nav_four.csv", encoding="utf-8-sig")
    Xw.to_csv(F / "legs_window.csv", encoding="utf-8-sig")
    (F / "result.json").write_text(json.dumps(dict(window=[str(win.min().date()), str(win.max().date())],
                                                   four=combos, six=sixs), ensure_ascii=False, indent=1), "utf-8")
    say(f"-> {F}")


if __name__ == "__main__":
    main()
