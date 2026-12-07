"""三腿组合：固定权重 + Walk-forward，输出指标/净值/风险贡献。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data as D

OUT = D.OUT
CAP = 10_000_000.0
ANN = 252

PROFILES = {
    "稳健版": dict(base="sv", fixed=(0.50, 0.35, 0.15), bounds=(0.20, 0.70, 0.10, 0.60, 0.05, 0.30)),
    "收益增强版": dict(base="off", fixed=(0.50, 0.35, 0.15), bounds=(0.20, 0.70, 0.10, 0.60, 0.05, 0.30)),
    "执行保守版": dict(base="sv_exec", fixed=(0.30, 0.50, 0.20), bounds=(0.10, 0.50, 0.30, 0.80, 0.05, 0.30)),
}


def perf(x: pd.Series) -> dict:
    eq = CAP + x.cumsum()
    r = x / eq.shift(1).fillna(CAP)
    n = len(x)
    ann = (eq.iloc[-1] / CAP) ** (ANN / n) - 1
    dd = (eq / eq.cummax() - 1).min()
    return dict(days=int(n), total=float(eq.iloc[-1] / CAP - 1), ann=float(ann),
                vol=float(r.std() * np.sqrt(ANN)),
                sharpe=float(r.mean() / r.std() * np.sqrt(ANN)),
                dd=float(dd), calmar=float(ann / abs(dd)) if dd < 0 else np.nan,
                win_days=float((r > 0).mean()))


def yearly(x: pd.Series) -> pd.DataFrame:
    eq = CAP + x.cumsum()
    prev = CAP
    rows = []
    for y, g in eq.groupby(eq.index.year):
        rows.append(dict(year=int(y), ret=float(g.iloc[-1] / prev - 1),
                         pnl=float(g.iloc[-1] - prev),
                         dd=float((g / g.cummax() - 1).min())))
        prev = g.iloc[-1]
    return pd.DataFrame(rows)


def wf(j: pd.DataFrame, base: str, bounds) -> tuple[pd.Series, dict]:
    lo_a, hi_a, lo_b, hi_b, lo_c, hi_c = bounds
    w = pd.Series(np.nan, index=j.index)
    ws = {}
    for y in [2023, 2024, 2025, 2026]:
        test = j[j.index.year == y]
        train = j[(j.index < test.index.min())
                  & (j.index >= test.index.min() - pd.Timedelta(days=365))]
        if len(train) < 120:
            continue
        best = (-9.0, None)
        for a in np.arange(lo_a, hi_a + 1e-9, 0.05):
            for b in np.arange(lo_b, hi_b + 1e-9, 0.05):
                c = 1 - a - b
                if c < lo_c or c > hi_c:
                    continue
                p = a * train[base] + b * train["fut"] + c * train["arb"]
                cal = perf(p)["calmar"]
                if cal > best[0]:
                    best = (cal, (float(a), float(b), float(c)))
        if best[1] is None:
            continue
        ws[y] = best[1]
        w.loc[test.index] = best[1][0]
    w = w.ffill().bfill().fillna(0.0)
    combo = w * j[base] + (1 - w) * 0  # placeholder
    return w, ws


def main() -> None:
    j = D.load()
    daily = pd.DataFrame(index=j.index)
    daily["sv"], daily["off"], daily["sv_exec"] = j["sv"], j["off"], j["sv_exec"]
    daily["fut"], daily["arb"] = j["fut"], j["arb"]

    rows, weights, yearly_rows = [], [], []
    for name, cfg in PROFILES.items():
        base = cfg["base"]
        a, b, c = cfg["fixed"]
        p = a * j[base] + b * j["fut"] + c * j["arb"]
        daily[f"{name}|fixed"] = p
        q = perf(p)
        rows.append(dict(组合=name, 口径="固定", 年化=q["ann"], 波动=q["vol"],
                         夏普=q["sharpe"], 最大回撤=q["dd"], Calmar=q["calmar"],
                         累计=q["total"]))
        # WF
        w, ws = wf(j, base, cfg["bounds"])
        # 用按年设定权重重放
        comp = pd.Series(0.0, index=j.index)
        for y, ww in ws.items():
            idx = j.index[j.index.year == y]
            comp.loc[idx] = ww[0] * j.loc[idx, base] + ww[1] * j.loc[idx, "fut"] + ww[2] * j.loc[idx, "arb"]
        # 2022 用固定权重
        idx22 = j.index[j.index.year == 2022]
        comp.loc[idx22] = a * j.loc[idx22, base] + b * j.loc[idx22, "fut"] + c * j.loc[idx22, "arb"]
        daily[f"{name}|wf"] = comp
        qf = perf(comp[comp.index.year >= 2023])
        rows.append(dict(组合=name, 口径="Walk-forward OOS 2023-2026", 年化=qf["ann"],
                         波动=qf["vol"], 夏普=qf["sharpe"], 最大回撤=qf["dd"],
                         Calmar=qf["calmar"], 累计=qf["total"]))
        for y, ww in ws.items():
            weights.append(dict(组合=name, 年份=y, 期权=ww[0], 期货=ww[1], 套利=ww[2]))
        yd = yearly(p)
        for r in yd.itertuples(index=False):
            yearly_rows.append(dict(组合=name, 年份=r.year, 收益=r.ret, 回撤=r.dd))

    # 双口径对照（P0）：同一套权重、同一段样本，只换卖方腿的成交口径
    dual = []
    for name, cfg in PROFILES.items():
        a, b, c = cfg["fixed"]
        for base, lab in [("sv", "研究口径（结算价成交）"),
                          ("sv_exec", "可执行口径（t+1 收盘+滑点）")]:
            p = a * j[base] + b * j["fut"] + c * j["arb"]
            q = perf(p)
            dual.append(dict(组合=name, 口径=lab, 年化=q["ann"], 波动=q["vol"],
                             夏普=q["sharpe"], 最大回撤=q["dd"], Calmar=q["calmar"],
                             累计=q["total"]))
    pd.DataFrame(dual).to_csv(OUT / "dual_caliber.csv", index=False, encoding="utf-8-sig")
    print()
    print("== 双口径（默认以可执行口径做决策）")
    print(pd.DataFrame(dual).round(4).to_string(index=False))

    # 单腿
    for col, lab in [("sv", "期权卖方（pure）"), ("off", "期权多策略（official）"),
                     ("sv_exec", "期权卖方（execution）"), ("fut", "期货趋势"),
                     ("arb", "严格套利")]:
        q = perf(j[col])
        rows.append(dict(组合=lab, 口径="单腿", 年化=q["ann"], 波动=q["vol"],
                         夏普=q["sharpe"], 最大回撤=q["dd"], Calmar=q["calmar"],
                         累计=q["total"]))

    # 相关/风险贡献（稳健版固定）
    corr = j[["sv", "off", "sv_exec", "fut", "arb"]].corr()
    a, b, c = PROFILES["稳健版"]["fixed"]
    port = a * j["sv"] + b * j["fut"] + c * j["arb"]
    rc = {}
    wmap = {"sv": a, "fut": b, "arb": c}
    for col in ("sv", "fut", "arb"):
        rc[col] = float(wmap[col] * np.cov(j[col], port)[0, 1] / np.var(port) * 100)
    # 产品贡献
    sp = D.sv_products()
    prod = sp.sum().sort_values(ascending=False).rename("pnl")
    prod = pd.DataFrame({"prod": prod.index, "pnl": prod.values})
    prod["pnl"] = prod["pnl"] / 1e4
    # 期货池选择
    pools = D.fut_pools()

    daily.to_csv(OUT / "daily.csv", encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(weights).to_csv(OUT / "weights.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(yearly_rows).to_csv(OUT / "yearly.csv", index=False, encoding="utf-8-sig")
    corr.to_csv(OUT / "corr.csv", encoding="utf-8-sig")
    prod.to_csv(OUT / "product.csv", index=False, encoding="utf-8-sig")
    pools.to_csv(OUT / "fut_pools.csv", index=False, encoding="utf-8-sig")
    summary = dict(rows=rows, risk_contrib=rc,
                   corr={k: {kk: float(vv) for kk, vv in v.items()} for k, v in corr.items()},
                   fixed_margin=None)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                 default=float), encoding="utf-8")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("risk contrib", rc)
    print(prod.head(8).to_string(index=False))
    print(pools.head(5)[["name", "ann", "dd", "calmar"]].to_string(index=False))


if __name__ == "__main__":
    main()
