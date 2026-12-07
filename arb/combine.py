"""把严格套利账本与现有卖方波动账本组合，做 Calmar / 回撤优化。

- 固定配置：80% 套利 + 20% 卖波动（全期，1.25× 规模，保证金峰值 ~62%）
- Walk-forward：每年用过去 252 天选权重（套利权重下限 20%），样本外 2023-2026
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C

CAP = 10_000_000.0
OUT = C.OUT / "combine"
OUT.mkdir(parents=True, exist_ok=True)


def load() -> pd.DataFrame:
    arb = pd.read_parquet(C.OUT / "daily_cr.parquet")
    sv = pd.read_csv(C.ROOT / "execution" / "out" / "paper_c1" / "equity_daily.csv",
                     parse_dates=["date"]).set_index("date")
    j = pd.concat([
        arb[["pnl", "margin"]].rename(columns={"pnl": "arb", "margin": "arb_m"}),
        sv[["pnl", "margin"]].rename(columns={"pnl": "sv", "margin": "sv_m"}),
    ], axis=1).dropna()
    return j


def perf(x: pd.Series) -> dict:
    eq = CAP + x.cumsum()
    r = x / eq.shift(1).fillna(CAP)
    n = len(x)
    ann = (eq.iloc[-1] / CAP) ** (252 / n) - 1
    vol = r.std() * np.sqrt(252)
    dd = (eq / eq.cummax() - 1).min()
    return dict(days=int(n), total=float(eq.iloc[-1] / CAP - 1), ann=float(ann),
                vol=float(vol), sharpe=float(r.mean() / r.std() * np.sqrt(252)),
                dd=float(dd), calmar=float(ann / abs(dd)) if dd < 0 else np.nan,
                win_days=float((r > 0).mean()))


def best_w(train: pd.DataFrame, lo: float = 0.2) -> float:
    best = (-9.0, lo)
    for w in np.arange(lo, 1.001, 0.05):
        p = w * train["arb"] + (1 - w) * train["sv"]
        c = perf(p)["calmar"]
        if c > best[0]:
            best = (c, float(w))
    return best[1]


def main() -> None:
    j = load()
    rows = []
    # 单账本
    for name, series in [("套利", j["arb"]), ("卖波动", j["sv"])]:
        p = perf(series)
        rows.append(dict(组合=name, 年化=p["ann"], 波动=p["vol"], 夏普=p["sharpe"],
                         最大回撤=p["dd"], Calmar=p["calmar"], 累计=p["total"]))
    # 固定 80/20
    fixed = 0.85 * j["arb"] + 0.15 * j["sv"]
    fm = 0.85 * j["arb_m"] + 0.15 * j["sv_m"]
    p = perf(fixed)
    rows.append(dict(组合="85% 套利 + 15% 卖波动", 年化=p["ann"], 波动=p["vol"],
                     夏普=p["sharpe"], 最大回撤=p["dd"], Calmar=p["calmar"], 累计=p["total"]))
    # walk-forward（下限 20%）
    w = pd.Series(0.5, index=j.index)
    ws = {}
    for y in [2023, 2024, 2025, 2026]:
        test = j[j.index.year == y]
        train = j[(j.index < test.index.min())
                  & (j.index >= test.index.min() - pd.Timedelta(days=365))]
        ww = best_w(train)
        w.loc[test.index] = ww
        ws[y] = ww
    combo_wf = w * j["arb"] + (1 - w) * j["sv"]
    m_wf = w * j["arb_m"] + (1 - w) * j["sv_m"]
    oos = combo_wf[combo_wf.index.year >= 2023]
    oos_m = m_wf[m_wf.index >= oos.index.min()]
    p = perf(oos)
    rows.append(dict(组合="Walk-forward（2023-2026 OOS）", 年化=p["ann"], 波动=p["vol"],
                     夏普=p["sharpe"], 最大回撤=p["dd"], Calmar=p["calmar"], 累计=p["total"]))

    # 规模版本（保证金峰值控制在 ~62%）
    fixed125 = 1.15 * fixed
    fixed125_m = 1.15 * fm
    p125 = perf(fixed125)
    oos15 = 1.5 * oos
    oos15_m = 1.5 * oos_m
    p_oos15 = perf(oos15)
    rows.append(dict(组合="固定 85/15 ×1.15", 年化=p125["ann"], 波动=p125["vol"],
                     夏普=p125["sharpe"], 最大回撤=p125["dd"], Calmar=p125["calmar"],
                     累计=p125["total"]))
    rows.append(dict(组合="WF ×1.5（OOS）", 年化=p_oos15["ann"], 波动=p_oos15["vol"],
                     夏普=p_oos15["sharpe"], 最大回撤=p_oos15["dd"], Calmar=p_oos15["calmar"],
                     累计=p_oos15["total"]))

    # 与官方 final_system 日损益组合（研究口径，未接执行层）
    import pickle
    fs = pickle.load(open(C.ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    off = fs["res"]["base"]["r"]["pnl"]
    off = off.loc[pd.Timestamp("2022-01-04"):pd.Timestamp("2026-10-30")]
    jj = pd.concat([off.rename("off"), j["arb"]], axis=1).dropna()
    off_rows = []
    for w in np.arange(0, 0.51, 0.05):
        p = (1 - w) * jj["off"] + w * jj["arb"]
        q = perf(p)
        off_rows.append(dict(w=float(w), ann=q["ann"], vol=q["vol"], sharpe=q["sharpe"],
                             dd=q["dd"], calmar=q["calmar"], total=q["total"]))
    off_frontier = pd.DataFrame(off_rows)
    off_frontier.to_csv(OUT / "official_frontier.csv", index=False, encoding="utf-8-sig")
    for w in (0.2, 0.3, 0.4):
        q = perf((1 - w) * jj["off"] + w * jj["arb"])
        rows.append(dict(组合=f"官方 final_system + {int(w*100)}% 套利",
                         年化=q["ann"], 波动=q["vol"], 夏普=q["sharpe"],
                         最大回撤=q["dd"], Calmar=q["calmar"], 累计=q["total"]))

    # 年化分年
    yearly = (combo_wf.groupby(combo_wf.index.year).sum() / CAP).rename("WF")
    yearly = pd.concat([yearly,
                        (fixed.groupby(fixed.index.year).sum() / CAP).rename("固定85/15"),
                        (j["arb"].groupby(j["arb"].index.year).sum() / CAP).rename("套利"),
                        (j["sv"].groupby(j["sv"].index.year).sum() / CAP).rename("卖波动")],
                       axis=1)

    # 保存
    daily = pd.DataFrame({
        "arb": j["arb"], "sv": j["sv"], "fixed": fixed,
        "wf": combo_wf, "w": w,
        "fixed_m": fm, "wf_m": m_wf,
    })
    daily.to_csv(OUT / "daily.csv", encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    yearly.to_csv(OUT / "yearly.csv", encoding="utf-8-sig")
    summary = dict(
        rows=rows, weights={str(k): v for k, v in ws.items()},
        corr_daily=float(j["arb"].corr(j["sv"])),
        corr_monthly=float(j["arb"].resample("ME").sum().corr(j["sv"].resample("ME").sum())),
        fixed_margin_max=float(fm.max() / CAP),
        fixed125_margin_max=float(fixed125_m.max() / CAP),
        wf_margin_max=float(m_wf.max() / CAP),
        oos15_margin_max=float(oos15_m.max() / CAP),
        oos_start=str(oos.index.min().date()),
        oos_end=str(oos.index.max().date()),
        corr_official=float(jj["off"].corr(jj["arb"])),
        official_frontier=off_frontier.to_dict(orient="records"),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                 default=float), encoding="utf-8")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("weights", ws)
    print("corr", summary["corr_daily"], summary["corr_monthly"])
    print("margin max fixed", summary["fixed_margin_max"], "wf", summary["wf_margin_max"])


if __name__ == "__main__":
    main()
