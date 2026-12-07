"""按“趋势/震荡互补 + 套利压舱”思路做最优组合与验证。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import extend as E

OUT = E.OUT
CAP = 10_000_000.0


def perf(x: pd.Series) -> dict:
    eq = CAP + x.cumsum()
    r = x / eq.shift(1).fillna(CAP)
    n = len(x)
    ann = (eq.iloc[-1] / CAP) ** (252 / n) - 1
    dd = (eq / eq.cummax() - 1).min()
    if isinstance(x.index, pd.DatetimeIndex):
        m = x.resample("ME").sum() / CAP
    else:
        m = pd.Series(x.to_numpy()).groupby(np.arange(len(x)) // 21).sum() / CAP
    return dict(ann=float(ann), vol=float(r.std() * np.sqrt(252)),
                sharpe=float(r.mean() / r.std() * np.sqrt(252)),
                dd=float(dd), calmar=float(ann / abs(dd)) if dd < 0 else np.nan,
                total=float(eq.iloc[-1] / CAP - 1),
                month_win=float((m > 0).mean()), worst_month=float(m.min()),
                best_month=float(m.max()))


def regime_table(j: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    m = pd.read_parquet(E.D.ROOT / "db" / "tables" / "main_close.parquet",
                        columns=["date", "prod", "ret", "adj_close", "oi"])
    m["date"] = pd.to_datetime(m["date"])
    m = m[(m["date"] >= "2021-01-01") & m.ret.notna() & m.adj_close.notna() & (m.oi > 0)]
    r = m.pivot_table(index="date", columns="prod", values="ret", aggfunc="last")
    idx = (1 + r.fillna(0)).cumprod().mean(axis=1)
    eff = (idx.diff(60).abs() / idx.diff().abs().rolling(60).sum()).reindex(j.index).ffill()
    mon = j.resample("ME").sum()
    effm = eff.resample("ME").mean()
    q = effm.quantile([0.33, 0.67])
    lab = pd.Series("mid", index=effm.index)
    lab[effm <= q.iloc[0]] = "chop"
    lab[effm >= q.iloc[1]] = "trend"
    rows = []
    for name in ["chop", "mid", "trend"]:
        x = mon[lab == name]
        for col, cn in [("fut", "期货趋势"), ("sv", "期权卖方"), ("arb", "严格套利")]:
            s = x[col] / CAP
            rows.append(dict(区间={"chop": "震荡", "mid": "中性", "trend": "趋势"}[name], 腿=cn,
                             月数=len(s), 月均万=float(x[col].mean() / 1e4),
                             年化=float(s.mean() * 12), 波动=float(s.std() * np.sqrt(12)),
                             夏普=float(s.mean() / s.std() * np.sqrt(12)) if s.std() else np.nan,
                             胜率=float((s > 0).mean())))
    T = pd.DataFrame(rows)
    corr = {name: float(mon[lab == name]["fut"].corr(mon[lab == name]["sv"]))
            for name in ["chop", "mid", "trend"]}
    return T, lab, pd.Series(corr), effm


def main() -> None:
    d = E.load_all()
    j = pd.concat([d["sv"], d["fut"], d["arb"]], axis=1, sort=True).dropna().loc["2022-01-04":"2026-10-30"]
    je = pd.concat([d["off"], d["fut"], d["arb"]], axis=1, sort=True).dropna().loc["2022-01-04":"2026-10-30"]
    jext = pd.concat([d["sv"], d["fut"], d["arb"]], axis=1, sort=True).dropna().loc["2021-09-28":"2026-10-30"]

    # 风险平价（全历史逆波动率，arb 上限 25%）
    vol = jext.rolling(60, min_periods=20).std()
    raw = 1 / vol.replace(0, np.nan)
    caps = pd.Series({"sv": 0.60, "fut": 0.40, "arb": 0.25})
    W = []
    for _, row in raw.iterrows():
        w = row / row.sum()
        for _ in range(10):
            over = w[w > caps]
            if over.empty:
                break
            excess = (over - caps[over.index]).sum()
            w[over.index] = caps[over.index]
            rest = w[w < caps]
            w[rest.index] = rest + excess * rest / rest.sum()
        W.append(w / w.sum())
    W = pd.DataFrame(W, index=raw.index).shift(1).fillna(1 / 3)
    rp_cap = (W * jext).sum(axis=1).loc[j.index]
    # 不加上限的 RP（理论）
    Wr = raw.div(raw.sum(axis=1), axis=0).shift(1).fillna(1 / 3)
    rp_all = (Wr * jext).sum(axis=1).loc[j.index]

    combos = {
        "minDD 50/25/25": 0.50 * j.sv + 0.25 * j.fut + 0.25 * j.arb,
        "balanced 50/30/20": 0.50 * j.sv + 0.30 * j.fut + 0.20 * j.arb,
        "return 50/35/15": 0.50 * j.sv + 0.35 * j.fut + 0.15 * j.arb,
        "minDD 1.4x": 1.4 * (0.50 * j.sv + 0.25 * j.fut + 0.25 * j.arb),
        "balanced 1.5x": 1.5 * (0.50 * j.sv + 0.30 * j.fut + 0.20 * j.arb),
        "enhanced 50/30/20": 0.50 * je.off + 0.30 * je.fut + 0.20 * je.arb,
        "enhanced 1.5x": 1.5 * (0.50 * je.off + 0.30 * je.fut + 0.20 * je.arb),
        "RP cap 60/40/25": rp_cap,
        "RP uncap": rp_all,
    }
    rows = []
    for name, p in combos.items():
        q = perf(p)
        rows.append(dict(组合=name, **q))
    # 震荡/趋势切换（R3，已证伪，作对照）
    T, lab, corr, effm = regime_table(jext)
    lab_next = lab.shift(1)
    w = pd.DataFrame(0.0, index=jext.index, columns=["sv", "fut", "arb"])
    for dt, r in lab_next.items():
        per = pd.Period(dt, freq="M")
        mask = (jext.index.year == per.year) & (jext.index.month == per.month)
        ww = {"chop": (0.55, 0.25, 0.20), "mid": (0.50, 0.30, 0.20),
              "trend": (0.40, 0.45, 0.15)}.get(r, (0.5, 0.3, 0.2))
        w.loc[mask, "sv"] = ww[0]
        w.loc[mask, "fut"] = ww[1]
        w.loc[mask, "arb"] = ww[2]
    regime_p = (w["sv"] * jext.sv + w["fut"] * jext.fut + w["arb"] * jext.arb).loc[j.index]
    combos["regime switch (R3)"] = regime_p
    q = perf(regime_p)
    rows.append(dict(组合="regime switch (R3)", **q))

    S = pd.DataFrame(rows)
    S.to_csv(OUT / "optimal_summary.csv", index=False, encoding="utf-8-sig")
    _d = pd.DataFrame(combos)
    _d.index.name = "date"
    _d.to_csv(OUT / "optimal_daily.csv", encoding="utf-8-sig")
    T.to_csv(OUT / "regime_conditional.csv", index=False, encoding="utf-8-sig")
    mon = jext.resample("ME").sum() / CAP
    mon["eff"] = effm.reindex(mon.index)
    mon["regime"] = lab.reindex(mon.index)
    mon.to_csv(OUT / "regime_monthly.csv", encoding="utf-8-sig")
    corr.rename("corr").to_csv(OUT / "regime_corr.csv", encoding="utf-8-sig")

    # 分年（minDD / balanced / enhanced）
    yr = []
    for name in ["minDD 50/25/25", "balanced 50/30/20", "enhanced 50/30/20"]:
        p = combos[name]
        eq = CAP + p.cumsum()
        prev = CAP
        for y, g in eq.groupby(eq.index.year):
            yr.append(dict(组合=name, 年份=int(y), 收益=float(g.iloc[-1] / prev - 1),
                           回撤=float((g / g.cummax() - 1).min())))
            prev = g.iloc[-1]
    pd.DataFrame(yr).to_csv(OUT / "optimal_yearly.csv", index=False, encoding="utf-8-sig")

    # Bootstrap（3 年、5 日块）minDD 与 enhanced
    rng = np.random.default_rng(13)
    boot = []
    for name in ["minDD 50/25/25", "balanced 50/30/20", "enhanced 50/30/20"]:
        arr = combos[name].to_numpy()
        n, block = 756, 5
        nb = int(np.ceil(n / block))
        for _ in range(600):
            st = rng.integers(0, len(arr) - block, size=nb)
            draw = np.concatenate([arr[s:s + block] for s in st])[:n]
            q = perf(pd.Series(draw))
            boot.append(dict(组合=name, ann=q["ann"], dd=q["dd"], calmar=q["calmar"]))
    pd.DataFrame(boot).to_csv(OUT / "optimal_bootstrap.csv", index=False, encoding="utf-8-sig")

    print(S.round(4).to_string(index=False))
    print(T.round(3).to_string(index=False))
    print("corr", corr.round(3).to_dict())


if __name__ == "__main__":
    main()
