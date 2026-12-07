"""四腿组合：期权卖方 + 期货趋势 + 期权套利 + 中证1000选股对冲。

口径
    三腿损益：portfolio/out/daily.csv（sv_exec=可执行口径卖方、fut=期货趋势、arb=严格套利，单位：元/1000万本金）
    cs 腿    ：cs1000/out/bt_daily_imp_buf80.parquet（复刻权重、无前视、缓冲带 80% 的日收益）
    共同区间 ：2022-08-31 → 2026-10-30（985 个交易日）
    组合日收益 = Σ w_i × r_i（w 为资金份额；Calmar 与整体资金规模无关，只与混合比例有关）

用法：python -m portfolio.combine4
产出：portfolio/out/legs4.parquet、portfolio/out/combine4.json
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
CS = BASE / "cs1000" / "out"

LEGS = ["sv", "fut", "arb", "cs"]
BASE_CAP = 1e7          # 三腿损益与 cs 收益的基准资金
MARGIN = {"sv": 0.25, "fut": 0.12, "arb": 0.29, "cs": 1.14}   # 每 1 元资金的占用（cs 含全额股票 + 期货保证金）


def say(*a):
    print(*a, flush=True)


def stat(r: pd.Series) -> dict:
    r = r.dropna()
    nav = (1 + r).cumprod()
    tot = float(nav.iloc[-1] - 1)
    yrs = len(r) / 244
    ann = (1 + tot) ** (1 / yrs) - 1
    mdd = float((nav / nav.cummax() - 1).min())
    return {"total": tot, "annual": float(ann), "vol": float(r.std() * np.sqrt(244)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(244)),
            "mdd": mdd, "calmar": float(ann / abs(mdd)),
            "worst_day": float(r.min()), "worst_month": float(
                r.resample("ME").apply(lambda x: (1 + x).prod() - 1).min()),
            "days": int(len(r))}


def load_legs(cs_kind: str = "buf80") -> pd.DataFrame:
    d = pd.read_csv(OUT / "daily.csv", parse_dates=["date"]).set_index("date")
    mapping = {"buf80": "bt_daily_imp_buf80.parquet",
               "base": "bt_daily_rep_pit_model.parquet",
               "blend": "bt_daily_imp_x_m2rv5_buf70.parquet"}
    cs = pd.read_parquet(CS / mapping[cs_kind])["r_tot"]
    idx = d.index.intersection(cs.index)
    df = pd.DataFrame({"sv": d.loc[idx, "sv_exec"] / BASE_CAP,
                       "fut": d.loc[idx, "fut"] / BASE_CAP,
                       "arb": d.loc[idx, "arb"] / BASE_CAP,
                       "cs": cs.loc[idx]})
    return df


def portfolio(legs: pd.DataFrame, w) -> pd.Series:
    return legs.values @ np.asarray(w, float)


def grid_search(legs: pd.DataFrame, step: float = 0.05, min_leg: float = 0.05):
    rows = []
    for a in np.arange(min_leg, 1.01 - 3 * min_leg, step):
        for b in np.arange(min_leg, 1.01 - a - 2 * min_leg, step):
            for c in np.arange(min_leg, 1.01 - a - b - min_leg, step):
                e = round(1 - a - b - c, 4)
                if e < min_leg - 1e-9:
                    continue
                w = np.array([a, b, c, e])
                s = stat(pd.Series(portfolio(legs, w), index=legs.index))
                rows.append({"w": [round(float(x), 4) for x in w], **s})
    rows.sort(key=lambda r: -r["calmar"])
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    legs = load_legs("buf80")
    legs.to_parquet(OUT / "legs4.parquet")

    res = {"period": {"start": str(legs.index.min().date()), "end": str(legs.index.max().date()),
                      "days": int(len(legs))},
           "legs": {c: stat(legs[c]) for c in LEGS},
           "corr": legs.corr().round(4).to_dict()}

    say(f"区间 {res['period']['start']} → {res['period']['end']}  {res['period']['days']} 日")
    for c in LEGS:
        s = res["legs"][c]
        say(f"  {c:4s} 年化 {s['annual']*100:6.2f}%  波动 {s['vol']*100:5.2f}%  "
            f"回撤 {s['mdd']*100:6.2f}%  Calmar {s['calmar']:5.2f}  Sharpe {s['sharpe']:5.2f}")

    # ---- 场景 ----
    scen = {}
    def add(name, w, note=""):
        s = stat(pd.Series(portfolio(legs, w), index=legs.index))
        s["w"] = [round(float(x), 4) for x in w]
        s["note"] = note
        s["margin"] = float(sum(MARGIN[k] * w[i] for i, k in enumerate(LEGS)))
        scen[name] = s
        say(f"  [{name}] 年化 {s['annual']*100:5.2f}% 回撤 {s['mdd']*100:6.2f}% "
            f"Calmar {s['calmar']:5.2f} Sharpe {s['sharpe']:5.2f} 占用 {s['margin']*100:.0f}%")
        return s

    say("\n场景：")
    add("三腿基准 50/35/15", [0.50, 0.35, 0.15, 0.00], "现有三腿（可执行口径）")
    for e in (0.05, 0.10, 0.15, 0.20, 0.25):
        add(f"三腿×{1-e:.0%} + cs {e:.0%}",
            [0.50 * (1 - e), 0.35 * (1 - e), 0.15 * (1 - e), e], "把三腿等比收缩，腾给 cs")
    vol = {c: res["legs"][c]["vol"] for c in LEGS}
    w_rp = np.array([1 / vol[c] for c in LEGS]); w_rp = w_rp / w_rp.sum()
    add("风险平价（按波动倒数）", w_rp, "等风险贡献")
    add("等资金 25%×4", [0.25, 0.25, 0.25, 0.25], "最朴素")
    grid = grid_search(legs)
    best = grid[0]
    add("网格最优 Calmar", best["w"], "样本内最优，含过拟合风险")
    # 稳健网格：限制每条腿 ≥5% 且 cs ≤20%
    robust = [g for g in grid if g["w"][3] <= 0.20]
    add("网格最优（cs≤20%）", robust[0]["w"], "更保守的上界")
    res["scenarios"] = scen
    res["grid_top"] = grid[:20]
    res["grid_robust"] = robust[:10]

    # ---- cs 权重敏感性（三腿等比收缩）----
    sens = []
    for e in np.arange(0, 0.41, 0.05):
        w = np.array([0.50 * (1 - e), 0.35 * (1 - e), 0.15 * (1 - e), e])
        s = stat(pd.Series(portfolio(legs, w), index=legs.index))
        sens.append({"cs_w": float(e), **{k: s[k] for k in ("annual", "vol", "mdd", "calmar", "sharpe")}})
    res["cs_sensitivity"] = sens
    say("\ncs 权重敏感性：")
    for s in sens:
        say(f"  cs {s['cs_w']*100:4.0f}%  年化 {s['annual']*100:5.2f}%  波动 {s['vol']*100:5.2f}%  "
            f"回撤 {s['mdd']*100:6.2f}%  Calmar {s['calmar']:5.2f}")

    # ---- cs 口径敏感性（基准 / 缓冲带 / 缓冲+rev5）----
    alt = {}
    for kind in ("base", "buf80", "blend"):
        l2 = load_legs(kind)
        w = np.array([0.45, 0.315, 0.135, 0.10])
        s = stat(pd.Series(portfolio(l2, w), index=l2.index))
        alt[kind] = {"leg": stat(l2["cs"]), "combo": s}
        say(f"  cs 口径={kind:6s}：cs 腿 年化 {stat(l2['cs'])['annual']*100:5.2f}% "
            f"Calmar {stat(l2['cs'])['calmar']:.2f} → 四腿 年化 {s['annual']*100:5.2f}% "
            f"回撤 {s['mdd']*100:6.2f}% Calmar {s['calmar']:.2f}")
    res["cs_variants"] = alt

    # ---- 分年 ----
    rec = pd.Series(portfolio(legs, [0.45, 0.315, 0.135, 0.10]), index=legs.index)
    yearly = {"四腿(90%三腿+10%cs)": {str(k): float(v) for k, v in
                                      rec.groupby(rec.index.year).apply(
                                          lambda x: (1 + x).prod() - 1).items()}}
    for c in LEGS:
        yearly[c] = {str(k): float(v) for k, v in
                     legs[c].groupby(legs[c].index.year).apply(
                         lambda x: (1 + x).prod() - 1).items()}
    res["yearly"] = yearly

    # ---- 滚动 12 个月 Calmar ----
    roll = {}
    for name, w in [("三腿", [0.5, 0.35, 0.15, 0.0]),
                    ("四腿", [0.45, 0.315, 0.135, 0.10])]:
        r = pd.Series(portfolio(legs, w), index=legs.index)
        win = 244
        ann = r.rolling(win).apply(lambda x: (1 + x).prod() - 1, raw=True)
        vol = r.rolling(win).std() * np.sqrt(244)
        def _mdd(x):
            nav = np.cumprod(1 + np.asarray(x, float))
            return float((nav / np.maximum.accumulate(nav) - 1).min())
        dd = r.rolling(win).apply(_mdd, raw=True)
        roll[name] = {"ann": ann, "vol": vol, "mdd": dd,
                      "calmar": (ann / dd.abs()).replace([np.inf, -np.inf], np.nan)}
    res["rolling_dd_median"] = {k: float(v["calmar"].median()) for k, v in roll.items()}
    (OUT / "rolling4.parquet").write_text("") if False else None
    pd.DataFrame({f"{k}_calmar": v["calmar"] for k, v in roll.items()}).to_parquet(
        OUT / "rolling4.parquet")

    # ---- 资金计划 ----
    W_REC = [0.45, 0.315, 0.135, 0.10]
    plan = {}
    for C in (3e7, 5e7, 1e8, 2e8):
        rows = {}
        for i, k in enumerate(LEGS):
            cap = C * W_REC[i]
            rows[k] = {"capital": cap, "notional": cap, "margin": cap * MARGIN[k],
                       "expected_pnl": cap * res["legs"][k]["annual"],
                       "expected_ret": res["legs"][k]["annual"]}
        mg = sum(r["margin"] for r in rows.values())
        rows["total"] = {"capital": C, "margin": mg,
                         "margin_usage": mg / C,
                         "expected_pnl": sum(r["expected_pnl"] for r in rows.values()),
                         "expected_ret": sum(r["expected_pnl"] for r in rows.values()) / C,
                         "max_scale_to_85pct": 0.85 / (mg / C)}
        plan[int(C)] = rows
    res["capital_plan"] = plan
    res["weights_recommended"] = W_REC
    # cs 腿最小规模 2400 万 → 不同权重下需要的总资金
    res["cs_min_capital"] = {f"{w:.0%}": 2.4e7 / w for w in (0.10, 0.15, 0.20, 0.25)}

    legs_out = legs.copy()
    legs_out["combo_4leg"] = rec
    legs_out.to_parquet(OUT / "legs4.parquet")
    (OUT / "combine4.json").write_text(json.dumps(res, indent=1, ensure_ascii=False,
                                                  default=float), encoding="utf-8")
    say("\n->", OUT / "combine4.json")


if __name__ == "__main__":
    main()
