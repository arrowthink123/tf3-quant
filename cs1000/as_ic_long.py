"""中证1000 IC 判决（含「低波动因子」这条真正的对手线 + 剔除低波动后的残差 IC）。

在 `cs1000/as_ic.py` 基础上加三件事：
    1. 支持 12-05 的大力版模型 `ftasl`（A股全宇宙 5,129 只 × 2000-2026 微调）；
    2. 加一条**基准因子**：低波动（score = −rv20）。12-02 它拿到 IC +0.0736，
       比零样本（+0.0277）和微调（+0.0224）都高 —— 微调必须跨过这条线才有意义；
    3. **残差 IC**：在截面上把「低波动」的影响用秩回归扣掉，看模型还剩多少真本事。
       12-02 的结论是「扣掉之后微调贡献 = 0」（t=0.19），这次要复核。

用法：
    python -X utf8 cs1000/as_ic_long.py [--preds ftasl,ftas,base]
产出：
    cs1000/out/as_ic_long_daily.parquet
    cs1000/out/as_ic_long_summary.csv
    cs1000/out/as_ic_long_pair.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "cs1000" / "out"
H = 5
PANEL_LONG = OUT / "as_panel_long.parquet"


def say(*a):
    print(*a, flush=True)


def vol_by_date(dates) -> dict:
    """每个决策日的 (code → rv20)，用作「低波动」基准与残差化的控制变量。"""
    P = pd.read_parquet(PANEL_LONG, columns=["date", "code", "rv20"])
    P["date"] = pd.to_datetime(P["date"])
    P = P[P["date"].isin(pd.DatetimeIndex(dates))]
    P["code"] = P["code"].astype(str)
    return {d: g.set_index("code")["rv20"] for d, g in P.groupby("date")}


def resid_ic(score, rv: np.ndarray, r5: np.ndarray) -> float:
    """扣掉低波动的秩残差 IC：rank(score) 对 rank(rv20) 回归，残差再与 r5 求秩相关。"""
    rk_s = pd.Series(np.asarray(score, float)).rank().to_numpy()
    rk_v = pd.Series(np.asarray(rv, float)).rank().to_numpy()
    if rk_v.std(ddof=0) < 1e-12 or rk_s.std(ddof=0) < 1e-12:
        return np.nan
    beta = float(np.polyfit(rk_v, rk_s, 1)[0])
    resid = rk_s - beta * rk_v
    return float(spearmanr(np.asarray(resid, float), np.asarray(r5, float)).statistic)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="ftasl,ftas,base")
    a = ap.parse_args()

    close = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    lp = np.log(close.where(close > 0))
    fwd = lp.shift(-H) - lp
    reb = pd.read_parquet(OUT / "rebal.parquet")
    reb["date"] = pd.to_datetime(reb["date"])
    reb_dates = np.array(sorted(reb["date"].unique()))

    preds = {}
    for m in [x.strip() for x in a.preds.split(",") if x.strip() and x.strip() != "lowvol"]:
        f = OUT / f"as_preds_{m}.parquet"
        if not f.exists():
            say(f"[skip] {f.name} 不存在")
            continue
        P = pd.read_parquet(f)
        P["date"] = pd.to_datetime(P["date"])
        P["code"] = P["code"].astype(str)
        preds[m] = P[["date", "code", "score"]]                      # 风险调整分数
        preds[m + ":raw"] = P[["date", "code", "slope5"]].rename(columns={"slope5": "score"})
    if not preds:
        raise SystemExit("没有任何预测文件")

    all_dates = pd.DatetimeIndex(sorted(set().union(*[set(v["date"]) for v in preds.values()])))
    RV = vol_by_date(all_dates)
    # 低波动基准因子：score = −rv20
    preds["lowvol"] = pd.concat([(-s_).rename("score").reset_index().assign(date=d)
                                 for d, s_ in RV.items()], ignore_index=True)[["date", "code", "score"]]

    rows = []
    for model, P in preds.items():
        for d, g in P.groupby("date"):
            prior = reb_dates[reb_dates <= np.datetime64(d)]
            if len(prior) == 0 or d not in fwd.index or d not in RV:
                continue
            uni = set(reb[reb["date"] == prior[-1]]["code"].astype(str))
            j = g[g["code"].isin(uni)].copy()
            if len(j) < 100:
                continue
            j["r5"] = fwd.loc[d].reindex(j["code"].values).values
            j["rv20"] = RV[d].reindex(j["code"].values).values
            j = j.dropna(subset=["score", "r5", "rv20"])
            if len(j) < 100 or j["score"].nunique() < 10:
                continue
            q = pd.qcut(j["score"].rank(method="first"), 10, labels=False)
            dec = j.groupby(q)["r5"].mean()
            top = j.loc[j["score"] >= j["score"].quantile(0.7), "r5"].mean()
            bot = j.loc[j["score"] <= j["score"].quantile(0.3), "r5"].mean()
            rows.append(dict(model=model, date=d, n=len(j),
                             ic=float(spearmanr(j["score"].to_numpy(), j["r5"].to_numpy()).statistic),
                             ic_resid=resid_ic(j["score"], j["rv20"].to_numpy(), j["r5"].to_numpy()),
                             top30=float(top), bot30=float(bot), ls=float(top - bot),
                             d1=float(dec.get(0, np.nan)), d10=float(dec.get(9, np.nan))))
    D = pd.DataFrame(rows)
    D.to_parquet(OUT / "as_ic_long_daily.parquet")

    summ = []
    for m, g in D.groupby("model"):
        ic = g["ic"].dropna()
        rc = g["ic_resid"].dropna()
        n = len(ic)
        icir, rcir = ic.mean() / ic.std(ddof=1), rc.mean() / rc.std(ddof=1) if len(rc) > 2 else np.nan
        summ.append(dict(model=m, n_dates=n, ic_mean=round(float(ic.mean()), 5),
                         t=round(float(icir * np.sqrt(n)), 2),
                         win_rate=round(float((ic > 0).mean() * 100), 1),
                         ic_resid=round(float(rc.mean()), 5) if len(rc) else np.nan,
                         t_resid=round(float(rcir * np.sqrt(len(rc))), 2) if len(rc) > 2 else np.nan,
                         ls_pct=round(float(g["ls"].mean() * 100), 3),
                         d1_pct=round(float(g["d1"].mean() * 100), 3),
                         d10_pct=round(float(g["d10"].mean() * 100), 3)))
    S = pd.DataFrame(summ).sort_values("ic_mean", ascending=False)
    S.to_csv(OUT / "as_ic_long_summary.csv", index=False, encoding="utf-8-sig")
    say("\n=== IC 汇总（test 2024-07~2026-11，中证1000 时点成分，115 个周频截面）===")
    say(S.to_string(index=False))

    # 配对检验：同一天同一批股票上，模型 IC 与低波动 IC 的差
    D["lowvol_ic"] = D["date"].map(D[D["model"] == "lowvol"].set_index("date")["ic"])
    pair = []
    for m, g in D.groupby("model"):
        if m in ("lowvol",):
            continue
        s = g.dropna(subset=["lowvol_ic"])
        if len(s) < 10:
            continue
        diff = s["ic"] - s["lowvol_ic"]
        t = diff.mean() / diff.std(ddof=1) * np.sqrt(len(diff))
        pair.append(dict(model=m, n=len(s), ic_model=round(float(s["ic"].mean()), 5),
                         ic_lowvol=round(float(s["lowvol_ic"].mean()), 5),
                         diff=round(float(diff.mean()), 5), t=round(float(t), 2),
                         wins=round(float((diff > 0).mean() * 100), 1)))
    Pp = pd.DataFrame(pair).sort_values("diff", ascending=False)
    Pp.to_csv(OUT / "as_ic_long_pair.csv", index=False, encoding="utf-8-sig")
    say("\n=== 配对检验（模型 IC − 低波动 IC，同日同股）===")
    say(Pp.to_string(index=False))
    say("\n判断线：diff>0 且 t>2 才算「真的比低波动因子强」。")

    # 模型之间的配对：这次(ftasl) vs 上次(ftas) / vs 零样本(base)
    piv = D.pivot_table(index="date", columns="model", values="ic", aggfunc="mean")
    pivr = D.pivot_table(index="date", columns="model", values="ic_resid", aggfunc="mean")
    pairs = []
    for m in [x.strip() for x in a.preds.split(",") if x.strip()]:
        if m in ("lowvol", "ftas"):
            continue
        for ref in ("ftas", "base"):
            pairs += [(m, ref), (m + ":raw", ref + ":raw")]
    out = []
    for x, y in pairs:
        if x not in piv or y not in piv:
            continue
        for tag, T in (("IC", piv), ("残差IC", pivr)):
            s2 = T[[x, y]].dropna()
            if len(s2) < 10:
                continue
            d2 = s2.iloc[:, 0] - s2.iloc[:, 1]
            out.append(dict(对比=f"{x} − {y}", 指标=tag, n=len(s2),
                            差值=round(float(d2.mean()), 5),
                            t=round(float(d2.mean() / d2.std(ddof=1) * np.sqrt(len(d2))), 2),
                            胜率=round(float((d2 > 0).mean() * 100), 1)))
    Pq = pd.DataFrame(out)
    Pq.to_csv(OUT / "as_ic_long_ab.csv", index=False, encoding="utf-8-sig")
    say("\n=== A/B：这次大力版 vs 上次/零样本（同日配对）===")
    say(Pq.to_string(index=False))


if __name__ == "__main__":
    main()
