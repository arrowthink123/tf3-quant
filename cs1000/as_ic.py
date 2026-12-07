"""中证1000 预测层评估：横截面 IC（零样本 vs 微调）。

IC = 每个决策日，把「预测分数」和「随后 5 日真实收益」做横截面秩相关（Spearman）。
    它衡量的是「排序能力」，不是「涨跌方向准确率」。

用法（本地）：
    python -X utf8 cs1000/as_ic.py
产出：
    cs1000/out/as_ic_daily.parquet   每个决策日的 IC / 分位收益
    cs1000/out/as_ic_summary.csv     均值/ICIR/t/胜率/多空
    cs1000/out/as_decile.csv         十分位平均前向收益
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "cs1000" / "out"
H = 5          # 预测/持有的交易日数（与 slope5 对应）


def say(*a):
    print(*a, flush=True)


def main():
    close = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    lp = np.log(close.where(close > 0))
    fwd = (lp.shift(-H) - lp)                     # 未来 5 个交易日（收盘→收盘）
    reb = pd.read_parquet(OUT / "rebal.parquet")
    reb["date"] = pd.to_datetime(reb["date"])
    reb_dates = np.array(sorted(reb["date"].unique()))

    rows, dec_rows = [], []
    for model in ("base", "ftas"):
        f = OUT / f"as_preds_{model}.parquet"
        if not f.exists():
            say(f"[skip] {f} 不存在")
            continue
        P = pd.read_parquet(f)
        P["date"] = pd.to_datetime(P["date"])
        for d, g in P.groupby("date"):
            prior = reb_dates[reb_dates <= np.datetime64(d)]
            if len(prior) == 0 or d not in fwd.index:
                continue
            uni = set(reb[reb["date"] == prior[-1]]["code"])
            g = g[g["code"].isin(uni)]
            if len(g) < 100:
                continue
            fw = fwd.loc[d]
            j = pd.DataFrame({"code": g["code"].values, "score": g["score"].values,
                              "slope": g["slope5"].values, "sig": g["sigma"].values,
                              "r5": fw.reindex(g["code"].values).values}).dropna()
            if len(j) < 100:
                continue
            ic_s = spearmanr(j["score"], j["r5"]).statistic
            ic_l = spearmanr(j["slope"], j["r5"]).statistic
            q = pd.qcut(j["score"].rank(method="first"), 10, labels=False)
            dec = j.groupby(q)["r5"].mean()
            top = j[j["score"] >= j["score"].quantile(0.7)]
            bot = j[j["score"] <= j["score"].quantile(0.3)]
            rows.append(dict(model=model, date=d, n=len(j), ic=ic_s, ic_raw=ic_l,
                             top30=top["r5"].mean(), bot30=bot["r5"].mean(),
                             ls=top["r5"].mean() - bot["r5"].mean(),
                             ic_top=float((top["r5"] > 0).mean()), ic_bot=float((bot["r5"] > 0).mean())))
            for k, v in dec.items():
                dec_rows.append(dict(model=model, date=d, decile=int(k) + 1, r5=float(v)))
    D = pd.DataFrame(rows)
    D.to_parquet(OUT / "as_ic_daily.parquet")
    DEC = pd.DataFrame(dec_rows)
    DEC.to_csv(OUT / "as_decile.csv", index=False, encoding="utf-8-sig")

    summ = []
    for model, g in D.groupby("model"):
        ic = g["ic"]
        n = len(ic)
        icir = ic.mean() / ic.std(ddof=1)
        summ.append(dict(model=model, n_dates=n, ic_mean=ic.mean(), ic_std=ic.std(ddof=1),
                         icir=icir, t=icir * np.sqrt(n), win_rate=(ic > 0).mean() * 100,
                         ic_raw=float(g["ic_raw"].mean()),
                         top30=g["top30"].mean() * 100, bot30=g["bot30"].mean() * 100,
                         ls=g["ls"].mean() * 100, ls_t=float(g["ls"].mean() / g["ls"].std(ddof=1) * np.sqrt(n))))
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "as_ic_summary.csv", index=False, encoding="utf-8-sig")
    say(S.round(4).to_string(index=False))

    dec = DEC.groupby(["model", "decile"])["r5"].mean().unstack(0) * 100
    dec.to_csv(OUT / "as_decile_mean.csv", encoding="utf-8-sig")
    say(dec.round(3).to_string())
    say(json.dumps({m: int((D["model"] == m).sum()) for m in D["model"].unique()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
