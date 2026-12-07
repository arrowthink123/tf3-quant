"""中证500 / 中证1000 增强回测：逐日预测 + 月度调仓（缓冲带 80%）+ 股指期货 β 对冲（2026-12-05）。

两边的规则**完全一样**（唯一差别是股票池与对冲标的）：
    股票池   500：cs500/out/rebal500_proxy.parquet（市值排名 301~800 的时点代理）
             1000：cs1000/out/rebal.parquet（官方时点成分）
    打分     预测斜率 slope（= p5 − last，原始点位斜率；另给风险调整版 score = slope/(σ√5) 作对照）
    选股     池内按分数取前 35%，**缓冲带 80%**（老票只要还在前 80% 分位就留着）
    权重     500：流通市值权重（代理）；1000：官方复刻权重
    对冲     500 空 IC、1000 空 IM；β 用过去 80 日估，手数取整
    成本     单边 12bp × 换手额
    调仓     月度（用「不晚于调仓日」的最近一个逐日预测）

产出
    cs500/out/bt_{univ}_{model}.csv        日频 long / hedge / cost / total
    cs500/out/bt_summary.json              指标汇总（含 IC）
用法
    python -X utf8 -m cs500.backtest_cs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

CS = BASE / "cs1000" / "out"
O5 = BASE / "cs500" / "out"
ANN = 244
TOP = 0.35
BUFFER = 0.80
COST = 0.0012
N = 1e7
MULT = {"IC": 200, "IM": 200}
NEAR = {"cq500": ("IC", "sh000905"), "cq1000": ("IM", "sh000852")}
UNIV_FILE = {"cq500": O5 / "rebal500_proxy.parquet", "cq1000": CS / "rebal.parquet"}


def say(*a):
    print(*a, flush=True)


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna().astype(float)
    if len(r) < 60:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    vol = float(r.std() * np.sqrt(ANN))
    return dict(cagr=round(cagr * 100, 2), vol=round(vol * 100, 2), mdd=round(mdd * 100, 2),
                calmar=round(cagr * 100 / abs(mdd * 100), 2) if mdd < 0 else None,
                sharpe=round(cagr / vol, 2) if vol > 0 else None, days=len(r))


def load_all(univ: str, model: str):
    f = (O5 if univ == "cq500" else CS) / f"as_preds_{model}_{univ}.parquet"
    P = pd.read_parquet(f)
    P["date"] = pd.to_datetime(P["date"])
    P["code"] = P["code"].astype(str)
    U = pd.read_parquet(UNIV_FILE[univ])
    U["date"] = pd.to_datetime(U["date"])
    U["code"] = U["code"].astype(str)
    px = pd.read_parquet(CS / "close_hfq_long.parquet").ffill()
    px.index = pd.to_datetime(px.index)
    idx = pd.read_parquet(BASE / "db/raw/index_daily.parquet")
    fut_sym, idx_sym = NEAR[univ]
    idxs = idx[idx.symbol == idx_sym].set_index("date")["close"].sort_index()
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet",
                         columns=["date", "prod", "adj_close", "price"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    mc["date"] = pd.to_datetime(mc["date"])
    fut = mc[mc["prod"] == fut_sym].drop_duplicates("date").set_index("date").sort_index()
    return P, U, px, idxs, fut


def run(univ: str, model: str, rank_col="slope") -> tuple[pd.DataFrame, dict]:
    P, U, px, idxs, fut = load_all(univ, model)
    udates = np.array(sorted(U["date"].unique()))
    pdays = np.array(sorted(P["date"].unique()))
    rows, prev_w, ics = [], None, []
    reb_dates = [d for d in udates if pd.Timestamp(d) >= pdays.min()]
    for i, d in enumerate(reb_dates):
        d = pd.Timestamp(d)
        nxt = pd.Timestamp(reb_dates[i + 1]) if i + 1 < len(reb_dates) else \
            min(px.index[px.index <= d + pd.DateOffset(months=1)].max(), px.index.max())
        src = pdays[pdays <= np.datetime64(d)]
        if not len(src):
            continue
        g = P[P["date"] == src[-1]].set_index("code")
        uni = U[U["date"] == d].set_index("code")["weight"]
        g = g[g.index.isin(uni.index)]
        if len(g) < 50:
            continue
        k = max(50, int(round(len(g) * TOP)))
        sc = g[rank_col]
        pct = sc.rank(pct=True)
        if prev_w is not None and BUFFER:
            keep = [c for c in prev_w.index if c in pct.index and pct[c] >= 1 - BUFFER]
            room = k - len(keep)
            add = sc.drop(index=[c for c in keep if c in sc.index], errors="ignore").nlargest(max(room, 0)).index
            sel = list(keep) + list(add)
        else:
            sel = list(sc.nlargest(k).index)
        w = uni.reindex(sel).dropna()
        p0 = px.loc[d, w.index] if d in px.index else None
        if p0 is None:
            continue
        ok = p0.notna() & (p0 > 0)
        w, p0 = w[ok], p0[ok]
        if len(w) < 50:
            continue
        w = w / w.sum()
        turn = np.nan if prev_w is None else float(
            np.abs(w.values - prev_w.reindex(w.index).fillna(0).values).sum())
        prev_w = w

        seg = px.loc[d:nxt, w.index]
        val = (seg.div(p0, axis=1)).mul(w, axis=1).sum(axis=1)
        r_long = val.pct_change().fillna(0.0)

        # 复刻基准：同一池子、全部成分、按同一套权重
        w_all = uni.dropna()
        p0a = px.loc[d, w_all.index]
        oka = p0a.notna() & (p0a > 0)
        w_all, p0a = w_all[oka], p0a[oka]
        w_all = w_all / w_all.sum()
        sega = px.loc[d:nxt, w_all.index]
        vala = (sega.div(p0a, axis=1)).mul(w_all, axis=1).sum(axis=1)
        r_rep = vala.pct_change().fillna(0.0)

        # β（过去 80 日）
        past = px.loc[:d, w.index].tail(80).pct_change().dropna()
        beta = 1.0
        if len(past) > 40:
            rb = (past * w).sum(axis=1)
            ri = idxs.pct_change().reindex(rb.index)
            cv = np.cov(rb.values, ri.values)
            if np.isfinite(cv).all() and cv[1, 1] > 0:
                beta = float(np.clip(cv[0, 1] / cv[1, 1], 0.3, 1.8))

        # 对冲腿（β 中性，手数取整）
        f0 = float(fut["price"].loc[:d].iloc[-1])
        m = int(round(N * beta / (f0 * MULT[NEAR[univ][0]])))
        fseg = fut["adj_close"].reindex(r_long.index).ffill()
        dF = fseg.diff()
        dF.iloc[0] = 0.0
        r_hedge = -m * MULT[NEAR[univ][0]] * dF / N

        c = pd.Series(0.0, index=r_long.index)
        if np.isfinite(turn) and len(c) > 1:
            c.iloc[1] = turn * COST

        rows.append(pd.DataFrame({"long": r_long, "hedge": r_hedge, "cost": c,
                                  "bench": idxs.reindex(r_long.index).pct_change().fillna(0.0),
                                  "replica": r_rep.reindex(r_long.index).fillna(0.0)}))

    B = pd.concat(rows)
    B = B[~B.index.duplicated(keep="first")].sort_index()
    B["total"] = B["long"] + B["hedge"] - B["cost"]
    B["excess"] = B["long"] - B["bench"]
    B["alpha_rep"] = B["long"] - B["replica"]

    # 截面 IC（逐日，用预测日对齐）
    by_date = {d: g.set_index("code") for d, g in P.groupby("date")}
    ics = {}
    for h in (5, 20):
        vals = []
        for d in pdays:
            d = pd.Timestamp(d)
            if d not in px.index:
                continue
            j = px.index.get_loc(d)
            if j + h >= len(px.index):
                break
            g = by_date.get(d)
            if g is None:
                continue
            uni = U[U["date"] <= d]
            if not len(uni):
                continue
            cur = uni[uni["date"] == uni["date"].max()].set_index("code").index
            g = g[g.index.isin(cur)]
            fwd = (px.iloc[j + h].reindex(g.index) / px.iloc[j].reindex(g.index) - 1).dropna()
            g = g.loc[fwd.index]
            if len(g) < 100:
                continue
            vals.append(spearmanr(g[rank_col], fwd).statistic)
        v = np.array([x for x in vals if np.isfinite(x)])
        ics[f"ic{h}"] = dict(mean=round(float(v.mean()), 4), t=round(float(v.mean() / v.std(ddof=1) * np.sqrt(len(v))), 2),
                             n=int(len(v)), win=round(float((v > 0).mean() * 100), 1))

    summ = dict(univ=univ, model=model, rank_col=rank_col,
                window=[str(B.index.min().date()), str(B.index.max().date())],
                long_only=perf(B["long"]), hedged=perf(B["total"]),
                bench=perf(B["bench"]), excess=perf(B["excess"]),
                excess_ann=round(float(B["excess"].mean() * ANN * 100), 2),
                excess_vol=round(float(B["excess"].std() * np.sqrt(ANN) * 100), 2),
                ir=round(float(B["excess"].mean() / B["excess"].std() * np.sqrt(ANN)), 2),
                replica=perf(B["replica"]),
                alpha_rep_ann=round(float(B["alpha_rep"].mean() * ANN * 100), 2),
                alpha_rep_vol=round(float(B["alpha_rep"].std() * np.sqrt(ANN) * 100), 2),
                alpha_rep_ir=round(float(B["alpha_rep"].mean() / B["alpha_rep"].std() * np.sqrt(ANN)), 2),
                ics=ics)
    return B, summ


def main() -> None:
    out = {}
    for univ, model in (("cq500", "ftasl2"), ("cq500", "base"), ("cq1000", "ftasl2")):
        try:
            B, s = run(univ, model)
        except Exception as e:                                    # noqa: BLE001
            say(f"[skip] {univ}/{model}: {e}")
            continue
        B.to_csv(O5 / f"bt_{univ}_{model}.csv", encoding="utf-8-sig")
        out[f"{univ}_{model}"] = s
        say(f"[{univ}/{model}] 区间 {s['window'][0]}~{s['window'][1]}")
        say(f"   多头 {s['long_only']}")
        say(f"   基准 {s['bench']['cagr']}%（年化）/ {s['bench']['mdd']}%")
        say(f"   超额(vs 指数) 年化 {s['excess_ann']}% 波动 {s['excess_vol']}% IR {s['ir']}")
        say(f"   复刻基准 {s['replica']['cagr']}% / 纯选股 alpha {s['alpha_rep_ann']}%（IR {s['alpha_rep_ir']}）")
        say(f"   对冲后 {s['hedged']}")
        say(f"   IC {s['ics']}")
    (O5 / "bt_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    say(f"-> {O5/'bt_summary.json'}")


if __name__ == "__main__":
    main()
