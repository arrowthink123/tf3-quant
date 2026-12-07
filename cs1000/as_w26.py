"""2026 年中证1000：按指数权重，比较「微调斜率」vs「零样本斜率」的选股增益。

做法
----
* 预测：复用 cs1000/out/as_preds_{base,ftas}.parquet（2026 有 42 个周频截面 × 1,000 只）
* 斜率：slope5 = p5 − last = 模型预测的未来 5 日 log 涨幅
* 实际：as_panel 的 y=log(后复权价)，realized = y(t+5) − y(t)
* 权重：rebal.parquet（每月最后一个交易日的 1,000 只 × 流通市值权重），两种口径
    (a) 时点权重：每个决策日取「≤ 当日」的最近一期快照（无前视，主口径）
    (b) 2026-11-18 最新权重固定不变（有前视，只作对照）
* 组合：斜率排序取前 30%（300 只）→ 选中的股票内按指数权重归一 → 与「同一权重下的全 1,000 只」比
        α = 300 只加权收益 − 全 1000 只加权收益（选股 α，不含 IM 对冲、不含成本）

输出：cs1000/out/as_w26_{summary,monthly,detail}.csv + as_w26.json

用法：.venv\\Scripts\\python.exe -X utf8 cs1000\\as_w26.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "cs1000" / "out"
TOPQ = 0.30
MODELS = {"base": "as_preds_base.parquet", "ft": "as_preds_ftas.parquet"}


def say(*a):
    print(*a, flush=True)


def wspearman(x, y, w):
    """加权 Spearman：先各自转秩，再做加权 Pearson。"""
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    w = np.asarray(w, float)
    w = w / w.sum()
    mx, my = np.sum(w * rx), np.sum(w * ry)
    cov = np.sum(w * (rx - mx) * (ry - my))
    vx = np.sum(w * (rx - mx) ** 2)
    vy = np.sum(w * (ry - my) ** 2)
    return float(cov / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else np.nan


def wmean(x, w):
    w = np.asarray(w, float)
    return float(np.sum(w * np.asarray(x, float)) / w.sum())


def load():
    y = pd.read_parquet(OUT / "as_panel.parquet", columns=["date", "code", "y"])
    y["date"] = pd.to_datetime(y["date"])
    y = y.sort_values(["code", "date"])
    y["fwd5"] = y.groupby("code")["y"].shift(-5) - y["y"]
    y = y.dropna(subset=["fwd5"])[["date", "code", "y", "fwd5"]]
    reb = pd.read_parquet(OUT / "rebal.parquet")
    reb["date"] = pd.to_datetime(reb["date"])
    return y, reb


def build(weights_mode: str):
    y, reb = load()
    snap = reb[["date", "code", "weight"]].copy()
    preds = {m: pd.read_parquet(OUT / f) for m, f in MODELS.items()}
    for m in preds:
        preds[m]["date"] = pd.to_datetime(preds[m]["date"])
    dates = sorted(set(preds["base"]["date"]) & set(preds["ft"]["date"]))
    dates = [d for d in dates if d >= pd.Timestamp("2026-01-01")]
    # 每个决策日对应哪一期快照
    snaps = sorted(snap["date"].unique())
    last_snap = snaps[-1]
    pick = {}
    for d in dates:
        if weights_mode == "fixed2026":
            pick[d] = last_snap
        else:
            cand = [s for s in snaps if s <= d]
            pick[d] = cand[-1] if cand else snaps[0]
    rows, detail = [], []
    prev_sel = {}
    for d in dates:
        s = pick[d]
        w = snap[snap["date"] == s][["code", "weight"]]
        P = preds["base"][preds["base"]["date"] == d].merge(
            preds["ft"][preds["ft"]["date"] == d][["code", "slope5", "score"]], on="code", suffixes=("_base", "_ft"))
        P["score_base"] = P["score_base"] if "score_base" in P else P["score"]
        P = P.merge(y[y["date"] == d][["code", "fwd5"]], on="code", how="inner").merge(w, on="code", how="inner")
        if len(P) < 800:
            continue
        P["weight"] = P["weight"] / P["weight"].sum()      # 归一（原始权重和=1，这里再保险）
        wt = P["weight"].to_numpy()
        r = P["fwd5"].to_numpy()
        bench_w = wmean(r, wt)
        bench_ew = float(r.mean())
        rec = dict(date=d, snap=s, n=len(P), w_top10=float(np.sort(wt)[-10:].sum()))
        for m, col in (("base", "slope5_base"), ("ft", "slope5_ft")):
            sl = P[col].to_numpy()
            sc = P[f"score_{m}"].to_numpy() if f"score_{m}" in P else sl
            k = max(int(round(TOPQ * len(P))), 1)
            order = np.argsort(-sl)
            sel = order[:k]
            wsel = wt[sel] / wt[sel].sum()
            port_w = float(np.sum(wsel * r[sel]))
            port_ew = float(r[sel].mean())
            bot = order[-k:]
            wbot = wt[bot] / wt[bot].sum()
            ls = float(np.sum(wsel * r[sel]) - np.sum(wbot * r[bot]))
            rec[f"{m}_ic"] = float(stats.spearmanr(sl, r).statistic)
            rec[f"{m}_ic_score"] = float(stats.spearmanr(sc, r).statistic)
            rec[f"{m}_ic_w"] = wspearman(sl, r, wt)
            rec[f"{m}_a_w"] = port_w - bench_w
            rec[f"{m}_a_ew"] = port_ew - bench_ew
            rec[f"{m}_ls"] = ls
            rec[f"{m}_mae"] = float(np.mean(np.abs(sl - r)))
            rec[f"{m}_mae_w"] = float(np.sum(wt * np.abs(sl - r)))
            rec[f"{m}_hit"] = float(np.mean(np.sign(sl) == np.sign(r)))
            rec[f"{m}_mean_pred"] = float(sl.mean())
            rec[f"{m}_sd_pred"] = float(sl.std())
            rec[f"{m}_sel"] = tuple(sorted(P["code"].to_numpy()[sel]))
            if m in prev_sel:
                rec[f"{m}_turn"] = 1 - len(set(rec[f"{m}_sel"]) & set(prev_sel[m])) / len(rec[f"{m}_sel"])
            prev_sel[m] = rec[f"{m}_sel"]
            detail.append(dict(date=d, model=m, **{k2: rec.get(k2) for k2 in
                                                   (f"{m}_ic", f"{m}_a_w", f"{m}_ls")}))
        rec["overlap"] = len(set(rec["base_sel"]) & set(rec["ft_sel"])) / len(rec["base_sel"])
        rec["sd_real"] = float(r.std())
        rec.pop("base_sel")
        rec.pop("ft_sel")
        rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(detail)


def agg(D: pd.DataFrame) -> pd.DataFrame:
    out = []
    for m in ("base", "ft"):
        ic = D[f"{m}_ic"].to_numpy()
        icw = D[f"{m}_ic_w"].to_numpy()
        aw = D[f"{m}_a_w"].to_numpy()
        rows = dict(model=m, sections=len(D),
                    ic=ic.mean(), ic_t=ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)),
                    icir=ic.mean() / ic.std(ddof=1),
                    ic_pos=(ic > 0).mean() * 100,
                    ic_w=icw.mean(), ic_w_t=icw.mean() / icw.std(ddof=1) * np.sqrt(len(icw)),
                    a_w_bp=aw.mean() * 1e4, a_w_t=aw.mean() / aw.std(ddof=1) * np.sqrt(len(aw)),
                    a_w_cum=(np.prod(1 + aw) - 1) * 100,
                    a_w_dd=(lambda nv: np.min(nv / np.maximum.accumulate(nv) - 1))(np.cumprod(1 + aw)) * 100,
                    a_ew_bp=D[f"{m}_a_ew"].mean() * 1e4,
                    ls_bp=D[f"{m}_ls"].mean() * 1e4,
                    ls_t=D[f"{m}_ls"].mean() / D[f"{m}_ls"].std(ddof=1) * np.sqrt(len(D)),
                    mae_bp=D[f"{m}_mae"].mean() * 1e4,
                    mae_w_bp=D[f"{m}_mae_w"].mean() * 1e4,
                    hit=D[f"{m}_hit"].mean() * 100,
                    mean_pred_bp=D[f"{m}_mean_pred"].mean() * 1e4,
                    sd_pred_bp=D[f"{m}_sd_pred"].mean() * 1e4,
                    turn=D.get(f"{m}_turn", pd.Series(np.nan)).mean() * 100,
                    ic_score=D[f"{m}_ic_score"].mean(),
                    disp=D[f"{m}_sd_pred"].mean() / D["sd_real"].mean(),
                    a_ann_pp=aw.mean() * 50 * 100)
        rows["ir"] = rows["a_w_bp"] / D[f"{m}_a_w"].std(ddof=1) / 1e4 * np.sqrt(50)
        out.append(rows)
    return pd.DataFrame(out).set_index("model")


def dm(a, b, lag=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    n = len(d)
    x = d - d.mean()
    v = x @ x / n
    for l in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - l / (lag + 1)) * (x[l:] @ x[:-l]) / n
    t = d.mean() / np.sqrt(v / n)
    return float(t), float(2 * (1 - stats.norm.cdf(abs(t))))


def run(mode: str):
    D, det = build(mode)
    T = agg(D)
    return D, det, T


def main():
    allT = {}
    for mode, cn in (("pit", "时点权重（无前视，主口径）"), ("fixed2026", "固定 2026-11 权重（有前视，对照）")):
        D, det, T = run(mode)
        allT[mode] = T
        say(f"\n===== {cn}　截面 {len(D)} 个（{D.date.min().date()} ~ {D.date.max().date()}）")
        say(f"  权重集中度：前 10 只占 {D.w_top10.mean()*100:.1f}%；base/ft 选股重叠 {D.overlap.mean()*100:.1f}%")
        show = ["ic", "ic_t", "icir", "ic_pos", "ic_w", "ic_w_t", "ic_score",
                "a_w_bp", "a_w_t", "a_w_cum", "a_w_dd", "a_ann_pp", "a_ew_bp", "ls_bp", "ls_t",
                "mae_bp", "mae_w_bp", "hit", "mean_pred_bp", "sd_pred_bp", "disp", "turn", "ir"]
        say(T[show].round(4).to_string())
        t_ic, p_ic = dm(D["ft_ic"], D["base_ic"])
        t_aw, p_aw = dm(D["ft_a_w"], D["base_a_w"])
        t_mae, p_mae = dm(D["ft_mae_w"], D["base_mae_w"])
        say(f"  差异检验（{len(D)} 期，逐期配对 DM）：ΔIC {D.ft_ic.mean()-D.base_ic.mean():+.4f} t={t_ic:.2f} p={p_ic:.3f}"
            f" | Δα(加权) {(D.ft_a_w.mean()-D.base_a_w.mean())*1e4:+.1f}bp t={t_aw:.2f} p={p_aw:.3f}"
            f" | ΔMAE(加权) {(D.ft_mae_w.mean()-D.base_mae_w.mean())*1e4:+.1f}bp t={t_mae:.2f} p={p_mae:.3f}")
        # 月度
        D["m"] = pd.to_datetime(D["date"]).dt.to_period("M").astype(str)
        M = D.groupby("m").agg(n=("date", "size"),
                               base_a=("base_a_w", "mean"), ft_a=("ft_a_w", "mean"),
                               base_ic=("base_ic", "mean"), ft_ic=("ft_ic", "mean"))
        M["d_a_bp"] = (M.ft_a - M.base_a) * 1e4
        M["d_ic"] = M.ft_ic - M.base_ic
        say("\n  按月（选股 α 加权，bp/5 日；Δ>0 = 微调好）")
        show = M.assign(base_a=M.base_a * 1e4, ft_a=M.ft_a * 1e4)[["n", "base_a", "ft_a", "d_a_bp", "base_ic", "ft_ic", "d_ic"]]
        say(show.round(3).to_string())
        if mode == "pit":
            cum = pd.DataFrame({"base": np.cumprod(1 + D["base_a_w"]), "ft": np.cumprod(1 + D["ft_a_w"])},
                               index=pd.to_datetime(D["date"]))
            cum.to_csv(OUT / "as_w26_cum.csv", encoding="utf-8-sig")
            D.to_csv(OUT / "as_w26_detail.csv", index=False, encoding="utf-8-sig")
            M.to_csv(OUT / "as_w26_monthly.csv", encoding="utf-8-sig")
            pd.DataFrame({"t_ic": [t_ic], "p_ic": [p_ic], "t_aw": [t_aw], "p_aw": [p_aw],
                          "t_mae": [t_mae], "p_mae": [p_mae]}).to_csv(OUT / "as_w26_tests.csv", index=False)
    T = pd.concat({k: v for k, v in allT.items()}, names=["mode", "model"])
    T.to_csv(OUT / "as_w26_summary.csv", encoding="utf-8-sig")
    (OUT / "as_w26.json").write_text(json.dumps(
        {"summary": T.reset_index().to_dict("records")}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    say("\n→ out/as_w26_{summary,monthly,detail}.csv")


if __name__ == "__main__":
    main()
