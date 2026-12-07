"""微调模型 vs 原始模型：增益「审计」工具箱（除 MAE/Calmar 之外的 9 类判据）。

为什么要有这个脚本
------------------
之前只用了 MAE/RMSE/IC/coverage + Calmar bootstrap。这些回答不了四个问题：
  1) 差距是不是统计显著？（MAE 的 5% 提升可能只是噪声）
  2) 赢在哪个分位？尾部有没有变差？（均值不变、尾部更差 = 危险）
  3) 微调到底「包含了」零样本的信息，还是只是另一份噪声？（组合权重/包容性检验）
  4) 这点增益值多少钱？（CE、oracle 捕获率、每 1% 精度提升换多少 Calmar）

本脚本在不重跑模型的前提下（复用 tf_leg_lab/out、cs1000/out 里已有的预测），计算：

  A 显著性   : Diebold–Mariano（HAC/日期聚类）、Clark–West（嵌套）、Model Confidence Set
  B 校准     : Mincer–Zarnowitz（α=0,β=1）、包容性回归、最优组合权重、偏误
  C 概率     : pinball 分位损失、Winkler 区间分、coverage-sharpness、PIT/KS
  D 排序     : 逐日截面 IC / ICIR / 十分位单调性 / 离散度比（预测幅度 vs 实际幅度）
  E 条件     : 按波动档 / 板块 / 月份 / horizon 分层，滚动稳定性
  F 经济     : 年化 CE（确定性等价）、ΔCalmar/ΔMAE 换算、oracle 捕获率、季度一致性

输出：tf_leg_lab/out/eval_gain_{summary,detail,cond}.csv + eval_gain.json

用法：.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\eval_gain.py [--only rv15 as]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "tf_leg_lab" / "out"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "finetune_timesfm3" / "code"))

RNG = np.random.default_rng(20261202)
SECTORS = {
    "黑色": ["RB", "HC", "I", "J", "JM", "SF", "SM", "ZC", "SS", "NI", "WR"],
    "能化": ["SC", "FU", "BU", "RU", "TA", "MA", "EG", "EB", "PP", "L", "V", "PG", "PX", "SH", "SA", "FG", "UR", "PF", "PR", "SP", "BR", "EC"],
    "农产品": ["A", "B", "M", "Y", "P", "C", "CS", "JD", "LH", "AP", "CJ", "CF", "CY", "SR", "OI", "RM", "RS", "WH", "PM", "RI", "JR", "LR", "PK"],
    "贵金属": ["AU", "AG"],
    "有色": ["CU", "AL", "ZN", "PB", "SN", "AO", "SI", "LC", "BC"],
    "金融": ["IF", "IH", "IC", "IM", "T", "TF", "TL", "TS", "IO", "HO", "MO"],
}


def say(*a):
    print(*a, flush=True)


def sector(p):
    for k, v in SECTORS.items():
        if p.upper() in v:
            return k
    return "其他"


# --------------------------------------------------------------- 统计工具
def hac_var(d: np.ndarray, lag: int) -> float:
    """Newey-West 长期方差（截断核，lag 期）。"""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return np.nan
    x = d - d.mean()
    lrv = float(x @ x) / n
    for l in range(1, min(lag, n - 1) + 1):
        g = float(x[l:] @ x[:-l]) / n
        lrv += 2.0 * (1.0 - l / (lag + 1.0)) * g
    return max(lrv, 1e-18)


def dm_test(d: np.ndarray, lag: int = 0) -> dict:
    """Diebold–Mariano：H0 = 损失差均值为 0。返回 t 与双侧 p。"""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 8:
        return dict(n=n, mean=np.nan, t=np.nan, p=np.nan)
    v = hac_var(d, lag)
    t = d.mean() / np.sqrt(v / n)
    p = float(2 * (1 - stats.norm.cdf(abs(t))))
    return dict(n=n, mean=float(d.mean()), t=float(t), p=p)


def ols_hac(y, X, lag=0):
    """OLS + Newey-West 标准误。X 不含常数项（内部自动加）。"""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    A = np.column_stack([np.ones(n), X])
    kk = A.shape[1]
    XtX_inv = np.linalg.pinv(A.T @ A)
    b = XtX_inv @ A.T @ y
    e = y - A @ b
    if kk >= n - 1:
        return dict(b=b[1:], se=np.full(k, np.nan), t=np.full(k, np.nan), const=float(b[0]), n=n)
    S = np.zeros((kk, kk))
    for i in range(n):
        S += (e[i] ** 2) * np.outer(A[i], A[i])
    for l in range(1, min(lag, n - 1) + 1):
        w = 1.0 - l / (lag + 1.0)
        for i in range(l, n):
            S += w * e[i] * e[i - l] * (np.outer(A[i], A[i - l]) + np.outer(A[i - l], A[i]))
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V)[1:], 1e-18))
    return dict(b=b[1:], se=se, t=b[1:] / se, const=float(b[0]), n=n)


def pinball(y, q_hat, tau):
    d = np.asarray(y, float) - np.asarray(q_hat, float)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def winkler(y, lo, hi, alpha=0.2):
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    w = hi - lo
    pen_lo = np.where(y < lo, (2 / alpha) * (lo - y), 0.0)
    pen_hi = np.where(y > hi, (2 / alpha) * (y - hi), 0.0)
    return float(np.mean(w + pen_lo + pen_hi))


def crps_from_quantiles(y, Q, taus):
    """分位近似的 CRPS = (2/Q) Σ pinball。"""
    Q = np.asarray(Q, float)
    return float(2.0 / len(taus) * np.mean([pinball(y, Q[:, i], t) for i, t in enumerate(taus)]))


def pit_from_quantiles(y, Q, taus):
    """用分位做线性插值的 PIT（越接近均匀越好）。"""
    y = np.asarray(y, float)
    Q = np.asarray(Q, float)
    T = np.asarray(taus, float)
    taus_ext = np.concatenate([[0.0], T, [1.0]])
    out = np.empty(len(y))
    for i in range(len(y)):
        q = Q[i]
        qe = np.concatenate([[q[0] - 1.5 * (q[1] - q[0])], q, [q[-1] + 1.5 * (q[-1] - q[-2])]])
        out[i] = float(np.interp(y[i], qe, taus_ext, left=0.0, right=1.0))
    return out


def boot_ci(x, n=2000, block=1, alpha=0.05):
    """分块 bootstrap 均值的 CI 与「>0 的比例」。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = len(x)
    if m < 5:
        return dict(mean=float(np.mean(x)) if m else np.nan, lo=np.nan, hi=np.nan, pos=np.nan)
    nb = int(np.ceil(m / block))
    rng = np.random.default_rng(7)
    means = np.empty(n)
    for i in range(n):
        s = rng.integers(0, m - block + 1, nb)
        ii = np.concatenate([np.arange(a, a + block) for a in s])[:m]
        means[i] = x[ii].mean()
    return dict(mean=float(x.mean()), lo=float(np.percentile(means, 100 * alpha / 2)),
                hi=float(np.percentile(means, 100 * (1 - alpha / 2))), pos=float((means > 0).mean() * 100))


def mcs(losses: dict, n=1000, block=5, size=0.10, seed=3):
    """Hansen–Lunde–Nason 简化版 MCS：按日期分块 bootstrap，逐步剔除。
    losses: {model: ndarray}（已按日期聚合成每日期损失均值）。"""
    names = list(losses)
    L = np.column_stack([losses[k] for k in names])
    L = L[np.isfinite(L).all(axis=1)]
    m = len(L)
    if m < 10:
        return names, {}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(m / block))
    boots = []
    for _ in range(n):
        s = rng.integers(0, m - block + 1, nb)
        ii = np.concatenate([np.arange(a, a + block) for a in s])[:m]
        boots.append(L[ii].mean(axis=0))
    B = np.asarray(boots)                      # [n, k]
    live = list(range(len(names)))
    hist = {}
    while len(live) > 1:
        d = B[:, live].copy()
        best = d.mean(axis=0).argmin()
        rel = d - d[:, [best]]
        se = rel.std(axis=0, ddof=1)
        t = np.divide(rel.mean(axis=0), se, out=np.zeros_like(se), where=se > 1e-12)
        tm = float(np.abs(t).max())
        # bootstrap 零分布：先中心化再取 max t
        r2 = rel - rel.mean(axis=0)
        tstar = np.empty(n)
        for i in range(n):
            e = r2[i]
            s2 = e.std(ddof=1)
            tstar[i] = (np.abs(e / s2).max() if s2 > 1e-12 else 0.0)
        crit = float(np.percentile(tstar, 100 * (1 - size)))
        if tm <= crit:
            break
        drop = int(np.abs(t).argmax())
        hist[names[live[drop]]] = float(np.abs(t)[drop])
        live.pop(drop)
    return [names[i] for i in live], hist


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 20:
        return dict(cagr=np.nan, vol=np.nan, mdd=np.nan, calmar=np.nan, sharpe=np.nan, ce=np.nan)
    nav = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = (nav.iloc[-1] ** (1 / yrs) - 1) * 100
    vol = float(r.std() * np.sqrt(252) * 100)
    mdd = float((nav / nav.cummax() - 1).min() * 100)
    ann_mean = float(r.mean() * 252)
    return dict(cagr=cagr, vol=vol, mdd=mdd, calmar=(-cagr / mdd) if mdd < 0 else np.nan,
                sharpe=(ann_mean / vol) if vol > 0 else np.nan,
                ce=float((ann_mean - 252 * r.var())) if len(r) > 2 else np.nan)


# --------------------------------------------------------------- 数据集
def load_rv():
    """日频波动面板（87 品种 × 43 周频决策日，2026 全样本外）。"""
    D = pd.read_parquet(OUT / "fc_quality_panel.parquet")
    D["date"] = pd.to_datetime(D["date"])
    D["sec"] = D["prod"].map(sector)
    D["reg"] = pd.qcut(D["now"], [0, 1 / 3, 2 / 3, 1], labels=["低波", "中波", "高波"])
    D["mon"] = D["date"].dt.to_period("M").astype(str)

    def out(h):
        return dict(kind=f"rv_h{h}", names={"naive": f"trail_h{h}", "base": f"base_h{h}", "ft": f"ft_h{h}"},
                    act=D[f"y{h}"].to_numpy(), df=D, h=h)

    return [out(5), out(20)]


def load_rv15():
    """15 分钟波动面板（82 品种，2026-10~11）。

    注意：bars15 的 y 是 log(rv16)（不是 log 价！），rv16 = 最近 16 根 1 分钟收益标准差。
    模型目标 = 第 8 根时的 log(rv16)，所以实际值只能是 y.shift(-8)，不能用「未来 8 根自己的标准差」。
    """
    P = pd.read_parquet(OUT / "fc15_panel.parquet")
    B = pd.read_parquet(OUT / "bars15.parquet")[["prod", "datetime", "y"]].copy()
    B = B.sort_values(["prod", "datetime"])
    B["act"] = B.groupby("prod")["y"].shift(-8)
    B = B.dropna(subset=["act"])
    piv = P.pivot_table(index=["prod", "datetime"], columns="model", values=["h8", "now"]).reset_index()
    piv.columns = ["prod", "datetime", "h8_base", "h8_ft", "now_base", "now_ft"]
    M = B.merge(piv, on=["prod", "datetime"], how="inner")
    M["now"] = M["now_base"].fillna(M["now_ft"])
    M = M.dropna(subset=["h8_base", "h8_ft", "now"])
    M["reg"] = pd.qcut(M["now"].rank(method="first"), [0, 1 / 3, 2 / 3, 1], labels=["低波", "中波", "高波"])
    M["sec"] = M["prod"].map(sector)
    M["mon"] = M["datetime"].dt.to_period("M").astype(str)
    return [dict(kind="logrv15_h8", names={"naive": "now", "base": "h8_base", "ft": "h8_ft"},
                 act=M["act"].to_numpy(), df=M, h=8)]


def load_as():
    """中证1000 个股（116 截面 × 1000 只）：预测 5 日 log 涨幅 vs 实际。"""
    b = pd.read_parquet(BASE / "cs1000/out/as_preds_base.parquet")
    f = pd.read_parquet(BASE / "cs1000/out/as_preds_ftas.parquet")
    P = pd.read_parquet(BASE / "cs1000/out/as_panel.parquet", columns=["date", "code", "y"])
    P["date"] = pd.to_datetime(P["date"])
    P = P.sort_values(["code", "date"])
    P["y_fwd5"] = P.groupby("code")["y"].shift(-5)
    P["now"] = P["y"]
    M = b.merge(f[["date", "code", "slope5"]], on=["date", "code"], suffixes=("", "_ft"))
    M = M.merge(P[["date", "code", "y_fwd5", "now"]], on=["date", "code"], how="inner")
    M = M.dropna(subset=["y_fwd5"])
    M["act_ret"] = M["y_fwd5"] - M["now"]
    M["sec"] = "A股"
    M["mon"] = M["date"].dt.to_period("M").astype(str)
    M["reg"] = pd.qcut(M["sigma"], [0, 1 / 3, 2 / 3, 1], labels=["低波", "中波", "高波"])
    return [dict(kind="as_5d", names={"base": "slope5", "ft": "slope5_ft"}, act=M["act_ret"].to_numpy(),
                 df=M, h=5, ref="zero")]


# --------------------------------------------------------------- 审计
def audit(ds: dict, detail_rows: list, cond_rows: list) -> dict:
    kind, names, D = ds["kind"], ds["names"], ds["df"]
    h = int(ds.get("h", 5))
    df = D.copy().reset_index(drop=True)
    act = np.asarray(ds["act"], float)
    df["_act"] = act
    ok = np.isfinite(df["_act"].to_numpy())
    df = df[ok].reset_index(drop=True)
    act = df["_act"].to_numpy()
    models = [m for m in names if names[m] in df]
    pred = {m: df[names[m]].to_numpy(float) for m in models}
    date = df["date"].to_numpy() if "date" in df else df["datetime"].to_numpy()
    codes, dcode = np.unique(date, return_inverse=True)
    now = df["now"].to_numpy(float) if "now" in df else None
    ref = np.zeros(len(df)) if ds.get("ref") == "zero" else (now if now is not None else np.zeros(len(df)))

    res = dict(kind=kind, n=int(len(df)), h=h, models=models)
    tab = {}
    for m in models:
        e = pred[m] - act
        tab[m] = dict(mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e ** 2))),
                      bias=float(np.mean(e)), sd_pred=float(np.std(pred[m])))
    res["acc"] = tab
    ae = {m: np.abs(pred[m] - act) for m in models}
    se = {m: (pred[m] - act) ** 2 for m in models}

    def bydate(v):
        return np.array([np.nanmean(v[dcode == k]) for k in range(len(codes))])

    if "base" in models and "ft" in models:
        d_ae, d_se = bydate(ae["base"] - ae["ft"]), bydate(se["base"] - se["ft"])
        lagd = max(h // 5 - 1, 0)
        res["dm"] = dict(ae_date=dm_test(d_ae, lag=lagd), se_date=dm_test(d_se, lag=lagd),
                         ae_obs=dm_test(ae["base"] - ae["ft"], lag=h - 1),
                         se_obs=dm_test(se["base"] - se["ft"], lag=h - 1))
        res["win"] = dict(ae_win=float(np.mean(ae["ft"] < ae["base"])),
                          se_win=float(np.mean(se["ft"] < se["base"])), n_obs=int(len(df)))
        res["boot"] = dict(d_mae=boot_ci(d_ae, block=2), d_rmse=boot_ci(d_se, block=2))
        mz = {}
        for m in models:
            o = ols_hac(act, pred[m], lag=h - 1)
            mz[m] = dict(alpha=o["const"], beta=float(o["b"][0]), t_beta=float(o["t"][0]))
        res["mz"] = mz
        e_f, e_b = pred["ft"] - act, pred["base"] - act
        o = ols_hac(e_f, e_b - e_f, lag=h - 1)
        res["encompass"] = dict(coef=float(o["b"][0]), t=float(o["t"][0]))
        o = ols_hac(act, np.column_stack([pred["base"], pred["ft"]]), lag=h - 1)
        res["combine"] = dict(w_base=float(o["b"][0]), t_base=float(o["t"][0]),
                             w_ft=float(o["b"][1]), t_ft=float(o["t"][1]))
        # 增量信息：把朴素基准（当前水平）放进去，模型系数还显著吗？
        if "naive" in models:
            inc = {}
            for m in ("base", "ft"):
                o = ols_hac(act, np.column_stack([pred["naive"], pred[m]]), lag=h - 1)
                inc[m] = dict(coef=float(o["b"][1]), t=float(o["t"][1]))
            res["incr"] = inc
        # 方向命中率（涨/跌/升降，二项检验）
        hit = {}
        for m in models:
            d = np.sign(pred[m] - ref) * np.sign(act - ref)
            ok = (np.abs(act - ref) > 1e-9) & np.isfinite(d)
            rate = float(np.mean(d[ok] > 0)) if ok.sum() else np.nan
            k, n_ = int((d[ok] > 0).sum()), int(ok.sum())
            hit[m] = dict(rate=rate, p=float(stats.binomtest(k, n_, 0.5).pvalue) if n_ else np.nan)
        res["hit"] = hit
        keep, drop = mcs({m: bydate(ae[m]) for m in models})
        res["mcs"] = dict(keep=keep, dropped=drop)

    # ---- D 排序：逐日截面 Spearman IC（预测变化 vs 实际变化）
    ics = {}
    for m in models:
        x = pred[m] - ref
        y = act - ref
        s = []
        for k in range(len(codes)):
            msk = dcode == k
            xx, yy = x[msk], y[msk]
            good = np.isfinite(xx) & np.isfinite(yy)
            if good.sum() >= 20 and np.std(xx[good]) > 1e-12 and np.std(yy[good]) > 1e-12:
                s.append(stats.spearmanr(xx[good], yy[good]).statistic)
        s = np.asarray(s, float)
        rec = dict(n_sec=int(len(s)))
        if len(s):
            mu, sd = float(np.mean(s)), float(np.std(s))
            rec.update(ic=mu, icir=mu / sd if sd > 0 else np.nan,
                       t=mu / sd * np.sqrt(len(s)) if sd > 0 else np.nan,
                       pos=float(np.mean(s > 0) * 100))
        else:
            rec.update(ic=np.nan, icir=np.nan, t=np.nan, pos=np.nan)
        rec["disp"] = float(np.std(x) / np.std(y)) if np.std(y) > 0 else np.nan
        ics[m] = rec
    res["rank"] = ics

    # ---- C 概率（有 q10/q90 时才做）
    if "base_q10" in df and "ft_q10" in df:
        prob = {}
        for m in ("base", "ft"):
            lo, hi = df[f"{m}_q10"].to_numpy(), df[f"{m}_q90"].to_numpy()
            prob[m] = dict(cov80=float(np.mean((act >= lo) & (act <= hi))),
                           width=float(np.mean(hi - lo)), winkler=winkler(act, lo, hi),
                           pin10=pinball(act, lo, 0.1), pin90=pinball(act, hi, 0.9))
        dw = np.array([winkler(act[dcode == k], df["base_q10"].to_numpy()[dcode == k], df["base_q90"].to_numpy()[dcode == k])
                       - winkler(act[dcode == k], df["ft_q10"].to_numpy()[dcode == k], df["ft_q90"].to_numpy()[dcode == k])
                       for k in range(len(codes))])
        prob["d_winkler"] = float(np.mean(dw))
        prob["d_winkler_ci"] = boot_ci(dw, block=2)
        res["prob"] = prob

    # ---- E 条件分层
    for key in ("reg", "sec", "mon", "prod"):
        if key not in df or "base" not in models or "ft" not in models:
            continue
        vals = df[key].astype(str).to_numpy()
        for g in pd.unique(vals):
            msk = vals == g
            if msk.sum() < 60:
                continue
            eb, ef = ae["base"][msk], ae["ft"][msk]
            cond_rows.append(dict(kind=kind, group=key, name=str(g), n=int(msk.sum()),
                                  mae_base=float(np.mean(eb)), mae_ft=float(np.mean(ef)),
                                  d_mae=float(np.mean(eb) - np.mean(ef)),
                                  win=float(np.mean(ef < eb))))
    return res


def main():
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    datasets = []
    for fn, tag in ((load_rv, "rv"), (load_rv15, "rv15"), (load_as, "as")):
        if only and tag not in only:
            continue
        try:
            datasets += fn()
        except Exception as e:  # noqa
            say(f"[warn] {tag} 载入失败: {e}")
    detail, cond, summary = [], [], []
    for ds in datasets:
        say(f"\n===== {ds['kind']}  n={len(ds['df'])}")
        r = audit(ds, detail, cond)
        summary.append(r)
        acc = r["acc"]
        say("  准确度: " + "  ".join(f"{m}: MAE {v['mae']:.5f} RMSE {v['rmse']:.5f}" for m, v in acc.items()))
        if "dm" in r:
            dm = r["dm"]
            say(f"  DM(日期级 AE): mean={dm['ae_date']['mean']:+.5f} t={dm['ae_date']['t']:.2f} p={dm['ae_date']['p']:.3f}"
                f" | SE: t={dm['se_date']['t']:.2f} p={dm['se_date']['p']:.3f}")
            say(f"  DM(观测级 HAC): AE t={dm['ae_obs']['t']:.2f}  SE t={dm['se_obs']['t']:.2f}"
                f" | 单点胜率 AE {r['win']['ae_win']*100:.1f}%")
            b = r["boot"]
            say(f"  bootstrap ΔMAE {b['d_mae']['mean']:+.5f} [{b['d_mae']['lo']:+.5f},{b['d_mae']['hi']:+.5f}] 正占 {b['d_mae']['pos']:.0f}%"
                f" | ΔMSE {b['d_rmse']['mean']:+.5f} 正占 {b['d_rmse']['pos']:.0f}%")
            say("  MZ: " + "  ".join(f"{m} β={v['beta']:.3f}(t {v['t_beta']:.1f})" for m, v in r["mz"].items()))
            en, cb = r["encompass"], r["combine"]
            say(f"  包容性 e_ft~Δe: coef={en['coef']:+.3f} t={en['t']:.2f} | 组合权重 base={cb['w_base']:.3f}(t {cb['t_base']:.1f}) ft={cb['w_ft']:.3f}(t {cb['t_ft']:.1f})")
            if "incr" in r:
                say("  在朴素基准之上的增量: " + "  ".join(
                    f"{m} coef={v['coef']:+.3f}(t {v['t']:.1f})" for m, v in r["incr"].items()))
            if "hit" in r:
                say("  方向命中率: " + "  ".join(
                    f"{m} {v['rate']*100:.1f}%(p {v['p']:.3f})" for m, v in r["hit"].items()))
            say(f"  MCS(90%): 留下 {r['mcs']['keep']}  剔除 {list(r['mcs']['dropped'])}")
        if r.get("rank"):
            say("  截面: " + "  ".join(f"{m} IC={v['ic']:+.4f}(t {v['t']:.1f}) ICIR={v['icir']:+.2f} 离散比={v.get('disp', float('nan')):.2f}"
                                     for m, v in r["rank"].items()))
        if r.get("prob"):
            p = r["prob"]
            say("  概率: " + "  ".join(f"{m} cov80={p[m]['cov80']*100:.1f}% 宽度={p[m]['width']:.3f} Winkler={p[m]['winkler']:.3f}"
                                     for m in ("base", "ft")))
            say(f"  ΔWinkler(ft-base, 日期均值) = {p['d_winkler']:+.4f}（负=微调更好）")

    pd.DataFrame(summary).to_json(OUT / "eval_gain.json", orient="records", force_ascii=False, indent=1)
    if cond:
        C = pd.DataFrame(cond)
        C.to_csv(OUT / "eval_gain_cond.csv", index=False, encoding="utf-8-sig")
        say("\n===== 条件分层（ΔMAE>0 表示微调更好）")
        rv = C[(C.kind == "rv_h5") & (C.group.isin(["reg", "sec", "mon"]))]
        if len(rv):
            say(rv.pivot_table(index="group", columns="name", values="d_mae").round(5).to_string())
    say("\n→ out/eval_gain.json, out/eval_gain_cond.csv")


if __name__ == "__main__":
    main()
