"""四腿 × 三种波动率预测 的完整分析（最终版）。

三种预测
    trail : 不用模型（当前 rv20 外推，朴素基准）
    base  : TimesFM3 零样本（google/timesfm-3.0-pytorch）
    ft    : TimesFM3 + LoRA(rvD_d87)（2026-11 云端微调，本地合并）

四腿（交易/选品/止损完全不动，只把「仓位系数」里的波动率预测换掉）
    sv 期权卖方 / arb 期权套利 / cs 股指对冲 / cta 商品海龟CTA(逐品种)

样本 2026-01-02 ~ 2026-11-18（模型训练截止 2025-12-31，整段样本外）

输出
    out/fc_quality.csv 预测精度对比
    out/legs_stats.csv 每腿三变体绩效
    out/port_stats.csv 组合绩效（固定权重 & 等风险）
    out/gamma_sens.csv 仓位弹性 γ 敏感性
    out/boot_dcalmar.json 区块 bootstrap：ΔCalmar 置信区间
    out/cases.csv     最大回撤日：模型是否提前减仓
    out/align.json 仓位与未来波动/收益的对准度
    out/placebo.json 打乱日期的安慰剂检验
    out/legs_daily.parquet / port_daily.parquet / mults.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "finetune_timesfm3" / "code"))
OUT = BASE / "tf_leg_lab" / "out"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd

START, END = "2026-01-02", "2026-11-18"
GAMMA = 1.0
M_LO, M_HI = 0.5, 2.0
TARGET_VOL = 0.10
VARIANTS = ["trail", "base", "ft"]
LEGS = ["sv", "arb", "cs", "cta"]
W_FIX = {"sv": 0.50, "arb": 0.30, "cs": 0.10, "cta": 0.10}
CN = {"trail": "不用模型（rv20 外推）", "base": "TimesFM3 零样本", "ft": "TimesFM3 微调"}
SHORT = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲", "cta": "商品海龟CTA",
         "fix": "组合(固定权重)", "erc": "组合(等风险)"}


def say(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------- 绩效
def perf(r) -> dict:
    r = pd.Series(r).dropna().astype(float)
    if len(r) < 20:
        return {}
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std(ddof=1)
    wk = (1 + r).resample("W").prod() - 1
    mo = (1 + r).resample("ME").prod() - 1
    k = max(1, int(len(r) * 0.05))
    return dict(cagr=cagr * 100, vol=sd * np.sqrt(252) * 100, mdd=mdd * 100,
                calmar=(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=(r.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
                total=(eq[-1] - 1) * 100, win=(r > 0).mean() * 100,
                worst1=r.min() * 100, worst_week=float(wk.min() * 100),
                worst_month=float(mo.min() * 100), cvar5=float(np.sort(r)[:k].mean() * 100),
                days=len(r))


def nav(r):
    return (1 + pd.Series(r).fillna(0)).cumprod()


# ----------------------------------------------------------------- 预测质量
def forward_targets():
    import ft_data3 as D
    raw = D.load_daily()
    return {p: dict(dates=g.sort_values("date")["date"].to_numpy(),
                    y=g.sort_values("date")["y"].to_numpy(np.float64))
            for p, g in raw.groupby("prod")}


def fc_quality(P, fwd):
    rows = []
    for (p, d), g in P.groupby(["prod", "date"]):
        a = fwd.get(p)
        if a is None:
            continue
        i = int(np.searchsorted(a["dates"], np.datetime64(pd.Timestamp(d)), side="right")) - 1
        if i < 0 or i + 20 >= len(a["y"]):
            continue
        rec = dict(prod=p, date=pd.Timestamp(d), now=a["y"][i], y5=a["y"][i + 5], y20=a["y"][i + 20])
        for m in ("base", "ft"):
            gg = g[g["model"] == m]
            if len(gg) == 0:
                continue
            r = gg.iloc[0]
            rec[f"{m}_h5"], rec[f"{m}_h20"] = r["h5"], r["h20"]
            rec[f"{m}_q10"], rec[f"{m}_q90"] = r["lo5"], r["hi5"]
        rows.append(rec)
    D = pd.DataFrame(rows)
    D["trail_h5"] = D["now"]
    D["trail_h20"] = D["now"]
    tab = []
    for m in VARIANTS:
        for h in (5, 20):
            pred, act = D[f"{m}_h{h}"], D[f"y{h}"]
            err = (pred - act).abs()
            ch_pred = (pred - D["now"]).groupby(D["date"]).rank()
            ch_act = (act - D["now"]).groupby(D["date"]).rank()
            hit = ((np.sign(pred - D["now"]) == np.sign(act - D["now"]))
                   & ((act - D["now"]).abs() > 0.05)).mean()
            cov = np.nan
            if h == 5 and m != "trail":
                cov = float(((act >= D[f"{m}_q10"]) & (act <= D[f"{m}_q90"])).mean())
            tab.append(dict(model=m, hor=h, n=len(D), mae_log=err.mean(),
                            rmse_log=float(np.sqrt((err ** 2).mean())),
                            ic_change=float(ch_pred.corr(ch_act)),
                            hit=hit * 100, cov80=cov * 100, bias=float((pred - act).mean())))
    return D, pd.DataFrame(tab)


# ----------------------------------------------------------------- 腿
def load_legs():
    sv = pd.read_parquet(BASE / "portfolio/out/sv_db.parquet")["sv_exec"] / 1e7
    arb = pd.read_parquet(BASE / "arb/out/daily_cr.parquet")["daily_ret"]
    cs = pd.read_parquet(BASE / "cs1000/out/bt_daily_imp_buf80.parquet")["r_tot"]
    cta = pd.read_parquet(BASE / "portfolio/out/turtle_products_pnl.parquet")
    for s in (sv, arb, cs, cta):
        s.index = pd.to_datetime(s.index)
    return {"sv": sv, "arb": arb, "cs": cs}, cta


def universe():
    opt = pd.read_parquet(BASE / "db/tables/opt_front.parquet")
    op = set(opt["prod"].str.upper().unique())
    idx = {"IF", "IM", "IH", "IC"}
    return {"sv": sorted(op - idx), "arb": sorted(idx), "cs": ["IM"]}


def sigma_hat(P, prods):
    out = {}
    for v in VARIANTS:
        col = "rv_now" if v == "trail" else "rv_hat5"
        g = P[P["model"] == v] if v != "trail" else P[P["model"] == "base"]
        g = g[g["prod"].isin(prods)]
        out[v] = g.pivot_table(index="date", columns="prod", values=col).median(axis=1)
    return pd.DataFrame(out)


def sizing(sig, gamma=GAMMA, ref_win=15):
    M = {}
    for v in VARIANTS:
        s = sig[v]
        ref = s.expanding(min_periods=ref_win).median().shift(1)
        raw = ((ref / s) ** gamma).clip(M_LO, M_HI)
        M[v] = (raw / raw.expanding(min_periods=ref_win).mean().shift(1)).clip(M_LO, M_HI).fillna(1.0)
    return pd.DataFrame(M, index=sig.index)


def cta_variants(cta, P, gamma=GAMMA):
    idx = cta.loc[START:END].index
    full = cta.loc["2025-01-01":END]
    marks = pd.Series(full.index).groupby(pd.Series(full.index).dt.to_period("M")).max().tolist()
    sig = {}
    for v in VARIANTS:
        col = "rv_now" if v == "trail" else "rv_hat5"
        g = P[P["model"] == v] if v != "trail" else P[P["model"] == "base"]
        sig[v] = g.pivot_table(index="date", columns="prod", values=col).reindex(columns=cta.columns)
    out, wlog = {}, {}
    for v in VARIANTS:
        pieces, wl = [], []
        for i, d in enumerate(marks[:-1]):
            nxt = marks[i + 1]
            sd = cta.loc[:d].tail(126).std()
            sd = sd[(sd > 0) & np.isfinite(sd)]
            if len(sd) == 0:
                continue
            sel = list(sd.index)
            S = sig[v][sel].reindex(cta.index).ffill()
            if v != "trail":
                ref = S.expanding(min_periods=8).median().shift(1).loc[d]
                mp = ((ref / S.loc[d]) ** gamma).clip(M_LO, M_HI).fillna(1.0)
            else:
                mp = pd.Series(1.0, index=sel)
            w = (1.0 / sd[sel]) * mp
            w = w / w.sum()
            wl.append(pd.Series(w, name=pd.Timestamp(d)))
            seg = cta[sel].loc[(cta.index > d) & (cta.index <= nxt)]
            if len(seg) == 0:
                continue
            pieces.append((seg * w).sum(axis=1))
        raw = pd.concat(pieces).sort_index() / 1e7
        vol = raw.rolling(126, min_periods=60).std() * np.sqrt(252)
        scale = (TARGET_VOL / vol).shift(1).clip(1e-3, 1e3)
        out[v] = (raw * scale).reindex(idx)
        wlog[v] = pd.DataFrame(wl)
    return pd.DataFrame(out), wlog


# ----------------------------------------------------------------- 组合
def port_fix(D, w=W_FIX):
    return {v: sum(D[(k, v)] * w[k] for k in LEGS).dropna() for v in VARIANTS}


def port_erc(D):
    out = {}
    for v in VARIANTS:
        R = pd.DataFrame({k: D[(k, v)] for k in LEGS})
        vol = R.rolling(60, min_periods=30).std() * np.sqrt(252)
        w = (TARGET_VOL / vol).clip(upper=6.0).shift(1)
        w = w.div(w.sum(axis=1), axis=0)
        out[v] = (R * w).sum(axis=1).dropna()
    return out


# ----------------------------------------------------------------- bootstrap
def block_boot(a, b, n=2000, block=10, seed=11):
    """配对区块 bootstrap：返回 ΔCalmar = Calmar(b) − Calmar(a) 的分布。"""
    a = pd.Series(a).dropna()
    b = pd.Series(b).reindex(a.index).dropna()
    a = a.reindex(b.index)
    n_obs = len(a)
    nb = int(np.ceil(n_obs / block))
    rng = np.random.default_rng(seed)
    diffs = []
    av, bv = a.to_numpy(), b.to_numpy()
    idx = a.index
    for _ in range(n):
        starts = rng.integers(0, n_obs - block + 1, nb)
        ii = np.concatenate([np.arange(s, s + block) for s in starts])[:n_obs]
        ca = perf(pd.Series(av[ii], index=idx[ii]))["calmar"]
        cb = perf(pd.Series(bv[ii], index=idx[ii]))["calmar"]
        diffs.append(cb - ca)
    d = np.array(diffs)
    return dict(mean=float(d.mean()), p05=float(np.percentile(d, 5)), p95=float(np.percentile(d, 95)),
                pos=float((d > 0).mean() * 100))


def main():
    say("[1/7] 预测质量")
    P = pd.read_parquet(OUT / "fc_panel.parquet")
    DQ, TQ = fc_quality(P, forward_targets())
    TQ.to_csv(OUT / "fc_quality.csv", index=False, encoding="utf-8-sig")
    DQ.to_parquet(OUT / "fc_quality_panel.parquet")
    say(TQ.round(4).to_string(index=False))

    say("\n[2/7] 四腿")
    legs, cta_raw = load_legs()
    U = universe()
    daily, mults, sigs = {}, {}, {}
    rows = []
    for leg in ("sv", "arb", "cs"):
        r = legs[leg].loc[START:END].dropna()
        sig = sigma_hat(P, U[leg]).reindex(r.index).ffill().bfill()
        M = sizing(sig)
        mults[leg], sigs[leg] = M, sig
        for v in VARIANTS:
            rr = r * M[v].shift(1).fillna(1.0)
            daily[(leg, v)] = rr
            rows.append(dict(leg=leg, model=v, **perf(rr)))
    cta, wlog = cta_variants(cta_raw, P)
    for v in VARIANTS:
        daily[("cta", v)] = cta[v].dropna()
        rows.append(dict(leg="cta", model=v, **perf(cta[v].dropna())))
    D = pd.DataFrame(daily)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "legs_stats.csv", index=False, encoding="utf-8-sig")
    D.to_parquet(OUT / "legs_daily.parquet")
    pd.concat({k: v for k, v in mults.items()}).to_parquet(OUT / "mults.parquet")

    say("\n[3/7] 组合")
    pf, pe = port_fix(D), port_erc(D)
    prow = []
    for v in VARIANTS:
        prow.append(dict(port="fix", model=v, **perf(pf[v])))
        prow.append(dict(port="erc", model=v, **perf(pe[v])))
    PS = pd.DataFrame(prow)
    PS.to_csv(OUT / "port_stats.csv", index=False, encoding="utf-8-sig")
    PD = pd.DataFrame({("fix", v): pf[v] for v in VARIANTS} |
                      {("erc", v): pe[v] for v in VARIANTS})
    PD.to_parquet(OUT / "port_daily.parquet")

    say("\n[4/7] γ 敏感性")
    grows = []
    for g in (0.5, 1.0, 2.0):
        for leg in ("sv", "arb", "cs"):
            r = legs[leg].loc[START:END].dropna()
            sig = sigs[leg]
            M = sizing(sig, gamma=g)
            for v in VARIANTS:
                grows.append(dict(gamma=g, leg=leg, model=v, **perf(r * M[v].shift(1).fillna(1.0))))
        cg, _ = cta_variants(cta_raw, P, gamma=g)
        for v in VARIANTS:
            grows.append(dict(gamma=g, leg="cta", model=v, **perf(cg[v].dropna())))
        Dg = pd.DataFrame({(k, v): (legs[k].loc[START:END].dropna() * sizing(sigs[k], gamma=g)[v]
                                    .shift(1).fillna(1.0)) for k in ("sv", "arb", "cs") for v in VARIANTS})
        for v in VARIANTS:
            Dg[("cta", v)] = cg[v]
        pg = port_fix(Dg)
        for v in VARIANTS:
            grows.append(dict(gamma=g, leg="fix", model=v, **perf(pg[v])))
    GS = pd.DataFrame(grows)
    GS.to_csv(OUT / "gamma_sens.csv", index=False, encoding="utf-8-sig")

    say("\n[5/7] bootstrap")
    boot = {}
    for leg in LEGS:
        boot[leg] = block_boot(D[(leg, "trail")], D[(leg, "ft")])
    boot["fix"] = block_boot(pf["trail"], pf["ft"])
    boot["erc"] = block_boot(pe["trail"], pe["ft"])
    (OUT / "boot_dcalmar.json").write_text(json.dumps(boot, ensure_ascii=False, indent=1), encoding="utf-8")
    boot2 = {}
    for leg in LEGS:
        boot2[leg] = block_boot(D[(leg, "base")], D[(leg, "ft")])
    boot2["fix"] = block_boot(pf["base"], pf["ft"])
    boot2["erc"] = block_boot(pe["base"], pe["ft"])
    (OUT / "boot_ft_vs_base.json").write_text(json.dumps(boot2, ensure_ascii=False, indent=1), encoding="utf-8")

    # 波动控制质量：20 日已实现波动的稳定性（越小说明仓位控制越贴目标）
    vc = {}
    for leg in LEGS + ["fix"]:
        for v in VARIANTS:
            r = pf[v] if leg == "fix" else D[(leg, v)]
            rv = r.dropna().rolling(20).std() * np.sqrt(252)
            vc[f"{leg}|{v}"] = dict(mean=float(rv.mean() * 100), sd=float(rv.std() * 100),
                                    cv=float(rv.std() / rv.mean()))
    pd.DataFrame(vc).T.to_csv(OUT / "vol_control.csv", encoding="utf-8-sig")

    say("\n[6/7] 归因 / 对准度 / 安慰剂")
    attr, amon = {}, {}
    for leg in ("sv", "arb", "cs"):
        r = legs[leg].loc[START:END].dropna()
        mt = mults[leg]["trail"].shift(1).fillna(1.0)
        for v in ("base", "ft"):
            m = mults[leg][v].shift(1).fillna(1.0)
            contrib = (m - mt) * r
            attr[f"{leg}|{v}"] = float(contrib.sum() * 100)
            amon[f"{leg}|{v}"] = contrib
    for v in ("base", "ft"):
        contrib = D[("cta", v)].loc[START:END] - D[("cta", "trail")].loc[START:END]
        attr[f"cta|{v}"] = float(contrib.sum() * 100)
        amon[f"cta|{v}"] = contrib
    pd.Series(attr).to_csv(OUT / "attribution.csv", encoding="utf-8-sig")
    AM = pd.DataFrame(amon)
    (AM.resample("ME").apply(lambda x: x.sum()) * 100).round(3).to_csv(
        OUT / "attr_monthly.csv", encoding="utf-8-sig")
    AM.cumsum().to_csv(OUT / "attr_cum.csv", encoding="utf-8-sig")

    align = {}
    for leg in ("sv", "arb", "cs"):
        r = legs[leg].loc[START:END].dropna()
        fut_abs = r.abs().rolling(5).sum().shift(-5)
        fut_r = r.rolling(5).sum().shift(-5)
        for v in ("base", "ft"):
            m = mults[leg][v].shift(1).fillna(1.0)
            align[f"{leg}|{v}"] = dict(corr_m_fut_absvol=float(m.corr(fut_abs)),
                                       corr_m_fut_ret=float(m.corr(fut_r)))
    (OUT / "align.json").write_text(json.dumps(align, ensure_ascii=False, indent=1), encoding="utf-8")

    rng = np.random.default_rng(7)
    plac = {}
    for leg in ("sv", "arb", "cs"):
        r = legs[leg].loc[START:END].dropna()
        sig = sigs[leg]
        base_cal = perf(r * sizing(sig)["trail"].shift(1).fillna(1.0))["calmar"]
        actual = perf(r * sizing(sig)["ft"].shift(1).fillna(1.0))["calmar"] - base_cal
        arr = []
        for _ in range(200):
            sh = sig.copy()
            sh["ft"] = sig["ft"].to_numpy()[rng.permutation(len(sig))]
            arr.append(perf(r * sizing(sh)["ft"].shift(1).fillna(1.0))["calmar"] - base_cal)
        arr = np.array(arr)
        plac[leg] = dict(actual_ft=actual, placebo_mean=float(arr.mean()),
                         placebo_p05=float(np.percentile(arr, 5)),
                         placebo_p95=float(np.percentile(arr, 95)),
                         pct=float((arr < actual).mean() * 100))
    (OUT / "placebo.json").write_text(json.dumps(plac, ensure_ascii=False, indent=1), encoding="utf-8")

    say("\n[7/7] 最大回撤日案例")
    cases = []
    for leg in ("sv", "arb", "cs"):
        r = legs[leg].loc[START:END].dropna()
        worst = r.nsmallest(4).index
        for d in worst:
            row = dict(leg=leg, date=str(pd.Timestamp(d).date()), ret=float(r.loc[d] * 100))
            for v in ("base", "ft"):
                row[f"m_{v}"] = float(mults[leg][v].shift(1).fillna(1.0).loc[d])
            row["m_trail"] = 1.0
            cases.append(row)
    C = pd.DataFrame(cases)
    C.to_csv(OUT / "cases.csv", index=False, encoding="utf-8-sig")

    say(pd.DataFrame({"fix": {v: perf(pf[v])["calmar"] for v in VARIANTS},
                      "erc": {v: perf(pe[v])["calmar"] for v in VARIANTS}}).round(3).to_string())
    say(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in boot.items()}, ensure_ascii=False))
    say(json.dumps({k: round(v, 3) for k, v in attr.items()}, ensure_ascii=False))
    say(f"→ {OUT}")


if __name__ == "__main__":
    main()
