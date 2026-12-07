"""微调增益的「经济价值」与「区间校准」审计（配合 eval_gain.py）。

补三件事（eval_gain.py 只做统计判据）：
  1) 区间重校准：微调的 80% 区间只有 72.5% 覆盖 → 按覆盖目标反解缩放系数 k，
     再看重校准后的 Winkler 分数是否真的赢（这是能直接上线的一个常数）。
  2) 组合是否值得：用「前半段拟合权重、后半段检验」的方式看 base+ft 组合能否打败单模型。
  3) 经济价值：年化确定性等价 CE、ΔCalmar/ΔMAE 换算、oracle 捕获率、季度一致性。

用法：.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\eval_econ.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "tf_leg_lab" / "out"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "finetune_timesfm3" / "code"))

from tf_leg_lab.eval_gain import pinball, winkler, boot_ci, dm_test  # noqa: E402
from tf_leg_lab.analyze import perf  # noqa: E402


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 1) 区间校准
def calibrate_intervals():
    D = pd.read_parquet(OUT / "fc_quality_panel.parquet")
    D["date"] = pd.to_datetime(D["date"])
    rows = []
    res = {}
    for h in (5, 20):
        y = D[f"y{h}"].to_numpy()
        for m in ("base", "ft"):
            med = D[f"{m}_h{h}"].to_numpy()
            lo, hi = D[f"{m}_q10"].to_numpy(), D[f"{m}_q90"].to_numpy()
            half = (hi - lo) / 2
            # 反解缩放：让实际覆盖率 = 80%
            ks = np.linspace(0.3, 6.0, 571)
            cov = [np.mean((y >= med - k * half) & (y <= med + k * half)) for k in ks]
            k80 = float(ks[int(np.argmin(np.abs(np.array(cov) - 0.8)))])
            covs = [np.mean((y >= med - k * half) & (y <= med + k * half)) for k in ks]
            def cov_at(alpha):
                return float(ks[int(np.argmin(np.abs(np.array(covs) - (1 - alpha))))])
            row = dict(hor=h, model=m, cov80_raw=float(np.mean((y >= lo) & (y <= hi))),
                       width_raw=float(np.mean(hi - lo)),
                       winkler_raw=winkler(y, lo, hi),
                       k80=k80, width_cal=k80 * float(np.mean(hi - lo)),
                       winkler_cal=winkler(y, med - k80 * half, med + k80 * half),
                       pin10=pinball(y, lo, 0.1), pin90=pinball(y, hi, 0.9),
                       cov50_cal=cov_at(0.5) if False else np.nan)
            rows.append(row)
            if h == 5:
                res[m] = row
    T = pd.DataFrame(rows)
    say("\n[1] 区间校准（80% 目标）")
    say(T.round(4).to_string(index=False))
    # 重校准后的 Winkler 差（日期级 DM）
    y = D["y5"].to_numpy()
    dd, W = [], {"base": [], "ft": []}
    for m in ("base", "ft"):
        med = D[f"{m}_h5"].to_numpy()
        half = (D[f"{m}_q90"].to_numpy() - D[f"{m}_q10"].to_numpy()) / 2
        k = res[m]["k80"]
        W[m] = winkler(y, med - k * half, med + k * half)
    for d, g in D.groupby("date"):
        yy = g["y5"].to_numpy()
        a = winkler(yy, g["base_h5"] - res["base"]["k80"] * (g["base_q90"] - g["base_q10"]) / 2,
                   g["base_h5"] + res["base"]["k80"] * (g["base_q90"] - g["base_q10"]) / 2)
        b = winkler(yy, g["ft_h5"] - res["ft"]["k80"] * (g["ft_q90"] - g["ft_q10"]) / 2,
                   g["ft_h5"] + res["ft"]["k80"] * (g["ft_q90"] - g["ft_q10"]) / 2)
        dd.append(a - b)
    dm = dm_test(np.array(dd), lag=0)
    say(f"    重校准后 ΔWinkler(base−ft) = {np.mean(dd):+.4f}  日期级 DM t={dm['t']:.2f} p={dm['p']:.3f}"
        f"  (>0 = 微调区间仍更好)")
    T.to_csv(OUT / "eval_intervals.csv", index=False, encoding="utf-8-sig")
    return T, dict(d_winkler_cal=float(np.mean(dd)), dm=dm)


# ---------------------------------------------------------------- 2) 组合 OOS
def combo_oos():
    say("\n[2] base+ft 组合样本外检验（前半段定权重，后半段测）")
    out = {}
    for h in (5, 20):
        D = pd.read_parquet(OUT / "fc_quality_panel.parquet")
        D["date"] = pd.to_datetime(D["date"])
        y = D[f"y{h}"].to_numpy()
        b, f = D[f"base_h{h}"].to_numpy(), D[f"ft_h{h}"].to_numpy()
        dates = np.array(sorted(D["date"].unique()))
        half = len(dates) // 2
        rows = []
        for tag, lo_d, hi_d, fit_d in (("前半", dates[0], dates[half - 1], "后半"),
                                      ("后半", dates[half], dates[-1], "前半")):
            tr = D["date"].isin(dates if fit_d == "前半" else dates[half:])
            te = (D["date"] >= pd.Timestamp(lo_d)) & (D["date"] <= pd.Timestamp(hi_d))
            A = np.column_stack([np.ones(tr.sum()), b[tr], f[tr]])
            w = np.linalg.lstsq(A, y[tr], rcond=None)[0]
            At = np.column_stack([np.ones(te.sum()), b[te], f[te]])
            combo = At @ w
            rows.append(dict(seg=tag, w0=w[0], w_base=w[1], w_ft=w[2], n=int(te.sum()),
                             mae_base=float(np.mean(np.abs(b[te] - y[te]))),
                             mae_ft=float(np.mean(np.abs(f[te] - y[te]))),
                             mae_combo=float(np.mean(np.abs(combo - y[te]))),
                             mae_avg=float(np.mean(np.abs((b[te] + f[te]) / 2 - y[te])))))
        T = pd.DataFrame(rows)
        say(T.round(4).to_string(index=False))
        out[f"h{h}"] = T.to_dict("records")
    return out


# ---------------------------------------------------------------- 3) 经济价值
def econ():
    say("\n[3] 经济价值（211 天，四腿，仓位只随波动预测变）")
    L = pd.read_parquet(OUT / "legs_daily.parquet")
    L.index = pd.to_datetime(L.index)
    stats = {}
    for leg in ("sv", "arb", "cs", "cta"):
        for m in ("trail", "base", "ft"):
            r = L[(leg, m)].dropna()
            p = perf(r)
            # 年化 CE（风险厌恶 γ=2：μ − γ/2 σ²）
            ce = r.mean() * 252 - 1.0 * (r.std() ** 2) * 252
            p["ce"] = float(ce * 100)
            stats[(leg, m)] = p
    T = pd.DataFrame(stats).T
    T.index.names = ["leg", "model"]
    say(T[["cagr", "vol", "mdd", "calmar", "ce", "cvar5"]].round(3).to_string())

    # 组合（固定权重）
    W = {"sv": 0.50, "arb": 0.30, "cs": 0.10, "cta": 0.10}
    comp = {m: sum(L[(k, m)] * w for k, w in W.items()).dropna() for m in ("trail", "base", "ft")}
    C = pd.DataFrame({m: {**perf(comp[m]), "ce": float((comp[m].mean() * 252 - (comp[m].std() ** 2) * 252) * 100)}
                      for m in comp}).T
    say("\n  组合(50/30/10/10)")
    say(C[["cagr", "vol", "mdd", "calmar", "sharpe", "ce", "cvar5"]].round(3).to_string())

    # ΔCE / ΔCalmar 的区块 bootstrap
    boot = {}
    for k in ("base", "ft"):
        pass
    boot["dCE_ft_base"] = boot_ci((comp["ft"] - comp["base"]).to_numpy(), block=10)
    boot["dCalmar_ft_base"] = boot_ci(np.array([C.loc["ft", "calmar"] - C.loc["base", "calmar"]]), block=1)  # 单点
    # 更稳的写法：分块重算 Calmar
    a, b = comp["base"].to_numpy(), comp["ft"].to_numpy()
    idx = comp["ft"].index
    rng = np.random.default_rng(5)
    n, block, nboot = len(a), 10, 1000
    nb = int(np.ceil(n / block))
    dcal, dce = [], []
    for _ in range(nboot):
        s = rng.integers(0, n - block + 1, nb)
        ii = np.concatenate([np.arange(x, x + block) for x in s])[:n]
        sa, sb = pd.Series(a[ii], index=idx[ii]), pd.Series(b[ii], index=idx[ii])
        pa, pb = perf(sa), perf(sb)
        ce_a = sa.mean() * 252 - (sa.std() ** 2) * 252
        ce_b = sb.mean() * 252 - (sb.std() ** 2) * 252
        dcal.append(pb.get("calmar", np.nan) - pa.get("calmar", np.nan))
        dce.append((ce_b - ce_a) * 100)
    dcal, dce = np.array(dcal, float), np.array(dce, float)
    boot["dCalmar_ft_base"] = dict(mean=float(np.nanmean(dcal)), lo=float(np.nanpercentile(dcal, 5)),
                                   hi=float(np.nanpercentile(dcal, 95)), pos=float(np.nanmean(dcal > 0) * 100))
    boot["dCE_ft_base"] = dict(mean=float(np.nanmean(dce)), lo=float(np.nanpercentile(dce, 5)),
                               hi=float(np.nanpercentile(dce, 95)), pos=float(np.nanmean(dce > 0) * 100))
    say(f"  bootstrap ΔCalmar(ft−base) = {boot['dCalmar_ft_base']['mean']:+.3f} "
        f"[{boot['dCalmar_ft_base']['lo']:+.3f},{boot['dCalmar_ft_base']['hi']:+.3f}] 正占 {boot['dCalmar_ft_base']['pos']:.0f}%")
    say(f"  bootstrap ΔCE(ft−base)     = {boot['dCE_ft_base']['mean']:+.2f}% 年化 "
        f"[{boot['dCE_ft_base']['lo']:+.2f},{boot['dCE_ft_base']['hi']:+.2f}] 正占 {boot['dCE_ft_base']['pos']:.0f}%")

    # 季度一致性
    q = pd.DataFrame({"base": comp["base"], "ft": comp["ft"]})
    qq = []
    for per, g in q.groupby(q.index.to_period("Q")):
        a, b = perf(g["base"]), perf(g["ft"])
        qq.append(dict(q=str(per), d_calmar=b.get("calmar", np.nan) - a.get("calmar", np.nan),
                       d_cagr=b.get("cagr", np.nan) - a.get("cagr", np.nan), days=len(g)))
    Q = pd.DataFrame(qq)
    say("\n  季度一致性（组合）")
    say(Q.round(3).to_string(index=False))
    say(f"    >0 的季度 {int((Q.d_calmar > 0).sum())}/{len(Q)}")

    # ΔCalmar / ΔMAE 换算（每 1% 精度提升值多少 Calmar）
    qc = pd.read_parquet(OUT / "fc_quality_panel.parquet")
    mae = {"base": float(np.mean(np.abs(qc["base_h5"] - qc["y5"]))),
           "ft": float(np.mean(np.abs(qc["ft_h5"] - qc["y5"])))}
    dmae = (mae["base"] - mae["ft"]) / mae["base"] * 100
    conv = {}
    for leg in ("sv", "arb", "cs", "cta"):
        dc = T.loc[(leg, "ft"), "calmar"] - T.loc[(leg, "base"), "calmar"]
        conv[leg] = float(dc / dmae) if dmae else np.nan
    conv["combo"] = float((C.loc["ft", "calmar"] - C.loc["base", "calmar"]) / dmae)
    say(f"\n  精度提升 {dmae:.2f}% → 每 1% 精度换来的 Calmar："
        + "  ".join(f"{k} {v:+.3f}" for k, v in conv.items()))

    # oracle 捕获率（用实际未来波动当完美预测，只对 sv/arb/cs 做，cta 逐品种另算）
    orc = oracle_capture()
    out = dict(legs=T.reset_index().to_dict("records"), combo=C.reset_index(names="model").to_dict("records"),
               boot=boot, quarter=Q.to_dict("records"), d_mae_pct=float(dmae), conv=conv, oracle=orc)
    (OUT / "eval_econ.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return out


def oracle_capture():
    """用「未来 20 日已实现波动」当完美预测（不可实现，只作上界），
    计算 sf/arb/cs 的 Calmar 上界，再算微调捕获了多少可得的增益。"""
    from tf_leg_lab.analyze import GAMMA, M_LO, M_HI, START, END, universe, load_legs
    P = pd.read_parquet(OUT / "fc_panel.parquet")
    DQ = pd.read_parquet(OUT / "fc_quality_panel.parquet")
    DQ["date"] = pd.to_datetime(DQ["date"])
    RAW = load_legs()[0]            # 未乘仓位系数的原始腿收益
    U = universe()

    def sig_table(prods):
        tab = {}
        for v, col in (("trail", "rv_now"), ("base", "rv_hat5"), ("ft", "rv_hat5")):
            g = P[(P["model"] == ("base" if v == "trail" else v)) & (P["prod"].isin(prods))]
            tab[v] = g.pivot_table(index="date", columns="prod", values=col).median(axis=1)
        orc = DQ[DQ["prod"].isin(prods)].pivot_table(index="date", columns="prod",
                                                     values="y5").median(axis=1).apply(np.exp)
        tab["orc"] = orc
        return pd.DataFrame(tab)

    def sizing(S):
        out = {}
        for v in S.columns:
            ref = S[v].expanding(min_periods=15).median().shift(1)
            raw = ((ref / S[v]) ** GAMMA).clip(M_LO, M_HI)
            out[v] = (raw / raw.expanding(min_periods=15).mean().shift(1)).clip(M_LO, M_HI).fillna(1.0)
        return pd.DataFrame(out, index=S.index)

    res = {}
    for leg in ("sv", "arb", "cs"):
        r = RAW[leg].loc[START:END].dropna()
        S = sig_table(U[leg]).reindex(r.index).ffill().bfill()
        M = sizing(S)
        row = {}
        for v in M.columns:
            row[v] = perf(r * M[v].shift(1).fillna(1.0))["calmar"]
        res[leg] = row
    # 组合（三腿，权重 5:3:1 归一）
    W = {"sv": 5 / 9, "arb": 3 / 9, "cs": 1 / 9}
    compd = {}
    for v in ("trail", "base", "ft", "orc"):
        parts = []
        r_any = None
        for leg in ("sv", "arb", "cs"):
            r = RAW[leg].loc[START:END].dropna()
            S = sig_table(U[leg]).reindex(r.index).ffill().bfill()
            M = sizing(S)
            parts.append(r * M[v].shift(1).fillna(1.0) * W[leg])
        compd[v] = sum(parts)
        res.setdefault("combo", {})[v] = perf(compd[v])["calmar"]
    cap = {}
    for k, row in res.items():
        denom = row["orc"] - row["base"]
        cap[k] = dict(row, capture_pct=float((row["ft"] - row["base"]) / denom * 100) if abs(denom) > 1e-9 else np.nan)
    say("\n  Oracle 捕获率（用未来实际波动当完美预测；oracle 不可实现，只是上界）")
    say(pd.DataFrame(cap).T.round(3).to_string())
    return cap


if __name__ == "__main__":
    T, iv = calibrate_intervals()
    cb = combo_oos()
    e = econ()
    j = json.loads((OUT / "eval_econ.json").read_text(encoding="utf-8"))
    j["intervals"] = dict(d_winkler_cal=iv["d_winkler_cal"], dm=iv["dm"],
                          table=T.to_dict("records"))
    j["combo_oos"] = cb
    (OUT / "eval_econ.json").write_text(json.dumps(j, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    say("\n→ out/eval_econ.json, out/eval_intervals.csv")
