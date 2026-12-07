"""实验 A：跨品种稳健性检验 —— 「价格打不过随机游走」是否只在 IF 上成立？

数据：D:\\duanxian\\out\\odh\\panel.parquet（22 个商品期货 + 期权链，2021-01 ~ 2026-10）
      -> tf3lib.load_commodity_chain() 构建比率调整前月连续价 + 跨期价差 + 期权特征

目标：各品种前月连续价（比率调整，换月无跳空）
变体：naive(随机游走) / AR(1) / TimesFM 单变量 / TimesFM 单变量+past-only 协变量
协变量：rv20、|收益|、20日动量、跨期价差、ATM IV、25d skew、期权持仓、期权成交、DTE
指标：以 bp 为单位的相对误差（跨品种可比）+ 方向命中 + 与 naive 的配对 z
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import tf3lib as L

PRODS = ["au", "sc", "ag", "MA", "TA", "SR", "CF", "RM"]
HORIZONS = [5, 20]
CTX = 480
ORIGINS = 40
STEP = 20

PO_COLS = ["rv20", "abs_ret", "mom20", "ts_slope", "iv_pct", "skew25", "log_oi", "log_vol", "dte_d"]
VARIANTS = [("naive", "A random walk (last close)"), ("ar1", "B AR(1)"),
            ("uni", "C TimesFM uni"), ("uni_po", "D TimesFM uni + past cov")]


def prep(C, prod):
    g = C[C["prod"] == prod].sort_values("date").reset_index(drop=True)
    need = ["adj_close"] + PO_COLS
    g[PO_COLS] = g[PO_COLS].ffill().fillna(0.0)
    g = g.dropna(subset=["adj_close"]).reset_index(drop=True)
    g = g[g.adj_close > 0].reset_index(drop=True)
    return g


def run_product(prod, C, horizons=HORIZONS, origins_n=ORIGINS, step=STEP, ctx=CTX, variants=VARIANTS):
    g = prep(C, prod)
    P = g.adj_close.to_numpy(np.float64)
    PO = g[PO_COLS].to_numpy(np.float32)
    n = len(g)
    rows = []
    for h in horizons:
        origins = L.origins_from(n, ctx, h, origins_n, step)
        if len(origins) < 8:
            L.say(f"  !! {prod} h={h}: only {len(origins)} origins, skipped")
            continue
        for vk, vn in variants:
            t0 = time.time()
            if vk == "naive":
                preds = [np.full(h, P[i]) for i in origins]
                los = his = [None] * len(origins)
            elif vk == "ar1":
                preds = [L.ar1_forecast(P[i - ctx + 1:i + 1], h) for i in origins]
                los = his = [None] * len(origins)
            else:
                model = L.get_model()
                ctxs = L.build_ctx(P, origins, ctx)
                po = L.build_cov(PO, origins, ctx) if vk == "uni_po" else None
                preds, los, his = L.predict(model, ctxs, po, None, h)
            dt = time.time() - t0
            for k, i in enumerate(origins):
                t = P[i + 1:i + 1 + h]
                p = np.asarray(preds[k], np.float64)
                ae = p - t
                lc = P[i]
                cov = float("nan")
                if los[k] is not None and not np.any(np.isnan(los[k])):
                    cov = float(np.mean((t >= los[k]) & (t <= his[k])))
                rows.append(dict(
                    prod=prod, horizon=h, variant=vk, name=vn,
                    origin=str(g.date.iloc[i].date()),
                    mae=float(np.abs(ae).mean()),                                   # 价格单位
                    mae_pct=float((np.abs(ae) / t).mean() * 100),                   # %
                    mae_bp=float((np.abs(ae) / t).mean() * 1e4),                    # bp
                    bias_pct=float((ae / t).mean() * 100),
                    dir_hit=(-1 if abs(p[-1] - lc) < 1e-12 else
                             int(np.sign(p[-1] - lc) == np.sign(t[-1] - lc))),
                    cov80=cov,
                    path_corr=float(np.corrcoef(p, t)[0, 1])
                    if p.std() > 1e-9 and t.std() > 1e-9 else float("nan"),
                    pred_ret_bp=float((p[-1] / lc - 1) * 1e4),
                    true_ret_bp=float((t[-1] / lc - 1) * 1e4),
                ))
            if vk not in ("naive", "ar1"):
                L.say(f"    {prod:<3} h={h:<3} {vk:<8} {dt:6.1f}s")
    return rows


def main():
    ap_args = sys.argv[1:]
    prods = ap_args if ap_args else PRODS
    L.say("=" * 92)
    L.say("EXPERIMENT A — commodity futures cross-section robustness")
    L.say("=" * 92)
    C = L.load_commodity_chain()
    C = L.add_comm_features(C)

    rows = []
    for prod in prods:
        L.say(f"\n>>> {prod}")
        rows.extend(run_product(prod, C))
    R = pd.DataFrame(rows)
    os.makedirs(L.OUT, exist_ok=True)
    R.to_csv(os.path.join(L.OUT, "expA_origins.csv"), index=False, encoding="utf-8")

    # ---------------- 每品种 vs naive ----------------
    per = []
    for (prod, h, vk), g in R.groupby(["prod", "horizon", "variant"]):
        base = R[(R["prod"] == prod) & (R.horizon == h) & (R.variant == "naive")]
        per.append(dict(prod=prod, horizon=h, variant=vk,
                        mae_bp=g.mae_bp.mean(), bias_pct=g.bias_pct.mean(),
                        vs_naive=(1 - g.mae_bp.mean() / base.mae_bp.mean()) * 100,
                        dir_acc=g.dir_hit[g.dir_hit >= 0].mean() * 100 if (g.dir_hit >= 0).any() else np.nan,
                        cov80=g.cov80.mean() * 100, path_corr=g.path_corr.mean()))
    P = pd.DataFrame(per)

    # 配对 z（同品种同 origin）
    for i, r in P.iterrows():
        d = R[(R["prod"] == r["prod"]) & (R.horizon == r["horizon"])]
        piv = d.pivot_table(index="origin", columns="variant", values="mae_bp")
        if "naive" in piv and r["variant"] in piv and r["variant"] != "naive":
            diff = (piv["naive"] - piv[r["variant"]]).dropna()
            se = diff.std(ddof=1) / np.sqrt(max(len(diff), 2))
            P.loc[i, "z"] = diff.mean() / se if se > 0 else np.nan
    P.to_csv(os.path.join(L.OUT, "expA_summary.csv"), index=False, encoding="utf-8")

    L.say("")
    L.say("=" * 92)
    L.say("PER-PRODUCT: relative MAE vs random walk  (positive = model better, %)")
    for h in HORIZONS:
        say = L.say
        say("-" * 92)
        say(f"horizon {h}d      " + "".join(f"{p:>9}" for p in prods))
        for vk, vn in VARIANTS[1:]:
            line = f"{vn:<24}"
            for p in prods:
                q = P[(P["prod"] == p) & (P.horizon == h) & (P.variant == vk)]
                line += f"{q.vs_naive.iloc[0]:>+9.1f}" if len(q) else f"{'-':>9}"
            say(line)
        line = f"{'paired z':<24}"
        for p in prods:
            q = P[(P["prod"] == p) & (P.horizon == h) & (P.variant == "uni_po")]
            line += f"{q.z.iloc[0]:>+9.2f}" if len(q) and not pd.isna(q.z.iloc[0]) else f"{'-':>9}"
        say(line)
        line = f"{'direction hit %':<24}"
        for p in prods:
            q = P[(P["prod"] == p) & (P.horizon == h) & (P.variant == "uni_po")]
            line += f"{q.dir_acc.iloc[0]:>9.0f}" if len(q) and not pd.isna(q.dir_acc.iloc[0]) else f"{'-':>9}"
        say(line)

    # ---------------- 跨品种汇总 ----------------
    L.say("")
    L.say("=" * 92)
    L.say("CROSS-PRODUCT POOLED (equal weight over products)")
    AGG = []
    for h in HORIZONS:
        for vk, vn in VARIANTS:
            q = P[(P.horizon == h) & (P.variant == vk)]
            AGG.append(dict(horizon=h, variant=vk, name=vn,
                            mean_vs_naive=q.vs_naive.mean(),
                            median_vs_naive=q.vs_naive.median(),
                            win_rate=(q.vs_naive > 0).mean() * 100,
                            n_prod=len(q)))
    A = pd.DataFrame(AGG)
    A.to_csv(os.path.join(L.OUT, "expA_pooled.csv"), index=False, encoding="utf-8")
    for h in HORIZONS:
        L.say("-" * 92)
        L.say(f"h={h}")
        L.say(f"{'variant':<30}{'mean vs naive':>16}{'median':>10}{'products better':>18}")
        for _, r in A[A.horizon == h].iterrows():
            L.say(f"{r['name']:<30}{r.mean_vs_naive:>+15.1f}%{r.median_vs_naive:>+9.1f}%"
                  f"{r.win_rate:>17.0f}%")

    # 跨品种合并的配对 z（(prod,origin) 为配对单元）
    L.say("")
    L.say("-" * 92)
    L.say("pooled paired z (unit = product x origin)")
    for h in HORIZONS:
        d = R[R.horizon == h].copy()
        d["pid"] = d["prod"] + "@" + d["origin"]
        piv = d.pivot_table(index="pid", columns="variant", values="mae_bp")
        for vk, vn in VARIANTS[1:]:
            diff = (piv["naive"] - piv[vk]).dropna()
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            L.say(f"  h={h:<3} {vk:<10} {diff.mean():+8.2f} bp  se {se:6.2f}  z {diff.mean() / se:+6.2f}"
                  f"   ({(diff > 0).mean() * 100:.0f}% of {len(diff)} pairs better)")
    L.say("")
    L.say(f"saved -> outputs/expA_origins.csv / expA_summary.csv / expA_pooled.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
