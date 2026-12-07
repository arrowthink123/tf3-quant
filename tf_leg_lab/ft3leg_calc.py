"""三腿 / 四腿 × 微调模型：组合曲线计算（复用 tf_leg_lab/out 缓存，不重跑模型）。

口径（与 §11.193 完全一致）：
  每腿交易/选品/止损不动，只把「仓位系数」里的波动预测换成
  trail=不用模型(rv20 外推) / base=TimesFM3 零样本 / ft=TimesFM3+LoRA(rvD_d87)
  每条腿平均仓位归一化到 1（只比时机，不比杠杆），样本 2026-01-05 ~ 2026-11-18（211 天）。

输出 out3/ft3_*.csv|json，供 ft3leg_report.py 出 PDF。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "tf_leg_lab" / "out"
F3 = OUT / "ft3"
F3.mkdir(parents=True, exist_ok=True)

VAR = ["trail", "base", "ft"]
CN = {"trail": "不用模型(rv20外推)", "base": "零样本", "ft": "微调"}
LEGCN = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲", "cta": "商品海龟CTA"}
W4 = {"sv": 0.50, "arb": 0.30, "cs": 0.10, "cta": 0.10}
W3 = {"sv": 0.50 / 0.90, "arb": 0.30 / 0.90, "cta": 0.10 / 0.90}  # 去掉 cs 后按原比例归一
LEGS4 = ["sv", "arb", "cs", "cta"]
LEGS3 = ["sv", "arb", "cta"]


def perf(r, rf=0.0) -> dict:
    r = pd.Series(r).dropna().astype(float)
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std(ddof=1)
    k = max(1, int(len(r) * 0.05))
    if isinstance(r.index, pd.DatetimeIndex):
        mo = (1 + r).resample("ME").prod() - 1
        worst_mo = float(mo.min() * 100)
    else:
        worst_mo = np.nan
    return dict(cagr=cagr * 100, vol=sd * np.sqrt(252) * 100, mdd=mdd * 100,
                calmar=(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=((r.mean() - rf / 252) / sd * np.sqrt(252)) if sd > 0 else np.nan,
                total=(eq[-1] - 1) * 100, win=(r > 0).mean() * 100,
                worst1=r.min() * 100, worst_mo=worst_mo,
                cvar5=float(np.sort(r)[:k].mean() * 100), days=len(r))


def nav(r):
    return (1 + pd.Series(r).fillna(0)).cumprod()


def dds(r):
    e = nav(r)
    return e / e.cummax() - 1


def wavg(d, w):
    return sum(d[c] * w[c] for c in w)


def erc_weights(d: pd.DataFrame, iters=20000) -> pd.Series:
    """简化 ERC：风险贡献均等（用对角近似 + 迭代调整）。"""
    cov = d.cov().to_numpy() * 252
    n = len(d.columns)
    w = np.ones(n) / n
    for _ in range(iters):
        mrc = cov @ w
        rc = w * mrc
        target = rc.mean()
        w = w * (target / np.maximum(rc, 1e-18)) ** 0.05
        w = np.clip(w, 1e-6, None)
        w = w / w.sum()
    return pd.Series(w, index=d.columns)


def block_boot_dcalmar(ra, rb, block=10, n=2000, seed=7):
    """ΔCalmar = calmar(a) - calmar(b) 的区块 bootstrap。"""
    rng = np.random.default_rng(seed)
    a = pd.Series(ra).dropna().to_numpy()
    b = pd.Series(rb).reindex(pd.Series(ra).dropna().index).to_numpy()
    L = len(a)
    nb = int(np.ceil(L / block))
    out = []
    for _ in range(n):
        st = rng.integers(0, L - block, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in st])[:L]
        pa, pb = perf(a[idx]), perf(b[idx])
        if not np.isnan(pa["calmar"]) and not np.isnan(pb["calmar"]):
            out.append(pa["calmar"] - pb["calmar"])
    out = np.array(out)
    return dict(mean=float(out.mean()), p05=float(np.percentile(out, 5)),
                p95=float(np.percentile(out, 95)), pos=float((out > 0).mean() * 100), n=len(out))


def main():
    legs = pd.read_parquet(OUT / "legs_daily.parquet")
    legs.index = pd.to_datetime(legs.index)
    legs.columns = [f"{a}|{b}" for a, b in legs.columns]
    d = pd.DataFrame({f"{L}|{v}": legs[f"{L}|{v}"] for L in LEGS4 for v in VAR})
    d = d.dropna(how="all")

    res, curves, dcurves = {}, {}, {}
    for tag, LEGS, W in [("3leg", LEGS3, W3), ("4leg", LEGS4, W4)]:
        for v in VAR:
            sub = pd.DataFrame({L: d[f"{L}|{v}"] for L in LEGS}).dropna()
            fix = wavg(sub, W)
            ew = erc_weights(sub)
            erc = wavg(sub, ew.to_dict())
            res[f"{tag}|fix|{v}"] = perf(fix)
            res[f"{tag}|erc|{v}"] = perf(erc)
            curves[f"{tag}|fix|{v}"] = nav(fix)
            curves[f"{tag}|erc|{v}"] = nav(erc)
            dcurves[f"{tag}|fix|{v}"] = dds(fix)
            if tag == "4leg":
                res[f"{tag}|ercw|{v}"] = ew.to_dict()
        # 逐腿单腿
        for L in LEGS:
            for v in VAR:
                s = d[f"{L}|{v}"].dropna()
                res[f"leg|{L}|{v}"] = perf(s)
                curves[f"leg|{L}|{v}"] = nav(s)
                dcurves[f"leg|{L}|{v}"] = dds(s)
        # 腿间相关（用 ft）
        sub = pd.DataFrame({L: d[f"{L}|{v}"] for L in LEGS for v in ["ft"]}).dropna()
        sub.columns = LEGS
        res[f"{tag}|corr|ft"] = sub.corr().round(3).to_dict()

    # 归因：每日 ΔPnL(ft - 基准) 分解到腿 + 波动择时归因
    attr = {}
    for tag, LEGS, W in [("3leg", LEGS3, W3), ("4leg", LEGS4, W4)]:
        for ref in ["trail", "base"]:
            tot = 0.0
            per = {}
            for L in LEGS:
                s = (d[f"{L}|ft"] - d[f"{L}|{ref}"]) * W[L]
                per[L] = float((1 + s).prod() - 1) * 100
                tot += per[L]
            attr[f"{tag}|ft_vs_{ref}"] = {"total_pp": tot, "legs": per}
    attr["注"] = "口径：ΔPnL = Σ_L w_L·(r_ft - r_ref)，按日算术差、期末复利求和；单位=占该组合本金 %"

    # bootstrap
    boot = {}
    for tag, LEGS, W in [("3leg", LEGS3, W3), ("4leg", LEGS4, W4)]:
        for v in VAR:
            sub = pd.DataFrame({L: d[f"{L}|{v}"] for L in LEGS}).dropna()
            globals()[f"_{tag}_{v}"] = wavg(sub, W)
        boot[f"{tag}|ft_vs_base"] = block_boot_dcalmar(globals()[f"_{tag}_ft"], globals()[f"_{tag}_base"])
        boot[f"{tag}|ft_vs_trail"] = block_boot_dcalmar(globals()[f"_{tag}_ft"], globals()[f"_{tag}_trail"])
        boot[f"{tag}|base_vs_trail"] = block_boot_dcalmar(globals()[f"_{tag}_base"], globals()[f"_{tag}_trail"])

    # 分段（前后半）
    split = {}
    for tag, LEGS, W in [("3leg", LEGS3, W3), ("4leg", LEGS4, W4)]:
        for v in VAR:
            s = globals()[f"_{tag}_{v}"]
            h = len(s) // 2
            split[f"{tag}|{v}|H1"] = perf(s.iloc[:h])
            split[f"{tag}|{v}|H2"] = perf(s.iloc[h:])

    # 同波动（8%）对照：把每条组合曲线放大到 8% 年化波动，便于跟实盘影子(8.05%)比
    for tag, LEGS, W in [("3leg", LEGS3, W3), ("4leg", LEGS4, W4)]:
        for v in VAR:
            for wt, wn in [(W, "fix"), ("erc", "erc")]:
                key = f"{tag}|{wn}|{v}"
                if wn == "erc":
                    sub = pd.DataFrame({L: d[f"{L}|{v}"] for L in LEGS}).dropna()
                    s = wavg(sub, erc_weights(sub).to_dict())
                else:
                    s = globals()[f"_{tag}_{v}"]
                k8 = 0.08 / (s.std(ddof=1) * np.sqrt(252))
                res[f"{key}|s8"] = perf(s * k8)
                res[f"{key}|s8|k"] = float(k8)
                curves[f"{key}|s8"] = nav(s * k8)
    # ---- 第二层：各腿「最优用法」参考口径
    sv = pd.read_parquet(OUT / "opt_sv_daily.parquet"); sv.index = pd.to_datetime(sv.index)
    arb = pd.read_parquet(OUT / "opt_arb_daily.parquet"); arb.index = pd.to_datetime(arb.index)
    cta = pd.read_parquet(OUT / "turtle_tf_daily.parquet"); cta.index = pd.to_datetime(cta.index)
    cs = d["cs|ft"]
    best = pd.DataFrame({
        "sv": sv["ft_flt"],      # 减仓开关（§11.196 唯一共识用法）
        "arb": arb["ft"],        # 波动预算缩放（§11.196）
        "cta": cta["ft"],        # 斜率闸门 + 波动止损（§11.195）
        "cs": cs,                # §11.193 波动择时
    }).dropna()
    best_ref = pd.DataFrame({
        "sv": sv["none"], "arb": arb["none"], "cta": cta["classic"], "cs": d["cs|trail"],
    }).reindex(best.index)
    res["best|legs"] = {c: perf(best[c]) for c in best.columns}
    res["best|legs_ref"] = {c: perf(best_ref[c]) for c in best_ref.columns}

    ew = erc_weights(best)
    r_erc = wavg(best, ew.to_dict())
    # 按目标波动 8% 放大（实盘现行组合波动量级 6.1%，影子 8.05%）
    scale = 0.08 / (r_erc.std(ddof=1) * np.sqrt(252))
    r_scaled = r_erc * scale
    res["best|erc"] = perf(r_erc)
    res["best|erc_scaled8"] = perf(r_scaled)
    res["best|ercw"] = ew.to_dict()
    res["best|scale"] = float(scale)
    curves["best|erc"] = nav(r_erc)
    curves["best|erc_scaled8"] = nav(r_scaled)
    dcurves["best|erc_scaled8"] = dds(r_scaled)
    for c in best.columns:
        curves[f"best|leg|{c}"] = nav(best[c])
    res["best|corr"] = best.corr().round(3).to_dict()

    # 落地成 json/csv
    (F3 / "ft3_stats.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), "utf-8")
    (F3 / "ft3_boot.json").write_text(json.dumps(boot, ensure_ascii=False, indent=1), "utf-8")
    (F3 / "ft3_attr.json").write_text(json.dumps(attr, ensure_ascii=False, indent=1), "utf-8")
    (F3 / "ft3_split.json").write_text(json.dumps(split, ensure_ascii=False, indent=1), "utf-8")
    pd.DataFrame(curves).to_csv(F3 / "ft3_nav.csv", encoding="utf-8-sig")
    pd.DataFrame(dcurves).to_csv(F3 / "ft3_dd.csv", encoding="utf-8-sig")
    d.to_csv(F3 / "ft3_legs_daily.csv", encoding="utf-8-sig")
    best.to_csv(F3 / "ft3_best_daily.csv", encoding="utf-8-sig")

    # 打印核心数字
    lines = []
    for k in ["3leg|fix|trail", "3leg|fix|base", "3leg|fix|ft", "3leg|erc|ft",
              "4leg|fix|trail", "4leg|fix|base", "4leg|fix|ft", "4leg|erc|ft",
              "best|erc", "best|erc_scaled8"]:
        p = res[k]
        lines.append(f"{k:22s} cagr {p['cagr']:6.2f}%  vol {p['vol']:5.2f}%  mdd {p['mdd']:6.2f}%  "
                     f"calmar {p['calmar']:5.2f}  sharpe {p['sharpe']:5.2f}  total {p['total']:6.2f}%")
    for k, v in res.items():
        if k.startswith("leg|") and k.endswith("|ft"):
            p = v
            lines.append(f"{k:22s} cagr {p['cagr']:6.2f}%  vol {p['vol']:5.2f}%  mdd {p['mdd']:6.2f}%  calmar {p['calmar']:5.2f}")
    lines.append("--- boot ---")
    for k, v in boot.items():
        lines.append(f"{k:22s} ΔCalmar mean {v['mean']:+.3f} [{v['p05']:+.3f},{v['p95']:+.3f}] pos {v['pos']:.1f}%")
    lines.append("--- attr ---")
    for k in ["3leg|ft_vs_trail", "3leg|ft_vs_base", "4leg|ft_vs_trail", "4leg|ft_vs_base"]:
        lines.append(f"{k}: total {attr[k]['total_pp']:+.2f}pp  legs {attr[k]['legs']}")
    lines.append("--- split ---")
    for k in ["3leg|ft|H1", "3leg|ft|H2", "3leg|base|H1", "3leg|base|H2",
              "4leg|ft|H1", "4leg|ft|H2", "4leg|base|H1", "4leg|base|H2"]:
        lines.append(f"{k:12s} cagr {split[k]['cagr']:6.2f}%  mdd {split[k]['mdd']:6.2f}%  calmar {split[k]['calmar']:5.2f}")
    lines.append("--- best legs ---")
    for c, p in res["best|legs"].items():
        q = res["best|legs_ref"][c]
        lines.append(f"best {c:4s} ft-cagr {p['cagr']:7.2f}% mdd {p['mdd']:6.2f}% calmar {p['calmar']:5.2f} "
                     f"| ref cagr {q['cagr']:7.2f}% mdd {q['mdd']:6.2f}% calmar {q['calmar']:5.2f}")
    lines.append(f"best ERC weights {res['best|ercw']}  scale {res['best|scale']:.3f}")
    lines.append(f"best corr {res['best|corr']}")
    print("\n".join(lines), flush=True)
    (F3 / "ft3_summary.txt").write_text("\n".join(lines), "utf-8")


if __name__ == "__main__":
    main()
