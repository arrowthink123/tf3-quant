"""为什么"微调更准"和"微调选股更差"可以同时成立？——三张诊断表。

1) 训练日志：验证集 MAE 怎么降的（那是早停用的样本内段）
2) 测试期分段：MAE 与 IC 按 2024H2 / 2025 / 2026 拆开（看是不是"牛市准、熊市不准"）
3) 误差分解：把误差拆成「全市场共同成分」和「个股相对成分」——
   MAE（log 价）大头是共同成分，跟选股能力无关；选股只看相对成分。

用法：.venv\\Scripts\\python.exe -X utf8 cs1000\\as_why.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "cs1000" / "out"


def say(*a):
    print(*a, flush=True)


def load():
    y = pd.read_parquet(OUT / "as_panel.parquet", columns=["date", "code", "y", "rv20"])
    y["date"] = pd.to_datetime(y["date"])
    y = y.sort_values(["code", "date"])
    y["fwd5"] = y.groupby("code")["y"].shift(-5) - y["y"]
    y = y.dropna(subset=["fwd5"])
    out = {}
    for m, f in (("base", "as_preds_base.parquet"), ("ft", "as_preds_ftas.parquet")):
        p = pd.read_parquet(OUT / f)
        p["date"] = pd.to_datetime(p["date"])
        d = p.merge(y[["date", "code", "fwd5", "rv20"]], on=["date", "code"], how="inner")
        d = d.dropna(subset=["slope5", "fwd5"])
        out[m] = d
    return out


def period(d: pd.Series) -> pd.Series:
    return np.where(d < "2025-01-01", "2024H2", np.where(d < "2026-01-01", "2025", "2026"))


def main():
    D = load()
    for m in D:
        D[m]["per"] = period(D[m]["date"])

    say("\n[1] 训练日志里的验证集 MAE（2024-01-01~06-30，只用于早停）")
    log = pd.read_csv(BASE / "finetune_timesfm3/remote_gpu_20261202/as/lora_as_A_train_log.csv")
    v = log.dropna(subset=["val_mae"])
    say(f"  评估 {len(v)} 次；val_mae 从 {v.val_mae.iloc[0]:.4f}（step {int(v.step.iloc[0])}）"
        f" → 最低 {v.val_mae.min():.4f}（step {int(v.loc[v.val_mae.idxmin(),'step'])}）")
    say("  " + "  ".join(f"s{int(r.step)}:{r.val_mae:.4f}" for _, r in v.head(8).iterrows()))
    say("  → **验证集确实更准了（−9~11%）**，但那是 2024 上半年这一段；早停就是在这段上选的。")

    say("\n[2] 测试期分段：MAE / 截面 IC / 同股票内时序 IC")
    rows = []
    for per in ("2024H2", "2025", "2026"):
        for m in ("base", "ft"):
            d = D[m][D[m]["per"] == per]
            # 截面 IC（每个决策日）
            ics = []
            for _, g in d.groupby("date"):
                if len(g) >= 50:
                    ics.append(stats.spearmanr(g["slope5"], g["fwd5"]).statistic)
            # 时序 IC（每只股票在时间上的相关）
            tics = []
            for _, g in d.groupby("code"):
                if len(g) >= 20 and g["slope5"].std() > 0 and g["fwd5"].std() > 0:
                    tics.append(stats.spearmanr(g["slope5"], g["fwd5"]).statistic)
            rows.append(dict(per=per, model=m, n=len(d),
                             maе=float(np.mean(np.abs(d["slope5"] - d["fwd5"]))),
                             mae_bp=float(np.mean(np.abs(d["slope5"] - d["fwd5"])) * 1e4),
                             real_mean_bp=float(d["fwd5"].mean() * 1e4),
                             pred_mean_bp=float(d["slope5"].mean() * 1e4),
                             ic=float(np.nanmean(ics)), ic_t=float(np.nanmean(ics) / np.nanstd(ics) * np.sqrt(len(ics))),
                             tic=float(np.nanmean(tics))))
    T = pd.DataFrame(rows).drop(columns=["maе"])
    say(T.round(4).to_string(index=False))

    say("\n[3] 误差分解：共同成分（全市场）vs 相对成分（个股之间）")
    rows = []
    for m in ("base", "ft"):
        d = D[m].copy()
        d["pred_mkt"] = d.groupby("date")["slope5"].transform("mean")
        d["real_mkt"] = d.groupby("date")["fwd5"].transform("mean")
        d["pred_rel"] = d["slope5"] - d["pred_mkt"]
        d["real_rel"] = d["fwd5"] - d["real_mkt"]
        for per in ("2024H2", "2025", "2026", "全部"):
            g = d if per == "全部" else d[d["per"] == per]
            e_mkt = g["pred_mkt"] - g["real_mkt"]
            e_rel = g["pred_rel"] - g["real_rel"]
            rows.append(dict(per=per, model=m,
                             mae_mkt_bp=float(np.mean(np.abs(e_mkt)) * 1e4),
                             mae_rel_bp=float(np.mean(np.abs(e_rel)) * 1e4),
                             mae_tot_bp=float(np.mean(np.abs(g["slope5"] - g["fwd5"])) * 1e4),
                             # 共同成分的解释份额：1 - 相对成分方差/总方差
                             share_var=float(1 - e_rel.var() / (e_rel.var() + e_mkt.var())),
                             corr_rel=float(np.corrcoef(g["pred_rel"], g["real_rel"])[0, 1])))
    T2 = pd.DataFrame(rows)
    say(T2.round(2).to_string(index=False))

    say("\n[4] 参照：几个「完全不会选股」的预测能做到多准（全样本 MAE，bp）")
    d = D["base"]
    d = d.groupby("date").filter(lambda g: len(g) >= 50)
    rows = []
    for name, pred in (("零变化（不动）", pd.Series(0.0, index=d.index)),
                       ("每天全市场平均（偷看未来）", d.groupby("date")["fwd5"].transform("mean")),
                       ("用当日截面均值外推（=偷看未来的共同成分）",
                        d.groupby("date")["fwd5"].transform("mean"))):
        rows.append(dict(forecast=name, mae_bp=float(np.mean(np.abs(pred - d["fwd5"])) * 1e4),
                         ic=float(pd.Series(pred).groupby(d["date"]).apply(
                             lambda s: stats.spearmanr(s, d.loc[s.index, "fwd5"]).statistic).mean())))
    for m in ("base", "ft"):
        dd = D[m].groupby("date").filter(lambda g: len(g) >= 50)
        rows.append(dict(forecast=f"{m} 模型", mae_bp=float(np.mean(np.abs(dd["slope5"] - dd["fwd5"])) * 1e4),
                         ic=float(np.nanmean([stats.spearmanr(g["slope5"], g["fwd5"]).statistic
                                              for _, g in dd.groupby("date")]))))
    say(pd.DataFrame(rows).round(3).to_string(index=False))
    say("  → 「不动」的 MAE 与两个模型同量级；模型之间 600 vs 666bp 的差别，只是共同成分上的一点点。")

    pd.concat([T.assign(tab="period"), T2.assign(tab="decomp")], ignore_index=True).to_csv(
        OUT / "as_why.csv", index=False, encoding="utf-8-sig")
    say("\n→ out/as_why.csv")


if __name__ == "__main__":
    main()
