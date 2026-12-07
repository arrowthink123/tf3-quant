"""零样本 + 后处理校准：不训练，能不能拿到微调那 +4%？

思路：微调在验证集上把中位数预测推准了（+4.0%），但那 4% 可能只是「系统性偏差」。
如果只是偏差，用几行最小二乘就能修掉 —— 成本几分钟，不碰模型。

四种校准（全部**在验证集 2025 上拟合**，在**测试集 2026 上评估**）：
  raw       不校准（基准）
  lin       线性：y = a·ŷ + b            （修幅度+水平偏差）
  shrink    收缩到「上期值」：y = w·ŷ + (1−w)·上一期
  lin+sh    先收缩再线性
  roll_lin  滚动线性：每个测试日期只用「当日之前」的数据重新拟合 a、b（更贴近实盘）
另做区间校准：把 q10/q90 的半宽乘以 c，使 80% 命中率在验证集成立，看测试集覆盖率是否跟着变好。

用法：python ft_calib.py [--target rv|slope] [--horizon 20]
"""
from __future__ import annotations
from pathlib import Path

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
LOG = os.path.join(BASE, "finetune_timesfm3", "logs")
VAR = "zs_cov"


def say(m=""):
    print(m, flush=True)


def _rowdata(path, target, h):
    R = pd.read_csv(path)
    R = R[(R.horizon == h) & (R.variant == VAR)].copy()
    R["last"] = R.pred_last - R.pred_delta          # 起点（上一期）的值
    R = R.dropna(subset=["pred_last", "act_last", "last"])
    return R


def fit_lin(pred, act):
    X = np.column_stack([np.ones(len(pred)), pred])
    c, *_ = np.linalg.lstsq(X, act, rcond=None)
    return c  # (b, a)


def apply_lin(c, pred):
    return c[0] + c[1] * np.asarray(pred, float)


def fit_shrink(pred, act, last):
    X = np.column_stack([pred, last])
    c, *_ = np.linalg.lstsq(X, act, rcond=None)
    return c  # (w_pred, w_last)


def metrics(pred, act):
    pred, act = np.asarray(pred, float), np.asarray(act, float)
    return dict(mae=float(np.abs(pred - act).mean()), bias=float((pred - act).mean()))


def paired_z(df, col_a, col_b, by=("prod", "date")):
    d = (df[col_a] - df[col_b]).dropna()
    if len(d) < 5 or d.std() == 0:
        return np.nan
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def band_calib(val, test):
    """区间校准：找 c 让验证集 80% 的名义区间真的覆盖 80%；再看测试集覆盖率。"""
    def cov(df, c):
        half = df.band_mean.to_numpy() * c / 2
        return float(np.mean(np.abs(df.act_last.to_numpy() - df.pred_last.to_numpy()) <= half))
    cs = np.linspace(0.5, 4.0, 71)
    c_cov = [(c, cov(val, c)) for c in cs]
    c_best = min(c_cov, key=lambda x: abs(x[1] - 0.8))[0]
    return dict(c_best=float(c_best), cov_val_raw=cov(val, 1.0), cov_val_cal=cov(val, c_best),
                cov_test_raw=cov(test, 1.0), cov_test_cal=cov(test, c_best),
                band_err_corr_test=float(spearmanr(test.band_mean, test.err_last).statistic))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="rv")
    ap.add_argument("--horizon", type=int, default=20)
    a = ap.parse_args()

    path = os.path.join(LOG, f"lora_{a.target}_eval_rows.csv")
    R = _rowdata(path, a.target, a.horizon)
    val = R[R.split == "val"].reset_index(drop=True)
    test = R[R.split == "test"].reset_index(drop=True)
    say(f"验证 {len(val)} 行 / 测试 {len(test)} 行（目标 {a.target}，H={a.horizon}）")

    out = {}

    # ---------- 基准
    for name, df in (("val", val), ("test", test)):
        out[name] = {"raw": metrics(df.pred_last, df.act_last)}

    # ---------- 1) 线性（验证集拟合）
    c_lin = fit_lin(val.pred_last, val.act_last)
    say(f"  线性校准 a={c_lin[1]:.4f}  b={c_lin[0]:+.4f}")
    val["p_lin"], test["p_lin"] = apply_lin(c_lin, val.pred_last), apply_lin(c_lin, test.pred_last)
    out["val"]["lin"], out["test"]["lin"] = metrics(val.p_lin, val.act_last), metrics(test.p_lin, test.act_last)

    # ---------- 2) 收缩到上一期
    c_sh = fit_shrink(val.pred_last, val.act_last, val.last)
    say(f"  收缩权重 w_pred={c_sh[0]:.4f}  w_last={c_sh[1]:.4f}")
    val["p_sh"] = c_sh[0] * val.pred_last + c_sh[1] * val.last
    test["p_sh"] = c_sh[0] * test.pred_last + c_sh[1] * test.last
    out["val"]["shrink"], out["test"]["shrink"] = metrics(val.p_sh, val.act_last), metrics(test.p_sh, test.act_last)

    # ---------- 3) 先收缩再线性
    c_lin2 = fit_lin(val.p_sh, val.act_last)
    val["p_shl"] = apply_lin(c_lin2, val.p_sh)
    test["p_shl"] = apply_lin(c_lin2, test.p_sh)
    out["val"]["lin+sh"], out["test"]["lin+sh"] = metrics(val.p_shl, val.act_last), metrics(test.p_shl, test.act_last)

    # ---------- 4) 滚动线性（每个测试日只用当日之前的数据）
    test["p_roll"] = np.nan
    for d in sorted(test.date.unique()):
        m = (test.date == d).to_numpy()
        hp = np.r_[val.pred_last.to_numpy(), test.loc[test.date < d, "pred_last"].to_numpy()]
        ha = np.r_[val.act_last.to_numpy(), test.loc[test.date < d, "act_last"].to_numpy()]
        cc = fit_lin(hp, ha) if len(hp) > 20 else c_lin
        test.loc[m, "p_roll"] = apply_lin(cc, test.loc[m, "pred_last"].to_numpy())
    out["test"]["roll_lin"] = metrics(test.p_roll, test.act_last)

    # ---------- 汇总
    say("")
    say(f"{'方案':<12}{'验证MAE':>10}{'测试MAE':>10}{'测试bias':>10}{'vs原始%':>9}{'配对z':>8}")
    raw_t = out["test"]["raw"]["mae"]
    rows = []
    for k in ["raw", "lin", "shrink", "lin+sh", "roll_lin"]:
        if k not in out["test"]:
            out["test"][k] = out["test"].get(k, {})
        col = {"raw": "pred_last", "lin": "p_lin", "shrink": "p_sh",
               "lin+sh": "p_shl", "roll_lin": "p_roll"}[k]
        z = np.nan if k == "raw" else paired_z(test, col, "pred_last")
        v = out["val"].get(k, {}).get("mae", np.nan)
        t = out["test"][k]["mae"]
        say(f"{k:<12}{v:>10.4f}{t:>10.4f}{out['test'][k]['bias']:>+10.4f}"
            f"{(1 - t / raw_t) * 100:>8.1f}%{z:>8.2f}")
        rows.append(dict(scheme=k, val_mae=v, test_mae=t, test_bias=out["test"][k]["bias"],
                         vs_raw=(1 - t / raw_t) * 100, z_vs_raw=z))

    # ---------- 对照：微调后（同一批窗口）
    F = pd.read_csv(path)
    F = F[(F.horizon == a.horizon) & (F.variant == "ft_cov") & (F.split == "test")]
    ft_mae = float(np.abs(F.pred_last - F.act_last).mean()) if len(F) else np.nan
    say(f"\n对照：同一批窗口里，微调后测试 MAE = {ft_mae:.4f}"
        f"（原始零样本 {raw_t:.4f}）")

    # ---------- 区间校准
    B = band_calib(val, test)
    say("")
    say("区间校准（名义 80% 区间）：")
    say(f"  验证集覆盖率 {B['cov_val_raw'] * 100:.0f}% → 乘系数 c={B['c_best']:.2f} 后 {B['cov_val_cal'] * 100:.0f}%")
    say(f"  测试集覆盖率 {B['cov_test_raw'] * 100:.0f}% → 同样 c 后 {B['cov_test_cal'] * 100:.0f}%")
    say(f"  带宽 vs 误差 相关（测试）{B['band_err_corr_test']:+.3f}")

    res = dict(target=a.target, horizon=a.horizon, n_val=len(val), n_test=len(test),
               schemes=rows, ft_test_mae=ft_mae, band=B,
               coef=dict(lin_a=float(c_lin[1]), lin_b=float(c_lin[0]),
                         shrink_wpred=float(c_sh[0]), shrink_wlast=float(c_sh[1])))
    p = os.path.join(LOG, f"calib_{a.target}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    say(f"\n-> {p}")


if __name__ == "__main__":
    main()
