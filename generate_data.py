"""生成测试数据（纯 numpy + csv，无 pandas 依赖）。

产出:
  data/multivariate.csv  600 天、3 个相关销量序列 + promo 协变量(已知未来)
  data/univariate.json   3 条不同长度的单变量序列（用于批量单变量测试）
"""

import csv
import json
import os

import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
N_DAYS = 600
N_HOLDOUT = 32  # 最后 32 天作为"未来"，用来算误差


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(20260930)

    t = np.arange(N_DAYS, dtype=np.float64)
    dates = np.datetime64("2025-01-01") + t.astype("timedelta64[D]")

    # 共享潜在因子：慢趋势 + 年周期 + 周周期 + 噪声
    trend = 0.02 * t
    yearly = 6.0 * np.sin(2 * np.pi * t / 365.25)
    weekly = 3.0 * np.sin(2 * np.pi * t / 7.0)
    latent = trend + yearly + weekly + rng.normal(0, 1.0, N_DAYS)

    # 促销日：约 12% 的日子打折，促销当天+次日有明显拉升（次日靠 lag 效应）
    promo = (rng.random(N_DAYS) < 0.12).astype(np.float64)
    promo_effect = 8.0 * promo + 4.0 * np.r_[0.0, promo[:-1]]

    series = {}
    series["sku_a"] = 50 + latent + promo_effect + rng.normal(0, 1.5, N_DAYS)
    series["sku_b"] = 30 + 0.7 * latent + 1.5 * promo_effect + rng.normal(0, 1.5, N_DAYS)
    series["sku_c"] = 18 - 0.3 * latent + 0.5 * promo_effect + rng.normal(0, 1.2, N_DAYS)
    for k in series:
        series[k] = np.round(np.clip(series[k], 1.0, None), 3)

    with open(os.path.join(OUT_DIR, "multivariate.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "sku_a", "sku_b", "sku_c", "promo"])
        for i in range(N_DAYS):
            w.writerow([
                str(dates[i]),
                f"{series['sku_a'][i]:.3f}",
                f"{series['sku_b'][i]:.3f}",
                f"{series['sku_c'][i]:.3f}",
                int(promo[i]),
            ])

    # 单变量：三条长度不同的序列（截断到不同长度，测试变长 batch）
    uni = {
        "sku_a_400": np.round(series["sku_a"][:400], 3).tolist(),
        "sku_b_320": np.round(series["sku_b"][:320], 3).tolist(),
        "sku_c_256": np.round(series["sku_c"][:256], 3).tolist(),
    }
    with open(os.path.join(OUT_DIR, "univariate.json"), "w", encoding="utf-8") as f:
        json.dump(uni, f)

    print(f"[ok] {OUT_DIR}\\multivariate.csv  ({N_DAYS} 行, 3 序列 + promo)")
    print(f"[ok] {OUT_DIR}\\univariate.json    ({ {k: len(v) for k, v in uni.items()} })")
    print(f"[info] 末尾 {N_HOLDOUT} 天留作预测对错的检验集")
    for k, v in series.items():
        mu, sd = float(np.mean(v)), float(np.std(v))
        nv = float(np.mean(np.abs(v[-N_HOLDOUT:] - v[-N_HOLDOUT - 1:-1])))  # naive 基线 MAE
        print(f"       {k}: mean={mu:7.2f} std={sd:5.2f}  朴素基线MAE≈{nv:5.2f}")


if __name__ == "__main__":
    main()
