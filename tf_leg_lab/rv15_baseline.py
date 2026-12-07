"""方案 S：期货 15 分钟波动（rv15）的「零成本基线」判决（2026-12-07）。

问的问题：**在花钱微调之前，先看这个问题有没有被 LightGBM / 简单持续性解释掉。**

三条基线（都用同样 5 个协变量、同样切分、同样 9 个分位）
    ① 持续性 persistence：未来 16 根的 log-rv = 当前这一根（推平）
    ② EWMA：当前值的指数加权（半衰 8 根）
    ③ LightGBM：9 个分位回归（objective=quantile），特征 = 当前 5 个协变量 + 当前 log-rv
    另给 ④「全取均值」= 训练集均值（最弱的参照）

指标（在 test = 2026-11-16~12-06 上算）
    pinball（9 个分位、16 个 horizon 的平均）｜MAE（中位数 vs 实际）｜
    IC(level)（预测均值 vs 实际均值，截面秩相关）｜IC(change)（预测变化 vs 实际变化）

产出
    tf_leg_lab/out/rv15_s/{baselines.json, preds.npz}
用法
    .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\rv15_baseline.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF3_BASE", str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune_timesfm3" / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "tf_leg_lab" / "out" / "rv15_s"
OUT.mkdir(parents=True, exist_ok=True)
Q = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
CTX, HOR, STRIDE = 256, 16, 1
CAP_TEST = 12          # 每条合约留最近 12 个窗口做测试


def say(*a):
    print(*a, flush=True)


def pinball(pred_q: np.ndarray, y: np.ndarray) -> float:
    """pred_q: (n,9,h)  y: (n,h)"""
    d = y[:, None, :] - pred_q
    loss = np.maximum(Q[:, None] * d, (Q[:, None] - 1) * d)
    return float(loss.mean())


def ic(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 20:
        return np.nan
    return float(spearmanr(a[m], b[m]).statistic)


def main() -> None:
    import ft_data7 as D
    df = D.load_target("rv15x", verbose=True)
    Z = D.zscore(df, "rv15x")
    Xtr, Ctr, Ytr, Mtr = D.windows(Z, CTX, HOR, STRIDE, None, D.TRAIN_END)
    Xte, Cte, Yte, Mte = D.windows(Z, CTX, HOR, STRIDE, D.TEST_LO, D.TEST_HI, per_prod=CAP_TEST)
    Xva, Cva, Yva, Mva = D.windows(Z, CTX, HOR, max(1, STRIDE // 2), D.VAL_LO, D.VAL_HI, per_prod=3)
    say(f"[窗] train {len(Xtr):,} / val {len(Xva):,} / test {len(Xte):,}")

    last_tr = Xtr[:, -1]
    last_te = Xte[:, -1]
    ymean = float(Ytr.mean())
    res = {}

    # ---------- ① 持续性：预测 = 当前值（推平 16 根），分位用训练残差分位
    resid = (last_tr[:, None] - Ytr).ravel()
    q_off = np.quantile(resid, Q)
    pred_p = np.repeat((last_te[:, None] + q_off[None, :])[:, :, None], HOR, axis=2)
    res["persistence"] = dict(pinball=pinball(pred_p, Yte),
                              mae=float(np.abs(pred_p[:, 4, :] - Yte).mean()))

    # ---------- ② EWMA（半衰 8 根）
    ewma = np.zeros(len(Xtr))
    for i, x in enumerate(Xtr):
        w = 0.5 ** (np.arange(len(x))[::-1] / 8.0)
        ewma[i] = float((x * w).sum() / w.sum())
    resid_e = (ewma[:, None] - Ytr).ravel()
    q_off_e = np.quantile(resid_e, Q)
    pred_e = np.repeat((ewma[:, None] + q_off_e[None, :])[:, :, None], HOR, axis=2)
    # 测试集同样算 EWMA
    ewma_te = np.array([float((x * (0.5 ** (np.arange(len(x))[::-1] / 8.0))).sum() /
                              (0.5 ** (np.arange(len(x))[::-1] / 8.0)).sum()) for x in Xte])
    pred_e_te = np.repeat((ewma_te[:, None] + q_off_e[None, :])[:, :, None], HOR, axis=2)
    res["ewma8"] = dict(pinball=pinball(pred_e_te, Yte),
                        mae=float(np.abs(pred_e_te[:, 4, :] - Yte).mean()))

    # ---------- ③ LightGBM：9 个分位回归
    import lightgbm as lgb
    Ftr = np.column_stack([Ctr[:, :, -1], last_tr])          # 5 协变量 + 当前 log-rv
    Fte = np.column_stack([Cte[:, :, -1], Xte[:, -1]])
    ytr = Ytr.mean(axis=1)                                 # 预测未来 16 根的平均
    preds, maes = [], []
    for q in Q:
        ds = lgb.Dataset(Ftr, label=ytr)
        m = lgb.train(dict(objective="quantile", alpha=float(q), learning_rate=0.05,
                           num_leaves=31, min_child_samples=40, feature_fraction=0.9,
                           bagging_fraction=0.8, bagging_freq=1, verbose=-1),
                      ds, num_boost_round=400)
        preds.append(m.predict(Fte))
    pred_l = np.repeat(np.stack(preds, axis=1)[:, :, None], HOR, axis=2)
    res["lightgbm"] = dict(pinball=pinball(pred_l, Yte),
                           mae=float(np.abs(pred_l[:, 4, :] - Yte).mean()))
    # 也报「每个 horizon 单独训练」的版本（更公平）
    preds_h, maes_h = [], []
    for h in range(HOR):
        ph = []
        for q in Q:
            ds = lgb.Dataset(Ftr, label=Ytr[:, h])
            m = lgb.train(dict(objective="quantile", alpha=float(q), learning_rate=0.05,
                               num_leaves=31, min_child_samples=40, feature_fraction=0.9,
                               bagging_fraction=0.8, bagging_freq=1, verbose=-1),
                          ds, num_boost_round=300)
            ph.append(m.predict(Fte))
        preds_h.append(np.stack(ph, axis=1))
    pred_lh = np.stack(preds_h, axis=2)                    # (n,9,h)
    res["lightgbm_perH"] = dict(pinball=pinball(pred_lh, Yte),
                                mae=float(np.abs(pred_lh[:, 4, :] - Yte).mean()))

    # ---------- ④ 全取均值
    base = np.full((len(Xte), 1), ymean) + q_off[None, :]
    pred_m = np.repeat(base[:, :, None], HOR, axis=2)
    res["mean"] = dict(pinball=pinball(pred_m, Yte),
                       mae=float(np.abs(pred_m[:, 4, :] - Yte).mean()))

    # ---------- 共同指标：IC(level) / IC(change)
    act_lv = Yte.mean(axis=1)
    act_ch = Yte.mean(axis=1) - last_te
    for nm, p in (("persistence", pred_p[:, 4, :].mean(axis=1)),
                  ("ewma8", pred_e_te[:, 4, :].mean(axis=1)),
                  ("lightgbm", pred_l[:, 4, :].mean(axis=1)),
                  ("lightgbm_perH", pred_lh[:, 4, :].mean(axis=1))):
        res[nm]["ic_level"] = ic(p, act_lv)
        res[nm]["ic_change"] = ic(p - last_te, act_ch)

    say("\n=== 基线结果（test = 2026-11-16~12-06）===")
    for k, v in res.items():
        say(f"  {k:16s} pinball {v['pinball']:.5f}  MAE {v['mae']:.5f}  "
            f"IC(level) {v.get('ic_level', float('nan')):+.3f}  IC(change) {v.get('ic_change', float('nan')):+.3f}")
    (OUT / "baselines.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    np.savez_compressed(OUT / "test_set.npz", Xte=Xte, Cte=Cte, Yte=Yte,
                        meta=Mte.astype(str).to_numpy())
    say(f"-> {OUT/'baselines.json'} / test_set.npz（{len(Xte):,} 窗）")


if __name__ == "__main__":
    main()
