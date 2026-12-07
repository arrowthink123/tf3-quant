"""TimesFM 3.0 冒烟测试（CPU）：单变量批量 + 多变量 + 协变量预测，并算误差。

用法:
    .venv\\Scripts\\python.exe test_timesfm3.py             # 完整测试
    .venv\\Scripts\\python.exe test_timesfm3.py --smoke      # 只跑一次最小推理（快速验证通路）

产物:
    outputs/forecast_week.csv       单变量 3 条序列的未来 32 天预测 + 分位
    outputs/forecast_multivar.csv   多变量联合预测（带 promo 协变量）
    outputs/plot.png                真值 vs 预测（含 10~90 分位带）
"""

import os
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
# 模型缓存放 D 盘，避免占满 C 盘（C 只剩 ~12G）
os.environ.setdefault("HF_HOME", os.path.join(BASE, "hf_cache"))

import numpy as np  # noqa: E402

HORIZON = 32
CACHE_DIR = os.path.join(BASE, "hf_cache")
OUT_DIR = os.path.join(BASE, "outputs")


def say(msg: str) -> None:
    print(msg, flush=True)


def load_csv(path):
    import csv

    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    dates = [r["date"] for r in rows]
    cols = {
        k: np.array([float(r[k]) for r in rows], dtype=np.float32)
        for k in rows[0]
        if k != "date"
    }
    return cols, dates


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def main(smoke: bool = False) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    cols, dates = load_csv(os.path.join(BASE, "data", "multivariate.csv"))
    os.makedirs(OUT_DIR, exist_ok=True)

    say("=" * 62)
    say("TimesFM 3.0 smoke test (CPU)")
    say("=" * 62)

    import torch
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    say(f"torch      : {torch.__version__}  cuda_available={torch.cuda.is_available()}")
    say(f"hf cache   : {CACHE_DIR}")

    t0 = time.time()
    cfg = ModelConfig(
        checkpoint_path="google/timesfm-3.0-pytorch",
        per_core_batch_size=8,
        device="cpu",
        cache_dir=CACHE_DIR,
    )
    model = TimesFM3Evaluator(cfg)
    say(f"[1] model loaded in {time.time() - t0:.1f}s")
    n_par = sum(p.numel() for p in model.model.parameters()) if hasattr(model, "model") else -1
    say(f"    global_context={model.global_context}  params={n_par / 1e6:.1f}M")

    # ---------- 最小通路验证 ----------
    if smoke:
        ctx = cols["sku_a"][:-HORIZON]
        t0 = time.time()
        out = model.predict(ctx, horizon=HORIZON, return_quantiles=True)
        say(f"[smoke] ctx={ctx.shape[0]} horizon={HORIZON} took {time.time() - t0:.1f}s")
        say(f"[smoke] forecast{out.forecast.shape} quantiles{out.quantiles.shape}")
        say(f"[smoke] first 5 preds: {np.round(out.forecast[:5], 2).tolist()}")
        say(f"[smoke] truth     5   : {np.round(cols['sku_a'][-HORIZON:][:5], 2).tolist()}")
        return 0

    # ---------- 测试 2：单变量批量（变长上下文） ----------
    say("")
    say("-" * 62)
    say("[2] univariate batch forecast (variable context lengths)")
    names = ["sku_a", "sku_b", "sku_c"]
    trunc = {"sku_a": 568, "sku_b": 400, "sku_c": 256}
    ctxs = [cols[n][-HORIZON - trunc[n]:-HORIZON] for n in names]
    truth = np.stack([cols[n][-HORIZON:] for n in names])
    naive = np.stack([np.full(HORIZON, cols[n][-HORIZON - 1]) for n in names])

    t0 = time.time()
    outs = list(
        model.predict_batch(ctxs, horizon=HORIZON, ts_ids=names, return_quantiles=True)
    )
    dt = time.time() - t0
    pred = np.stack([o.forecast for o in outs])
    q = np.stack([o.quantiles for o in outs])  # (3, H, 9)
    say(f"    {len(ctxs)} series, ctx={[len(c) for c in ctxs]}, horizon={HORIZON}")
    say(f"    took {dt:.2f}s  ({dt / len(ctxs) * 1000:.0f} ms/series)")
    say(f"    forecast shape {pred.shape}   quantiles shape {q.shape}")
    say("")
    say(f"    {'series':<8}{'model MAE':>11}{'naive MAE':>11}{'gain':>8}{'80% cov':>9}")
    for i, n in enumerate(names):
        lo, hi = q[i][:, 0], q[i][:, 8]
        cov = float(np.mean((truth[i] >= lo) & (truth[i] <= hi))) * 100
        gain = (1 - mae(pred[i], truth[i]) / mae(naive[i], truth[i])) * 100
        say(f"    {n:<8}{mae(pred[i], truth[i]):>11.2f}{mae(naive[i], truth[i]):>11.2f}{gain:>7.0f}%{cov:>8.0f}%")

    # 落盘 CSV
    with open(os.path.join(OUT_DIR, "forecast_week.csv"), "w", encoding="utf-8") as f:
        f.write("date,series,truth,pred,q10,q90\n")
        fut_dates = dates[-HORIZON:]
        for i, n in enumerate(names):
            for h in range(HORIZON):
                f.write(
                    f"{fut_dates[h]},{n},{truth[i][h]:.3f},{pred[i][h]:.3f},"
                    f"{q[i][h, 0]:.3f},{q[i][h, 8]:.3f}\n"
                )

    # ---------- 测试 3：多变量 + past-and-future 协变量 ----------
    say("")
    say("-" * 62)
    say("[3] multivariate forecast with past-and-future covariate (promo)")
    clen = 480
    target = np.stack([cols[n][-HORIZON - clen:-HORIZON] for n in names])  # (3, clen)
    promo_pf = cols["promo"][-HORIZON - clen:]                            # (clen+H,)
    promo_pf = promo_pf[None, :].astype(np.float32)

    t0 = time.time()
    out_mv = model.predict(
        target,
        horizon=HORIZON,
        past_future_covariates=promo_pf,
        return_quantiles=True,
        ts_id="basket",
    )
    dt = time.time() - t0
    mv = np.asarray(out_mv.forecast)
    mvq = np.asarray(out_mv.quantiles)
    say(f"    3 variates joint, ctx={clen}, covariate promo known {clen + HORIZON} days")
    say(f"    took {dt:.2f}s   forecast{mv.shape}  quantiles{mvq.shape}")
    say("")
    say(f"    {'series':<8}{'multi MAE':>11}{'uni MAE':>10}{'delta':>9}")
    for i, n in enumerate(names):
        say(f"    {n:<8}{mae(mv[i], truth[i]):>11.2f}{mae(pred[i], truth[i]):>10.2f}"
            f"{(mae(mv[i], truth[i]) - mae(pred[i], truth[i])):>+9.2f}")

    with open(os.path.join(OUT_DIR, "forecast_multivar.csv"), "w", encoding="utf-8") as f:
        f.write("date,series,truth,pred_multivar,pred_univar,q10,q90\n")
        fut_dates = dates[-HORIZON:]
        for i, n in enumerate(names):
            for h in range(HORIZON):
                f.write(
                    f"{fut_dates[h]},{n},{truth[i][h]:.3f},{mv[i][h]:.3f},{pred[i][h]:.3f},"
                    f"{mvq[i][h, 0]:.3f},{mvq[i][h, 8]:.3f}\n"
                )

    # ---------- 画图 ----------
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
        hist = 90
        for i, (ax, n) in enumerate(zip(axes, names)):
            hx = np.arange(-hist, 0)
            ax.plot(hx, cols[n][-HORIZON - hist:-HORIZON], color="#555", lw=1.4, label="history")
            fx = np.arange(0, HORIZON)
            ax.plot(fx, truth[i], color="black", lw=2, label="actual")
            ax.plot(fx, pred[i], color="#1f77b4", lw=1.8, label="TimesFM-3.0 uni")
            ax.fill_between(fx, q[i][:, 0], q[i][:, 8], color="#1f77b4", alpha=0.18,
                            label="10-90%")
            ax.plot(fx, mv[i], color="#d62728", lw=1.4, ls="--", label="TimesFM-3.0 multi")
            ax.axvline(0, color="gray", lw=0.8, ls=":")
            ax.set_title(f"{n}  (uni MAE {mae(pred[i], truth[i]):.2f} | "
                         f"multi MAE {mae(mv[i], truth[i]):.2f})", fontsize=10)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.legend(fontsize=8, ncol=5, loc="upper left")
        axes[-1].set_xlabel("days (0 = forecast origin)")
        fig.suptitle("TimesFM 3.0 CPU smoke test", fontsize=12)
        fig.tight_layout()
        p = os.path.join(OUT_DIR, "plot.png")
        fig.savefig(p, dpi=130)
        say("")
        say(f"[4] plot -> {p}")
    except Exception as e:  # 没装 matplotlib 也不影响主流程
        say(f"[4] plot skipped: {e}")

    say("")
    say("=" * 62)
    say("ALL TESTS PASSED")
    say(f"outputs -> {OUT_DIR}")
    say("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(smoke="--smoke" in sys.argv))
