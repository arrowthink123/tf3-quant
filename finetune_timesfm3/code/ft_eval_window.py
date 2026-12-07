"""在指定时间区间上评估 TimesFM3（零样本 or 微调后的模型）。

指标（都会写进报告里解释）：
  pinball  分位数损失（9 个分位数的平均，越小越好，训练就是最小化它）
  MAE      中位数预测的绝对误差（越小越好）
  NRMSE    MAE / 真值标准差（跨频率可比的"相对误差"）
  IC       中位数预测与真值的 Spearman 秩相关（越大越好，0 附近=没用）
  cov80    80% 预测区间（10%~90% 分位数）真正包住真值的比例（理想 0.80）

用法：
  python ft_eval_window.py --data ft_data3 --target rv15 --model base --split test
  python ft_eval_window.py --data ft_data3 --target rv15 --model ../model_lora_rv15_x --split test
"""
from __future__ import annotations
from pathlib import Path

import argparse
import importlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
HF = os.path.join(BASE, "hf_cache")
PRETRAIN = "google/timesfm-3.0-pytorch"
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def say(*a):
    print(*a, flush=True)


def pinball(pred, target, qs):
    t = target.unsqueeze(-1)
    e = t - pred
    q = torch.tensor(qs, dtype=pred.dtype, device=pred.device).view(1, 1, 1, -1)
    return torch.maximum(q * e, (q - 1) * e).mean()


def build(model, dev):
    from timesfm3 import ModelConfig, TimesFM3Evaluator
    return TimesFM3Evaluator(ModelConfig(checkpoint_path=model, per_core_batch_size=8,
                                         device=dev, cache_dir=HF)).model


def evaluate(net, X, C, Y, batch=8, dev="cpu", max_n=None, dump=None):
    net.eval()
    n = len(X) if max_n is None else min(max_n, len(X))
    tot, cnt, mae = 0.0, 0, 0.0
    med_all, act_all, prod_ic = [], [], []
    inside80 = 0
    cnt80 = 0
    with torch.no_grad():
        for i in range(0, n, batch):
            xb = torch.from_numpy(X[i:i + batch]).unsqueeze(1).to(dev)
            cb = torch.from_numpy(C[i:i + batch]).to(dev)
            yb = torch.from_numpy(Y[i:i + batch]).unsqueeze(1).to(dev)
            out = net.decode(target=xb, horizon=yb.shape[-1], past_only_covariates=cb)[:, :1]
            tot += float(pinball(out, yb, QUANTILES)) * len(xb)
            med = out[..., 4]
            mae += float((med - yb).abs().mean()) * len(xb)
            if out.shape[-1] >= QUANTILES.__len__():
                # 80% 区间 = 0.1 与 0.9 分位数
                if out.shape[-1] == len(QUANTILES):
                    lo, hi = out[..., 0], out[..., -1]
                    inside80 += int(((yb >= lo) & (yb <= hi)).sum().item())
                    cnt80 += int(yb.numel())
            h = yb.shape[-1] - 1
            med_all.append(med[..., h].detach().float().cpu().numpy().reshape(-1))
            act_all.append(yb[..., h].detach().float().cpu().numpy().reshape(-1))
            cnt += len(xb)
    m = np.concatenate(med_all); a = np.concatenate(act_all)
    if dump:
        pd.DataFrame({"pred": m, "actual": a}).to_parquet(dump, index=False)
    ic = float(spearmanr(m, a).statistic) if np.std(m) > 0 and np.std(a) > 0 else float("nan")
    return dict(pinball=tot / max(cnt, 1), mae=mae / max(cnt, 1), nrmse=mae / max(cnt, 1) / max(np.std(a), 1e-9),
                ic=ic, cov80=(inside80 / cnt80) if cnt80 else float("nan"), n=cnt,
                y_std=float(np.std(a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="ft_data3")
    ap.add_argument("--target", required=True)
    ap.add_argument("--model", default="base", help="base=预训练；或微调后模型目录")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--hor", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-n", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", default="", help="把预测/真值存成 parquet，便于画图")
    a = ap.parse_args()

    D = importlib.import_module(a.data)
    sp = getattr(D, "SPLITS", {}).get(a.target)
    TR_END, V_LO, V_HI, T_LO, T_HI = sp if sp else (D.TRAIN_END, D.VAL_LO, D.VAL_HI, None, None)
    ctx = a.ctx or (128 if a.target == "rv15" else 256)
    hor = a.hor or (16 if a.target == "rv15" else 32)

    dev = a.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(8)

    say(f"[{a.target}] 数据={a.data} 模型={a.model} 区间={a.split} ctx={ctx} hor={hor} device={dev}")
    df = D.zscore(D.load_target(a.target), a.target, ref_end=TR_END)
    tr = df[df["prod"] != D.HOLD_OUT]
    rng = {"train": (None, TR_END), "val": (V_LO, V_HI), "test": (T_LO, T_HI), "all": (None, None)}[a.split]
    X, C, Y, M = D.windows(tr, ctx, hor, 1, rng[0], rng[1])
    say(f"  窗口 {X.shape}")
    if len(X) == 0:
        raise SystemExit("没有窗口")

    model = PRETRAIN if a.model == "base" else a.model
    if model != PRETRAIN and not os.path.isdir(model) and os.path.isdir(model + "_noimprove"):
        say(f"  [warn] {model} 不存在，改用 {model}_noimprove")
        model = model + "_noimprove"
    t0 = time.time()
    net = build(model, dev)
    say(f"  模型就绪 {time.time()-t0:.0f}s")
    t0 = time.time()
    res = evaluate(net, X, C, Y, a.batch, dev, a.max_n or None, a.dump or None)
    res = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}
    res.update(target=a.target, data=a.data, model=a.model, split=a.split, ctx=ctx, hor=hor,
               seconds=round(time.time() - t0, 1), split_range=list(rng),
               n_products=int(M["prod"].nunique()),
               date_range=[str(M["date"].min()), str(M["date"].max())])
    say("  " + json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()
                           if k not in ("split_range", "date_range")}, ensure_ascii=False))
    out = a.out or os.path.join(BASE, "finetune_timesfm3", "logs",
                                f"eval_{a.target}_{a.split}_{os.path.basename(a.model.rstrip('/'))}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    say(f"  -> {out}")


if __name__ == "__main__":
    main()
