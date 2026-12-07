"""TimesFM 3.0 · CPU 小规模微调（多协变量模式）

做法
----
* 目标变量 1 个（对数收盘价），**协变量 5 个**（ATM IV / 25Δ skew / RV20 / 期限结构斜率 / IV 分位），
  走模型原生的 past-only covariates 通道（就是 tf3lib.predict 里 past_only_covariates 那条路）。
* 只解冻 **最后 2 层 Transformer + 输出头 + 前置 ResBlock**（约 36M / 331M 参数），其余冻结 ——
  CPU + 8.5GB 内存跑得动，也不容易把预训练知识训坏。
* 损失：9 个分位数的 pinball（分位数）损失，horizon=32 天。
* 用 `model.decode.__wrapped__` 走**和推理完全一样**的前向路径（含 RevIN / 去趋势 / 拼接），
  只是去掉 `@torch.no_grad()`，保证训练-推理一致。
* 存到 D:\\tf3\\finetune_timesfm3\\model_ft（原模型在 hf_cache 里，一个字都不动）。

用法
----
python ft_train.py --steps 200 --batch 8            # 正式
python ft_train.py --steps 2 --batch 4 --smoke      # 冒烟（不保存）
"""
from __future__ import annotations
from pathlib import Path

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import ft_data as D

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
HF = os.path.join(BASE, "hf_cache")
OUT = os.path.join(BASE, "finetune_timesfm3")
MODEL_DIR = os.path.join(OUT, "model_ft")
LOG_DIR = os.path.join(OUT, "logs")
PRETRAIN = "google/timesfm-3.0-pytorch"

os.environ.setdefault("HF_HOME", HF)
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def say(m=""):
    print(m, flush=True)


def pinball(pred, target, qs):
    """pred (b,1,h,nq) / target (b,1,h) → 标量"""
    t = target.unsqueeze(-1)
    e = t - pred
    q = torch.tensor(qs, dtype=pred.dtype, device=pred.device).view(1, 1, 1, -1)
    loss = torch.maximum(q * e, (q - 1) * e)
    return loss.mean()


def build_model():
    from timesfm3 import ModelConfig, TimesFM3Evaluator
    ev = TimesFM3Evaluator(ModelConfig(checkpoint_path=PRETRAIN, per_core_batch_size=8,
                                       device="cpu", cache_dir=HF))
    net = ev.model
    for p in net.parameters():
        p.requires_grad_(False)
    layers = net.transformer_stack.layers
    head_params, layer_params = [], []
    n_unfreeze = 2
    for lay in layers[-n_unfreeze:]:
        for p in lay.parameters():
            p.requires_grad_(True)
            layer_params.append(p)
    for mod in (net.output_head, net.pre_transformer_resblock):
        for p in mod.parameters():
            p.requires_grad_(True)
            head_params.append(p)
    n_tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in net.parameters())
    say(f"  trainable {n_tr / 1e6:.1f}M / {n_all / 1e6:.1f}M "
        f"({n_tr / n_all * 100:.1f}%)：最后 {n_unfreeze} 层 + 输出头 + 前置 ResBlock")
    return net, head_params, layer_params


def run_eval(net, X, C, Y, batch=8, max_n=None):
    """在给定窗口上算 pinball loss 和 MAE（中位数预测）。"""
    net.eval()
    n = len(X) if max_n is None else min(max_n, len(X))
    tot, cnt, mae = 0.0, 0, 0.0
    with torch.no_grad():
        for i in range(0, n, batch):
            xb = torch.from_numpy(X[i:i + batch])
            cb = torch.from_numpy(C[i:i + batch])
            yb = torch.from_numpy(Y[i:i + batch]).unsqueeze(1)
            h = yb.shape[-1]
            out = net.decode(target=xb.unsqueeze(1), horizon=h, past_only_covariates=cb)
            out = out[:, :1]
            tot += float(pinball(out, yb, QUANTILES)) * len(xb)
            med = out[..., 4]
            mae += float((med - yb).abs().mean()) * len(xb)
            cnt += len(xb)
    return dict(loss=tot / max(cnt, 1), mae=mae / max(cnt, 1), n=cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--hor", type=int, default=32)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--val-n", type=int, default=120)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(LOG_DIR, exist_ok=True)

    say("=" * 92)
    say("1) 数据")
    df = D.load_panel()
    df, cov_stats = D.zscore_covs(df)
    tr = df[df["prod"] != D.HOLD_OUT]
    te_unseen = df[df["prod"] == D.HOLD_OUT]
    Xtr, Ctr, Ytr, Mtr = D.make_windows(tr, a.ctx, a.hor, 4, None, D.TRAIN_END)
    Xva, Cva, Yva, Mva = D.make_windows(tr, a.ctx, a.hor, 4, D.VAL_LO, D.VAL_HI)
    # 退化窗口（长期停牌/涨跌停不动）在 RevIN 里会把方差除到 0 → 前向出现 inf
    def _clean(X, C):
        keep = (np.isfinite(X).all(axis=1) & np.isfinite(C).all(axis=(1, 2))
                & (X.std(axis=1) > 1e-4) & (C.std(axis=2) > 1e-6).all(axis=1))
        return keep
    k = _clean(Xtr, Ctr)
    say(f"  训练窗退化剔除 {int((~k).sum())} 个")
    Xtr, Ctr, Ytr, Mtr = Xtr[k], Ctr[k], Ytr[k], Mtr[k]
    k = _clean(Xva, Cva)
    Xva, Cva, Yva, Mva = Xva[k], Cva[k], Yva[k], Mva[k]
    say(f"  train {Xtr.shape} / val {Xva.shape}  协变量 {Ctr.shape[1]} 个: {D.COVS}")
    say(f"  品种 {sorted(tr['prod'].unique())}，留出品种 {D.HOLD_OUT}")
    say(f"  train 日期 {Mtr['date'].min().date()} ~ {Mtr['date'].max().date()}"
        f" ; val {Mva['date'].min().date()} ~ {Mva['date'].max().date()}")

    say("=" * 92)
    say("2) 模型（解冻最后 2 层 + 头）")
    t0 = time.time()
    net, head_params, layer_params = build_model()
    say(f"  装载 {time.time() - t0:.0f}s")

    opt = torch.optim.AdamW([
        {"params": layer_params, "lr": a.lr, "weight_decay": 0.01},
        {"params": head_params, "lr": a.head_lr, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.1)

    v0 = run_eval(net, Xva, Cva, Yva, a.batch, a.val_n)
    say(f"  微调前 val: pinball {v0['loss']:.5f}  MAE {v0['mae']:.5f}  (n={v0['n']})")

    say("=" * 92)
    say("3) 训练")
    rows = []
    best = dict(loss=v0["loss"], step=0)
    n = len(Xtr)
    rng = np.random.default_rng(a.seed)
    t_start = time.time()
    net.train()
    for step in range(1, a.steps + 1):
        idx = rng.integers(0, n, a.batch)
        xb = torch.from_numpy(Xtr[idx])
        cb = torch.from_numpy(Ctr[idx]).clamp(-10, 10)
        yb = torch.from_numpy(Ytr[idx]).unsqueeze(1)
        t0 = time.time()
        out = net.decode.__wrapped__(net, target=xb.unsqueeze(1), horizon=a.hor,
                                     past_only_covariates=cb)
        loss = pinball(out[:, :1], yb, QUANTILES)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            rows.append(dict(step=step, train_loss=float("nan"), grad_norm=float("nan"),
                             sec=time.time() - t0, lr=opt.param_groups[0]["lr"], skipped=1))
            say(f"  step {step:4d} 非有限损失，跳过")
            continue
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            [p for p in net.parameters() if p.requires_grad], 1.0)
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            rows.append(dict(step=step, train_loss=float(loss.detach()), grad_norm=float("nan"),
                             sec=time.time() - t0, lr=opt.param_groups[0]["lr"], skipped=1))
            say(f"  step {step:4d} 非有限梯度，跳过")
            continue
        opt.step()
        sched.step()
        dt = time.time() - t0
        rows.append(dict(step=step, train_loss=float(loss.detach()), grad_norm=float(gn), skipped=0,
                         sec=dt, lr=opt.param_groups[0]["lr"]))
        if step % 10 == 0 or step == 1:
            el = time.time() - t_start
            eta = el / step * (a.steps - step)
            say(f"  step {step:4d}/{a.steps}  loss {float(loss):.5f}  |g| {float(gn):.2f}"
                f"  {dt:.1f}s/step  eta {eta / 60:.1f}min")
        if step % a.val_every == 0 or step == a.steps:
            v = run_eval(net, Xva, Cva, Yva, a.batch, a.val_n)
            rows[-1].update(val_loss=v["loss"], val_mae=v["mae"])
            flag = ""
            if v["loss"] < best["loss"]:
                best = dict(loss=v["loss"], step=step, mae=v["mae"])
                flag = "  *best* -> 存盘"
                net.eval()
                net.save_pretrained(MODEL_DIR, config=net.to_dict())
            say(f"          val pinball {v['loss']:.5f}  MAE {v['mae']:.5f}{flag}")
            net.train()
        if a.smoke and step >= a.steps:
            break

    log = pd.DataFrame(rows)
    log.to_csv(os.path.join(LOG_DIR, "train_log.csv"), index=False, encoding="utf-8-sig")
    say(f"  训练完成 {time.time() - t_start:.0f}s；best val {best['loss']:.5f} @ step {best['step']}")

    if a.smoke:
        say("  [smoke] 不保存模型")
        return

    say("=" * 92)
    say("4) 保存（独立目录，不动原模型）")
    os.makedirs(MODEL_DIR, exist_ok=True)
    net.eval()
    if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
        net.save_pretrained(MODEL_DIR, config=net.to_dict())
    meta = dict(
        base_model=PRETRAIN, steps=a.steps, batch=a.batch, lr=a.lr, head_lr=a.head_lr,
        ctx=a.ctx, hor=a.hor, quantiles=QUANTILES, frozen="last2_layers+head+resblock",
        trainable_params=int(sum(p.numel() for p in net.parameters() if p.requires_grad)),
        total_params=int(sum(p.numel() for p in net.parameters())),
        covariates=D.COVS, cov_name_cn=D.COV_NAME_CN,
        products=sorted(tr["prod"].unique()), hold_out=D.HOLD_OUT,
        train_end=D.TRAIN_END, val=(D.VAL_LO, D.VAL_HI),
        n_train=int(len(Xtr)), n_val=int(len(Xva)),
        val_before=v0, val_best=best,
        cov_stats={k: {"mu": v[0], "sd": v[1]} for k, v in cov_stats.items()},
        train_seconds=round(time.time() - t_start, 1),
    )
    with open(os.path.join(MODEL_DIR, "finetune_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    with open(os.path.join(LOG_DIR, "train_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    say(f"  模型 -> {MODEL_DIR}")
    say("  " + ", ".join(sorted(os.listdir(MODEL_DIR))))


if __name__ == "__main__":
    main()
