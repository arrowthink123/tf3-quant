"""第二轮微调：LoRA（全 20 层）+ 目标换成 波动率 / 期限结构斜率。

和第一轮的区别
  · 冻结方式：不再「只解冻最后 2 层」，而是**全 20 层都加 LoRA**（r=8, α=16），
    可训练参数约 4.1M（1.2%），比第一轮 35.7M 还少，但覆盖面是全网络；
  · 目标：log(rv20) / ts_slope（价格已经证伪，不再做）；
  · 保存前把 LoRA **合并**回主干权重，存出来就是标准 TimesFM3Torch，
    可以 `TimesFM3Forecaster.from_pretrained(dir)` 直接加载，不需要额外代码。

用法
  python ft_lora_train.py --target rv   --steps 150
  python ft_lora_train.py --target slope --steps 150
  python ft_lora_train.py --target rv --steps 2 --smoke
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
from torch import nn

import ft_data2 as D2

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
HF = os.path.join(BASE, "hf_cache")
OUT = os.path.join(BASE, "finetune_timesfm3")
LOG_DIR = os.path.join(OUT, "logs")
PRETRAIN = "google/timesfm-3.0-pytorch"
os.environ.setdefault("HF_HOME", HF)
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
LORA_TARGETS = ("query_proj", "key_proj", "value_proj", "out_proj", "ff0", "ff1")


def say(m=""):
    print(m, flush=True)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        dev, dt = base.weight.device, base.weight.dtype
        self.A = nn.Parameter(torch.zeros(r, base.in_features, device=dev, dtype=dt))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        y = self.base(x)
        return y + ((x @ self.A.t()) @ self.B.t()) * self.scale

    @torch.no_grad()
    def merge(self):
        self.base.weight.data += (self.B @ self.A) * self.scale


def apply_lora(model, r=8, alpha=16, verbose=True):
    n_lora = 0
    for mod in model.modules():
        for name in LORA_TARGETS:
            child = getattr(mod, name, None)
            if isinstance(child, nn.Linear):
                setattr(mod, name, LoRALinear(child, r, alpha))
                n_lora += 1
    if verbose:
        say(f"  LoRA 注入 {n_lora} 个 Linear（r={r}, alpha={alpha}）")
    return n_lora


def merge_lora(model):
    n = 0
    for mod in model.modules():
        for name in LORA_TARGETS:
            child = getattr(mod, name, None)
            if isinstance(child, LoRALinear):
                child.merge()
                setattr(mod, name, child.base)
                n += 1
    return n


def pinball(pred, target, qs):
    t = target.unsqueeze(-1)
    e = t - pred
    q = torch.tensor(qs, dtype=pred.dtype, device=pred.device).view(1, 1, 1, -1)
    return torch.maximum(q * e, (q - 1) * e).mean()


# 设备：本地 CPU，云端 GPU（timesfm3 支持 ModelConfig(device=...)）
DEV = "cpu"


def T(x):
    """numpy -> 当前设备的 tensor。"""
    return torch.from_numpy(np.ascontiguousarray(x)).to(DEV)


def build_model(dev="cpu"):
    from timesfm3 import ModelConfig, TimesFM3Evaluator
    ev = TimesFM3Evaluator(ModelConfig(checkpoint_path=PRETRAIN, per_core_batch_size=8,
                                       device=dev, cache_dir=HF))
    return ev.model


def run_eval(net, X, C, Y, batch=8, max_n=None, h_ic=20):
    """loss=pinball；mae=全 horizon 中位数 MAE；mae_h=最后第 h_ic 步的 MAE；ic=该步的 Spearman。"""
    from scipy.stats import spearmanr
    net.eval()
    n = len(X) if max_n is None else min(max_n, len(X))
    tot, cnt, mae = 0.0, 0, 0.0
    pred_h, act_h = [], []
    with torch.no_grad():
        for i in range(0, n, batch):
            xb = T(X[i:i + batch]).unsqueeze(1)
            cb = T(C[i:i + batch])
            yb = T(Y[i:i + batch]).unsqueeze(1)
            out = net.decode(target=xb, horizon=yb.shape[-1], past_only_covariates=cb)[:, :1]
            tot += float(pinball(out, yb, QUANTILES)) * len(xb)
            med = out[..., 4]
            mae += float((med - yb).abs().mean()) * len(xb)
            if med.shape[-1] >= h_ic:
                pred_h.append(med[..., h_ic - 1].detach().float().cpu().numpy())
                act_h.append(yb[..., h_ic - 1].detach().float().cpu().numpy())
            cnt += len(xb)
    mae_h = ic = float("nan")
    if pred_h:
        p = np.concatenate(pred_h)
        a = np.concatenate(act_h)
        mae_h = float(np.abs(p - a).mean())
        if np.std(p) > 0 and np.std(a) > 0:
            ic = float(spearmanr(p, a).statistic)
    return dict(loss=tot / max(cnt, 1), mae=mae / max(cnt, 1), mae_h=mae_h, ic=ic, n=cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="rv/slope(ft_data2) 或 rv15/rvD(ft_data3)")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--hor", type=int, default=32)
    ap.add_argument("--val-every", type=int, default=20)
    ap.add_argument("--val-n", type=int, default=120)
    ap.add_argument("--tag", default="",
                    help="输出后缀：网格实验时避免互相覆盖（cloud sweep 使用）")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--data", default="ft_data2", choices=["ft_data2", "ft_data3", "ft_data4", "ft_data5", "ft_data6", "ft_data7"],
                    help="数据模块：ft_data2=原 17 品种日频；ft_data3=15 分钟/全品种日频")
    ap.add_argument("--stride", type=int, default=4, help="窗口步长（ft_data3 建议 1~3）")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="auto=有卡就用卡（云端 GPU）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--early-metric", choices=["pinball", "mae", "ic"], default="pinball",
                    help="验证集早停指标：pinball(旧) / mae(第20步中位数MAE，越小越好) / ic(越大越好)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    global DEV, D2
    import importlib
    D2 = importlib.import_module(a.data)
    if a.target not in D2.SPEC:
        raise SystemExit(f"--target {a.target} 不在 {a.data}.SPEC 里：{list(D2.SPEC)}")

    global DEV
    if a.device == "auto":
        DEV = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        DEV = a.device
    if DEV == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    TAG = f"_{a.tag}" if a.tag else ""
    MODEL_DIR = os.path.join(OUT, f"model_lora_{a.target}{TAG}")
    os.makedirs(LOG_DIR, exist_ok=True)
    BEST_LORA = os.path.join(LOG_DIR, f"lora_{a.target}{TAG}_best.pt")

    say("=" * 92)
    splits = getattr(D2, "SPLITS", {}).get(a.target)
    if splits:
        TR_END, V_LO, V_HI = splits[0], splits[1], splits[2]
    else:
        TR_END, V_LO, V_HI = D2.TRAIN_END, D2.VAL_LO, D2.VAL_HI
    say(f"1) 数据：{a.data} / 目标 = {a.target}（y={D2.SPEC[a.target]['y']}）"
        f"  切分 train≤{TR_END} val={V_LO}~{V_HI}  stride={a.stride}")
    df = D2.load_target(a.target)
    df = D2.zscore(df, a.target, ref_end=TR_END)
    tr = df[df["prod"] != D2.HOLD_OUT]
    Xtr, Ctr, Ytr, Mtr = D2.windows(tr, a.ctx, a.hor, a.stride, None, TR_END)
    Xva, Cva, Yva, Mva = D2.windows(tr, a.ctx, a.hor, max(1, a.stride // 2), V_LO, V_HI)
    say(f"  train {Xtr.shape} / val {Xva.shape} 协变量 {D2.SPEC[a.target]['covs']}")
    say(f"  train {Mtr['date'].min().date()} ~ {Mtr['date'].max().date()}")

    say("=" * 92)
    say(f"2) 模型 + LoRA  (device={DEV})")
    t0 = time.time()
    net = build_model(DEV)
    apply_lora(net, a.rank, a.alpha)
    n_tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in net.parameters())
    say(f"  trainable {n_tr / 1e6:.2f}M / {n_all / 1e6:.1f}M（{n_tr / n_all * 100:.2f}%）"
        f"  装载 {time.time() - t0:.0f}s")

    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.05)

    v0 = run_eval(net, Xva, Cva, Yva, a.batch, a.val_n)
    say(f"  微调前 val: pinball {v0['loss']:.5f}  MAE {v0['mae']:.5f}")

    say("=" * 92)
    say("3) 训练（LoRA）")
    rows, best = [], dict(loss=v0["loss"], step=0, mae=v0["mae"], mae_h=v0["mae_h"], ic=v0["ic"])

    def _key(v):
        if a.early_metric == "mae":
            return v["mae_h"] if np.isfinite(v["mae_h"]) else v["mae"]
        if a.early_metric == "ic":
            return -(v["ic"] if np.isfinite(v["ic"]) else -9)
        return v["loss"]

    best_key = _key(v0)
    n = len(Xtr)
    rng = np.random.default_rng(a.seed)
    net.train()
    t_start = time.time()
    for step in range(1, a.steps + 1):
        idx = rng.integers(0, n, a.batch)
        xb = T(Xtr[idx]).unsqueeze(1)
        cb = T(Ctr[idx])
        yb = T(Ytr[idx]).unsqueeze(1)
        t0 = time.time()
        out = net.decode.__wrapped__(net, target=xb, horizon=a.hor, past_only_covariates=cb)
        loss = pinball(out[:, :1], yb, QUANTILES)
        opt.zero_grad(set_to_none=True)
        rec = dict(step=step, train_loss=float(loss.detach()), grad_norm=np.nan,
                   sec=time.time() - t0, lr=opt.param_groups[0]["lr"], skipped=0)
        if not torch.isfinite(loss):
            rows.append(rec)
            say(f"  step {step:4d} 非有限损失，跳过")
            continue
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            rec["skipped"] = 1
            rows.append(rec)
            say(f"  step {step:4d} 非有限梯度，跳过")
            continue
        rec["grad_norm"] = float(gn)
        opt.step()
        sched.step()
        rec["sec"] = time.time() - t0
        rows.append(rec)
        if step % 10 == 0 or step == 1:
            el = time.time() - t_start
            say(f"  step {step:4d}/{a.steps}  loss {float(loss):.5f}  |g| {float(gn):.3f}"
                f"  {rec['sec']:.1f}s/step  eta {el / step * (a.steps - step) / 60:.1f}min")
        if (step % a.val_every == 0 or step == a.steps) and not a.smoke:
            v = run_eval(net, Xva, Cva, Yva, a.batch, a.val_n)
            rows[-1].update(val_loss=v["loss"], val_mae=v["mae"], val_mae_h=v["mae_h"], val_ic=v["ic"])
            flag = ""
            if _key(v) < best_key:
                best_key = _key(v)
                best = dict(loss=v["loss"], step=step, mae=v["mae"],
                            mae_h=v["mae_h"], ic=v["ic"])
                flag = f"  *best({a.early_metric})* -> 记录 LoRA 权重"
                # 只存 LoRA 的两个小矩阵（约 16MB），不复制 1.3GB 的整模型
                torch.save({k: v.detach().float().cpu().clone() for k, v in net.state_dict().items()
                            if k.endswith(".A") or k.endswith(".B")}, BEST_LORA)
            say(f"          val pinball {v['loss']:.5f}  MAE {v['mae']:.5f}{flag}")

    pd.DataFrame(rows).to_csv(os.path.join(LOG_DIR, f"lora_{a.target}{TAG}_train_log.csv"),
                              index=False, encoding="utf-8-sig")
    say(f"  训练完成 {(time.time() - t_start) / 60:.1f} min；best val {best['loss']:.5f} @ {best['step']}")

    if a.smoke:
        say("  [smoke] 不保存")
        return

    say("=" * 92)
    say("4) 合并 LoRA 并保存（标准 TimesFM3Torch 格式，可直接 from_pretrained）")
    if best["step"] == 0:
        say("  [warn] 验证集从未改善 → 不覆盖 model_*，另存 _noimprove 备查")
        MODEL_DIR = MODEL_DIR + "_noimprove"
    if os.path.exists(BEST_LORA):
        sd = torch.load(BEST_LORA, map_location="cpu")
        missing = net.load_state_dict(sd, strict=False)
        say(f"  载入 val 最优 LoRA（{len(sd)} 个张量）")
        del missing
    net.eval()
    save_merged(net, MODEL_DIR)
    meta = dict(base_model=PRETRAIN, target=a.target, y_field=D2.SPEC[a.target]["y"],
                log_y=D2.SPEC[a.target]["log_y"], steps=a.steps, batch=a.batch, lora_lr=a.lr,
                lora_rank=a.rank, lora_alpha=a.alpha, lora_modules=list(LORA_TARGETS),
                ctx=a.ctx, hor=a.hor, quantiles=QUANTILES,
                trainable_params=int(n_tr), total_params=int(n_all),
                covariates=D2.SPEC[a.target]["covs"], cov_name_cn=D2.SPEC[a.target]["cn"],
                products=sorted(tr["prod"].unique()), hold_out=D2.HOLD_OUT,
                n_products=int(tr["prod"].nunique()),
                train_end=TR_END, val=(V_LO, V_HI), data_module=a.data, stride=a.stride,
                n_train=int(len(Xtr)), n_val=int(len(Xva)),
                val_before=v0, val_best=best,
                train_minutes=round((time.time() - t_start) / 60, 1), note="LoRA 已合并进主干权重")
    with open(os.path.join(MODEL_DIR, "finetune_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    with open(os.path.join(LOG_DIR, f"lora_{a.target}{TAG}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    say(f"  模型 -> {MODEL_DIR}")


def save_merged(net, dst):
    """合并 LoRA → 存成标准格式；存完再把手上的模型恢复成带 LoRA 的（继续训练）。"""
    import copy
    snap = copy.deepcopy(net)          # 深拷贝一份来合并，避免影响训练中的权重
    merge_lora(snap)
    snap = snap.to("cpu")              # 存权重一律落在 CPU，云端 GPU 也一样
    os.makedirs(dst, exist_ok=True)
    snap.save_pretrained(dst, config=snap.to_dict())


if __name__ == "__main__":
    main()
