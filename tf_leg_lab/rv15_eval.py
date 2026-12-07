"""rv15x 评估：零样本 vs 3 个微调 seed（在固定的 test 窗口上）。

读 tf_leg_lab/out/rv15_s/test_set.npz（本地生成后上传），
对每个模型算 pinball（9 分位 × 16 horizon）/ MAE（中位数）/ IC(level) / IC(change) / cov80。

用法（云端）
    python3 rv15_eval.py --models base,model_lora_rv15x_s0,model_lora_rv15x_s1,model_lora_rv15x_s2
产出
    tf_leg_lab/out/rv15_s/eval_<model>.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", "/home/ubuntu/tf3/hf_cache")
BASE = Path(os.environ.get("TF3_BASE", "/home/ubuntu/tf3"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

Q = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
OUT = BASE / "tf_leg_lab" / "out" / "rv15_s"


def pinball(pred_q: np.ndarray, y: np.ndarray) -> float:
    d = y[:, None, :] - pred_q
    loss = np.maximum(Q[:, None] * d, (Q[:, None] - 1) * d)
    return float(loss.mean())


def ic(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 20 or np.nanstd(a[m]) == 0 or np.nanstd(b[m]) == 0:
        return float("nan")
    return float(spearmanr(a[m], b[m]).statistic)


def model_path(name: str) -> str:
    if name == "base":
        return "google/timesfm-3.0-pytorch"
    return str(BASE / "finetune_timesfm3" / name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="base,model_lora_rv15x_s0,model_lora_rv15x_s1,model_lora_rv15x_s2")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    Z = np.load(OUT / "test_set.npz", allow_pickle=False)
    Xte, Cte, Yte = Z["Xte"], Z["Cte"], Z["Yte"]
    last = Xte[:, -1]
    print(f"[test] {len(Xte):,} 窗", flush=True)

    from timesfm3 import ModelConfig, TimesFM3Evaluator
    res = {}
    for nm in [x.strip() for x in a.models.split(",") if x.strip()]:
        p = model_path(nm)
        print(f"[model] {nm} <- {p}", flush=True)
        net = TimesFM3Evaluator(ModelConfig(checkpoint_path=p, per_core_batch_size=64,
                                           device="cuda" if torch.cuda.is_available() else "cpu",
                                           cache_dir=str(BASE / "hf_cache"))).model
        net.eval()
        X = torch.from_numpy(Xte).cuda()
        Cc = torch.from_numpy(Cte).cuda()
        outs = []
        with torch.no_grad():
            for i in range(0, len(X), a.batch):
                o = net.decode(target=X[i:i + a.batch].unsqueeze(1), horizon=Yte.shape[1],
                               past_only_covariates=Cc[i:i + a.batch])
                outs.append(o[:, 0, :, :].float().cpu().numpy().transpose(0, 2, 1))   # (b, h, 9) -> (b, 9, h)
        P = np.concatenate(outs)
        pb = pinball(P, Yte)
        mae = float(np.abs(P[:, 4, :] - Yte).mean())
        med = P[:, 4, :].mean(axis=1)
        lv = Yte.mean(axis=1)
        ch = lv - last
        cov80 = float(((Yte >= P[:, 0, :]) & (Yte <= P[:, 8, :])).mean())
        res[nm] = dict(pinball=pb, mae=mae, ic_level=ic(med, lv), ic_change=ic(med - last, ch),
                       cov80=cov80, n=int(len(Xte)))
        print(f"  {nm}: pinball {pb:.5f}  MAE {mae:.5f}  IC(level) {res[nm]['ic_level']:+.3f}  "
              f"IC(change) {res[nm]['ic_change']:+.3f}  cov80 {cov80*100:.1f}%", flush=True)
        (OUT / f"eval_{nm}.json").write_text(json.dumps(res[nm], ensure_ascii=False, indent=1), "utf-8")
        del net
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    (OUT / "eval_all.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
