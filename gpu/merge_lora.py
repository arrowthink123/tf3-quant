"""把本地的 16.5 MB LoRA 小矩阵 + 1.3 GB 基础模型，合并成一个可直接调用的模型。

用法：
    python gpu/merge_lora.py --best finetune_timesfm3/remote_gpu_20261202/logs/lora_rv15_m15a_best.pt ^
                             --meta finetune_timesfm3/remote_gpu_20261202/logs/lora_rv15_m15a_meta.json ^
                             --out  finetune_timesfm3/model_local_rv15_m15a
    python gpu/merge_lora.py ... --dry-run      # 只检查键名能不能对上，不写 1.3 GB
"""
from __future__ import annotations
from pathlib import Path

import argparse
import json
import os
import sys

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[1]))
CODE = os.path.join(BASE, "finetune_timesfm3", "code")
sys.path.insert(0, CODE)
os.environ.setdefault("HF_HOME", os.path.join(BASE, "hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch  # noqa: E402

import ft_lora_train as FT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", required=True, help="训练产出的 *_best.pt（LoRA 小矩阵）")
    ap.add_argument("--meta", default="", help="同名的 *_meta.json（读 rank/alpha；不给就默认 8/16）")
    ap.add_argument("--out", required=True, help="输出目录（标准 TimesFM3Torch 格式）")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--alpha", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    rank, alpha = a.rank or 8, a.alpha or 16
    if a.meta and os.path.exists(a.meta):
        m = json.load(open(a.meta, encoding="utf-8"))
        rank = a.rank or int(m.get("lora_rank", rank))
        alpha = a.alpha or int(m.get("lora_alpha", alpha))
        print(f"[meta] target={m.get('target')} rank={rank} alpha={alpha} "
              f"ctx={m.get('ctx')} hor={m.get('hor')}")

    sd = torch.load(a.best, map_location="cpu")
    lora_keys = [k for k in sd if k.endswith(".A") or k.endswith(".B")]
    print(f"[load] {a.best}: {len(sd)} 个张量（其中 LoRA A/B {len(lora_keys)} 个）")

    print("[model] 加载基础模型 ...")
    net = FT.build_model("cpu")
    n = FT.apply_lora(net, rank, alpha, verbose=False)
    print(f"[lora] 注入 {n} 处 Linear（r={rank}, alpha={alpha}）")

    missing, unexpected = net.load_state_dict(sd, strict=False)
    bad = [k for k in unexpected if k.endswith((".A", ".B"))]
    print(f"[check] 未匹配的 LoRA 张量 {len(bad)} 个；缺失 {len(missing)} 个")
    if bad:
        print("  !! 键名对不上，前 3 个：", bad[:3])
        raise SystemExit("LoRA 与当前模型结构不匹配，别覆盖输出目录")
    if a.dry_run:
        print("[dry-run] 键名全部对得上，可以合并（正式跑去掉 --dry-run）")
        return

    FT.merge_lora(net)
    net.eval()
    os.makedirs(a.out, exist_ok=True)
    net.save_pretrained(a.out, config=net.to_dict())
    size = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out)) / 1e6
    print(f"[done] -> {a.out}（{size:.0f} MB）")
    print("  调用：")
    print("    from timesfm3 import ModelConfig, TimesFM3Evaluator")
    print(f"    ev = TimesFM3Evaluator(ModelConfig(checkpoint_path=r'{a.out}', device='cpu',"
          f" cache_dir=r'{os.environ['HF_HOME']}'))")


if __name__ == "__main__":
    main()
