#!/usr/bin/env bash
# 云端 GPU 环境准备（优云智算 / 任意 Linux GPU 机器）
#   bash setup_remote.sh              # 建 venv + 装依赖 + 预拉权重
#   SKIP_PULL=1 bash setup_remote.sh  # 不预拉模型
set -euo pipefail

BASE=${TF3_BASE:-$PWD}
VENV=$BASE/.venv
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-$BASE/hf_cache}
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1

echo "== [1/5] base tools =="
if ! python3 -m pip --version >/dev/null 2>&1; then
  echo "  installing python3-pip / python3-venv ..."
  (sudo apt-get update -qq && sudo apt-get install -y -qq python3-pip python3-venv) || true
fi
python3 -V

echo "== [2/5] venv -> $VENV =="
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV" || { sudo apt-get install -y -qq python3-venv && python3 -m venv "$VENV"; }
fi
PIP="$VENV/bin/pip"
$PIP config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple >/dev/null
$PIP install -q -U pip setuptools wheel

echo "== [3/5] torch (CUDA) =="
if $VENV/bin/python -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  $VENV/bin/python -c "import torch;print('  have torch',torch.__version__,'cuda',torch.version.cuda,'gpus',torch.cuda.device_count())"
else
  echo "  installing torch (tsinghua pypi first, then pytorch cu124 index) ..."
  $PIP install torch 2>&1 | tail -2 || $PIP install torch --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -2
  $VENV/bin/python -c "import torch;print('  torch',torch.__version__,'cuda_ok',torch.cuda.is_available())"
fi

echo "== [4/5] other deps =="
$PIP install -q "timesfm==3.0.2" pandas pyarrow scipy matplotlib

echo "== [5/5] warm up TimesFM3 weights =="
mkdir -p "$HF_HOME" "$BASE/db/tables" "$BASE/finetune_timesfm3/logs"
if [ "${SKIP_PULL:-0}" != "1" ]; then
  $VENV/bin/python - <<'PY'
import os, time, torch
t0 = time.time()
from timesfm3 import ModelConfig, TimesFM3Evaluator
dev = "cuda" if torch.cuda.is_available() else "cpu"
ev = TimesFM3Evaluator(ModelConfig(cache_dir=os.environ["HF_HOME"], device=dev))
n = sum(p.numel() for p in ev.model.parameters()) / 1e6
print(f"  weights ready in {time.time()-t0:.0f}s  device={dev}  params={n:.1f}M")
if dev == "cuda":
    print(f"  vram allocated {torch.cuda.memory_allocated()/2**30:.2f} GB  "
          f"({torch.cuda.get_device_name(0)})")
PY
fi

echo "== self check =="
$VENV/bin/python - <<'PY'
import torch, time
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"  {p.name}  {p.total_memory/2**30:.1f} GB  sm_{p.major}{p.minor}")
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(20):
        x = x @ x * 1e-3
    torch.cuda.synchronize(); dt = time.time() - t0
    print(f"  bf16 4096^3 matmul: {20*2*4096**3/dt/1e12:.1f} TFLOPS")
PY
echo "OK"
