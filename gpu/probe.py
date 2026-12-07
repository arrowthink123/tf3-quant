"""远端 GPU 机器体检：这台能不能拿来微调 TimesFM3。

    python gpu/probe.py            # 读 gpu/host.json
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SCRIPT = r"""
echo "@@HOST@@"; hostname; echo "@@ARCH@@"; uname -m
echo "@@OS@@"; (cat /etc/os-release 2>/dev/null | tr '\n' ' '); echo
echo "@@CPU@@"; nproc; grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2
echo "@@MEM@@"; free -g 2>/dev/null | sed -n 2p; echo
echo "@@DISK@@"; df -h / /root /data 2>/dev/null | grep -v Filesystem
echo "@@GPU@@"; (nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version,utilization.gpu --format=csv,noheader 2>/dev/null) || echo NO_GPU
echo "@@NVCC@@"; (nvcc --version 2>/dev/null | tail -2 | tr '\n' ' ') || echo NO_NVCC; echo
echo "@@PY@@"; for p in python3 python; do command -v $p >/dev/null && $p -V; done
echo "@@TORCH@@"; python3 -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), (torch.version.cuda or ''))" 2>/dev/null || echo NO_TORCH
echo "@@PKGS@@"; python3 -m pip list 2>/dev/null | grep -iE "^(torch|torchvision|transformers|safetensors|numpy|pandas|pyarrow|accelerate|peft|einops|xformers) " | tr '\n' ';'; echo
echo "@@TOOLS@@"; for t in tmux screen git rsync curl wget docker apt-get conda; do command -v $t >/dev/null && printf "%s " $t; done; echo
echo "@@NET_HF@@"; curl -s -o /dev/null -w "%{http_code} %{time_total}" -m 15 https://hf-mirror.com/ || echo FAIL
echo; echo "@@NET_HF_ORI@@"; curl -s -o /dev/null -w "%{http_code} %{time_total}" -m 8 https://huggingface.co/ || echo FAIL
echo; echo "@@NET_PYPI@@"; curl -s -o /dev/null -w "%{http_code} %{time_total}" -m 15 https://pypi.tuna.tsinghua.edu.cn/simple/ || echo FAIL
echo; echo "@@NET_GH@@"; curl -s -o /dev/null -w "%{http_code} %{time_total}" -m 10 https://github.com/ || echo FAIL
echo; echo "@@UPTIME@@"; uptime
echo "@@DONE@@"
"""


def _blocks(out):
    d, cur = {}, None
    for line in out.splitlines():
        m = re.match(r"@@(\w+)@@(.*)", line)
        if m:
            cur = m.group(1)
            d.setdefault(cur, [])
            rest = m.group(2).strip()
            if rest:
                d[cur].append(rest)
        elif cur:
            d[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in d.items()}


def probe(c):
    """跑体检脚本（Conn 和 CSConn 两种后端都支持：都用 sh()）。"""
    out = c.sh(SCRIPT, timeout=300, tail=20000)["out"]
    b = _blocks(out)

    def num(s, pat, default=None):
        m = re.search(pat, s or "")
        return m.group(1) if m else default

    gpus = []
    for line in (b.get("GPU", "") or "").splitlines():
        if "," in line:
            p = [x.strip() for x in line.split(",")]
            mem, used = float(num(p[2], r"([\d.]+)", 0)), float(num(p[3], r"([\d.]+)", 0))
            if mem > 512:            # nvidia-smi 这里给的是 MiB
                mem, used = mem / 1024, used / 1024
            gpus.append(dict(idx=p[0], name=p[1], mem_gb=round(mem, 1),
                             used_gb=round(used, 1), driver=p[4], util=p[5] if len(p) > 5 else ""))
    torch_line = b.get("TORCH", "")
    torch_ok = torch_line and not torch_line.startswith("NO_TORCH")
    cuda_ok = bool(torch_ok and " True " in torch_line + " ")
    disk = {}
    for line in (b.get("DISK", "") or "").splitlines():
        p = line.split()
        if len(p) >= 4:
            disk[p[-1] if p[-1].startswith("/") else (p[5] if len(p) > 5 else p[0])] = dict(
                size=p[1], used=p[2], free_gb=num(p[3], r"([\d.]+)"))

    def net(k):
        s = b.get(k, "") or ""
        m = re.search(r"(\d{3})\s*([\d.]+)", s)
        if not m:
            return dict(ok=False, code=None, secs=None)
        return dict(ok=m.group(1) == "200", code=int(m.group(1)), secs=float(m.group(2)))

    ram = b.get("MEM", "")
    ram_total = num(ram, r"^\s*\d+\s+(\d+)") or None
    rep = dict(
        host=b.get("HOST", "").splitlines()[0] if b.get("HOST") else "",
        arch=b.get("ARCH", ""),
        os=b.get("OS", "")[:120],
        cpu_cores=num(b.get("CPU", ""), r"^\s*(\d+)"),
        cpu_model=(b.get("CPU", "").splitlines()[1].strip() if len((b.get("CPU", "") or "").splitlines()) > 1 else ""),
        ram_gb_total=num(b.get("MEM", ""), r"Mem:\s*\d+\s+(\d+)"),
        ram_line=ram,
        disk=disk,
        gpus=gpus,
        nvcc=b.get("NVCC", "")[:120],
        python=b.get("PY", "").replace("\n", " "),
        torch=torch_line,
        torch_ok=bool(torch_ok),
        cuda_ok=cuda_ok,
        pkgs=b.get("PKGS", ""),
        tools=b.get("TOOLS", ""),
        net=dict(hf_mirror=net("NET_HF"), hf=net("NET_HF_ORI"), pypi=net("NET_PYPI"), github=net("NET_GH")),
        uptime=b.get("UPTIME", ""),
        raw=b,
    )
    return rep


def verdict(rep):
    v = []
    if rep["gpus"]:
        g = rep["gpus"][0]
        v.append(("✅ GPU", f"{len(rep['gpus'])}× {g['name']}，显存 {g['mem_gb']}GB/张，驱动 {g['driver']}"))
    else:
        v.append(("❌ GPU", "nvidia-smi 没输出，可能没卡 / 没驱动 / 不是 GPU 实例"))
    v.append(("✅ CUDA torch" if rep["cuda_ok"] else "⚠ torch",
              rep["torch"] if rep["torch_ok"] else "未装 torch（一条 pip 命令可装）"))
    free = None
    for k, d in rep["disk"].items():
        if k in ("/", "/root", "/data"):
            free = d.get("free_gb")
            break
    v.append(("✅ 磁盘" if free and float(free) > 30 else "⚠ 磁盘",
              f"可用 {free}GB" if free else "未取到"))
    hf = rep["net"]["hf_mirror"]
    v.append(("✅ HF 镜像" if hf["ok"] else "❌ HF 镜像",
              f"hf-mirror {hf['code']} {hf['secs']}s")) 
    py = rep["net"]["pypi"]
    v.append(("✅ pip 源" if py["ok"] else "❌ pip 源", f"清华源 {py['code']} {py['secs']}s"))
    v.append(("✅ " + str(rep["cpu_cores"]) + " 核", (rep["ram_line"] or "").strip()))
    return v


def render(rep):
    print(f"\n=== 远端体检 {rep['host']} ===")
    print(f"系统 {rep['os'][:80]}")
    print(f"CPU {rep['cpu_cores']} 核 {rep['cpu_model'][:50]}  内存 {rep['ram_gb_total']} GB")
    for k, d in rep["disk"].items():
        print(f"磁盘 {k}: {d['size']} 可用 {d['free_gb']}GB")
    for g in rep["gpus"]:
        print(f"GPU{g['idx']}: {g['name']} {g['mem_gb']}GB 已用 {g['used_gb']}GB 驱动 {g['driver']}")
    if not rep["gpus"]:
        print("GPU: 无")
    print(f"Python: {rep['python']}")
    print(f"torch : {rep['torch']}")
    print(f"包     : {rep['pkgs']}")
    print(f"工具   : {rep['tools']}")
    for k, v in rep["net"].items():
        print(f"net {k}: {'OK' if v['ok'] else 'FAIL'} {v['code']} {v['secs']}s")
    print("\n--- 判定 ---")
    for tag, msg in verdict(rep):
        print(f"{tag}  {msg}")


if __name__ == "__main__":
    import remote
    with remote.conn() as c:
        rep = probe(c)
    render(rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "raw"}, ensure_ascii=False)[:800])
