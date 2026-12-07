"""把本地 TimesFM3 微调搬到云 GPU：同步 / 装环境 / 训练 / 回传。

    python gpu/push.py sync            # 上传代码 + 2 个数据表（约 25MB）
    python gpu/push.py setup           # 远端装 torch-cu + timesfm + 拉权重
    python gpu/push.py train --target rv --steps 300 --rank 16     # 后台跑
    python gpu/push.py status          # 看进度 / GPU 占用
    python gpu/push.py fetch           # 拉回 logs/ 与 model_lora_rv/
    python gpu/push.py shell --cmd "nvidia-smi"

连接信息在 gpu/host.json，见 gpu/README.md。
"""
from __future__ import annotations

import argparse
import os
import posixpath
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_BASE = os.path.dirname(HERE)          # D:\tf3
sys.path.insert(0, HERE)
import remote as R  # noqa: E402

CODE_FILES = ["ft_data.py", "ft_data2.py", "ft_data3.py", "ft_data4.py", "ft_data5.py", "ft_data6.py",
              "ft_lora_train.py", "ft_eval.py", "ft_eval2.py",
              "ft_calib.py", "ft_train.py", "ft_report.py", "ft_report2.py", "ft_plain_report.py"]
DATA_FILES = ["db/tables/vrp_daily.parquet", "db/tables/main_close.parquet",
              "cs1000/out/as_panel_long.parquet"]


def envline(cfg):
    rd = cfg["remote_dir"]
    return (f"export TF3_BASE={rd}; export PATH={rd}/.venv/bin:$PATH; export HF_HOME={rd}/hf_cache;"
            f" export HF_ENDPOINT=https://hf-mirror.com; export PYTHONUNBUFFERED=1;"
            f" export PYTHONIOENCODING=utf-8;")


def remote_code(cfg):
    return posixpath.join(cfg["remote_dir"], "finetune_timesfm3/code")


def sync(c):
    cfg = c.cfg
    rd = cfg["remote_dir"]
    print(f"[sync] -> {cfg['host']}:{rd}")
    for d in ("db/tables", "cs1000/out", "finetune_timesfm3/code", "finetune_timesfm3/logs", "hf_cache"):
        c.mkdirs(posixpath.join(rd, d))
    n = 0
    for f in CODE_FILES:
        src = os.path.join(LOCAL_BASE, "finetune_timesfm3/code", f)
        if os.path.exists(src):
            c.put(src, posixpath.join(remote_code(cfg), f)); n += 1
    for f in DATA_FILES:
        src = os.path.join(LOCAL_BASE, f.replace("/", os.sep))
        if os.path.exists(src):
            c.put(src, posixpath.join(rd, f)); n += 1
    print(f"[sync] 完成 {n} 个文件")


def setup(c):
    cfg = c.cfg
    rd = cfg["remote_dir"]
    src = open(os.path.join(HERE, "setup_remote.sh"), encoding="utf-8").read()
    src = src.replace(chr(13) + chr(10), chr(10))   # 统一 LF，否则 bash 报 invalid option
    c.put_text(src, posixpath.join(rd, "setup_remote.sh"))   # 统一 LF，避免 CRLF 让 bash 报 invalid option
    print("[setup] 远端安装依赖（首次 5~15 分钟，取决于带宽）…")
    r = c.run(f"{envline(cfg)} cd {rd} && bash setup_remote.sh", timeout=3600)
    print(r["out"][-3000:])
    print(f"[setup] rc={r['rc']}")


def train(c, extra):
    cfg = c.cfg
    ts = time.strftime("%Y%m%d_%H%M%S")
    args = " ".join(extra) if extra else "--target rv --steps 300"
    log = posixpath.join(cfg["remote_dir"], f"finetune_timesfm3/logs/gpu_{ts}.log")
    sess = f"tf3ft_{ts}"
    script = f"""
{envline(cfg)}
cd {remote_code(cfg)} || exit 9
if command -v tmux >/dev/null; then
  tmux new-session -d -s {sess} "python3 ft_lora_train.py {args} 2>&1 | tee {log}; echo EXIT=\\$? >> {log}; sleep 86400"
else
  setsid nohup python3 -u ft_lora_train.py {args} > {log} 2>&1 &
fi
sleep 3
echo "{log}"
tail -n 3 {log} 2>/dev/null
"""
    r = c.sh(script, timeout=120)
    print(r["out"])
    print(f"[train] 已后台启动：tail -f {log}")
    with open(os.path.join(HERE, "last_train.txt"), "w", encoding="utf-8") as f:
        f.write(log)


def _last_log(c):
    p = os.path.join(HERE, "last_train.txt")
    if os.path.exists(p):
        return open(p, encoding="utf-8").read().strip()
    r = c.run(f"ls -t {c.cfg['remote_dir']}/finetune_timesfm3/logs/*.log | head -1")
    return r["out"].strip()


def status(c):
    log = _last_log(c)
    print(f"--- GPU ---")
    print(c.run("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu "
                "--format=csv,noheader")["out"].strip())
    print(f"--- 进程 ---")
    print(c.run("ps -eo pid,etime,pcpu,pmem,cmd | grep -E 'ft_lora_train' | grep -v grep | head -3")["out"].strip() or "（没在跑）")
    if log:
        print(f"--- log: {log} ---")
        print(c.run(f"tail -n 25 {log} 2>/dev/null")["out"])


def fetch(c, targets=None):
    cfg = c.cfg
    rd = cfg["remote_dir"]
    dst_root = os.path.join(LOCAL_BASE, "finetune_timesfm3", "remote")
    targets = targets or ["finetune_timesfm3/logs", "finetune_timesfm3/model_lora_rv",
                          "finetune_timesfm3/model_lora_slope"]
    for t in targets:
        src = posixpath.join(rd, t)
        dst = os.path.join(dst_root, t.replace("finetune_timesfm3/", ""))
        if t.endswith("logs"):
            r = c.run(f"ls {src}/*.log {src}/*.json {src}/*.csv 2>/dev/null | head -50")
            for f in r["out"].split():
                c.get(f, os.path.join(dst, os.path.basename(f)))
        else:
            c.get(src, dst)
    print(f"[fetch] -> {dst_root}")


DEFAULT_GRID = [
    dict(target="rv", rank=8, steps=300, lr=1e-3),
    dict(target="rv", rank=16, steps=300, lr=1e-3),
    dict(target="rv", rank=8, steps=300, lr=3e-3),
    dict(target="slope", rank=8, steps=300, lr=1e-3),
]


def sweep(c, grid=None):
    """按网格串行跑（一张卡一次只跑一个才不抢显存），每组独立 tag，跑完自动汇总。"""
    cfg = c.cfg
    rd = cfg["remote_dir"]
    grid = grid or DEFAULT_GRID
    ts = time.strftime("%m%d_%H%M")
    logs = posixpath.join(rd, "finetune_timesfm3/logs")
    lines = [envline(cfg), f"cd {remote_code(cfg)} || exit 9"]
    for i, g in enumerate(grid):
        tag = f"s{ts}_{i}"
        args = (f"--target {g['target']} --steps {g['steps']} --rank {g.get('rank', 8)}"
                f" --lr {g.get('lr', 1e-3)} --alpha {g.get('alpha', 16)} --device cuda --tag {tag}")
        lines.append(f'echo "=== [{i+1}/{len(grid)}] {args}" | tee -a {logs}/sweep_{ts}.log')
        lines.append(f'python3 -u ft_lora_train.py {args} >> {logs}/{tag}.log 2>&1')
    lines.append(f'echo "=== ALL DONE $(date) ===" | tee -a {logs}/sweep_{ts}.log')
    script = "\n".join(lines) + "\n"
    path = posixpath.join(rd, f"finetune_timesfm3/logs/sweep_{ts}.sh")
    c.put_text(script, path)
    sess = f"tf3sweep_{ts}"
    runner = f"""chmod +x {path}
if command -v tmux >/dev/null; then
  tmux new-session -d -s {sess} "bash {path}; sleep 86400"
else
  setsid nohup bash {path} > /dev/null 2>&1 &
fi
sleep 2; echo "sweep 已在后台跑：{sess}  日志 {logs}/sweep_{ts}.log"
"""
    print(c.sh(runner, timeout=120)["out"])
    with open(os.path.join(HERE, "last_train.txt"), "w", encoding="utf-8") as f:
        f.write(f"{logs}/sweep_{ts}.log")


def collect(c):
    """把所有 *_meta.json 汇总成一张表，按 val IC / MAE 排序。"""
    cfg = c.cfg
    logs = posixpath.join(cfg["remote_dir"], "finetune_timesfm3/logs")
    r = c.run(f"ls {logs}/*_meta.json 2>/dev/null")
    files = [f for f in r["out"].split() if f.endswith(".json")]
    if not files:
        print("[collect] 远端还没有 meta.json（还没跑完）")
        return
    import json as _json
    rows = []
    for f in files:
        raw = c.run(f"cat {f}")["out"]
        try:
            m = _json.loads(raw)
        except Exception:
            continue
        vb, vbest = m.get("val_before", {}), m.get("val_best", {})
        rows.append(dict(tag=os.path.basename(f).replace("_meta.json", ""),
                         target=m.get("target"), steps=m.get("steps"), rank=m.get("lora_rank"),
                         lr=m.get("lora_lr"), batch=m.get("batch"),
                         val_ic0=vb.get("ic"), val_ic=vbest.get("ic"),
                         val_mae0=vb.get("mae"), val_mae=vbest.get("mae"),
                         best_step=vbest.get("step"), minutes=m.get("train_minutes")))
    import pandas as pd
    df = pd.DataFrame(rows)
    if df.empty:
        print("[collect] 解析失败")
        return
    df = df.sort_values(["target", "val_ic"], ascending=[True, False])
    out = os.path.join(LOCAL_BASE, "finetune_timesfm3", "remote")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "sweep_summary.csv")
    df.to_csv(p, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print(f"[collect] -> {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["sync", "setup", "train", "sweep", "collect",
                                       "status", "fetch", "shell", "probe"])
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    ap.add_argument("--cmd")
    a = ap.parse_args()
    with R.conn() as c:
        if a.action == "sync":
            sync(c)
        elif a.action == "setup":
            setup(c)
        elif a.action == "train":
            train(c, [x for x in a.rest if x != "--"])
        elif a.action == "sweep":
            sweep(c)
        elif a.action == "collect":
            collect(c)
        elif a.action == "status":
            status(c)
        elif a.action == "fetch":
            fetch(c)
        elif a.action == "shell":
            r = c.run(a.cmd or "nvidia-smi")
            print(r["out"]); print(f"[rc={r['rc']}]")
        elif a.action == "probe":
            from probe import probe, render
            rep = probe(c); render(rep)


if __name__ == "__main__":
    main()
