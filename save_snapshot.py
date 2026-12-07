"""把当前进度打包到 D:\\tf3。

    python save_snapshot.py            # 自动用今天日期
    python save_snapshot.py 20261116

生成：
    progress_snapshot_<date>.zip   代码 + 文档 + 报告 + 小结果（约 30 MB）
    db_tables_<date>.zip           数据库 parquet 表（约 310 MB）

包含：根目录文档/代码/PDF/HTML/outputs、db 代码、integrated/intraday/enh/volcheck 的
      代码+文档+pdf/html+小 parquet/csv/json（pkl 仅收录 <30MB 的汇总文件）
不包含：.venv / hf_cache / db/raw（4 GB 原始缓存）/ __pycache__ / 大 pkl（可重跑生成）
"""
from __future__ import annotations

import hashlib
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".venv", ".venv_ctp", "__pycache__", "hf_cache", ".pipcache", "raw",
             "node_modules", ".git"}
PROJECT_DIRS = ["integrated", "intraday", "enh", "volcheck",
                "execution", "arb", "portfolio", "v2", "final_report", "pythonGO",
                # 2026-11-18 新增：自建报单系统 + 可视化面板
                "autoexec", "dashboard",
                # 2026-11-18 下午：一键启停 + 桌面终端
                "start", "cs",
                # 2026-11-19：中证1000 选股 + 对冲（股票线）
                "cs1000",
                # 2026-11-20：看板说明 / 仿真联调报告 / 短线研究文档
                "doc",
                # 2026-11-20~21：三源合一研究 / 改进落地实验（因子库 120MB 缓存不进快照）
                "vibe_lab",
                # 2026-11-21：报告术语小窗（含 pi 插件源码，可随快照迁移）
                "术语小窗",
                # 2026-11-21 晚：v4（因子库移植/双模型/组合搜索/界面/pi 桥）
                # 含 Kronos 权重 110MB（不排除，保证恢复后直接能跑）
                "v4",
                # 2026-11-24：短线研究包（Ross Hook / 分钟动量 / tick+TimesFM）
                "shortterm",
                # 2026-12-01~02：云 GPU 遥控（compshare CLI 包装）+ TimesFM3 微调工程
                "gpu", "finetune_timesfm3"]
TEXT_EXT = {".py", ".md", ".sh", ".json", ".csv", ".html", ".pdf", ".toml",
            ".txt", ".yaml", ".yml", ".ini", ".bat", ".js", ".css", ".vbs",
            ".cmd", ".ps1",
            # 2026-11-21：pi 插件是 TypeScript
            ".ts", ".mjs", ".cjs"}
DATA_EXT = {".parquet", ".db"}
MAX_PKL_MB = 30
MAX_DATA_MB = 40


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


SKIPPED_BIG: list[tuple[str, float]] = []


def md5(p: Path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def add_dir(z: zipfile.ZipFile, base: Path, n: list[int]) -> None:
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        parts = set(p.relative_to(ROOT).parts)
        if parts & SKIP_DIRS:
            continue
        r = rel(p)
        # 缓存/日志/临时令牌不进快照（可重建或含一次性信息）
        if any(part.startswith("model_lora_") for part in p.parts):
            continue
        if r.startswith((
                         # 2026-12-07：打包产物（PyInstaller onefile 268MB×2，可 3.5 分钟重建）
                         "dist/", "build/", "sim/out/cache/",
                         "cs/data/", "cs/logs/", "start/logs/", "dashboard/out/",
                         "cs/dist/", "cs/build/", "execution/data/chain_cache/",
                         "cs1000/out/px/", "cs1000/logs/",
                         # vibe_lab：399 个因子面板 120MB（02_factors.py 3 分钟重建）
                         "vibe_lab/factors/", "vibe_lab/__pycache__/",
                         # 术语小窗：预览图 / 依赖 node_modules
                         "术语小窗/_预览.png",
                         # 2026-12-02：微调产出的合并权重每个 1.3GB（4 个 = 5.2GB），
                         # 用 ft_lora_train.py 或 HF 重新下载/重训即可重建；logs/*_best.pt 仍收
                         "finetune_timesfm3/model_ft/",
                         # 云 GPU 凭据与连接信息：绝不进快照
                         "gpu/compshare.key", "gpu/host.json", "gpu/host_dsa.json")):
            continue
        ext = p.suffix.lower()
        if "db/tables" in rel(p) and ext == ".parquet" and p.name not in (
                "catalog.parquet", "coverage.parquet", "intraday_coverage.parquet"):
            continue          # 大表单独打包
        ok = ext in TEXT_EXT or ext in DATA_EXT
        if ext == ".png":     # 当天报告里的面板截图（只收报告归档 / doc/v3_shots，限 3 MB）
            ok = ("报告归档_" in rel(p) or r.startswith("doc/v3_shots/")) and p.stat().st_size <= 3e6
        if ext == ".pkl":
            ok = p.stat().st_size <= MAX_PKL_MB * 1e6
        if not ok:
            continue
        if ext in DATA_EXT and p.stat().st_size > MAX_DATA_MB * 1e6:
            continue          # 大行情缓存/中间结果，按脚本可重建
        # 逐笔明细 CSV 单文件 80~90MB，一条命令可重跑，不进快照
        if ext == ".csv" and p.stat().st_size > 30e6:
            SKIPPED_BIG.append((rel(p), p.stat().st_size / 1e6))
            continue

        z.write(p, rel(p), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        n[0] += 1


def pack_main(date: str) -> Path:
    out = ROOT / f"progress_snapshot_{date}.zip"
    n = [0]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in ["README.md", "工作进度.md", "requirements.txt", "run.bat"]:
            p = ROOT / name
            if p.exists():
                z.write(p, name)
                n[0] += 1
        done = {"README.md", "工作进度.md", "requirements.txt", "run.bat"}
        for p in sorted(ROOT.glob("*")):
            if p.is_file() and p.suffix.lower() in TEXT_EXT:
                if p.name in done or p.name.startswith(("progress_snapshot_", "db_tables_")):
                    continue
                z.write(p, p.name)
                n[0] += 1
        for d in PROJECT_DIRS + ["db", "outputs"]:
            base = ROOT / d
            if base.exists():
                sub = base if d != "db" else base
                add_dir(z, sub, n)
        # CTP 录的 tick（db/raw 整体跳过，但这 3.3 MB 无法重建，单独收）
        tick = ROOT / "db" / "raw" / "tick"
        if tick.exists():
            for p in sorted(tick.rglob("*.parquet")):
                z.write(p, rel(p), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
                n[0] += 1
            s = tick / "_summary.json"
            if s.exists():
                z.write(s, rel(s), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
                n[0] += 1
        # 按日期命名的报告归档（报告归档_YYYYMMDD）也要进快照，否则恢复后找不到当天报告
        for base in sorted(ROOT.glob("报告归档_*")):
            if base.is_dir():
                add_dir(z, base, n)
    print(f"  {out.name}: {n[0]} 个文件, {out.stat().st_size/1e6:.1f} MB")
    return out


def pack_tables(date: str) -> Path:
    out = ROOT / f"db_tables_{date}.zip"
    files = sorted((ROOT / "db" / "tables").glob("*.parquet")) +             sorted((ROOT / "db" / "tables").glob("*.csv")) +             sorted((ROOT / "db" / "tables").glob("*.json"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for p in files:
            z.write(p, f"db/tables/{p.name}")
    print(f"  {out.name}: {len(files)} 个表, {out.stat().st_size/1e6:.1f} MB")
    return out


def main() -> None:
    date = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%Y%m%d")
    print(f"打包进度 {date} ...")
    a = pack_main(date)
    b = pack_tables(date)
    manifest = ROOT / f"SNAPSHOT_{date}.md"
    lines = [f"# 进度快照 {date}\n",
             f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M')}",
             f"- `{a.name}`（代码/文档/报告/小结果，{a.stat().st_size/1e6:.1f} MB）",
             f"  MD5 `{md5(a)}`",
             f"- `{b.name}`（数据库 parquet 表，{b.stat().st_size/1e6:.1f} MB）",
             f"  MD5 `{md5(b)}`",
             "",
             "## 恢复",
             "```bat",
             "cd /d D:\\tf3",
             f"tar -xf {a.name}",
             f"tar -xf {b.name}",
             ":: 环境见 工作进度.md 第 9 节；大 pkl 可用 run_mtm.py / final_system.py 等重跑",
             "```",
             "",
             "## 不含",
             "`.venv`、`hf_cache`、`db/raw`（4.1 GB 原始缓存）、`integrated/out/gated_input.pkl`（1.75 GB，"
             "`gated.py build` 15 秒重建）、>30 MB 的结果 pkl（按脚本可重跑）、"
             "`cs/tf3-terminal.exe`（31 MB，双击 `cs\打包EXE.bat` 可重建）、"
             "`cs/data`（WebView2 缓存）、`cs/logs`、`start/logs`（运行日志/截图）、"
             "`execution/data/chain_cache`（97 MB，信号链缓存，跑一次信号会自动重建）。",
             ""]
    if SKIPPED_BIG:
        lines += ["## 未收录的大文件（都可用一条命令重跑）", ""]
        for name, mb in sorted(SKIPPED_BIG):
            lines.append(f"- `{name}`（{mb:.0f} MB）")
        lines.append("")
    manifest.write_text("\n".join(lines), encoding="utf-8")
    print("  manifest:", manifest.name)
    print("  main MD5", md5(a))
    print("  tables MD5", md5(b))


if __name__ == "__main__":
    main()
