"""报告小工具（2026-12-01 新增）：绩效口径、Markdown→HTML→PDF、图。

统一给「下一步全流程」的几个脚本用，避免每个脚本复制一遍。
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parents[1]
ARC = BASE / "报告归档_20261201_下一步全流程"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

EDGE = next((c for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                         r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]
             if Path(c).exists()), None)


def say(*a):
    print(*a, flush=True)


def perf(r, freq: int = 252) -> dict:
    r = np.asarray(pd.Series(r).dropna(), float)
    if len(r) < 20:
        return {}
    eq = np.cumprod(1 + r)
    yrs = len(r) / freq
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std(ddof=1)
    k = max(1, int(len(r) * 0.01))
    s5 = pd.Series(r).rolling(5).sum().dropna().min()
    return dict(cagr=cagr * 100, vol=sd * np.sqrt(freq) * 100, mdd=mdd * 100,
                calmar=(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=(r.mean() / sd * np.sqrt(freq)) if sd > 0 else np.nan,
                cvar99=float(np.sort(r)[:k].mean() * 100),
                worst1=float(r.min() * 100), worst5=float(s5 * 100))


def drawdown(r) -> pd.Series:
    eq = (1 + pd.Series(r).fillna(0)).cumprod()
    return eq / eq.cummax() - 1


# ------------------------------------------------------------------ 图上色
PALETTE = ["#1d4ed8", "#0d9488", "#f59e0b", "#dc2626", "#7c3aed", "#64748b",
           "#0891b2", "#b45309", "#15803d", "#be185d"]


def plot_lines(series: dict, path: Path, title: str, ylabel: str = "净值", pct_level=False,
               figsize=(9.6, 4.0)):
    fig, ax = plt.subplots(figsize=figsize)
    for i, (k, s) in enumerate(series.items()):
        ax.plot(s.index, s.values * (100 if pct_level else 1), lw=1.6, label=k,
                color=PALETTE[i % len(PALETTE)])
    ax.set_title(title, fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_bars(labels, values, path: Path, title: str, ylabel: str = "%", color="#1d4ed8",
              figsize=(9.6, 3.6)):
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(range(len(values)), values, color=color)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5, rotation=20)
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10.5)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ 文档
CSS = ("body{font-family:'Microsoft YaHei',sans-serif;font-size:10.5pt;line-height:1.85;"
       "color:#1a202c;max-width:1020px;margin:0 auto;padding:26px 32px;}"
       "table{border-collapse:collapse;width:100%;margin:12px 0;font-size:9.3pt;}"
       "th,td{border:1px solid #cbd5e1;padding:5px 7px;}th{background:#eef2f7;}"
       "tr:nth-child(even){background:#f8fafc;}"
       "code{background:#f1f5f9;padding:1px 4px;border-radius:3px;font-size:9.3pt;}"
       "pre{background:#0f172a;color:#e2e8f0;padding:10px;border-radius:6px;font-size:8.6pt;"
       "overflow-x:auto;}img{max-width:100%;border:1px solid #e2e8f0;border-radius:6px;margin:10px 0;}"
       "h1{font-size:20pt;border-bottom:2px solid #1d4ed8;padding-bottom:6px;}"
       "h2{font-size:15pt;color:#1d4ed8;margin-top:26px;}h3{font-size:12pt;color:#0f172a;}"
       "blockquote{border-left:4px solid #93c5fd;background:#f8fafc;margin:10px 0;"
       "padding:8px 14px;color:#334155;}.big{background:#eff6ff;border:1px solid #bfdbfe;"
       "border-radius:8px;padding:12px 16px;margin:12px 0;}")


def _inline(t: str) -> str:
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)


def md_to_html(md: str) -> str:
    out: list[str] = []
    buf: list[str] = []
    bq: list[str] = []          # 多行引用（"> " 连续多行）先攒起来再拼
    in_tbl = in_code = in_ul = False

    def flush_bq():
        if bq:
            out.append("<blockquote>" + _inline(" ".join(bq)) + "</blockquote>")
            bq.clear()

    def flush_para():
        if buf:
            out.append("<p>" + _inline(" ".join(buf)) + "</p>")
            buf.clear()

    def flush_p():
        flush_bq()
        flush_para()

    def flush_ul():
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    def flush_tbl():
        nonlocal in_tbl
        if in_tbl:
            out.append("</table>")
            in_tbl = False

    for ln in md.splitlines():
        if ln.startswith("```"):
            flush_p(); flush_ul(); flush_tbl()
            out.append("<pre>" if not in_code else "</pre>")
            in_code = not in_code
            continue
        if in_code:
            out.append(ln.replace("&", "&amp;").replace("<", "&lt;"))
            continue
        if ln.startswith("|"):
            flush_p(); flush_ul()
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            if not in_tbl:
                out.append("<table>")
                in_tbl = True
                tag = "th"
            else:
                tag = "td"
            out.append("<tr>" + "".join(f"<{tag}>{_inline(c)}</{tag}>" for c in cells) + "</tr>")
            continue
        flush_tbl()
        if ln.startswith("!["):
            flush_p(); flush_ul()
            m = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
            if m:
                out.append(f'<img src="{m.group(2)}" alt="{m.group(1)}">')
            continue
        st = ln.strip()
        if not st:
            flush_p(); flush_ul()
            continue
        if st.startswith("- ") or st.startswith("* "):
            flush_p()
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append("<li>" + _inline(st[2:]) + "</li>")
            continue
        if re.match(r"^\d+\. ", st):
            flush_p()
            if not in_ul:
                out.append("<ol>")
                in_ul = True
            out.append("<li>" + _inline(re.sub(r"^\d+\. ", "", st)) + "</li>")
            continue
        if st == "---":
            flush_p(); flush_ul()
            out.append("<hr>")
            continue
        head = next(((k, v) for k, v in (("# ", "h1"), ("## ", "h2"), ("### ", "h3"))
                     if st.startswith(k)), None)
        if head:
            flush_p(); flush_ul()
            out.append(f"<{head[1]}>{_inline(st[len(head[0]):])}</{head[1]}>")
            continue
        if st.startswith("> "):
            flush_para(); flush_ul()
            bq.append(st[2:])
            continue
        if in_ul:
            # 列表项的续行（原文换行）→ 并进上一条 li，不新开段落
            out[-1] = out[-1][:-5] + " " + _inline(st) + "</li>"
            continue
        buf.append(st)
    flush_p(); flush_ul(); flush_tbl(); flush_bq()
    return ("<!doctype html><html><head><meta charset='utf-8'><style>" + CSS +
            "</style></head><body>" + "\n".join(out) + "</body></html>")


def save_report(md: str, stem: str, root_copy: str | None = None) -> Path:
    """写 md/html/pdf，可选复制一份到 D:\\tf3 根目录。返回 pdf 路径。"""
    ARC.mkdir(parents=True, exist_ok=True)
    (ARC / f"{stem}.md").write_text(md, encoding="utf-8")
    hp = ARC / f"{stem}.html"
    hp.write_text(md_to_html(md), encoding="utf-8")
    pdf = ARC / f"{stem}.pdf"
    if EDGE:
        subprocess.run([EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=600)
    if pdf.exists() and root_copy:
        shutil.copy2(pdf, BASE / root_copy)
    return pdf
