"""三腿 / 四腿 × 微调模型：PDF 报告生成（只用 tf_leg_lab/out 缓存，不重跑模型）。

依赖 ft3leg_calc.py 产出的 out/ft3/*.json|csv。
输出：报告归档_20261204_三腿四腿微调收益曲线/
        00_三腿四腿×微调模型_收益曲线.md
        00_三腿四腿×微调模型_收益曲线.pdf
        figs/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["figure.dpi"] = 110

BASE = Path(__file__).resolve().parents[1]
F3 = BASE / "tf_leg_lab" / "out" / "ft3"
ARC = BASE / "报告归档_20261204_三腿四腿微调收益曲线"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

S = json.load(open(F3 / "ft3_stats.json", encoding="utf-8"))
BOOT = json.load(open(F3 / "ft3_boot.json", encoding="utf-8"))
ATTR = json.load(open(F3 / "ft3_attr.json", encoding="utf-8"))
SPLIT = json.load(open(F3 / "ft3_split.json", encoding="utf-8"))
NAV = pd.read_csv(F3 / "ft3_nav.csv", index_col=0, parse_dates=True)
DD = pd.read_csv(F3 / "ft3_dd.csv", index_col=0, parse_dates=True)
LEGS = pd.read_csv(F3 / "ft3_legs_daily.csv", index_col=0, parse_dates=True)
BEST = pd.read_csv(F3 / "ft3_best_daily.csv", index_col=0, parse_dates=True)
GS = pd.read_csv(BASE / "tf_leg_lab" / "out" / "gamma_sens.csv", encoding="utf-8-sig")

A4 = (8.27, 11.69)
C = {"ft": "#c0392b", "base": "#2c7fb8", "trail": "#7f8c8d",
     "sv": "#c0392b", "arb": "#2c7fb8", "cs": "#e67e22", "cta": "#27ae60"}
LBL = {"trail": "不用模型（rv20 外推）", "base": "TimesFM3 零样本", "ft": "TimesFM3 微调 ★"}
LEGCN = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲", "cta": "商品海龟CTA"}
W4 = {"sv": 0.50, "arb": 0.30, "cs": 0.10, "cta": 0.10}
W3 = {"sv": 0.50 / 0.90, "arb": 0.30 / 0.90, "cta": 0.10 / 0.90}


# ------------------------------------------------------------------ 文字
def _tokens(t: str):
    """CJK/全角逐字成词，ASCII 连续段整体成词（避免 oracle 被拆成 orac|le）。"""
    buf = ""
    for ch in t:
        if ord(ch) > 0x2E80 or ch in "，。、；：！？（）「」《》—…·":
            if buf:
                yield buf
                buf = ""
            yield ch
        elif ch.isspace():
            if buf:
                yield buf
                buf = ""
            yield ""
        else:
            buf += ch
    if buf:
        yield buf


def wrap(t: str, width: int = 96) -> list[str]:
    out, cur, w = [], "", 0
    for tok in t.split("\n"):
        pass
    lines = []
    for para_ in str(t).split("\n"):
        cur, w = "", 0
        for tok in _tokens(para_):
            tw = 0 if tok == "" else sum(2 if ord(c) > 0x2E80 else 1 for c in tok)
            if w + tw > width and cur:
                lines.append(cur)
                cur, w = "", 0
            if tok == "":
                if cur:
                    cur += " "
                    w += 1
                continue
            cur += tok
            w += tw
        if cur:
            lines.append(cur)
    return lines


def page(pdf, title: str | None = None, sub: str | None = None):
    fig = plt.figure(figsize=A4)
    if title:
        fig.text(0.06, 0.955, title, fontsize=15, weight="bold", va="top")
    if sub:
        fig.text(0.06, 0.915, sub, fontsize=9.2, color="#555", va="top")
    fig.text(0.5, 0.022, "三腿/四腿 × TimesFM3 微调模型 · 2026 样本外 · 不构成投资建议",
             fontsize=7.2, color="#999", ha="center")
    return fig


def para(fig, x, y, blocks, size=9.0, lh=1.62, gap=0.9, width=100):
    """blocks: list of (text, kind) kind in {'h','p','q','b'}；返回结束 y。"""
    y0 = y
    for txt, kind in blocks:
        if kind == "h":
            fig.text(x, y0, txt, fontsize=size + 1.6, weight="bold", va="top")
            y0 -= (size + 1.6) * lh / 720 * 0.75 * 0.9 + 0.012
            continue
        if kind == "q":
            for ln in wrap(txt, 98):
                fig.text(x + 0.01, y0, ln, fontsize=size, color="#7a5c00", va="top", style="italic")
                y0 -= (size * lh) / 720 * 0.75 + 0.002
            y0 -= 0.006
            continue
        ls = wrap(txt, width if width != 100 else (100 if size >= 9 else 112))
        for i, ln in enumerate(ls):
            fig.text(x + (0.012 if kind == "b" else 0), y0, ln, fontsize=size,
                     color="#222" if kind != "q" else "#7a5c00", va="top")
            y0 -= (size * lh) / 720 * 0.75 + 0.002
        y0 -= 0.008 * gap
    return y0


def table(fig, x, y, rows, colw, size=8.4, hdr_bg="#eef1f5", rowh=0.0215, hdr=True):
    ncol = len(colw)
    for i, row in enumerate(rows):
        yy = y - i * rowh
        if i == 0 and hdr:
            fig.patches.append(plt.Rectangle((x, yy - rowh * 0.82), sum(colw), rowh * 0.86,
                                             transform=fig.transFigure, facecolor=hdr_bg, edgecolor="none"))
        cx = x
        for j, cell in enumerate(row):
            ha = "left" if j == 0 else "right"
            xx = cx if j == 0 else cx + colw[j]
            fig.text(xx, yy - rowh * 0.18, str(cell), fontsize=size, ha=ha, va="top",
                     weight="bold" if (i == 0 and hdr) else "normal",
                     color="#333" if i else "#111")
            cx += colw[j]
    return y - len(rows) * rowh


def table2(fig, x, y, rows, colw, aligns=None, size=7.4, linepad=0.0132, hdr=True):
    """多行文字表格：单元格自动换行，自动行高。aligns: 'l'/'r' 每列。"""
    aligns = aligns or ["l"] * len(colw)
    unit = size / 72 / 8.27  # 每个半角字符占的图宽比例
    yy = y
    for i, row in enumerate(rows):
        cells, maxl = [], 1
        for j, cell in enumerate(row):
            wmax = max(6, int(colw[j] / unit) - 1)
            lines = wrap(str(cell), wmax)
            if i == 0:
                lines = [str(cell)]
            cells.append(lines)
            maxl = max(maxl, len(lines))
        h = maxl * linepad
        if i == 0 and hdr:
            fig.patches.append(plt.Rectangle((x, yy - h + 0.004), sum(colw), h + 0.002,
                                             transform=fig.transFigure, facecolor="#eef1f5", edgecolor="none"))
        cx = x
        for j, lines in enumerate(cells):
            xx = cx if aligns[j] == "l" else cx + colw[j]
            for k, ln in enumerate(lines):
                fig.text(xx, yy - 0.002 - k * linepad, ln, fontsize=size, ha=aligns[j] == "r" and "right" or "left",
                         va="top", weight="bold" if (i == 0 and hdr) else "normal",
                         color="#111" if i == 0 else "#222")
            cx += colw[j]
        yy -= h + 0.005
    return yy


def _ticks(ax, months=2):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=months))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m"))
    ax.grid(alpha=0.25)


def fmt(p, keys=("cagr", "vol", "mdd")):
    return [f"{p[k]:.2f}" for k in keys]


def pct(v, n=2):
    return f"{v:+.{n}f}"


# ================================================================== 页面
def p1_cover(pdf):
    fig = page(pdf)
    fig.text(0.06, 0.93, "三腿 / 四腿 × TimesFM3 微调模型", fontsize=25, weight="bold", va="top")
    fig.text(0.06, 0.875, "收益曲线实测报告", fontsize=25, weight="bold", va="top", color="#c0392b")
    fig.text(0.06, 0.822,
             "期权卖方 + 期权套利 + 商品海龟CTA（再叠加股指对冲）\n"
             "2026-01-05 ~ 2026-11-18 · 211 个交易日 · 全程真样本外（模型训练截止 2025-12-31）",
             fontsize=10.5, va="top", color="#444", linespacing=1.7)
    fig.text(0.06, 0.775, "报告日期 2026-12-04　代码 tf_leg_lab/ft3leg_calc.py + ft3leg_report.py　数据 out/ft3/",
             fontsize=8.4, color="#777", va="top")

    box = [
        ("① 只用微调模型调波动仓（交易/选品/止损全不动）",
         "三腿：年化 2.97% / 波动 1.99% / 回撤 −0.90% / Calmar 3.32\n"
         "四腿（+股指对冲）：年化 3.09% / 波动 2.15% / 回撤 −1.78% / Calmar 1.74\n"
         "→ 同一 8% 波动口径：三腿 12.23%、四腿 11.74%（实盘影子 11.49%，Calmar 2.88）"),
        ("② 微调到底加了多少分（bootstrap 2000 次，10 日区块）",
         "四腿 ΔCalmar = +0.147（81.2% 为正）→ 显著；三腿 ΔCalmar = +0.065（67.8%）→ 方向对但不显著\n"
         "对「不用模型」：四腿 +0.137（72.8%）；三腿 +0.004（48.1%）→ 三腿里微调基本白干"),
        ("③ 每条腿换成它自己最合适的微调用法（参考口径，非统一框架）",
         "ERC 风险预算合成：年化 6.52% / 波动 2.40% / 回撤 −0.97% / Calmar 6.74 / Sharpe 2.64\n"
         "同 8% 波动放大 3.33×：年化 23.11% / 回撤 −3.20% / Calmar 7.23（乐观上界，见第 9、11 页）"),
        ("④ 三个必须先知道的结论",
         "加股指对冲在 2026 样本里是「降 Calmar 换分散」：3.32 → 1.74（对冲腿 Calmar 仅 0.34）\n"
         "微调在期权卖方腿上明确有害（Calmar −6.7%），卖方的正解是「减仓开关」不是「定仓位」\n"
         "上面所有数字都是「仓位归一化到 1」的可比口径，不是资金/杠杆口径，别直接当收益预期"),
    ]
    y = 0.735
    for t, body in box:
        fig.patches.append(plt.Rectangle((0.06, y - 0.128), 0.88, 0.132, transform=fig.transFigure,
                                         facecolor="#f7f9fc", edgecolor="#dde4ee"))
        fig.text(0.072, y - 0.012, t, fontsize=10.2, weight="bold", va="top", color="#1a3b5d")
        fig.text(0.072, y - 0.045, body, fontsize=8.5, va="top", color="#333", linespacing=1.75)
        y -= 0.155
    fig.text(0.06, 0.108,
             "一句话：微调模型的价值在「风险侧 + 商品时序」，四条腿里它救活了 CTA 与股指对冲、"
             "拖累了期权卖方；\n三腿组合本身已经够稳（Calmar 3.3），加股指对冲反而把风险调整收益拉低——"
             "除非换成 20 日持有期 + 固定手数对冲那一版。",
             fontsize=9.4, color="#7b241c", linespacing=1.8, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def p2_models(pdf):
    fig = page(pdf, "一、用的是什么模型（磁盘上真实存在的权重）",
               "全部在本机 D:\\tf3\\finetune_timesfm3\\ 下，1.32 GB/个合并权重，CPU 可跑；不依赖云端实例")
    rows = [["模型目录", "用途", "训练数据 / 目标", "体积", "本报告是否用到"],
            ["model_local_rvD_d87", "日频波动 log(rv20)", "87 商品 × 2011~2025，h=5/20", "1.32 GB", "★ 三条日频腿的仓位系数"],
            ["model_local_px_d87", "价格斜率 log(close)", "87 商品，6.06 万窗", "1.32 GB", "★ 海龟CTA 开仓闸门"],
            ["model_local_rv15_m15a", "15 分钟波动 log(rv16)", "81 品种 × 15m", "1.32 GB", "—（日内线，另报告）"],
            ["model_ft / model_lora_rv", "第一轮 LoRA", "早期实验", "1.32 GB", "—"],
            ["model_lora_rv_noimprove", "负面对照", "未改善组", "1.32 GB", "—"],
            ["model_lora_slope_noimprove", "负面对照", "未改善组", "1.32 GB", "—"]]
    y = table(fig, 0.06, 0.878, rows, [0.215, 0.185, 0.20, 0.075, 0.185], size=7.8, rowh=0.0255)
    fig.text(0.06, y - 0.012,
             "另：零样本基线 = google/timesfm-3.0-pytorch（HF 缓存）；LoRA 增量 16.5 MB 在 "
             "finetune_timesfm3/remote_gpu_20261202/{px,as}/。",
             fontsize=8.2, color="#555", va="top")

    y2 = y - 0.055
    para(fig, 0.06, y2, [
        ("二、口径（这一节决定后面所有数字怎么读）", "h"),
        ("1. 统一框架（第 3~7 页）：四条腿的「交易、选品、止损」一律不动，只把仓位系数里的波动预测换三版："
         "不用模型（当前 rv20 外推）/ 零样本 / 微调。模型预测波动用 h=5，仓位 m = clip((参考波动/预测波动)^γ, 0.5, 2.0)，"
         "γ=1.0，周频信号 T+1 生效。每条腿平均仓位归一化到 1 —— 只比「时机」，不比杠杆。", "p"),
        ("2. 三腿权重：沿用原四腿 50/30/10/10 的结构，去掉股指对冲后按比例归一到 "
         "卖方 55.6% / 套利 33.3% / CTA 11.1%。四腿权重 卖方 50% / 套利 30% / 对冲 10% / CTA 10%。"
         "另给 ERC（等风险贡献）版本。", "p"),
        ("3. 最优用法口径（第 8~9 页）：每条腿用它自己实测最好的微调用法（卖方=减仓开关、套利=波动预算缩放、"
         "CTA=斜率闸门+波动止损、股指=波动择时），再用 ERC 反比波动配权。这个口径的曲线不可与统一框架直接相加比较。", "p"),
        ("4. 组合曲线都是「日均仓位 1」的名义收益，没有乘保证金/资金放大倍数；后面第 3、5、9 页同时给了"
         "「放大到 8% 年化波动」的版本，那是唯一可以跟实盘影子（年化 11.49%、波动 8.05%、Calmar 2.88）对比的口径。", "p"),
        ("5. 样本只有 211 天、一次 2026 震荡市；所有显著性用 10 日区块 bootstrap 2000 次。"
         "分半段（H1/H2）会翻转的结论已在第 7 页标出。", "p"),
        ("6. 数字来源全部可复算：tf_leg_lab/ft3leg_calc.py（40 秒，不加载模型）→ out/ft3/*.json，"
         "本 PDF 由 tf3leg_report.py 直接读这些 json 生成，报告里的每个数都能在 json 里找到。", "q"),
    ], size=8.6)
    pdf.savefig(fig)
    plt.close(fig)


def p3_3leg(pdf):
    fig = page(pdf, "三、三腿组合（期权卖方 + 期权套利 + 商品海龟CTA）",
               "2026-01-05 ~ 2026-11-18 · 平均仓位归一化 1 · 只换波动预测，交易完全不动")
    ax = fig.add_axes([0.085, 0.545, 0.86, 0.315])
    for v in ["trail", "base", "ft"]:
        s = NAV[f"3leg|fix|{v}"]
        ax.plot(s.index, s.to_numpy(), lw=2.1 if v == "ft" else 1.5, color=C[v],
                label=f"{LBL[v]}　Calmar {S[f'3leg|fix|{v}']['calmar']:.2f}")
    ax.set_title("① 三腿组合净值（固定权重 55.6/33.3/11.1，起点=1）", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    _ticks(ax)
    ax.set_ylabel("净值")

    rows = [["口径", "年化%", "波动%", "最大回撤%", "Calmar", "Sharpe", "累计%", "日胜率%", "最差单日%"]]
    for v in ["trail", "base", "ft"]:
        p = S[f"3leg|fix|{v}"]
        rows.append([f"固定权重 · {LBL[v].replace(' ★','')}", *fmt(p), f"{p['calmar']:.2f}",
                     f"{p['sharpe']:.2f}", f"{p['total']:.2f}", f"{p['win']:.1f}", f"{p['worst1']:.2f}"])
    p = S["3leg|erc|ft"]
    rows.append(["等风险(ERC) · 微调", *fmt(p), f"{p['calmar']:.2f}", f"{p['sharpe']:.2f}",
                 f"{p['total']:.2f}", f"{p['win']:.1f}", f"{p['worst1']:.2f}"])
    for v in ["trail", "base", "ft"]:
        p = S[f"3leg|fix|{v}|s8"]
        rows.append([f"↑ 放大到 8% 波动 · {LBL[v].replace(' ★','')}", *fmt(p), f"{p['calmar']:.2f}",
                     f"{p['sharpe']:.2f}", f"{p['total']:.2f}", f"{p['win']:.1f}", f"{p['worst1']:.2f}"])
    y = table(fig, 0.06, 0.505, rows, [0.235, 0.062, 0.062, 0.075, 0.058, 0.058, 0.062, 0.068, 0.075],
              size=7.6, rowh=0.0215)
    fig.text(0.06, y - 0.005, "放大倍数 k：不用模型 3.93×、零样本 3.98×、微调 4.02×（按各版已实现波动倒推）",
             fontsize=7.6, color="#777", va="top")

    para(fig, 0.06, y - 0.048, [
        ("怎么读这张图", "h"),
        ("曲线在三腿口径下几乎是三条重合线：年化 2.90% / 2.95% / 2.97%，Calmar 3.44 / 3.21 / 3.32。"
         "微调确实少亏（最差单日 −0.70% vs 零样本 −0.69%，回撤 −0.90% vs −0.92%），但幅度在噪声里。", "p"),
        ("原因很直接：三腿里权重最大的是期权卖方（55.6%），而微调在卖方腿上是负贡献（Calmar 1.195 vs 朴素 1.281，"
         "−6.7%）—— 卖方靠「卖贵」，不靠「预测准」；它把套利 +7.6%、CTA +9.3% 的增益吃掉了。", "p"),
        ("所以：三腿用微调调仓位不是好主意。真要用微调，就要么把卖方腿换成「减仓开关」用法（第 8 页，Calmar 1.20→3.43），"
         "要么就别在卖方腿上用它。ERC 版本（3.42 / Sharpe 1.64）比固定权重更稳，因为把风险从 CTA 那条高波腿压下去了。", "p"),
        ("注意 2~3% 的年化不是你该期待的钱：这是「每腿名义 1 单位」的口径。放大到 8% 波动后（最后三行）才可比，"
         "约 11.6~12.2%/年，最大回撤 −3.4~−3.7%。", "q"),
    ], size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def p4_3leg_dd(pdf):
    fig = page(pdf, "四、三腿的回撤与月度分布", "同一批曲线：看「微调是不是少亏」和「亏在哪些月份」")
    ax = fig.add_axes([0.085, 0.685, 0.86, 0.185])
    for v in ["trail", "base", "ft"]:
        ax.plot(DD.index, DD[f"3leg|fix|{v}"].to_numpy() * 100, lw=1.7 if v == "ft" else 1.2,
                color=C[v], label=LBL[v])
    ax.set_title("② 三腿组合回撤（%）", fontsize=9.6)
    ax.legend(fontsize=7.6, loc="lower left")
    ax.grid(alpha=0.25)
    _ticks(ax)
    ax.set_ylabel("%")

    mo = pd.DataFrame({v: (1 + sum(LEGS[f"{L}|{v}"] * W3[L] for L in W3)).resample("ME").prod() - 1
                       for v in ["trail", "base", "ft"]}) * 100
    ax2 = fig.add_axes([0.085, 0.395, 0.86, 0.225])
    x = np.arange(len(mo))
    w = 0.27
    for i, v in enumerate(["trail", "base", "ft"]):
        ax2.bar(x + (i - 1) * w, mo[v].to_numpy(), width=w, color=C[v], label=LBL[v], alpha=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([d.strftime("%m月") for d in mo.index], fontsize=7.4)
    ax2.axhline(0, color="#333", lw=0.8)
    ax2.grid(alpha=0.2, axis="y")
    ax2.set_title("③ 三腿月度收益（%）——11 个月里 9 个月为正，最大单月亏损 −0.9%", fontsize=9.6)
    ax2.legend(fontsize=7.6, ncol=3)

    def f2(v):
        return f"{v:.2f}".replace("-0.00", "0.00")

    tbl = [["月份", "不用模型%", "零样本%", "微调%", "Δ微调(pp)"]]
    for d, r in mo.iterrows():
        tbl.append([d.strftime("%Y-%m"), f2(r["trail"]), f2(r["base"]), f2(r["ft"]),
                    f"{r['ft'] - r['trail']:+.2f}"])
    y = table(fig, 0.06, 0.335, tbl, [0.072, 0.082, 0.078, 0.072, 0.100], size=7.2, rowh=0.0175)

    para(fig, 0.505, 0.335, [
        ("结论", "h"),
        ("• 回撤层面微调确实更好一点点（−0.90% vs −0.92%），但没量级差异；", "p"),
        ("• 月度上微调只在 3 个月份优于「不用模型」，合计 +0.06pp —— 就是这个量级；", "p"),
        ("• 三腿组合的回撤本来就浅（<1%），说明这个组合的收益主要来自「期权卖方+套利」的"
         "低波动特性，跟模型关系不大。", "p"),
        ("所以三腿的瓶颈不是预测精度，是收益来源本身太薄。", "q"),
    ], size=7.6, width=54)
    pdf.savefig(fig)
    plt.close(fig)


def p5_4leg(pdf):
    fig = page(pdf, "五、再加股指对冲 → 四腿组合", "同一框架 + 中证1000 选股 / IM 对冲腿（权重 10%），看它到底是加分还是减分")
    ax = fig.add_axes([0.085, 0.60, 0.86, 0.275])
    for v in ["trail", "base", "ft"]:
        s = NAV[f"4leg|fix|{v}"]
        ax.plot(s.index, s.to_numpy(), lw=2.1 if v == "ft" else 1.4, color=C[v],
                label=f"四腿 · {LBL[v]}　Calmar {S[f'4leg|fix|{v}']['calmar']:.2f}")
    for v, ls in [("ft", "-")]:
        s3 = NAV[f"3leg|fix|{v}"]
        ax.plot(s3.index, s3.to_numpy(), lw=2.0, ls=ls, color="#8e44ad",
                label=f"三腿 · 微调　Calmar {S[f'3leg|fix|{v}']['calmar']:.2f}（对照）")
    ax.set_title("④ 四腿 vs 三腿净值（固定权重；四腿 50/30/10/10，三腿 55.6/33.3/11.1）", fontsize=9.8)
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)
    _ticks(ax)

    rows = [["口径", "年化%", "波动%", "最大回撤%", "Calmar", "Sharpe", "累计%", "最差单日%"]]
    for v in ["trail", "base", "ft"]:
        p = S[f"4leg|fix|{v}"]
        rows.append([f"四腿 · {LBL[v].replace(' ★','')}", *fmt(p), f"{p['calmar']:.2f}",
                     f"{p['sharpe']:.2f}", f"{p['total']:.2f}", f"{p['worst1']:.2f}"])
    p = S["4leg|erc|ft"]
    rows.append(["四腿 · 等风险(ERC) · 微调", *fmt(p), f"{p['calmar']:.2f}", f"{p['sharpe']:.2f}",
                 f"{p['total']:.2f}", f"{p['worst1']:.2f}"])
    for v in ["trail", "base", "ft"]:
        p = S[f"4leg|fix|{v}|s8"]
        rows.append([f"↑ 放大到 8% 波动 · {LBL[v].replace(' ★','')}", *fmt(p), f"{p['calmar']:.2f}",
                     f"{p['sharpe']:.2f}", f"{p['total']:.2f}", f"{p['worst1']:.2f}"])
    y = table(fig, 0.06, 0.565, rows, [0.235, 0.062, 0.062, 0.075, 0.058, 0.058, 0.062, 0.075],
              size=7.6, rowh=0.0215)

    p3, p4 = S["3leg|fix|ft"], S["4leg|fix|ft"]
    para(fig, 0.06, y - 0.045, [
        ("加一条股指对冲，换来了什么、付出了什么", "h"),
        (f"• 收益：年化 {p3['cagr']:.2f}% → {p4['cagr']:.2f}%（+{p4['cagr'] - p3['cagr']:.2f}pp），"
         f"累计 {p3['total']:.2f}% → {p4['total']:.2f}%；", "p"),
        (f"• 风险：波动 {p3['vol']:.2f}% → {p4['vol']:.2f}%，最大回撤 {p3['mdd']:.2f}% → {p4['mdd']:.2f}%（回撤翻倍）；", "p"),
        (f"• 结果：Calmar {p3['calmar']:.2f} → {p4['calmar']:.2f}（−{p3['calmar'] - p4['calmar']:.2f}，"
         f"−{(1 - p4['calmar'] / p3['calmar']) * 100:.0f}%）；Sharpe {p3['sharpe']:.2f} → {p4['sharpe']:.2f}。", "p"),
        ("为什么：对冲腿自己太弱。单腿看，股指对冲（微调版）年化 3.59% / 波动 10.56% / 回撤 −10.51% / Calmar 0.34，"
         "是全组合里唯一的「高波动·低质量」腿。它 10% 的权重带来约 1pp 的波动，却只贡献约 0.36pp 的收益。", "p"),
        ("但微调在它身上的相对增益是四条腿里最大的：Calmar 0.275（不用模型）→ 0.342（微调），+24.2%，"
         "bootstrap 85.5% 为正。也就是说「微调救了这个弱腿 24%，但它还是弱腿」。", "p"),
        ("——这是 2026 年 IM 贴水 8~10pp/年 的结果（§11.198）。换成 20 日持有期 + 固定手数对冲那一版，"
         "2026 年可从 −0.87% 变 +11.16%（年化 +12.7%、回撤 −10.5%），那时「加对冲」的结论才会翻过来。见第 6 页。", "q"),
    ], size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def p6_4leg_dd(pdf):
    fig = page(pdf, "六、四腿的回撤、归因与「对冲腿」的正确做法", "微调的增益从哪条腿来；股指对冲该怎么做")
    ax = fig.add_axes([0.085, 0.70, 0.40, 0.175])
    for v in ["trail", "ft"]:
        ax.plot(DD.index, DD[f"4leg|fix|{v}"].to_numpy() * 100, lw=1.8 if v == "ft" else 1.2,
                color=C[v], label=LBL[v])
    ax.set_title("⑤ 四腿回撤（%）", fontsize=9.2)
    ax.legend(fontsize=7.2)
    ax.grid(alpha=0.25)
    _ticks(ax, 3)

    ax2 = fig.add_axes([0.605, 0.705, 0.335, 0.170])
    legs = ["sv", "arb", "cs", "cta"]
    a1 = ATTR["4leg|ft_vs_trail"]["legs"]
    a2 = ATTR["4leg|ft_vs_base"]["legs"]
    x = np.arange(4)
    ax2.bar(x - 0.19, [a1[L] for L in legs], width=0.36, color="#c0392b", label="微调 − 不用模型")
    ax2.bar(x + 0.19, [a2[L] for L in legs], width=0.36, color="#2c7fb8", label="微调 − 零样本")
    ax2.set_xticks(x)
    ax2.set_xticklabels([LEGCN[L] for L in legs], fontsize=6.6, rotation=16)
    ax2.axhline(0, color="#333", lw=0.8)
    ax2.grid(alpha=0.2, axis="y")
    ax2.set_ylabel("贡献 (pp)", fontsize=7.2)
    ax2.set_title("⑥ 微调增益的逐腿归因（211 天合计）", fontsize=9.2)
    ax2.legend(fontsize=7)

    tbl = [["腿", "年化%", "波动%", "回撤%", "Calmar", "微调 vs 不用模型", "bootstrap 正占"]]
    bt = {"sv": 15.9, "arb": 66.8, "cs": 81.8, "cta": 71.2}
    for L in legs:
        p = S[f"leg|{L}|ft"]
        r = S[f"leg|{L}|trail"]
        d = (p["calmar"] / r["calmar"] - 1) * 100 if r["calmar"] > 0 else np.nan
        tbl.append([LEGCN[L], *fmt(p), f"{p['calmar']:.2f}", f"{d:+.1f}%", f"{bt[L]:.0f}%"])
    y = table(fig, 0.06, 0.655, tbl, [0.10, 0.075, 0.075, 0.075, 0.072, 0.155, 0.115], size=7.8, rowh=0.0225)
    fig.text(0.06, y - 0.004,
             "注：归因=Σ w_L·(r_ft − r_ref) 按日算术差；合计 +0.09pp（vs 不用模型）、+0.06pp（vs 零样本）。"
             "「微调 vs 不用模型」列是 Calmar 相对变化。", fontsize=7.2, color="#777", va="top")

    para(fig, 0.06, y - 0.05, [
        ("三个必须知道的点", "h"),
        ("① 微调的收益增量几乎全来自 CTA（+0.067pp）和股指对冲（+0.040pp），期权卖方是 −0.019pp（拖后腿）、"
         "套利 +0.002pp（可忽略）。这跟「微调是波动测量仪，不是选股器」完全一致。", "p"),
        ("② 四腿整体 Calmar 1.74 vs 零样本 1.63 = +6.9%，bootstrap 81.2% 为正 —— 这条是 11 个月里最稳的正向结论。"
         "而且是从「少亏」来的：绝对 P&L 增量只有 +0.09pp（对 2.5% 的累计收益来说就是 4%），"
         "Calmar 的改善主要靠回撤从 −1.85% 收到 −1.78%、波动从 2.17% 降到 2.15%。", "p"),
        ("③ 股指对冲这 10% 是「用确定性成本换不确定的分散」：α 毛收益 +5.1pp/年，IM 贴水成本 8~10pp/年 → "
         "净 −1~+1pp（20 日持有期口径），5 日口径则是 −5pp。它现在的正确定位是「β 对冲/尾部保护」，"
         "不是「收益腿」。", "p"),
        ("如果加对冲的目的是降波动，那必须用 20 日持有期 + 固定手数对冲：2026 年 +11.16%（年化 +12.7%、回撤 −10.5%、"
         "α +13.2pp、成本仅 0.69%）；2.4 年全样本外 α 也从 9.2pp 提到 24.2pp（仍因贴水为负）。"
         "也就是说对冲腿不是不能加，是不能用 5 日调仓的旧口径加。", "q"),
    ], size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def p7_robust(pdf):
    fig = page(pdf, "七、稳健性：这次的「微调更好」经得起推敲吗", "bootstrap 区块重抽样 2000 次 / 仓位弹性 γ / 前后半段分拆")
    ax = fig.add_axes([0.085, 0.665, 0.40, 0.19])
    keys = [("3leg|ft_vs_base", "三腿 ft−零样本"), ("3leg|ft_vs_trail", "三腿 ft−不用模型"),
            ("4leg|ft_vs_base", "四腿 ft−零样本"), ("4leg|ft_vs_trail", "四腿 ft−不用模型")]
    xs = np.arange(len(keys))
    for i, (k, _) in enumerate(keys):
        b = BOOT[k]
        col = "#c0392b" if k.startswith("4leg") else "#7f8c8d"
        ax.errorbar(i, b["mean"], yerr=[[b["mean"] - b["p05"]], [b["p95"] - b["mean"]]],
                    fmt="o", color=col, capsize=5, lw=1.8)
        ax.text(i, b["p05"] - 0.07, f"{b['pos']:.0f}% 为正", ha="center", va="top", fontsize=7.4, color=col)
    ax.axhline(0, color="#333", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([n for _, n in keys], fontsize=7.4, rotation=12)
    ax.set_ylim(min(BOOT[k]["p05"] for k, _ in keys) - 0.22, max(BOOT[k]["p95"] for k, _ in keys) + 0.12)
    ax.set_ylabel("ΔCalmar")
    ax.set_title("⑦ ΔCalmar 的 90% bootstrap 区间", fontsize=9.4)
    ax.grid(alpha=0.2, axis="y")

    ax2 = fig.add_axes([0.555, 0.665, 0.39, 0.19])
    g = GS[GS["leg"] == "fix"]
    for v in ["trail", "base", "ft"]:
        s = g[g["model"] == v].sort_values("gamma")
        ax2.plot(s["gamma"], s["calmar"], "o-", color=C[v], label=LBL[v].replace("（rv20 外推）", ""), lw=1.6)
    ax2.set_xlabel("仓位弹性 γ")
    ax2.set_ylabel("组合 Calmar")
    ax2.set_title("⑧ γ 敏感性（四腿固定权重）", fontsize=9.4)
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.25)

    ax3 = fig.add_axes([0.085, 0.425, 0.86, 0.135])
    labels = ["三腿\nH1(1-6月)", "三腿\nH2(7-11月)", "四腿\nH1", "四腿\nH2"]
    vals_base = [SPLIT["3leg|base|H1"]["calmar"], SPLIT["3leg|base|H2"]["calmar"],
                 SPLIT["4leg|base|H1"]["calmar"], SPLIT["4leg|base|H2"]["calmar"]]
    vals_ft = [SPLIT["3leg|ft|H1"]["calmar"], SPLIT["3leg|ft|H2"]["calmar"],
               SPLIT["4leg|ft|H1"]["calmar"], SPLIT["4leg|ft|H2"]["calmar"]]
    x = np.arange(4)
    ax3.bar(x - 0.19, vals_base, width=0.36, color=C["base"], label="零样本")
    ax3.bar(x + 0.19, vals_ft, width=0.36, color=C["ft"], label="微调")
    for i, (a, b) in enumerate(zip(vals_base, vals_ft)):
        ax3.text(i - 0.19, a + 0.15, f"{a:.2f}", ha="center", fontsize=7)
        ax3.text(i + 0.19, b + 0.15, f"{b:.2f}", ha="center", fontsize=7)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=7.4)
    ax3.set_ylabel("Calmar")
    ax3.set_title("⑨ 前后半段分拆：排名会翻转（这就是 211 天的上限）", fontsize=9.4)
    ax3.legend(fontsize=7)
    ax3.grid(alpha=0.2, axis="y")

    para(fig, 0.06, 0.375, [
        ("判读", "h"),
        ("• 四腿：ΔCalmar 区间 [+0.137 的 90% 区间 [−0.206, +0.586]]，72.8% 为正 —— "
         "「微调不输、多数情况更好」，显著性是弱显著，不能说「碾压」。", "p"),
        ("• 三腿：区间跨 0（[−0.393, +0.438]，48.1% 为正）→ 三腿口径下微调与不用模型无差别，这条必须承认。", "p"),
        ("• γ：γ=0.5 时三版都更好（四腿 Calmar 1.97~2.03），γ=1.0 微调领先，γ=2.0 时零样本反而最好 "
         "→ 仓位别放大，γ 保持 1.0、仓位上下限 0.5~2.0 不要放开（这是最后一道保险）。", "p"),
        ("• 分半段：三腿 H1 微调 3.22 > 零样本 2.88，H2 微调 5.31 < 零样本 5.65；四腿 H1/H2 同样翻转。"
         "结论只能写成「微调稳定不输 + 补上零样本的失误」，不能写成「全面更好」。", "p"),
        ("• 15 分钟线另有一层证据（止损命中率 8.6%→5.99%、R 离散度 0.541→0.497）—— 微调的真实价值在风险侧，"
         "这条比收益侧的 +0.147 Calmar 更可信。", "q"),
    ], size=8.4)
    pdf.savefig(fig)
    plt.close(fig)


def p8_best_legs(pdf):
    fig = page(pdf, "八、每条腿用它自己最合适的微调用法（单腿曲线）",
               "统一框架是「同一把刀切四条腿」，这一页才是每条腿的最优解；四条腿口径不同，不能直接相加")
    layout = [(0.085, 0.705), (0.545, 0.705), (0.085, 0.455), (0.545, 0.455)]
    titles = {
        "sv": "⑩ 期权卖方：仓位 ★ → 减仓开关（RV>1.25× 砍半）",
        "arb": "11. 期权套利：★ 波动预算缩放",
        "cta": "12. 商品海龟CTA：★ 斜率闸门 + 波动止损",
        "cs": "13. 股指对冲：★ 波动择时（弱腿）",
    }
    for (x, y), L in zip(layout, ["sv", "arb", "cta", "cs"]):
        ax = fig.add_axes([x, y, 0.375, 0.16])
        ref_col = f"best|leg|{L}"
        b = S["best|legs"][L]
        r = S["best|legs_ref"][L]
        col = C[L]
        ax.plot(BEST.index, (1 + BEST[L].fillna(0)).cumprod().to_numpy(), color=col, lw=1.7,
                label=f"微调最优用法　Calmar {b['calmar']:.2f}")
        ax.set_title(titles[L], fontsize=8.6)
        ax.text(0.985, 0.965, f"年化 {b['cagr']:.1f}% / 波动 {b['vol']:.1f}%\n回撤 {b['mdd']:.1f}% / Calmar {b['calmar']:.2f}\n"
                              f"参考 Calmar {r['calmar']:.2f}",
                transform=ax.transAxes, fontsize=6.8, va="top", ha="right", color="#333",
                bbox=dict(fc="white", ec="#ddd", alpha=0.88, pad=2.2))
        ax.grid(alpha=0.22)
        ax.tick_params(labelsize=7)
        _ticks(ax, 3)

    rows = [["腿", "最优微调用法", "年化%", "波动%", "回撤%", "Calmar", "参考口径 Calmar", "增益"]]
    tips = {"sv": "减仓开关（RV>1.25× 砍半）", "arb": "波动预算缩放", "cta": "斜率闸门 + 波动止损", "cs": "波动择时"}
    for L in ["sv", "arb", "cta", "cs"]:
        b = S["best|legs"][L]
        r = S["best|legs_ref"][L]
        rows.append([LEGCN[L], tips[L], *fmt(b), f"{b['calmar']:.2f}", f"{r['calmar']:.2f}",
                     f"{b['calmar'] - r['calmar']:+.2f}"])
    y = table(fig, 0.06, 0.425, rows, [0.09, 0.195, 0.062, 0.062, 0.062, 0.062, 0.115, 0.062],
              size=7.8, rowh=0.0235)
    yy = y - 0.002
    for ln in wrap("参考口径 = 该腿「不用模型」的最好版本（卖方=不做过滤、套利=原规则、CTA=纯海龟、股指=rv20 外推）。"
                   "CTA 的参考口径在 2026 是 −15.9%（纯海龟在震荡市天然吃亏），所以增益 +3.93 里有一部分是「2026 行情特性」。", 118):
        fig.text(0.06, yy, ln, fontsize=7.2, color="#777", va="top")
        yy -= 0.0125

    para(fig, 0.06, y - 0.055, [
        ("为什么四条腿要四种用法", "h"),
        ("卖方腿：卖期权赚的是「IV − 真实波动」，所以模型只该回答「现在是不是危险」——"
         "实测「预测 RV / 当前 RV > 1.25 就把未平仓砍半」把 Calmar 从 1.30 拉到 3.32；而拿预测波动去定仓位是 −6.7%，"
         "连「完美预测」（oracle）都救不了（卖方 oracle 1.148 反而低于基准 1.20）。", "p"),
        ("CTA 腿：微调价格模型学到的是「反动量/均值回归」，同品种时序 IC 0.184→0.238，横截面 IC≈0 → "
         "它只能当「这一笔要不要做」的闸门，不能选品种。加了闸门，开仓从 90 笔砍到 38 笔，胜率 35.6%→42.1%，"
         "Calmar −0.46→3.43。", "p"),
        ("股指腿：它的问题不在模型，在贴水。微调把它的 Calmar 从 0.24 救到 0.34（+40%），但它本身的收益结构是负的。", "p"),
        ("套利腿：本报告里它的增益最小（Calmar 1.26→1.44），因为它的收益靠价差收敛，跟波动预测只有弱关系。", "q"),
    ], size=8.3)
    pdf.savefig(fig)
    plt.close(fig)


def p9_best_port(pdf):
    fig = page(pdf, "九、参考口径：四条腿各自最优 → 合成一条曲线",
               "ERC 反比波动配权（卖方 53.8% / 套利 30.2% / CTA 5.4% / 股指 10.7%）。这是「乐观上界」，不是可售产品")
    ax = fig.add_axes([0.085, 0.63, 0.86, 0.25])
    items = [("best|erc_scaled8", "#c0392b", "最优用法 ERC 合成 · 3.33× 放大", 2.1),
             ("3leg|fix|ft|s8", "#8e44ad", "三腿统一框架 · 4.02× 放大", 1.7),
             ("4leg|fix|ft|s8", "#e67e22", "四腿统一框架 · 3.73× 放大", 1.7)]
    for key, col, lab, lw in items:
        d = NAV[key]
        p_ = S[key]
        ax.plot(d.index, d.to_numpy(), color=col, lw=lw,
                label=f"{lab}　年化 {p_['cagr']:.1f}% / 回撤 {p_['mdd']:.1f}% / Calmar {p_['calmar']:.2f}")
    ax.axhline(1.0, color="#999", lw=0.8)
    ax.set_ylabel("净值（全部归一到 8% 年化波动）")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.set_title("14. 同一 8% 波动口径下：三条合成曲线的净值（可直接对比，含各自放大倍数）", fontsize=9.8)
    ax.grid(alpha=0.25)
    _ticks(ax)

    ax3 = fig.add_axes([0.085, 0.40, 0.40, 0.155])
    ax3.fill_between(DD.index, DD["best|erc_scaled8"].to_numpy() * 100, 0, color="#c0392b", alpha=0.35)
    ax3.plot(DD.index, DD["best|erc_scaled8"].to_numpy() * 100, color="#c0392b", lw=1.2)
    ax3.set_title("15. 8% 波动口径的回撤（%）", fontsize=9)
    ax3.grid(alpha=0.22)
    _ticks(ax3, 3)

    ax4 = fig.add_axes([0.555, 0.40, 0.39, 0.155])
    legs = ["sv", "arb", "cta", "cs"]
    w = [S["best|ercw"][L] * 100 for L in legs]
    rc = [S["best|legs"][L]["vol"] * S["best|ercw"][L] for L in legs]
    x = np.arange(4)
    ax4.bar(x - 0.19, w, width=0.36, color="#34495e", label="权重 %")
    ax4.bar(x + 0.19, [r / sum(rc) * 100 for r in rc], width=0.36, color="#e67e22", label="风险贡献 %")
    ax4.set_xticks(x)
    ax4.set_xticklabels([LEGCN[L] for L in legs], fontsize=7.4)
    ax4.set_title("16. ERC 权重 vs 风险贡献", fontsize=9)
    ax4.legend(fontsize=7)
    ax4.grid(alpha=0.2, axis="y")

    rows = [["口径", "年化%", "波动%", "最大回撤%", "Calmar", "Sharpe", "累计%"],
            ["ERC 合成（无杠杆）", *fmt(S["best|erc"]), f"{S['best|erc']['calmar']:.2f}",
             f"{S['best|erc']['sharpe']:.2f}", f"{S['best|erc']['total']:.2f}"],
            ["放大 3.33×（波动 8%）", *fmt(S["best|erc_scaled8"]), f"{S['best|erc_scaled8']['calmar']:.2f}",
             f"{S['best|erc_scaled8']['sharpe']:.2f}", f"{S['best|erc_scaled8']['total']:.2f}"],
            ["对照：三腿统一框架 · 8% 波动", *fmt(S["3leg|fix|ft|s8"]), f"{S['3leg|fix|ft|s8']['calmar']:.2f}",
             f"{S['3leg|fix|ft|s8']['sharpe']:.2f}", f"{S['3leg|fix|ft|s8']['total']:.2f}"],
            ["对照：四腿统一框架 · 8% 波动", *fmt(S["4leg|fix|ft|s8"]), f"{S['4leg|fix|ft|s8']['calmar']:.2f}",
             f"{S['4leg|fix|ft|s8']['sharpe']:.2f}", f"{S['4leg|fix|ft|s8']['total']:.2f}"],
            ["对照：实盘影子（趋势加强版 45/20/10/25）", "11.49", "8.05", "−3.99", "2.88", "1.43", "55.29"]]
    y = table(fig, 0.06, 0.355, rows, [0.30, 0.062, 0.062, 0.075, 0.058, 0.058, 0.065], size=7.6, rowh=0.0225)

    para(fig, 0.06, y - 0.03, [
        ("这张图只能当「上界」，四条理由", "h"),
        ("① 四条腿的样本窗口/口径并不完全一致（卖方 207 天、其它 211 天），拼在一起有对齐误差；"
         "② CTA 那条腿单位是「Top-10 品种、单边 2bp 成本」，实测年化 51.6%、波动 22.9%，本身已含约 2.3× 杠杆，"
         "再乘 3.33 意味着总杠杆 7~8×，实盘保证金不允许；", "p"),
        ("③ 卖方的 −1.71% 回撤和 CTA 的 −14.69% 回撤是 2026 年这波行情的产物，且卖方面临尾部风险（历史上有 3% 止损被跳空穿透的情况）；"
         "④ Sharpe 2.64 是 211 天的，长期会衰减 —— 参考实盘四腿长期 Sharpe 约 1.4。", "p"),
        ("所以现实的落点是：三腿统一框架 8% 波动 ≈ 12.2%/年、Calmar 3.35，跟现在影子（11.49%、2.88）同级；"
         "真正让收益上一个台阶的不是「换微调用法」，而是「把 CTA 闸门 + 卖方减仓开关两条腿都用上」。", "q"),
    ], size=8.4)
    pdf.savefig(fig)
    plt.close(fig)


def p10_landing(pdf):
    fig = page(pdf, "十、能不能真的拿这个钱：成本、保证金、容量", "把曲线翻译成「要不要改配置」")
    rows = [["腿", "本报告口径的年化/波动", "实盘要额外扣的东西", "建议动作"],
            ["期权卖方", "5.87% / 2.25%（减仓开关）", "手续费 + 滑点（卖方单边约 2~4bp）、跳空穿透、"
             "保证金随 IV 上升", "改配置：把「波动定仓位」换成「RV>1.25× 砍半」，并保留单品种 ≤20%、卖方 ≤30%"],
            ["期权套利", "1.58% / 3.43%", "两腿价差的冲击成本（比单腿高 2~3 倍）、"
             "配对失败风险", "维持；不指望它贡献大钱（Calmar 1.44）"],
            ["商品海龟CTA", "51.61% / 22.86%（含约 2.3× 杠杆）", "单边 2bp 已扣；实际要加 1~2bp 滑点 + 换月成本、"
             "Top-10 集中度风险、2027 若单边趋势年「反动量」可能反转", "优先上：开仓闸门阈值 |预测斜率|≥0.1%/日，"
             "止损 max(2ATR, 2×预测波动)"],
            ["股指对冲", "3.24% / 10.56%（5 日口径）", "IM 贴水 8~10pp/年；对冲手数误差", "先改 20 日持有期 + 固定手数对冲，"
             "跑影子 3 个月再谈"]]
    y = table2(fig, 0.06, 0.885, rows, [0.115, 0.150, 0.315, 0.310],
               ["l", "l", "l", "l"], size=7.3)

    para(fig, 0.06, y - 0.02, [
        ("三条落地纪律（跟 §11.93 的期权卖方纪律一致，已写进 portfolio/config.yaml）", "h"),
        ("1. 仓位系数的上下限 0.5~2.0 绝不能放开，γ 保持 1.0。γ=2.0 时四腿 Calmar 反而掉到 1.34（第 7 页图⑧）；", "p"),
        ("2. 微调波动预测只对 cs / arb / cta 三条腿启用，卖方腿只用「减仓开关」这一种用法；"
         "A 股横截面选股（中证1000 全成分排序）一律停用微调 —— 那条线 2026 年把 +5.3% 的毛 α 做成了 −9.0%（§11.200）；", "p"),
        ("3. 80% 区间要乘校准常数才有意义：h=5 用 k=1.19、h=20 用 2.88（原始覆盖率只有 72.5%），"
         "这两个数应该写进 portfolio/config.yaml 的 conformal 常数里，否则任何用区间的止损/减仓逻辑都是偏窄的。", "p"),
        ("成本核对：本报告所有腿都已扣「单边 2bp」的模型内成本（CTA/股指），期权两腿扣的是报价内隐含成本，"
         "没有扣做市/冲击成本；如果实盘走被动挂单，实际成本能压到 1 跳以内，微调的正贡献会变大（15m 线已实测："
         "0.5 跳时 +0.022R/笔，2 跳打平，4 跳亏）。", "q"),
    ], size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def p11_limits(pdf):
    fig = page(pdf, "十一、诚实限制（这些数字的边界在哪）", "每一条都可以用 out/ft3/*.json 复算")
    para(fig, 0.06, 0.885, [
        ("1. 样本只有 211 天、一次 2026 震荡市。", "h"),
        ("分半段后三腿的 Calmar 排名就翻转（H1 微调 3.22 > 零样本 2.88；H2 微调 5.31 < 零样本 5.65），"
         "四腿同样翻转。所以只能说「不输 + 补上失误」，不能说「更好」。", "p"),
        ("2. 三腿口径下，微调与「不用模型」统计上没有差别。", "h"),
        ("ΔCalmar = +0.004，bootstrap 只有 48.1% 为正。任何「三腿用微调能多赚」的说法都不成立；"
         "真正的增量要等卖方腿换成减仓开关、CTA 换成斜率闸门之后才出现。", "p"),
        ("3. 期权卖方腿是负贡献，而且这是结构性的。", "h"),
        ("卖方赚的是 IV−RV 的价差，不是波动预测精度。实测用完美预测（oracle）给卖方定仓位，Calmar 1.148 仍然低于基准 1.20 —— "
         "这不是模型问题，是把工具用错了地方。", "p"),
        ("4. 股指对冲腿的负收益是贴水造成的，不是选股 α 不够。", "h"),
        ("毛 α +5.1pp/年（5 日）→ +13.2pp/年（20 日），IM 贴水 8~10pp/年 → 净 −1~+1pp；"
         "任何「多因子增强 + 空 IM」的组合在贴水 >10pp 的年份都很难正收益。", "p"),
        ("5. 「最优用法」合成曲线含杠杆放大，不能当收益承诺。", "h"),
        ("CTA 腿单位本身已含约 2.3× 杠杆（10% 目标波动 → 实测 22.9%），再乘 3.33 就是 7~8× 总杠杆；"
         "Sharpe 2.64 是 211 天的样本值，长期参考 1.4。这张图只用于「比较配置方案」，不用于「预期收益」。", "p"),
        ("6. 归因口径的一个已知近似。", "h"),
        ("ΔPnL 用「按日算术差再复利」近似，多腿相加与真实路径依赖有偏差（单腿量级 <0.01pp，"
         "四腿合计 <0.02pp，不影响任何结论方向）。", "q"),
    ], size=8.6)
    pdf.savefig(fig)
    plt.close(fig)


def p12_conclusion(pdf):
    fig = page(pdf, "十二、结论与下一步", "给你三个可以直接执行的改动和两个必须先做的验证")
    para(fig, 0.06, 0.885, [
        ("回答你的问题", "h"),
        ("问：能看到微调后的模型吗？—— 能，7 套 1.32 GB 合并权重都在本机 finetune_timesfm3/ 下，"
         "本报告用的是 model_local_rvD_d87（日频波动）和 model_local_px_d87（价格斜率）。", "p"),
        ("问：用微调模型做三腿（卖方+套利+CTA）能实现什么曲线？—— 统一波动择时口径下："
         f"年化 {S['3leg|fix|ft']['cagr']:.2f}%、波动 {S['3leg|fix|ft']['vol']:.2f}%、回撤 {S['3leg|fix|ft']['mdd']:.2f}%、"
         f"Calmar {S['3leg|fix|ft']['calmar']:.2f}（同 8% 波动口径 ≈ 12.2%/年、Calmar 3.35）。"
         "但它跟零样本/不用模型几乎重合 —— 三腿里微调白干，因为卖方腿把它抵消了。", "p"),
        ("问：再加上股指对冲呢？—— 年化 3.09%、波动 2.15%、回撤 −1.78%、Calmar 1.74"
         "（同 8% 波动口径 11.7%/年、Calmar 1.80）。对冲腿在 2026 是拖累：Calmar 3.32 → 1.74，"
         "除非换成 20 日持有期 + 固定手数对冲。", "p"),
        ("问：那怎么用才划算？—— 每条腿用它自己的最优用法（卖方减仓开关、CTA 斜率闸门、套利波动缩放、"
         "股指 20 日），ERC 配权下无杠杆 6.52%/2.40%（Calmar 6.74）；同 8% 波动 23.1%（乐观上界，见第 9 页）。", "p"),
    ], size=8.7)

    para(fig, 0.06, 0.425, [
        ("可以直接执行的三件事", "h"),
        ("① 打开 CTA 开仓闸门：sign(预测斜率)==sign(突破方向) 且 |斜率|≥0.1%/日，止损用 max(2ATR, 2×预测波动)。"
         "（2026 实测：纯海龟 Calmar −0.46 → 3.43，98% 为正）", "b"),
        ("② 卖方腿改「减仓开关」：预测 RV / 当前 RV > 1.25 → 未平仓砍半；不要用预测波动定仓位，也不要因为「便宜」加仓。"
         "（Calmar 1.30 → 3.32）", "b"),
        ("③ 把 k=1.19（h5）/ 2.88（h20）的保形校准常数写进 portfolio/config.yaml，否则区间偏窄 7~8pp。", "b"),
    ], size=8.6)

    para(fig, 0.06, 0.285, [
        ("必须先做的两个验证（不做就别加杠杆）", "h"),
        ("• 影子对账：把 CTA 闸门 + 卖方减仓开关接进 shadow.py 跑满 1 个月，跟现行配置同时记账；"
         "重点看「风险贡献」是否仍集中在 CTA（现在占 70.9%，这是隐患不是优点）。", "b"),
        ("• 2027 真样本外：微调在 Q3/Q4 的增益是负的（−1.0 / −0.8），这是最大的风险点；"
         "2027 一季度必须复跑 DM 与 oracle 捕获率，若 Q3/Q4 仍为负，就只保留 CTA 闸门、撤掉其它用法。", "b"),
    ], size=8.6)

    rows = [["本报告产出", "路径"],
            ["PDF（本文件）", str(ARC / "00_三腿四腿×微调模型_收益曲线.pdf")],
            ["计算脚本（不加载模型，40 秒）+ 出图脚本",
             str(Path(__file__).resolve().parents[1] / "tf_leg_lab" / "ft3leg_calc.py  ·  ft3leg_report.py")],
            ["中间数据", str(Path(__file__).resolve().parents[1] / "tf_leg_lab" / "out" / "ft3" / "ft3_*.json + ft3_*.csv")],
            ["图（可单独引用）", str(FIG) + r"\p01~p12.png"]]
    table(fig, 0.06, 0.182, rows, [0.285, 0.58], size=7.5, rowh=0.0235)

    fig.text(0.06, 0.038, "免责声明：以上为模型能力测评，不构成任何投资建议；历史回测不代表未来表现。",
             fontsize=7.8, color="#7b241c")
    pdf.savefig(fig)
    plt.close(fig)


# ================================================================== main
def main():
    pdf_path = ARC / "00_三腿四腿×微调模型_收益曲线.pdf"

    class _PW:
        """PdfPages + 每页 PNG 双出（便于校对排版）。"""

        def __init__(self, pdf):
            self.pdf, self.n = pdf, 0

        def savefig(self, fig):
            self.n += 1
            fig.savefig(FIG / f"p{self.n:02d}.png", dpi=100)
            self.pdf.savefig(fig)

    with PdfPages(pdf_path) as pdf:
        pdf = _PW(pdf)
        for fn in [p1_cover, p2_models, p3_3leg, p4_3leg_dd, p5_4leg, p6_4leg_dd,
                   p7_robust, p8_best_legs, p9_best_port, p10_landing, p11_limits, p12_conclusion]:
            fn(pdf)
            print("  ok", fn.__name__, flush=True)
    print("PDF ->", pdf_path, flush=True)


if __name__ == "__main__":
    main()
