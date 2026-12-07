"""多年度四腿组合 × 资金使用率：PDF 报告（2026-12-05）。

读 tf_leg_lab/out/long/*（由 ft4long.py 生成），输出
    报告归档_20261205_多年度四腿组合/
        00_多年度四腿组合_最优配比.pdf
        figs/p*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tf_leg_lab.ft4long as FL  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["figure.dpi"] = 110

BASE = Path(__file__).resolve().parents[1]
LG = BASE / "tf_leg_lab" / "out" / "long"
ARC = BASE / "报告归档_20261205_多年度四腿组合"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

S = json.load(open(LG / "long_stats.json", encoding="utf-8"))
SINGLE = pd.read_csv(LG / "long_single.csv")
YEARLY = pd.read_csv(LG / "long_yearly.csv", index_col=0, parse_dates=True)
LEGS = {t: pd.read_csv(LG / f"long_legs_{t}.csv", index_col=0, parse_dates=True)
        for t in ("W4", "W3", "W2", "W0")}
GRID = {t: pd.read_csv(LG / f"long_grid_W4_{t}.csv") for t in ("timed", "raw")}
SCEN = {k: pd.read_csv(LG / f"long_scen_{k}.csv") for k in
        ["推荐_4y", "最稳_4y", "进攻_4y", "现行四腿_4y"]}

MARGIN = dict(sv=0.25, arb=0.29, cs=1.14, trend=0.12)
LEGCN = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲", "trend": "商品海龟CTA"}
LEGCOL = {"sv": "#c0392b", "arb": "#2c7fb8", "cs": "#e67e22", "trend": "#27ae60"}

CAND = {
    "推荐 60/15/10/15": {"sv": .60, "arb": .15, "cs": .10, "trend": .15},
    "最稳 70/5/10/15": {"sv": .70, "arb": .05, "cs": .10, "trend": .15},
    "进攻 55/0/15/30": {"sv": .55, "cs": .15, "trend": .30},
    "现行四腿 45/20/10/25": {"sv": .45, "arb": .20, "cs": .10, "trend": .25},
    "旧四腿 50/30/10/10": {"sv": .50, "arb": .30, "cs": .10, "trend": .10},
    "revalidated 55/30/10/5": {"sv": .55, "arb": .30, "cs": .10, "trend": .05},
    "等风险 25×4": {"sv": .25, "arb": .25, "cs": .25, "trend": .25},
    "不要 cs 55/15/0/30": {"sv": .55, "arb": .15, "trend": .30},
    "只趋势": {"trend": 1.0},
    "只卖方": {"sv": 1.0},
}
LEGSHORT = {"sv": "卖方", "arb": "套利", "cs": "股指", "trend": "海龟CTA"}
SHORT = {"推荐 60/15/10/15": "推荐", "最稳 70/5/10/15": "偏稳", "进攻 55/0/15/30": "进攻",
         "现行四腿 45/20/10/25": "现行四腿", "旧四腿 50/30/10/10": "旧四腿",
         "revalidated 55/30/10/5": "revalidated", "等风险 25×4": "等风险",
         "不要 cs 55/15/0/30": "不要 cs", "只趋势": "只趋势", "只卖方": "只卖方"}
EV = {nm: FL.eval_combo(LEGS["W4"], w) for nm, w in CAND.items()}
A4 = (8.27, 11.69)

TRW4 = SINGLE[(SINGLE["window"] == "W4") & (SINGLE["timing"] == "timed") & (SINGLE["leg"] == "trend")].iloc[0]
TRW2 = SINGLE[(SINGLE["window"] == "W2") & (SINGLE["timing"] == "timed") & (SINGLE["leg"] == "trend")].iloc[0]
TRW0 = SINGLE[(SINGLE["window"] == "W0") & (SINGLE["timing"] == "timed") & (SINGLE["leg"] == "trend")].iloc[0]
_nt = GRID["timed"]
_nt = _nt[_nt["w_trend"] == 0].sort_values("cap_cagr", ascending=False)
NOTREND_CAGR = float(_nt.iloc[0]["cap_cagr"])
NOTREND_W = f"{int(_nt.iloc[0]['w_sv']*100)}/{int(_nt.iloc[0]['w_arb']*100)}/{int(_nt.iloc[0]['w_cs']*100)}"
FIXY = pd.read_csv(LG / "long_fix_yearly.csv", index_col=0)
FIXB = pd.read_csv(LG / "long_fix_contrib_buggy.csv", index_col=0)
FIXF = pd.read_csv(LG / "long_fix_contrib_fixed.csv", index_col=0)
FIXN = json.load(open(LG / "long_fix_note.json", encoding="utf-8"))


def risk_contrib(nm) -> dict:
    R = LEGS["W4"]
    cols = list(R.columns)
    w = CAND[nm]
    wv = np.array([w.get(c2, 0.0) for c2 in cols])
    cov = R.cov().to_numpy() * 252
    rc = wv * (cov @ wv) / float(wv @ cov @ wv)
    return {c2: float(x) * 100 for c2, x in zip(cols, rc)}


def navx(nm):
    n, _ = navs(nm)
    return n.iloc[-1] / 1000.0


# ============================================================ 版式
def _tokens(t: str):
    buf = ""
    for ch in t:
        if ord(ch) > 0x2E80 or ch in "，。、；：！？（）「」《》—…·%":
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


def wrap(t: str, width: int = 96):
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
    CL = "。，、；：）」』%"
    out = []
    for ln in lines:
        if out:
            k = 0
            while k < len(ln) and ln[k] in CL:
                k += 1
            if k:
                out[-1] += ln[:k]
                ln = ln[k:]
        if ln.strip():
            out.append(ln)
    return out


def page(pdf, title=None, sub=None):
    fig = plt.figure(figsize=A4)
    if title:
        fig.text(0.06, 0.955, title, fontsize=15, weight="bold", va="top")
    if sub:
        fig.text(0.06, 0.918, sub, fontsize=9.2, color="#555", va="top")
    fig.text(0.5, 0.022, "多年度四腿组合 × 资金使用率 · 2022-2026 主样本 / 2006-2026 趋势锚 · 不构成投资建议",
             fontsize=7.2, color="#999", ha="center")
    return fig


def para(fig, x, y, blocks, size=9.0, lh=1.62, gap=1.0, width=100):
    for kind, txt in blocks:
        if kind == "h":
            fig.text(x, y, txt, fontsize=size + 1.5, weight="bold", va="top")
            y -= 0.031
            continue
        if kind == "q":
            for ln in wrap(txt, int(width * 0.98)):
                fig.text(x + 0.008, y, ln, fontsize=size - 0.3, color="#7a5c00", va="top", style="italic")
                y -= (size * lh) / 720 * 0.75 + 0.0015
            y -= 0.006
            continue
        for ln in wrap(txt, width):
            fig.text(x, y, ln, fontsize=size, color="#222", va="top")
            y -= (size * lh) / 720 * 0.75 + 0.0015
        y -= 0.007 * gap
    return y


def table_wrap(fig, x, y, rows, colw, aligns=None, size=7.4, linepad=0.0128):
    aligns = aligns or ["l"] * len(colw)
    unit = size / 72 / 8.27
    yy = y
    for i, row in enumerate(rows):
        cells, maxl = [], 1
        for j, cell in enumerate(row):
            wmax = max(5, int(colw[j] / unit) - 1)
            lines = wrap(str(cell), wmax)
            cells.append(lines)
            maxl = max(maxl, len(lines))
        h = maxl * linepad
        if i == 0:
            fig.patches.append(plt.Rectangle((x, yy - h + 0.004), sum(colw), h + 0.002,
                                             transform=fig.transFigure, facecolor="#eef1f5", edgecolor="none"))
        cx = x
        for j, lines in enumerate(cells):
            xx = (cx + 0.011 if j > 0 else cx) if aligns[j] == "l" else cx + colw[j] - 0.006
            for k, ln in enumerate(lines):
                fig.text(xx, yy - 0.002 - k * linepad, ln, fontsize=size,
                         ha="right" if aligns[j] == "r" else "left", va="top",
                         weight="bold" if i == 0 else "normal")
            cx += colw[j]
        yy -= h + 0.0045
    return yy


def ticks(ax, years=1):
    ax.xaxis.set_major_locator(mdates.YearLocator(years))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)


def f2(v, n=2):
    return f"{v:.{n}f}".replace("-0.00", "0.00")


def navs(nm):
    d = EV[nm]
    return d["_nav"] * 1000, d["_occ"] * 100


def yearly_of(nm):
    n, _ = navs(nm)
    e = n.resample("YE").last()
    e = pd.concat([pd.Series([1000.0], index=[n.index[0] - pd.Timedelta(days=1)]), e])
    return (e.pct_change().dropna() * 100)


def stat_line(tag, leg):
    r = SINGLE[(SINGLE["window"] == tag) & (SINGLE["timing"] == "timed") & (SINGLE["leg"] == leg)]
    return r.iloc[0] if len(r) else None


# ============================================================ 1 封面
def p1(pdf):
    fig = page(pdf)
    r, g = EV["推荐 60/15/10/15"], EV["进攻 55/0/15/30"]
    c = EV["现行四腿 45/20/10/25"]
    fig.text(0.06, 0.930, "多年度四腿组合 × 合理资金使用率", fontsize=23, weight="bold", va="top")
    fig.text(0.06, 0.881, "把 2026 年的结论，放到有数据的 4 年 / 6.6 年 / 20 年上重跑一遍", fontsize=15.5,
             va="top", color="#c0392b")
    fig.text(0.06, 0.836,
             "主样本 2022-08-31 ~ 2026-11-18（1020 个交易日，4.05 年，四腿全在、全部真账本）\n"
             "长样本 2020-01-02 ~ 2026-11-18（1649 日，6.57 年）· 趋势锚 2006-01 ~ 2026-11（20.2 年）",
             fontsize=10.0, va="top", color="#444", linespacing=1.7)
    fig.text(0.06, 0.788, "报告日期 2026-12-05　代码 tf_leg_lab/ft4long.py + ft4long_report.py　本金 1000 万",
             fontsize=8.4, color="#777", va="top")

    boxes = [
        ("① 最佳净值曲线（Calmar 最优）：卖方 60 / 套利 15 / 股指 10 / 趋势 15",
         f"资金年化 {f2(r['cap_cagr'])}%　波动 {f2(r['cap_vol'])}%　最大回撤 {f2(r['cap_mdd'])}%　"
         f"Calmar {f2(r['cap_calmar'])}　Sharpe {f2(r['cap_sharpe'])}　杠杆 {f2(r['i_k_mean'])}×　占用 {f2(r['i_use'],1)}%\n"
         "四条腿 4 年一起跑，这条曲线最深只回撤 2.0%；但它是「低波」换来的，别指望它一年赚 12%"),
        ("② 最佳收益（回撤约束内）：卖方 55 / 股指 15 / 趋势 30",
         f"资金年化 {f2(g['cap_cagr'])}%　波动 {f2(g['cap_vol'])}%　最大回撤 {f2(g['cap_mdd'])}%　"
         f"Calmar {f2(g['cap_calmar'])}　Sharpe {f2(g['cap_sharpe'])}　杠杆 {f2(g['i_k_mean'])}×　占用 {f2(g['i_use'],1)}%\n"
         f"同样的 4 年样本，多赚 {g['cap_cagr']-r['cap_cagr']:.1f}pp 年化，代价是回撤从 {abs(r['cap_mdd']):.1f}% "
         f"变 {abs(g['cap_mdd']):.1f}%；换到最差的 4 年历史段，回撤会到 {abs(SCEN['进攻_4y']['cap_mdd'].min()):.1f}%"),
        ("③ 现行四腿 45/20/10/25 —— 其实已经站在「收益最优」前沿上",
         f"资金年化 {f2(c['cap_cagr'])}%　波动 {f2(c['cap_vol'])}%　最大回撤 {f2(c['cap_mdd'])}%　"
         f"Calmar {f2(c['cap_calmar'])}　Sharpe {f2(c['cap_sharpe'])}　杠杆 {f2(c['i_k_mean'])}×　占用 {f2(c['i_use'],1)}%\n"
         f"和「进攻」组合年化只差 {g['cap_cagr']-c['cap_cagr']:.1f}pp；真正的改进空间不是加收益，"
         f"而是把回撤从 {abs(c['cap_mdd']):.1f}% 压到 {abs(r['cap_mdd']):.1f}%"),
        ("④ 最反直觉的一条：70% 的资金占用，在这套架构里基本用不满",
         "四条腿里唯一「资金效率」高的是海龟（要 6% 波动只需 6.8% 保证金）；卖方想跑 6% 波动要 122% 的占用。\n"
         "所以约束不是保证金，而是 6% 的波动红线 —— 全部 1,771 组权重里，最好那批全部卡在波动上限。"),
    ]
    y = 0.752
    for t, b in boxes:
        fig.patches.append(plt.Rectangle((0.06, y - 0.101), 0.88, 0.105, transform=fig.transFigure,
                                         facecolor="#f7f9fc", edgecolor="#dde4ee"))
        fig.text(0.072, y - 0.010, t, fontsize=9.4, weight="bold", va="top", color="#1a3b5d")
        fig.text(0.072, y - 0.038, b, fontsize=8.1, va="top", color="#333", linespacing=1.75)
        y -= 0.114

    yy = 0.273
    for ln in wrap("一句话：这套结构在多年度上站得住的，不是「卖期权最赚钱」，而是「海龟赚钱 + 卖方压波动 + 股指对冲削峰」。"
                   f"把趋势腿拿掉，年化天花板只有 {NOTREND_CAGR:.1f}%；把股指对冲拿掉，回撤立刻从 "
                   f"{abs(EV['进攻 55/0/15/30']['cap_mdd']):.1f}% 变 {abs(EV['不要 cs 55/15/0/30']['cap_mdd']):.1f}%。", 96):
        fig.text(0.06, yy, ln, fontsize=9.3, color="#7b241c", va="top")
        yy -= 0.026

    fig.patches.append(plt.Rectangle((0.06, 0.075), 0.88, 0.118, transform=fig.transFigure,
                                     facecolor="#fff9e6", edgecolor="#e8d9a8"))
    fig.text(0.072, 0.178, "和 12-04 那份 211 天报告的关系", fontsize=9.6, weight="bold", va="top", color="#7a5c00")
    fig.text(0.072, 0.152,
             "12-04 的报告只有 2026-01~11（211 天）—— 那是 TimesFM 微调模型的样本外窗口，只能回答「模型值不值钱」。\n"
             "这份报告把模型层拿掉（模型的样本外历史不可能超过 2026），只保留「四条腿 + 波动择时 + 资金使用率」这套结构，"
             "放到 4~6.6 年上重跑；\n所以两边的数字不能直接比：这里没有微调模型的增益，也没有 211 天样本的运气，"
             "换来的是 1020 天、跨 4 个完整年度的结论。",
             fontsize=8.2, va="top", color="#5a4600", linespacing=1.8)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 2 口径
def p2(pdf):
    fig = page(pdf, "口径：这一版和以前每一版的对应关系",
               "每一层都沿用项目里已经定义好的口径，没有新造指标；只有「多年度」这一件事是新的")
    rows = [
        ["层", "这一版用什么", "出处 / 为什么这样做"],
        ["腿收益（4 条）", "sv/arb/cs/trend 直接取 portfolio/out/legs5_all.parquet 的日收益",
         "现行影子账本的同一份腿表，未重估；trend=turtle27 等风险、10% 波动目标"],
        ["波动择时（可选）", "rv20 扩张中位 ÷ 当前 → 仓位系数 clip(0.5,2)，再除以扩张均值",
         "与 tf_leg_lab/analyze.py 的 sizing() 逐行一致；t-1 生效，无未来信息"],
        ["长历史卖方", "2022-08 之前用 sv_long_history 的 25Δ 宽跨 + 2 步减仓，×1.63 校准到真账本波动",
         "2022-08 之后直接换回真账本 sv；重叠段相关 0.22、波动比 0.61 → 只借「形状」不借「收益」"],
        ["资金层", "MARGIN sv .25 / arb .29 / cs 1.14 / trend .12；闲置现金 1.5%/年",
         "portfolio/{stress_margin,plan_min4,combine4}.py；与 12-04 资金报告同一套"],
        ["杠杆 k", "k=min(70%÷占用, 卖方≤30%资金, 套利≤65%, 6%÷滚动波动, 75%÷占用)，月末重设",
         "portfolio/config.yaml 的 margin_rule / tail_risk / risk.max_vol（6% = max_vol）"],
        ["调仓", "腿内沿用原腿的月度/季度规则；组合层只做杠杆与配比的月度调整",
         "不做日内/周内择时，避免把「回测自由度」当收益"],
    ]
    y = table_wrap(fig, 0.06, 0.870, rows, [0.115, 0.40, 0.365], ["l", "l", "l"], size=7.5)

    blocks = [
        ("h", "四个窗口，为什么只能是这四个"),
        ("p", "W4 2022-08-31~2026-11-18（1020 日，4.05 年）：四条腿全在。cs 腿（中证1000 选股对冲）需要 2022 年才上线的"
              "选股信号，所以它是四腿共同窗口的下界。这一窗口的腿全部是真账本，没有任何代理。"),
        ("p", "W3 2022-01-04~2026-11-18（1171 日，4.71 年）：去掉 cs。套利腿最早只能到 2022-01（指数期权反向宽跨要 MO/IO/HO 报价）。"),
        ("p", "W2 2020-01-02~2026-11-18（1649 日，6.57 年）：只剩卖方 + 趋势。这是能拿到的最长「含期权」窗口，"
              "里面装进了 2020 疫情、2021 商品牛市、2022 商品挤压。"),
        ("p", "W0 2006-01-02~2026-11-18（5093 日，20.2 年）：只有趋势腿。它的用途不是组合回测，而是给趋势腿一个长期锚 —— "
              f"2022-2026 趋势腿年化 {f2(TRW4['cagr'])}%、Calmar {f2(TRW4['calmar'])}，"
              f"20 年是 {f2(TRW0['cagr'])}%、Calmar {f2(TRW0['calmar'])}。用哪个当预期，结论差一倍。"),
        ("h", "三个必须说清楚的偏差"),
        ("q", "① 卖方长历史是「模型复现」而不是「真账本」：重叠段（2022-08~2026-11）与真账本日收益相关只有 0.22、波动只有 0.61 倍。"
              "我按 1.63 倍把波动放大到和真账本一致，但没有放大它的收益；2022-08 之后一律用真账本。"),
        ("q", "② 趋势腿的品种池是「今天还在交易、还有流动性」的 27 个商品 —— 20 年口径里存在幸存者偏差（历史上退市或失去流动性的"
              f"品种没进来）。所以 W0 的 {f2(TRW0['cagr'])}% 要当「上界参考」而不是「承诺」。"),
        ("q", "③ 网格搜索在同一段样本上选最优，天然过拟合。第 11 页的前推检验（前 60% 寻优 → 后 40% 验证）和第 13 页的"
              "「换一个 4 年窗口」检验，就是专门量化这个偏差的。"),
    ]
    para(fig, 0.06, y - 0.022, blocks, size=8.6, width=104)
    pdf.savefig(fig)
    plt.close(fig)



# ============================================================ 2 修正说明
def p_fix(pdf):
    fig = page(pdf, "先修正一个 bug：趋势腿 2023 年被虚增了 35pp",
               "回答「2023-2024 是哪些品种赚的」时发现的：`turtle_products_pnl` 在品种上市前是 0 填充")
    ax = fig.add_axes([0.09, 0.615, 0.36, 0.215])
    yrs = list(FIXY.index)
    x = np.arange(len(yrs))
    ax.bar(x - 0.19, FIXY["旧口径_有bug"], width=0.38, color="#95a5a6", label="旧口径（有 bug）")
    ax.bar(x + 0.19, FIXY["修正后"], width=0.38, color="#27ae60", label="修正后")
    for i, (a, b) in enumerate(zip(FIXY["旧口径_有bug"], FIXY["修正后"])):
        ax.text(i - 0.19, a + 0.8, f"{a:.0f}", ha="center", fontsize=6.8, color="#555")
        ax.text(i + 0.19, b + 0.8, f"{b:.0f}", ha="center", fontsize=6.8, color="#27ae60")
    ax.set_xticks(x, [str(t) for t in yrs], fontsize=8)
    ax.axhline(0, color="#333", lw=0.6)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.8, loc="upper right")
    ax.set_ylabel("趋势腿年度收益 %", fontsize=7.6)
    ax.set_title("同一条腿、同一套规则，只改「波动怎么估」", fontsize=9.2)

    ax2 = fig.add_axes([0.575, 0.615, 0.345, 0.215])
    b = FIXB["2023"].sort_values(ascending=False).head(6)
    f = FIXF["2023"].reindex(b.index)
    yy = np.arange(len(b))
    ax2.barh(yy - 0.19, b.to_numpy(), height=0.38, color="#95a5a6", label="旧口径")
    ax2.barh(yy + 0.19, f.to_numpy(), height=0.38, color="#27ae60", label="修正后")
    ax2.set_yticks(yy, list(b.index), fontsize=7.4)
    ax2.invert_yaxis()
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=6.8, loc="lower right")
    ax2.set_xlabel("2023 年对趋势腿的贡献（pp）", fontsize=7.6)
    ax2.set_title("2023：碳酸锂 LC 从 +20.8pp 掉到 +1pp", fontsize=9.2)

    rows = [["项目", "旧口径", "修正后", "说明"]]
    lc_b = float(FIXB.loc["LC", "2023"]) if "LC" in FIXB.index else np.nan
    lc_f = float(FIXF.loc["LC", "2023"]) if "LC" in FIXF.index else np.nan
    rows += [
        ["2023 趋势腿", f"{FIXY.loc[2023,'旧口径_有bug']:+.1f}%", f"{FIXY.loc[2023,'修正后']:+.1f}%",
         "虚增 35pp，主要来自 2023 下半年新上市的 4 个品种"],
        ["其中碳酸锂 LC", f"{lc_b:+.1f}pp", f"{lc_f:+.1f}pp",
         "LC 2023-07-21 上市，126 日窗口里 87 天是 0 → 波动被低估 1.8 倍 → 权重虚高"],
        ["2024 趋势腿", f"{FIXY.loc[2024,'旧口径_有bug']:+.1f}%", f"{FIXY.loc[2024,'修正后']:+.1f}%",
         "2024 影响小（EC 满一年后归位）"],
        ["2022-2026 年化", "15.4%", f"{f2(TRW4['cagr'])}%", f"4 年 Calmar 从 1.68 掉到 {f2(TRW4['calmar'])}"],
        ["推荐组合（资金口径）", "8.73% / 4.31", f"{f2(EV['推荐 60/15/10/15']['cap_cagr'])}% / "
         f"{f2(EV['推荐 60/15/10/15']['cap_calmar'])}", "本报告其余数字都已按修正口径重算（年化 / Calmar）"],
    ]
    y = table_wrap(fig, 0.06, 0.560, rows, [0.145, 0.095, 0.105, 0.535],
                   ["l", "r", "r", "l"], size=7.2)

    blocks = [
        ("h", "bug 是什么"),
        ("p", "`turtle_products_pnl.parquet` 给每个品种的日损益在上市前填 0（`fillna(0)`）；建腿时用 `pnl.tail(126).std()` 估波动当风险单位，"
              "新品种上市头几个月窗口里绝大部分是 0，算出来的波动只有真值的 40%~60%，于是 `pnl/波动` 被放大 2~3 倍、仓位跟着虚高。"),
        ("p", "2023 正好是商品期货的「新品种大年」：氧化铝 AO（06）、碳酸锂 LC（07）、丁二烯橡胶 BR（07）、集运指数 EC（08）"
              "四个月连上 4 个，又都赶上单边行情 —— 虚高的权重吃到了虚高的收益。"),
        ("h", "修正后，2023-2024 到底是谁赚的"),
        ("p", f"2023（{FIXY.loc[2023,'修正后']:+.1f}%）：集运指数 EC {FIXF.loc['EC','2023']:+.1f}pp（红海绕行→运价单边，12 月单月 +4.8pp）、"
              f"纯碱 SA {FIXF.loc['SA','2023']:+.1f}pp（867→2208，区间 +155%）、白糖 SR {FIXF.loc['SR','2023']:+.1f}pp、"
              f"甲醇 MA {FIXF.loc['MA','2023']:+.1f}pp。"),
        ("p", f"2024（{FIXY.loc[2024,'修正后']:+.1f}%）：白银 AG {FIXF.loc['AG','2024']:+.1f}pp、生猪 LH {FIXF.loc['LH','2024']:+.1f}pp、"
              f"棉花 CF {FIXF.loc['CF','2024']:+.1f}pp、黄金 AU {FIXF.loc['AU','2024']:+.1f}pp、菜粕 RM {FIXF.loc['RM','2024']:+.1f}pp，"
              "没有单一品种超过 1.6pp —— 这是「正常年份」的样子。"),
        ("h", "影响面"),
        ("q", "① 本报告其余所有数字（腿、组合、网格、前推、窗口替换）都已按修正口径重算；② `portfolio/out/legs5_all.parquet`"
              "（影子账本用的腿表）trend 列仍是旧口径，需用 `portfolio.build_trend_leg` 重跑；③ 11-29「趋势Top10」、"
              "12-02「海龟CTA×微调」两张报告的 2023 收益含同样偏差，需按本条复核。"),
    ]
    para(fig, 0.06, y - 0.022, blocks, size=8.4, width=104, lh=1.5)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 3 数据可得性
def p3(pdf):
    fig = page(pdf, "数据到底能回测到多早",
               "这张图决定后面所有结论的边界：期权腿要等到 2019 年底以后才有足够多的品种")
    ax = fig.add_axes([0.185, 0.625, 0.745, 0.205])
    rows0 = [("期权卖方（商品期权）", "2017-04", 2017.3, 2026.9, "#c0392b"),
             ("期权套利（指数期权）", "2022-01", 2022.0, 2026.9, "#2c7fb8"),
             ("股指对冲 cs", "2022-08", 2022.6, 2026.9, "#e67e22"),
             ("商品海龟 CTA", "2005-07", 2005.5, 2026.9, "#27ae60")]
    for i, (nm, st, a, b, col) in enumerate(rows0):
        ax.barh(len(rows0) - 1 - i, b - a, left=a, height=0.5, color=col, alpha=0.55)
        ax.text(a + 0.15, len(rows0) - 1 - i, f"{st} 起", va="center", fontsize=7.6, color="#222")
    ax.set_yticks(range(len(rows0)))
    ax.set_yticklabels([r[0] for r in rows0][::-1], fontsize=8.2)
    ax.set_xlim(2004.5, 2027.2)
    ax.set_ylim(-0.6, 3.55)
    ax.grid(axis="x", alpha=0.25)
    ax.axvspan(2022.8, 2026.9, color="#c0392b", alpha=0.08)
    ax.text(2024.55, 3.22, "W4 四腿共同窗口（4.05 年）", fontsize=7.8, color="#c0392b", ha="center")
    ax.set_title("四条腿的可用区间：能四腿同时跑的只有 2022-08 之后", fontsize=9.6)

    rows = [["窗口", "区间", "天数", "年数", "包含的腿", "这段里发生了什么"],
            ["W4", "2022-08-31 ~ 2026-11-18", "1020", "4.05", "sv/arb/cs/trend",
             "IM 贴水收敛、2023 商品大趋势、2024 波动率压缩、2026 关税冲击"],
            ["W3", "2022-01-04 ~ 2026-11-18", "1171", "4.71", "sv/arb/trend",
             "多一个 2022 上半年（商品挤压最猛的一段）"],
            ["W2", "2020-01-02 ~ 2026-11-18", "1649", "6.57", "sv/trend",
             "含 2020 疫情、2021 牛市、2022 挤压"],
            ["W0", "2006-01-02 ~ 2026-11-18", "5093", "20.2", "trend",
             "含 2008、2011-15 商品熊市、2016-19 震荡"]]
    y = table_wrap(fig, 0.06, 0.560, rows, [0.048, 0.235, 0.052, 0.042, 0.125, 0.392],
                   ["l", "l", "r", "r", "l", "l"], size=7.2)

    blocks = [
        ("h", "为什么不能更早：期权池的品种数是硬约束"),
        ("p", "2017-04 只有 SR 一个品种、2018-09 两个、2019-12 七个（+MA/TA/AU/IO），2020-01 十二个，2022-08 十八个。"
              "卖方腿靠「多品种、多到期日」把单笔尾部摊薄，品种数少于 10 个时，「卖方腿」这条曲线的含义就变了"
              "（2020 之前的 4 品种版本虽然能跑，但风险预算只有 4×0.5%，和现在的 18 品种不可比）。"),
        ("p", "股指对冲只能到 2022-08：这条腿的收益来自「中证1000 选股 alpha − IM 对冲成本」，选股信号要 AI 模型打分，"
              "而模型和打分面板都是 2022 年才建起来的。没有模型就没有 cs 腿，没有 cs 就没有四腿共同窗口。"),
        ("p", "趋势腿能到 2005 年（20 年），所以它被单独拿出来当「长期锚」：所有关于「这套组合长期靠不靠得住」的判断，"
              "都要用它的 20 年分布去校准，而不是用 2022-2026 这 4 年。"),
    ]
    para(fig, 0.06, y - 0.025, blocks, size=8.7, width=104)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 4 单腿
def p4(pdf):
    fig = page(pdf, "四条腿的净值（W4：2022-08 ~ 2026-11）",
               "同一起点 1000；上=四条腿 4 年（W4 2022-08~2026-11），下=趋势腿 20 年锚（W0 2006-2026），右下=各窗口单腿绩效")
    ax = fig.add_axes([0.10, 0.625, 0.80, 0.235])
    for c in LEGS["W4"].columns:
        n = (1 + LEGS["W4"][c]).cumprod() * 1000
        ax.plot(n.index, n, color=LEGCOL[c], lw=1.5, label=f"{LEGCN[c]}（{n.iloc[-1]/10-100:+.0f}%）")
    ax.set_yscale("log")
    ax.set_ylim(880, 1900)
    ax.set_yticks([900, 1000, 1200, 1500, 1800])
    ax.set_yticklabels(["900", "1000", "1200", "1500", "1800"])
    ax.legend(fontsize=7.4, loc="upper left", ncol=2)
    ax.grid(alpha=0.25)
    ax.set_title(f"四条腿 4 年净值（对数轴）：趋势腿 {1+LEGS['W4']['trend'].sum():.2f} 倍（累计），套利腿几乎原地不动", fontsize=9.4)
    ticks(ax, 1)

    ax2 = fig.add_axes([0.10, 0.375, 0.80, 0.175])
    n0 = (1 + LEGS["W0"]["trend"]).cumprod() * 1000
    ax2.plot(n0.index, n0, color="#27ae60", lw=1.3, label="turtle27 趋势腿（10% 波动目标，2006-2026）")
    ax2.set_yscale("log")
    ax2.set_yticks([1000, 2000, 4000, 8000, 12000])
    ax2.set_yticklabels(["1000", "2000", "4000", "8000", "12000"])
    ax2.legend(fontsize=7.2, loc="upper left")
    ax2.grid(alpha=0.25)
    ax2.set_title(f"趋势腿 20 年：净值 {(1+LEGS['W0']['trend']).prod():.1f} 倍（年化 {f2(TRW0['cagr'])}%），但 2011-15 有过 4 年不赚钱的横盘", fontsize=9.4)
    ticks(ax2, 2)

    rows = [["腿", "窗口", "年化", "波动", "回撤", "Calmar", "Sharpe", "最差月", "读数"]]
    lbl = {"W4": "W4", "W2": "W2", "W0": "W0"}
    note = {"W4sv": "低波、稳；几乎不亏", "W4arb": "最弱：4 年只赚 3%",
            "W4cs": "波动最大、占用最贵", "W4trend": "唯一收益引擎，能亏 9%",
            "W2sv": "6.6 年口径下仍只 1.9%", "W2trend": "拉长两年，回撤变 16.3%",
            "W0trend": f"20 年 Calmar {f2(TRW0['calmar'])}", "W3sv": "含 2022 上半年挤压"}
    for tag in ("W4", "W2", "W0"):
        for leg in LEGS[tag].columns:
            r = stat_line(tag, leg)
            rows.append([LEGSHORT[leg], lbl[tag], f2(r["cagr"]) + "%", f2(r["vol"]) + "%",
                         f2(r["mdd"]) + "%", f2(r["calmar"]), f2(r["sharpe"]),
                         f2(r["worst_mo"]) + "%", note.get(f"{tag}{leg}", "")])
    table_wrap(fig, 0.06, 0.335, rows,
               [0.10, 0.05, 0.058, 0.058, 0.06, 0.055, 0.06, 0.06, 0.275],
               ["l", "l", "r", "r", "r", "r", "r", "r", "l"], size=7.0)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 5 相关 & 逐年
def p5(pdf):
    fig = page(pdf, "相关性 & 逐年：谁在真正分散风险", "上：腿间相关（W4）与逐年收益。下：逐年数值表")
    c = pd.DataFrame(S["corr"]["W4"]).loc[list(LEGS["W4"].columns), list(LEGS["W4"].columns)]
    ax = fig.add_axes([0.115, 0.635, 0.315, 0.215])
    im = ax.imshow(c.to_numpy(), cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    ax.set_xticks(range(len(c)), [LEGCN[x] for x in c.columns], fontsize=7.4, rotation=22)
    ax.set_yticks(range(len(c)), [LEGCN[x] for x in c.index], fontsize=7.4)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(c.iloc[i, j]) > 0.15 else "#222")
    ax.set_title("腿间相关系数（4 年）", fontsize=9.2)
    fig.colorbar(im, ax=ax, fraction=0.045)

    ax2 = fig.add_axes([0.605, 0.635, 0.325, 0.215])
    cols = [f"W4|{x}" for x in LEGS["W4"].columns]
    Y = YEARLY[cols].copy()
    Y = Y.loc[Y.index >= "2022-01-01"]
    Y.columns = [LEGCN[x] for x in LEGS["W4"].columns]
    x = np.arange(len(Y))
    for i, col in enumerate(Y.columns):
        ax2.bar(x + (i - 1.5) * 0.2, Y[col], width=0.2, color=list(LEGCOL.values())[i], label=col)
    ax2.axhline(0, color="#333", lw=0.6)
    ax2.set_xticks(x, [str(t.year) for t in Y.index], fontsize=8)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=6.4, ncol=2, loc="upper right")
    ax2.set_title("逐年收益（腿口径，%）", fontsize=9.2)

    rows = [["腿", "2022（8-12月）", "2023", "2024", "2025", "2026（至11-18）", "4 年累计"]]
    for c2 in Y.columns:
        v = Y[c2]
        cum = (1 + v / 100).prod() - 1
        rows.append([c2] + [f2(v.iloc[i]) for i in range(len(v))] + [f2(cum * 100)])
    y = table_wrap(fig, 0.10, 0.575, rows, [0.155, 0.115, 0.085, 0.085, 0.085, 0.125, 0.085],
                   ["l", "r", "r", "r", "r", "r", "r"], size=7.6)

    blocks = [
        ("h", "怎么读"),
        ("p", "① 绝对值最大的相关性是「套利 vs 股指」的 +0.16：两条腿都在赚「波动率/基差」的钱，同涨同跌，"
              "所以加起来不会降低回撤，只是把同一笔风险做大。"),
        ("p", "② 唯一为负的是「卖方 vs 趋势」−0.13：卖方怕大波动、趋势爱大波动，这是四腿里唯一真正对冲的一对。"),
        ("p", f"③ 逐年看，四条腿没有「同一年都赚钱」的年份：2023 趋势 {f2(YEARLY['W4|trend'].loc['2023-12-31'])}%、"
              f"2024 趋势只 {f2(YEARLY['W4|trend'].loc['2024-12-31'])}%（靠套利和卖方撑住）、"
              f"2026 卖方 {f2(YEARLY['W4|sv'].loc['2026-12-31'])}%。这正是组合要的东西。"),
        ("p", "④ 注意 2022 只统计 8-12 月：这段里趋势腿 −3.7%、股指对冲 +4.1%，是个「开局就不同步」的样本，"
              "也是四腿相对三腿优势最明显的一段。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.7, width=104)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 6 资金使用率机制
def p6(pdf):
    fig = page(pdf, "资金使用率：真正的约束不是保证金，是 6% 的波动红线",
               "左：单腿跑到 6% 波动需要多少保证金占用（虚线 70% 目标 / 点线 100% 满仓）。右：1,771 组权重的占用与波动（颜色=Calmar）")
    ax = fig.add_axes([0.185, 0.615, 0.30, 0.225])
    need = {}
    for leg, m in MARGIN.items():
        v = float(stat_line("W4", leg)["vol"]) / 100
        need[leg] = 0.06 / v * m
    names = [LEGCN[k] for k in need]
    vals = [need[k] * 100 for k in need]
    bars = ax.barh(names, vals, color=[LEGCOL[k] for k in need])
    for b, v in zip(bars, vals):
        ax.text(v + 2.5, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=8)
    ax.axvline(70, color="#c0392b", ls="--", lw=1)
    ax.axvline(100, color="#333", ls=":", lw=1)
    ax.set_xlim(0, 138)

    ax.grid(axis="x", alpha=0.25)
    ax.set_title("单腿跑到 6% 波动需要的占用", fontsize=9.0)

    ax2 = fig.add_axes([0.60, 0.615, 0.315, 0.225])
    g = GRID["timed"]
    sc = ax2.scatter(g["i_use"], g["cap_vol"], c=g["cap_calmar"], cmap="viridis", s=5, alpha=0.55)
    for nm, mk in (("推荐 60/15/10/15", "*"), ("进攻 55/0/15/30", "P"), ("现行四腿 45/20/10/25", "s")):
        d = EV[nm]
        ax2.scatter([d["i_use"]], [d["cap_vol"]], marker=mk, s=110, facecolor="none",
                    edgecolor="#c0392b", lw=1.5, label=SHORT[nm])
    ax2.axhline(6, color="#c0392b", ls="--", lw=1)
    ax2.axvline(70, color="#555", ls="--", lw=0.8)

    ax2.text(20, 6.15, "6% 波动上限", fontsize=6.4, color="#c0392b")
    ax2.set_xlabel("保证金占用 %", fontsize=7.6)
    ax2.set_ylabel("资金口径年化波动 %", fontsize=7.6)
    ax2.legend(fontsize=6.6, loc="lower left")
    ax2.grid(alpha=0.25)
    ax2.set_title("占用 vs 波动：点全部贴在 6% 线上", fontsize=9.0)
    fig.colorbar(sc, ax=ax2, fraction=0.045, label="Calmar")

    rows = [["腿", "名义 1 单位的波动", "保证金系数", "跑到 6% 波动要的占用", "结论"]]
    verdict = {"trend": "资金效率之王：占用便宜、波动够大",
               "arb": "占用不算贵，但收益太薄",
               "cs": "占用最贵（1.14），要它就得牺牲别的腿",
               "sv": "物理上不可能 —— 卖方永远用不满资金"}
    for leg in ("trend", "arb", "cs", "sv"):
        rows.append([LEGSHORT[leg], f2(stat_line("W4", leg)["vol"]) + "%", f2(MARGIN[leg]),
                     f"{need[leg]*100:.0f}%", verdict[leg]])
    y = table_wrap(fig, 0.06, 0.545, rows, [0.105, 0.125, 0.09, 0.15, 0.415],
                   ["l", "r", "r", "r", "l"], size=7.6)

    blocks = [
        ("h", "为什么这条结论很重要"),
        ("p", "过去所有报告都在问「使用率能不能到 70%」。这一版把 1,771 组权重全算了一遍，答案是：最优的那批组合全部卡在"
              "「6% 波动上限」，没有一组是卡在「70% 占用」上的（唯一能顶到 69% 的是 cs 或套利重的组合，而它们的 Calmar 明显更低）。"),
        ("p", "原因就在左图：只有海龟腿是「占用便宜 + 波动够大」，卖方和套利都是「占用不便宜 + 波动太小」。"
              "想让卖方的 1.3% 波动变成 6%，需要 4.6 倍杠杆、122% 的保证金 —— 不存在的。"),
        ("p", "所以「好的资金使用率」在这套架构里的真实含义是：用趋势腿交付风险、用卖方和套利交付稳定性、把剩下的现金躺着吃 1.5%。"
              "这恰好也是 12-04 报告里「加杠杆 Calmar 单调降」的原因。"),
        ("p", "压测补充：占用 60%~65% 是这套组合的自然位置（对应 6% 波动），离 75% 自查线还有 10pp 空间，"
              "足够吸收「交易所提保 +20%」；只有 cs 或套利压得很重的组合才会顶到 69%（第 14 页）。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.6, width=104)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 7 前沿
def p7(pdf):
    fig = page(pdf, "1,771 组权重的前沿：收益 vs 回撤",
               "每个点是一组配比（5% 步长、允许某条腿为 0），颜色=资金 Calmar。推荐 = 「Calmar ≥3.1 里年化最高」的那组")
    ax = fig.add_axes([0.09, 0.565, 0.72, 0.300])
    g = GRID["timed"]
    sc = ax.scatter(g["cap_mdd"], g["cap_cagr"], c=g["cap_calmar"], cmap="viridis", s=12, alpha=0.65)
    ax.axvline(-4, color="#999", ls=":", lw=0.9)
    ax.axhline(10, color="#999", ls=":", lw=0.9)
    marks = (("推荐 60/15/10/15", "*", (12, 4)), ("进攻 55/0/15/30", "P", (-34, -14)),
             ("现行四腿 45/20/10/25", "s", (12, -14)), ("只趋势", "o", (10, 2)),
             ("不要 cs 55/15/0/30", "^", (10, -12)), ("只卖方", "v", (10, -12)))
    for nm, mk, off in marks:
        d = EV[nm]
        ax.scatter([d["cap_mdd"]], [d["cap_cagr"]], marker=mk, s=130, facecolor="none",
                   edgecolor="#c0392b", lw=1.5)
        ax.annotate(SHORT[nm], (d["cap_mdd"], d["cap_cagr"]), textcoords="offset points",
                    xytext=off, fontsize=7.2, color="#7b241c")
    ax.set_xlabel("资金口径最大回撤 %", fontsize=8)
    ax.set_ylabel("资金口径年化 %", fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_title("前沿：能同时做到「年化 12% + 回撤 3.7%」的只有少数几组；再往上加收益，回撤会跳一个台阶", fontsize=9.2)
    fig.colorbar(sc, ax=ax, fraction=0.03, label="Calmar")

    rows = [["候选", "sv/arb/cs/trend", "名义年化", "资金年化", "波动", "回撤", "Calmar", "Sharpe", "k", "占用"]]
    order = ["推荐 60/15/10/15", "最稳 70/5/10/15", "进攻 55/0/15/30", "现行四腿 45/20/10/25",
             "不要 cs 55/15/0/30", "只趋势", "只卖方"]
    for nm in order:
        d = EV[nm]
        w = CAND[nm]
        ws = "/".join(f"{int(round(w.get(k, 0)*100))}" for k in ("sv", "arb", "cs", "trend"))
        rows.append([SHORT[nm], ws, f2(d["nom_cagr"]) + "%", f2(d["cap_cagr"]) + "%", f2(d["cap_vol"]) + "%",
                     f2(d["cap_mdd"]) + "%", f2(d["cap_calmar"]), f2(d["cap_sharpe"]),
                     f2(d["i_k_mean"]) + "×", f2(d["i_use"], 1) + "%"])
    y = table_wrap(fig, 0.06, 0.500, rows,
                   [0.115, 0.105, 0.07, 0.07, 0.062, 0.062, 0.058, 0.06, 0.05, 0.062],
                   ["l", "l", "r", "r", "r", "r", "r", "r", "r", "r"], size=7.4)

    blocks = [
        ("h", "五句话"),
        ("p", f"① 前沿的「拐点」在年化 12% 附近：从推荐（{f2(EV['推荐 60/15/10/15']['cap_cagr'])}%/"
              f"{f2(EV['推荐 60/15/10/15']['cap_mdd'])}%）挪到进攻（{f2(EV['进攻 55/0/15/30']['cap_cagr'])}%/"
              f"{f2(EV['进攻 55/0/15/30']['cap_mdd'])}%），多赚 "
              f"{EV['进攻 55/0/15/30']['cap_cagr']-EV['推荐 60/15/10/15']['cap_cagr']:.1f}pp 年化、回撤多 "
              f"{abs(EV['进攻 55/0/15/30']['cap_mdd'])-abs(EV['推荐 60/15/10/15']['cap_mdd']):.1f}pp、Calmar 从 "
              f"{f2(EV['推荐 60/15/10/15']['cap_calmar'])} 掉到 {f2(EV['进攻 55/0/15/30']['cap_calmar'])} —— "
              "这是一次「值得但不免费」的交换。"),
        ("p", f"② 现行四腿的年化（{f2(EV['现行四腿 45/20/10/25']['cap_cagr'])}%）几乎等于最优收益组合"
              f"（{f2(EV['进攻 55/0/15/30']['cap_cagr'])}%），差别只在配比：现行配置不需要为了「赚更多」去改。"),
        ("p", f"③ 真正能改进的是回撤：趋势腿 25%→15%、卖方 45%→60%，回撤从 {f2(EV['现行四腿 45/20/10/25']['cap_mdd'])}% "
              f"变 {f2(EV['推荐 60/15/10/15']['cap_mdd'])}%，代价是年化 "
              f"−{EV['现行四腿 45/20/10/25']['cap_cagr']-EV['推荐 60/15/10/15']['cap_cagr']:.1f}pp。"
              "这是同一架构、同一资金口径下最干净的改进。"),
        ("p", "④ 只趋势（Calmar 0.90）和只卖方（1.58）都被组合干掉：单腿再好也打不过配比，这就是多腿的价值。"),
        ("p", f"⑤「不要 cs」是这次最重要的反例：去掉 cs 后年化只降 "
              f"{f2(EV['进攻 55/0/15/30']['cap_cagr']-EV['不要 cs 55/15/0/30']['cap_cagr'])}pp，"
              f"回撤从 {f2(EV['进攻 55/0/15/30']['cap_mdd'])}% 跳到 {f2(EV['不要 cs 55/15/0/30']['cap_mdd'])}%、"
              f"Calmar 从 {f2(EV['进攻 55/0/15/30']['cap_calmar'])} 掉到 {f2(EV['不要 cs 55/15/0/30']['cap_calmar'])} —— "
              "cs 的问题是「占用贵」，不是「没用」。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5, width=104)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 8 最佳净值
def p8(pdf):
    fig = page(pdf, "最佳净值曲线：4 年、1000 万本金、同一条杠杆规则",
               "上：六条净值曲线（含现行配置对照）。下：回撤")
    ax = fig.add_axes([0.09, 0.610, 0.82, 0.265])
    pick = [("推荐 60/15/10/15", "#c0392b", 2.2), ("进攻 55/0/15/30", "#e67e22", 2.0),
            ("现行四腿 45/20/10/25", "#2c7fb8", 1.6), ("旧四腿 50/30/10/10", "#8e44ad", 1.2),
            ("等风险 25×4", "#7f8c8d", 1.1), ("只趋势", "#27ae60", 1.2)]
    for nm, col, lw in pick:
        n, _ = navs(nm)
        ax.plot(n.index, n, color=col, lw=lw,
                label=f"{SHORT[nm]}（{f2(EV[nm]['cap_cagr'])}% / Calmar {f2(EV[nm]['cap_calmar'])}）")
    ax.set_ylabel("净值（起点 1000）", fontsize=8)
    ax.legend(fontsize=7.2, loc="upper left")
    ax.grid(alpha=0.25)
    ax.set_title(f"4.05 年净值：推荐 {navx('推荐 60/15/10/15'):.2f} 倍 / 进攻 {navx('进攻 55/0/15/30'):.2f} 倍 / "
                 f"现行 {navx('现行四腿 45/20/10/25'):.2f} 倍 / 只趋势 {navx('只趋势'):.2f} 倍", fontsize=9.4)
    ticks(ax, 1)

    ax2 = fig.add_axes([0.09, 0.415, 0.82, 0.125])
    for nm, col, lw in pick[:4]:
        n, _ = navs(nm)
        dd = (n / n.cummax() - 1) * 100
        ax2.plot(dd.index, dd, color=col, lw=lw, label=SHORT[nm])
    ax2.set_ylabel("回撤 %", fontsize=8)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=6.6, loc="lower left", ncol=4)
    ax2.set_title(f"回撤：推荐最深 {f2(EV['推荐 60/15/10/15']['cap_mdd'])}%，只趋势 {f2(EV['只趋势']['cap_mdd'])}%", fontsize=9.0)
    ax2.set_xticklabels([])

    rows = [["组合", "净值终点", "年化", "波动", "回撤", "Calmar", "Sharpe", "最差月", "最差年", "月胜率"]]
    for nm in ["推荐 60/15/10/15", "最稳 70/5/10/15", "进攻 55/0/15/30", "现行四腿 45/20/10/25",
               "不要 cs 55/15/0/30", "只趋势"]:
        d = EV[nm]
        n, _ = navs(nm)
        rows.append([SHORT[nm], f"{n.iloc[-1]:.0f}", f2(d["cap_cagr"]) + "%", f2(d["cap_vol"]) + "%",
                     f2(d["cap_mdd"]) + "%", f2(d["cap_calmar"]), f2(d["cap_sharpe"]),
                     f2(d["cap_worst_mo"]) + "%", f2(d["cap_worst_yr"]) + "%", f2(d["cap_pos_months"], 0) + "%"])
    y = table_wrap(fig, 0.06, 0.395, rows,
                   [0.115, 0.075, 0.062, 0.062, 0.065, 0.06, 0.062, 0.068, 0.068, 0.07],
                   ["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=7.4)

    r = EV["推荐 60/15/10/15"]
    blocks = [
        ("h", "最佳净值曲线的三个特征"),
        ("p", f"① 直线感：4 年最大回撤 {f2(r['cap_mdd'])}%、月胜率 {f2(r['cap_pos_months'],0)}%、最差月 {f2(r['cap_worst_mo'])}% —— "
              "这不是「赚得多」，是「几乎不难受」。Calmar 最高的其实是 60/20/10/10（5.64% / "
              f"{f2(GRID['timed'].cap_calmar.max())}），与推荐只差「趋势腿多 5pp」这一点。"),
        ("p", f"② 但风险贡献很不平：推荐权重下趋势腿贡献 {risk_contrib('推荐 60/15/10/15')['trend']:.0f}% 的风险、"
              f"股指 {risk_contrib('推荐 60/15/10/15')['cs']:.0f}%、卖方 {risk_contrib('推荐 60/15/10/15')['sv']:.0f}%、"
              f"套利 {risk_contrib('推荐 60/15/10/15')['arb']:.0f}% —— 它本质是「趋势腿 + 低波压舱石」。"
              "也正因为趋势腿只有 15% 权重，回撤才压得住 2%。"),
        ("p", f"③ 杠杆只有 {f2(r['i_k_mean'])}×：不是把 70% 占用用满，而是把 6% 波动用满（实际占用 {f2(r['i_use'],1)}%）。"
              "如果强行加到 70% 占用，波动会到 6.5% 以上、回撤跟着放大，Calmar 反而降。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.6, width=104)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 9 逐年 & 滚动
def p9(pdf):
    fig = page(pdf, "逐年 & 滚动：这个组合每年到底赚多少",
               "左：推荐 vs 现行的逐年收益（资金口径）。右：滚动 12 个月收益。下：逐年数值表")
    YR = {nm: yearly_of(nm) for nm in ("推荐 60/15/10/15", "进攻 55/0/15/30",
                                       "现行四腿 45/20/10/25", "只趋势")}
    ax = fig.add_axes([0.09, 0.615, 0.36, 0.235])
    yrs = list(YR["推荐 60/15/10/15"].index)
    x = np.arange(len(yrs))
    for i, (nm, col) in enumerate((("推荐 60/15/10/15", "#c0392b"), ("现行四腿 45/20/10/25", "#2c7fb8"))):
        v = YR[nm].reindex(yrs).to_numpy()
        ax.bar(x + (i - 0.5) * 0.36, v, width=0.36, color=col, label=SHORT[nm])
        for xx, vv in zip(x + (i - 0.5) * 0.36, v):
            ax.text(xx, vv + (0.25 if vv >= 0 else -0.9), f"{vv:.1f}", ha="center", fontsize=6.8)
    ax.set_xticks(x, [str(t.year) for t in yrs], fontsize=8)
    ax.axhline(0, color="#333", lw=0.6)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.2)
    ax.set_title("逐年收益（资金口径，%）", fontsize=9.2)

    ax2 = fig.add_axes([0.58, 0.615, 0.35, 0.235])
    for nm, col in (("推荐 60/15/10/15", "#c0392b"), ("进攻 55/0/15/30", "#e67e22"),
                    ("现行四腿 45/20/10/25", "#2c7fb8")):
        n, _ = navs(nm)
        r1y = (n / n.shift(252) - 1) * 100
        ax2.plot(r1y.index, r1y, color=col, lw=1.3, label=SHORT[nm])
    ax2.axhline(0, color="#333", lw=0.6)
    ax2.set_ylabel("滚动 12 个月收益 %", fontsize=7.8)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=6.8, loc="upper left")
    _r = {}
    for nm in ("推荐 60/15/10/15", "进攻 55/0/15/30"):
        n_, _o = navs(nm)
        _rr = (n_ / n_.shift(252) - 1).dropna() * 100
        _r[nm] = (_rr.min(), _rr.max())
    ax2.set_title(f"滚动 12 个月收益：推荐 {_r['推荐 60/15/10/15'][0]:.0f}%~{_r['推荐 60/15/10/15'][1]:.0f}%、"
                  f"进攻 {_r['进攻 55/0/15/30'][0]:.0f}%~{_r['进攻 55/0/15/30'][1]:.0f}%", fontsize=9.2)
    ticks(ax2, 1)

    rows = [["年份", "推荐", "进攻", "现行", "只趋势", "卖方", "套利", "股指", "最差月"]]
    n_r, _ = navs("推荐 60/15/10/15")
    mo = n_r.resample("ME").last().pct_change() * 100
    for t in yrs:
        ry = {nm: YR[nm].get(t, np.nan) for nm in YR}
        mo_y = mo.loc[str(t.year)] if str(t.year) in mo.index.astype(str).str[:4].tolist() else pd.Series([np.nan])
        rows.append([str(t.year), f2(ry["推荐 60/15/10/15"]), f2(ry["进攻 55/0/15/30"]),
                     f2(ry["现行四腿 45/20/10/25"]), f2(ry["只趋势"]),
                     f2(YEARLY[f"W4|sv"].get(t, np.nan)), f2(YEARLY[f"W4|arb"].get(t, np.nan)),
                     f2(YEARLY[f"W4|cs"].get(t, np.nan)), f2(mo_y.min())])
    y = table_wrap(fig, 0.06, 0.560, rows,
                   [0.07, 0.078, 0.078, 0.07, 0.082, 0.078, 0.078, 0.078, 0.085],
                   ["l", "r", "r", "r", "r", "r", "r", "r", "r"], size=7.5)

    rr = YR["推荐 60/15/10/15"]
    ra = YR["进攻 55/0/15/30"]
    full = rr.iloc[1:]
    blocks = [
        ("h", "逐年读数"),
        ("p", "① 推荐组合 2023-2026 四个完整年度：" + "、".join(f"{t.year} {v:+.1f}%" for t, v in full.items())
              + f"，全部为正；进攻组合同期 " + "、".join(f"{v:+.1f}%" for v in ra.iloc[1:]) + "。"),
        ("p", f"② 但年份之间很不平：2023 趋势腿 {f2(YEARLY['W4|trend'].loc['2023-12-31'])}%，推荐组合 +{rr.iloc[1]:.1f}%；"
              f"2025 趋势腿 {f2(YEARLY['W4|trend'].loc['2025-12-31'])}%，推荐 +{rr.iloc[3]:.1f}%。"
              "收益依赖趋势腿有没有行情 —— 回撤可控，但收益不平滑。"),
        ("p", f"③ 2022 年只是 8-12 月：推荐 {rr.iloc[0]:+.2f}%、进攻 {ra.iloc[0]:+.2f}%。这段 IM 贴水还在高位、趋势腿在震荡，"
              "四条腿都没赚钱 —— 这套组合不是没有坏年份，只是坏年份的亏损控制在 −1% 量级。"),
        ("p", "④ 2026 只到 11-18，且四条腿全正：这是 4 年里最顺的一年，样本尾部偏乐观（第 13 页会把这个乐观折算掉）。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.6, width=104)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 10 前推 & 稳健
def p10(pdf):
    fig = page(pdf, "前推检验 & 参数稳健性：把「挑权重」本身当成风险",
               "上：前 60% 寻优 → 后 40% 验证，对照同窗口等权。下：卖方权重上下扫一遍")
    wf = S["wf"]
    rows = [["窗口", "训练期权重", "训练 年化/Calmar", "验证 年化", "验证 回撤", "验证 Calmar", "等权验证", "结论"]]
    verdict = {k: (f"择优 {wf[k]['test']['cagr']:.1f}% vs 等权 {wf[k]['test_eq']['cagr']:.1f}%"
                   + ("，配比不敏感" if abs(wf[k]['test']['cagr'] - wf[k]['test_eq']['cagr']) < 1.2
                      else "，等权反而更好 → 择优没有 alpha"))
               for k in ("W4", "W3", "W2")}
    for k in ("W4", "W3", "W2"):
        v = wf[k]
        ws = "/".join(f"{int(round(v['w'][x]*100))}" for x in ("sv", "arb", "cs", "trend") if v["w"].get(x, 0) > 0)
        rows.append([k, ws, f"{f2(v['train']['cagr'])}% / {f2(v['train']['calmar'])}",
                     f2(v["test"]["cagr"]) + "%", f2(v["test"]["mdd"]) + "%", f2(v["test"]["calmar"]),
                     f"{f2(v['test_eq']['cagr'])}% / {f2(v['test_eq']['calmar'])}", verdict[k]])
    y = table_wrap(fig, 0.06, 0.855, rows, [0.05, 0.105, 0.10, 0.068, 0.068, 0.075, 0.115, 0.315],
                   ["l", "l", "l", "r", "r", "r", "l", "l"], size=7.3)

    blocks = [
        ("h", "这一页想说的：配比优化带来的收益很薄，别把它当 alpha"),
        ("p", f"在 4 年样本上，最优配比（Calmar {f2(GRID['timed'].cap_calmar.max())}）比等权（Calmar "
              f"{f2(EV['等风险 25×4']['cap_calmar'])}）好一大截，但这个「好」几乎全部来自「事后知道该选哪组权重」——"
              f"而选权重用的是同一段历史。前推检验把它打回原形：训练期 {f2(wf['W4']['train']['cagr'])}%、"
              f"验证期 {f2(wf['W4']['test']['cagr'])}%，与等权验证期的 {f2(wf['W4']['test_eq']['cagr'])}% 相比还略低。"),
        ("p", f"W2（卖方+趋势 6.6 年）更明显：训练期选出 sv95/trend5，验证期只赚 {f2(wf['W2']['test']['cagr'])}%，"
              f"而等权 50/50 赚 {f2(wf['W2']['test_eq']['cagr'])}%。原因是 2024-2026 恰好是趋势腿的强段，训练期看不到。"),
        ("p", "结论：配比的作用是「决定这个组合的性格」（回撤/收益的量级），不是「创造超额收益」。所以推荐的权重，"
              "标准是「在很宽的邻域里都成立」，不是「历史上最优的那一个点」。"),
    ]
    yy = para(fig, 0.06, y - 0.022, blocks, size=8.6, width=104)

    ax = fig.add_axes([0.09, 0.235, 0.82, 0.245])
    w0 = CAND["推荐 60/15/10/15"]
    rest = {k: v for k, v in w0.items() if k != "sv"}
    rs = sum(rest.values())
    xs = np.arange(25, 81, 2.5)
    ys, ys2 = [], []
    for sv in xs / 100:
        w = {k: v * (1 - sv) / rs for k, v in rest.items()}
        w["sv"] = sv
        d = FL.eval_combo(LEGS["W4"], w)
        ys.append(d["cap_cagr"])
        ys2.append(d["cap_calmar"])
    ax.plot(xs, ys, "o-", color="#c0392b", lw=1.5, ms=3.2, label="资金年化 %")
    ax.axvline(60, color="#333", ls=":", lw=0.9)
    ax.text(61, min(ys) + 0.2, "推荐：卖方 60%", fontsize=7, color="#333")
    ax.set_xlabel("卖方权重 %（其余三腿按 15:10:15 等比缩放）", fontsize=7.8)
    ax.set_ylabel("资金口径年化 %", fontsize=7.8)
    ax.grid(alpha=0.25)
    ax.set_title(f"参数稳健性：卖方权重从 25% 扫到 80%，年化在 {min(ys):.1f}%~{max(ys):.1f}% 之间连续移动，没有悬崖",
                 fontsize=9.2)
    ax2 = ax.twinx()
    ax2.plot(xs, ys2, "-", color="#2c7fb8", lw=1.2, label="Calmar")
    ax2.set_ylabel("资金 Calmar", fontsize=7.8, color="#2c7fb8")
    ax2.tick_params(axis="y", labelsize=7, colors="#2c7fb8")
    ax2.set_ylim(0, max(ys2) * 1.15)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 11 长窗口
def p11(pdf):
    fig = page(pdf, "长窗口：2020-2026 六年半，只有卖方 + 趋势",
               "这段时间装进了 2020 疫情、2022 商品挤压 —— 是这套结构唯一能拿到的「危机样本」")
    ax = fig.add_axes([0.09, 0.615, 0.82, 0.235])
    L2 = LEGS["W2"]
    for c, col in (("sv", "#c0392b"), ("trend", "#27ae60")):
        n = (1 + L2[c]).cumprod() * 1000
        ax.plot(n.index, n, color=col, lw=1.2, alpha=0.85, label=f"{LEGCN[c]} 单腿")
    best2 = S["best"]["W2|timed"]
    w2 = {k.replace("w_", ""): v for k, v in best2.items() if k.startswith("w_") and v > 0}
    d2 = FL.eval_combo(L2, w2)
    ax.plot(d2["_nav"].index, d2["_nav"] * 1000, color="#7b241c", lw=2.1,
            label=f"W2 最优 {int(w2['sv']*100)}/{int(w2['trend']*100)}（{f2(d2['cap_cagr'])}% / {f2(d2['cap_mdd'])}%）")
    w_eq = {"sv": .5, "trend": .5}
    dq = FL.eval_combo(L2, w_eq)
    ax.plot(dq["_nav"].index, dq["_nav"] * 1000, color="#2c7fb8", lw=1.6,
            label=f"W2 各 50%（{f2(dq['cap_cagr'])}% / {f2(dq['cap_mdd'])}%）")
    ax.set_ylabel("净值（起点 1000）", fontsize=8)
    ax.legend(fontsize=7.2, loc="upper left")
    ax.grid(alpha=0.25)
    ax.set_title(f"6.57 年：趋势腿单腿 {(1+L2['trend']).prod():.2f} 倍但回撤 {f2(TRW2['mdd'])}%；配比后回撤压到 −2% 量级", fontsize=9.4)
    ticks(ax, 1)

    rows = [["窗口", "可用腿", "最优配比", "资金年化", "波动", "回撤", "Calmar", "k", "占用", "备注"]]
    note2 = {"W2|timed": "卖方是稳定器，趋势腿同时给收益和回撤",
             "W2|raw": "不做波动择时反而略好",
             "W3|timed": "加套利后几乎不变 → 套利信息量低",
             "W3|raw": "同上",
             "W4|timed": "四腿齐全 = 本报告主样本"}
    for tag in ("W2|timed", "W2|raw", "W3|timed", "W3|raw", "W4|timed"):
        b = S["best"][tag]
        ws = "/".join(f"{int(round(b['w_' + k]*100))}" for k in ("sv", "arb", "cs", "trend")
                      if b.get("w_" + k, 0) > 0)
        rows.append([tag.replace("|", " "), {"W2": "sv/trend", "W3": "sv/arb/trend", "W4": "四腿"}[tag[:2]],
                     ws, f2(b["cap_cagr"]) + "%", f2(b["cap_vol"]) + "%", f2(b["cap_mdd"]) + "%",
                     f2(b["cap_calmar"]), f2(b["i_k_mean"]) + "×", f2(b["i_use"], 1) + "%", note2[tag]])
    y = table_wrap(fig, 0.06, 0.560, rows, [0.075, 0.085, 0.07, 0.062, 0.05, 0.055, 0.052, 0.04, 0.052, 0.32],
                   ["l", "l", "l", "r", "r", "r", "r", "r", "r", "l"], size=7.0)

    blocks = [
        ("h", "长窗口给出的三条修正"),
        ("p", f"① 趋势腿的回撤会突然变大：4 年样本里最深 {f2(TRW4['mdd'])}%，6.6 年样本里 {f2(TRW2['mdd'])}%"
              "（2020 年 3 月 + 2021 年震荡）。多出来的这两年，就是「四腿 Calmar "
              f"{f2(EV['推荐 60/15/10/15']['cap_calmar'])}」和「真实长期预期」之间最大的距离。"),
        ("p", f"② 卖方在长窗口里「用不出去」：最优配比被推到 sv90/trend10，但年化只有 "
              f"{f2(S['best']['W2|timed']['cap_cagr'])}%、占用只有 {f2(S['best']['W2|timed']['i_use'],1)}% —— "
              "因为卖方一过 40%，「卖方 ≤30% 资金」这条上限就把杠杆压到 1.3 倍，钱被迫趴在账上。这说明「卖方 60%」这种配比"
              "在长窗口里是靠不住的。"),
        ("p", f"③ 套利腿信息量最低：W3（加套利）与 W2（不加）的最优年化几乎一样（{f2(S['best']['W3|timed']['cap_cagr'])}% vs "
              f"{f2(S['best']['W2|timed']['cap_cagr'])}%），回撤也一样（{f2(S['best']['W3|timed']['cap_mdd'])}% vs "
              f"{f2(S['best']['W2|timed']['cap_mdd'])}%）。它的作用是「占用便宜」，不是「赚钱」。"),
    ]
    para(fig, 0.06, y - 0.028, blocks, size=8.6, width=104)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 12 窗口替换
def p12(pdf):
    fig = page(pdf, "稳健性：把趋势腿换成 20 年里的任意一个 4 年窗口",
               "相关性接近 0，所以可以把 2022-2026 的卖方/套利/股指原样叠到历史上每一个 4 年趋势段上；共 65 段")
    ax = fig.add_axes([0.09, 0.590, 0.38, 0.245])
    keys = ["推荐_4y", "最稳_4y", "进攻_4y", "现行四腿_4y"]
    names = ["推荐", "偏稳", "进攻", "现行四腿"]
    data = [SCEN[k]["cap_cagr"].to_numpy() for k in keys]
    bp = ax.boxplot(data, tick_labels=names, widths=0.55, patch_artist=True, showfliers=True)
    for patch, col in zip(bp["boxes"], ["#c0392b", "#7b241c", "#e67e22", "#2c7fb8"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.42)
    for i, k in enumerate(keys):
        med = float(SCEN[k]["cap_cagr"].median())
        ax.text(i + 1, med, f"{med:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylabel("资金年化 %（65 个历史 4 年段）", fontsize=7.8)
    ax.set_title("换一段趋势行情，年化落在哪儿", fontsize=9.2)

    ax2 = fig.add_axes([0.57, 0.590, 0.35, 0.245])
    for i, k in enumerate(keys):
        ax2.scatter(SCEN[k]["cap_mdd"], SCEN[k]["cap_cagr"], s=9, alpha=0.55,
                    color=["#c0392b", "#7b241c", "#e67e22", "#2c7fb8"][i], label=names[i])
    ax2.axvline(-4, color="#999", ls=":", lw=0.8)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=6.8, loc="lower left")
    ax2.set_xlabel("该 4 年段的回撤 %", fontsize=7.8)
    ax2.set_title("年化 vs 回撤（一个点 = 一段历史）", fontsize=9.2)

    rows = [["组合", "本样本 年化/回撤", "历史 65 段 中位年化", "P5", "P95", "中位回撤", "最差回撤", "中位 Calmar", "最差 Calmar"]]
    for k, nm in zip(keys, ["推荐 60/15/10/15", "最稳 70/5/10/15", "进攻 55/0/15/30", "现行四腿 45/20/10/25"]):
        v = SCEN[k]
        d = EV[nm]
        rows.append([SHORT[nm], f"{f2(d['cap_cagr'])}% / {f2(d['cap_mdd'])}%",
                     f"{v['cap_cagr'].median():.2f}%", f"{v['cap_cagr'].quantile(.05):.2f}%",
                     f"{v['cap_cagr'].quantile(.95):.2f}%", f"{v['cap_mdd'].median():.2f}%",
                     f"{v['cap_mdd'].min():.2f}%", f"{v['cap_calmar'].median():.2f}",
                     f"{v['cap_calmar'].min():.2f}"])
    y = table_wrap(fig, 0.06, 0.520, rows, [0.075, 0.115, 0.135, 0.06, 0.06, 0.075, 0.075, 0.085, 0.085],
                   ["l", "r", "r", "r", "r", "r", "r", "r", "r"], size=7.4)

    a, b_, c_ = SCEN["推荐_4y"], SCEN["进攻_4y"], SCEN["现行四腿_4y"]
    blocks = [
        ("h", "这张表是本报告最该看的一页"),
        ("p", f"① 推荐组合：本样本 {f2(EV['推荐 60/15/10/15']['cap_cagr'])}% / "
              f"{f2(EV['推荐 60/15/10/15']['cap_mdd'])}%、Calmar {f2(EV['推荐 60/15/10/15']['cap_calmar'])}；"
              f"换成 65 个历史 4 年段后中位数是 {a['cap_cagr'].median():.2f}% / "
              f"{a['cap_mdd'].median():.2f}%、Calmar {a['cap_calmar'].median():.2f}，最差一段 Calmar "
              f"{a['cap_calmar'].min():.2f}。这才是可以拿去跟资金方讲的数字。"),
        ("p", f"② 进攻组合：中位 {b_['cap_cagr'].median():.2f}%，但最差回撤 {b_['cap_mdd'].min():.2f}%、Calmar 中位 "
              f"{b_['cap_calmar'].median():.2f} —— 收益的「好」与「坏」都来自趋势腿的年份。"),
        ("p", f"③ 现行四腿：中位 {c_['cap_cagr'].median():.2f}% / 最差回撤 {c_['cap_mdd'].min():.2f}%、Calmar 中位 "
              f"{c_['cap_calmar'].median():.2f}；它和进攻组合的分布几乎重合，说明两者本质是同一类风险。"),
        ("p", f"④ 结论：本样本的 Calmar {f2(EV['推荐 60/15/10/15']['cap_calmar'])} 与历史中位 "
              f"{a['cap_calmar'].median():.2f} 基本同量级（修正后甚至略好于中位），说明这套结论不依赖「2022-2026 行情特别好」这个运气；"
              f"但「最差一段」的 Calmar 只有 {a['cap_calmar'].min():.2f}、回撤 {a['cap_mdd'].min():.1f}%，"
              "做预算时请按这一档准备。"),
    ]
    para(fig, 0.06, y - 0.028, blocks, size=8.6, width=104)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 13 压力测试
def p13(pdf):
    fig = page(pdf, "压力测试：占用、提保、最差 5 日", "以推荐组合为主，对照现行四腿；所有冲击都换算成「占用会不会破 75%」")
    d = EV["推荐 60/15/10/15"]
    dc = EV["现行四腿 45/20/10/25"]
    use_r, use_c = d["i_use"], dc["i_use"]
    n, _ = navs("推荐 60/15/10/15")
    nc, _ = navs("现行四腿 45/20/10/25")
    w1 = (n / n.shift(1) - 1).min() * 100
    w5 = (n / n.shift(5) - 1).min() * 100
    w20 = (n / n.shift(20) - 1).min() * 100
    w1c = (nc / nc.shift(1) - 1).min() * 100
    w5c = (nc / nc.shift(5) - 1).min() * 100
    w20c = (nc / nc.shift(20) - 1).min() * 100

    rows = [["情形", "推荐\n占用", "推荐\n亏损", "破75%", "现行\n占用", "现行\n亏损", "破75%"]]
    for nm, h in (("提保20%", 0.20), ("提保50%", 0.50), ("提保100%", 1.00)):
        o1, o2 = use_r * (1 + h), use_c * (1 + h)
        rows.append([nm, f"{o1:.1f}%", "—", "是" if o1 > 75 else "否",
                     f"{o2:.1f}%", "—", "是" if o2 > 75 else "否"])
    for nm, s1, s2 in (("最差1日", w1, w1c), ("最差5日", w5, w5c), ("最差20日", w20, w20c)):
        o1, o2 = use_r / (1 + s1 / 100), use_c / (1 + s2 / 100)
        rows.append([nm, f"{o1:.1f}%", f"{s1:.2f}%", "是" if o1 > 75 else "否",
                     f"{o2:.1f}%", f"{s2:.2f}%", "是" if o2 > 75 else "否"])
    y = table_wrap(fig, 0.06, 0.855, rows, [0.115, 0.09, 0.09, 0.075, 0.09, 0.09, 0.075],
                   ["l", "r", "r", "r", "r", "r", "r"], size=7.4)

    ax = fig.add_axes([0.09, 0.455, 0.375, 0.205])
    _, occ_r = navs("推荐 60/15/10/15")
    _, occ_c = navs("现行四腿 45/20/10/25")
    ax.plot(occ_r.index, occ_r, color="#c0392b", lw=1.6, label=f"推荐（均值 {occ_r.mean():.1f}%）")
    ax.plot(occ_c.index, occ_c, color="#2c7fb8", lw=1.1, label=f"现行四腿（均值 {occ_c.mean():.1f}%）")
    ax.axhline(75, color="#c0392b", ls="--", lw=1)
    ax.text(occ_r.index[3], 76.2, "75% 自查线", fontsize=7, color="#c0392b")
    ax.axhline(70, color="#555", ls=":", lw=0.9)
    ax.set_ylabel("保证金占用 %", fontsize=7.6)
    ax.set_ylim(30, 82)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, loc="lower right")
    ax.set_title("占用路径：全程 39%~65%，没有一天破 75%", fontsize=9.0)
    ticks(ax, 1)

    ax2 = fig.add_axes([0.575, 0.455, 0.345, 0.205])
    for nm, col in (("推荐 60/15/10/15", "#c0392b"), ("进攻 55/0/15/30", "#e67e22"),
                    ("现行四腿 45/20/10/25", "#2c7fb8")):
        n2, _ = navs(nm)
        rv = n2.pct_change().rolling(63).std() * np.sqrt(252) * 100
        ax2.plot(rv.index, rv, color=col, lw=1.1, label=SHORT[nm])
    ax2.axhline(6, color="#c0392b", ls="--", lw=1)
    ax2.text(ax2.get_xlim()[0], 6.3, "6% 上限", fontsize=6.6, color="#c0392b")
    ax2.set_ylabel("滚动 63 日年化波动 %", fontsize=7.6)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=6.8, loc="upper right")
    ax2.set_title("实际滚动波动：推荐基本在 6% 以下", fontsize=9.0)
    ticks(ax2, 1)

    blocks = [
        ("h", "读法"),
        ("p", f"① 推荐组合的自然占用 {use_r:.1f}%，距 75% 自查线 {75-use_r:.1f}pp：可完整吸收一次「提保 +16%」；"
              f"提保 20% 时需小幅减仓（{max(0,1-75/(use_r*1.2))*100:.1f}%），提保 50% 才需要减到 22.5%。"),
        ("p", f"② 行情冲击比提保危险得多：最差 5 日资金亏 {w5:.2f}%，占用跳到 {use_r/(1+w5/100):.1f}%，仍在 75% 以内；"
              f"但「最差 5 日 + 提保 50%」叠加会到 {use_r*1.5/(1+w5/100):.1f}%，必须减仓。"),
        ("p", f"③ 回撤控制不靠「杠杆低」，靠「四条腿不同步」：同样 75% 占用下，只趋势组合回撤 −10.6%，四腿 {f2(d['cap_mdd'])}%。"
              "所以省下来的保证金不要加杠杆 —— 那是把结构优势还回去。"),
        ("p", "④ 与 config.yaml 对得上的动作：margin_rule.trim_if_margin_hike 0.20（提保 ≥20% 次日减到目标）在这套配比下"
              "触发概率很低；真正要盯的是趋势腿的回撤刹车（trend_brake: dd −8% → 半仓）。"),
    ]
    para(fig, 0.06, 0.420, blocks, size=8.6, width=104)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 14 门槛
def p14(pdf):
    fig = page(pdf, "资金门槛与整数化：1000 万够不够跑这个配比",
               "1 手 IM 对冲 = 120 万篮子名义；1 包指数套利 = 36 万保证金；1 组卖方 = 20 万保证金；趋势腿可连续")
    k = EV["推荐 60/15/10/15"]["i_k_mean"]
    w = CAND["推荐 60/15/10/15"]

    def ladder(Cm):
        C = Cm * 1e4
        e = {}
        n_cs = int(np.floor(w["cs"] * k * C / 120e4))
        n_arb = int(np.floor(w["arb"] * k * C * 0.29 / 36e4))
        n_sv = int(np.floor(w["sv"] * k * C * 0.25 / 20e4))
        e["cs"] = n_cs * 120e4 / C
        e["arb"] = n_arb * 36e4 / 0.29 / C
        e["sv"] = n_sv * 20e4 / 0.25 / C
        used = e["cs"] * 1.14 + e["arb"] * 0.29 + e["sv"] * 0.25
        e["trend"] = max(0.0, min(w["trend"] * k, (0.65 - used) / 0.12))
        occ = used + e["trend"] * 0.12
        r = sum(LEGS["W4"][c] * e[c] for c in e) + max(0.0, 1 - occ) * 0.015 / 252
        return dict(n_cs=n_cs, n_arb=n_arb, n_sv=n_sv, e=e, occ=occ, perf=FL.perf(r))

    rows = [["本金", "cs 手数", "套利包", "卖方组", "趋势", "占用", "颗粒度损失", "年化", "回撤"]]
    for Cm in (300, 500, 800, 1000, 2000, 3000, 5000):
        u = ladder(Cm)
        rows.append([f"{Cm} 万", u["n_cs"], u["n_arb"], u["n_sv"], f"{u['e']['trend']*Cm:.0f} 万",
                     f"{u['occ']*100:.1f}%", f"{(0.645-u['occ'])*100:.1f}pp",
                     f"{u['perf']['cagr']:.2f}%", f"{u['perf']['mdd']:.2f}%"])
    y = table_wrap(fig, 0.06, 0.830, rows, [0.11, 0.062, 0.065, 0.062, 0.10, 0.062, 0.088, 0.062, 0.062],
                   ["l", "r", "r", "r", "r", "r", "r", "r", "r"], size=7.4)

    blocks = [
        ("h", "门槛"),
        ("p", "① 1000 万是这套配比的临界点：cs 只能 1 手、套利 2 包、卖方 14 组，颗粒度损失 12pp 占用、年化 8.20%（设计值 8.73%）；"
              "300 万时 cs 归零（等于退回三腿）、套利 0 包，年化掉到 7.58%。"),
        ("p", "② 想让「四腿都按设计值跑」，需要 2000 万以上：cs 3 手、套利 6 包、卖方 29 组，颗粒度损失降到 2pp 以内。"),
        ("p", "③ 只有 500~800 万：建议直接跳过 cs 腿（尾部改用 IM 虚值 put，成本 1~2%/年、不占保证金），"
              "把权重按 65/17/0/18 归一，回撤会从 −2% 变 −4% 左右，但结构不会崩。"),
        ("p", "④ 不要为了「凑整」去压趋势腿：趋势腿可以任意金额（27 品种等风险、期货保证金 12%），"
              "它恰恰是这套组合里唯一没有颗粒度问题的腿。"),
    ]
    yy = para(fig, 0.06, y - 0.020, blocks, size=8.6, width=104)

    ax = fig.add_axes([0.09, 0.175, 0.82, 0.215])
    Cms = [300, 500, 800, 1000, 1500, 2000, 3000, 5000, 8000, 10000]
    res = [(Cm, ladder(Cm)["perf"]["cagr"], ladder(Cm)["occ"] * 100) for Cm in Cms]
    ax.plot([x[0] for x in res], [x[1] for x in res], "o-", color="#c0392b", lw=1.5, ms=4)
    for Cm, cg, oc in res:
        ax.annotate(f"{oc:.0f}%", (Cm, cg), textcoords="offset points", xytext=(0, 7), fontsize=6.6,
                    color="#666", ha="center")
    ax.axhline(EV["推荐 60/15/10/15"]["cap_cagr"], color="#333", ls=":", lw=1)
    ax.set_ylim(7.3, 9.05)
    ax.text(9800, EV["推荐 60/15/10/15"]["cap_cagr"] + 0.04, "设计值 8.73%（连续口径）", fontsize=6.8,
            color="#333", ha="right")
    ax.set_xscale("log")
    ax.set_xticks(Cms, [str(c) for c in Cms], fontsize=7)
    ax.set_xlabel("本金（万元，对数轴）", fontsize=7.8)
    ax.set_ylabel("资金年化 %", fontsize=7.8)
    ax.grid(alpha=0.25)
    ax.set_title("规模 → 年化（标注=实际占用）：1000 万已达到设计值的 95%，2000 万以后基本饱和", fontsize=9.2)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 15 结论
def p15(pdf):
    fig = page(pdf, "结论与落地建议",
               "全部结论限定在：四腿结构、6% 波动红线、70% 占用目标、2022-2026 真账本 + 2006-2026 趋势锚")
    blocks = [
        ("h", "一、这套结构在多年度上站得住的部分"),
        ("p", f"① 四腿合成 4.05 年：最优 Calmar {f2(EV['推荐 60/15/10/15']['cap_calmar'])}"
              f"（{f2(EV['推荐 60/15/10/15']['cap_cagr'])}% 年化 / {f2(EV['推荐 60/15/10/15']['cap_mdd'])}% 回撤），"
              f"最优收益 {f2(EV['进攻 55/0/15/30']['cap_cagr'])}% / {f2(EV['进攻 55/0/15/30']['cap_mdd'])}%。"
              f"换成 65 个历史 4 年窗口后中位 Calmar {SCEN['推荐_4y']['cap_calmar'].median():.2f}、"
              f"最差 {SCEN['推荐_4y']['cap_calmar'].min():.2f} —— 「稳」是真的，但没到 4 的程度。"),
        ("p", f"② 趋势腿是唯一收益引擎（4 年 {f2(TRW4['cagr'])}%、20 年 {f2(TRW0['cagr'])}%），卖方/套利/股指都不赚大钱；"
              f"但把它拿掉，年化从 {f2(EV['进攻 55/0/15/30']['cap_cagr'])}% 掉到 {NOTREND_CAGR:.1f}%"
              f"（sv/arb/cs = {NOTREND_W} 就是无趋势的最优解）。三条「不赚钱」的腿是拿来回撤的。"),
        ("p", f"③ 股指对冲 cs 并不像 12-04 报告说的「只降 Calmar」：4 年口径下它把回撤从 "
              f"{abs(EV['不要 cs 55/15/0/30']['cap_mdd']):.1f}% 压到 {abs(EV['进攻 55/0/15/30']['cap_mdd']):.1f}%、"
              f"Calmar 从 {f2(EV['不要 cs 55/15/0/30']['cap_calmar'])} 抬到 {f2(EV['进攻 55/0/15/30']['cap_calmar'])} —— "
              "它的问题是占用贵（1.14），不是没用。"),
        ("p", f"④ 波动择时（rv20 版）在多年度上没有增益：W4 四腿里 sv/arb/cs 择时后 Calmar "
              f"{f2(stat_line('W4','sv')['calmar'])}/{f2(stat_line('W4','arb')['calmar'])}/"
              f"{f2(stat_line('W4','cs')['calmar'])}，不择时反而更好。与 12-04「三腿微调白干」的结论一致 —— 别指望择时层。"),
        ("h", "二、要写进配置的三件事"),
        ("p", f"① 配比：以「收益优先」为目标，现行 45/20/10/25 已在前沿上（{f2(EV['现行四腿 45/20/10/25']['cap_cagr'])}%/"
              f"{f2(EV['现行四腿 45/20/10/25']['cap_mdd'])}%/Calmar {f2(EV['现行四腿 45/20/10/25']['cap_calmar'])}），不必改；"
              f"要以「回撤优先」，改成 60/15/10/15（{f2(EV['推荐 60/15/10/15']['cap_cagr'])}%/"
              f"{f2(EV['推荐 60/15/10/15']['cap_mdd'])}%/Calmar {f2(EV['推荐 60/15/10/15']['cap_calmar'])}），代价年化 "
              f"−{EV['现行四腿 45/20/10/25']['cap_cagr']-EV['推荐 60/15/10/15']['cap_cagr']:.1f}pp。"),
        ("p", "② 杠杆：不要按 70% 占用定 k，要按 6% 波动定（本周期自然 k≈1.98、占用 64.5%）。否则会为了凑占用加杠杆，"
              "把 Calmar 打回 3 以下（第 7 页的 1,771 组证据）。"),
        ("p", "③ 规模：1000 万可跑但 cs 只有 1 手（颗粒度损失 3pp）；2000 万以上才按设计值跑；500~800 万建议跳过 cs，"
              "用 IM 虚值 put 做尾部。"),
        ("h", "三、最大的三个风险"),
        ("p", f"① 趋势腿的年份风险：20 年 Calmar {f2(TRW0['calmar'])} vs 4 年 {f2(TRW4['calmar'])}。若未来 4 年趋势腿只回到长期水平，推荐组合的中位预期是 "
              f"{SCEN['推荐_4y']['cap_cagr'].median():.1f}% / {SCEN['推荐_4y']['cap_mdd'].median():.1f}%，"
              f"最差 4 年段 {SCEN['推荐_4y']['cap_mdd'].min():.1f}% —— 请按这个数做预算。"),
        ("p", "② 卖方尾部：长历史卖方模型 2020-2026 的最深回撤 −11.9%（5% 波动口径），2022-2026 只有 −7.4%。"
              "推荐组合里卖方占 60% 权重，一旦出现 2020 年 3 月那种行情，组合回撤会明显超过 2%。"),
        ("p", f"③ 样本内的「顺」：2022-2026 是趋势 CTA 的顺风年（2025 趋势腿 {f2(YEARLY['W4|trend'].loc['2025-12-31'])}%），"
              f"也是 IM 贴水收敛的好年份（cs 4 年 {f2(SINGLE[(SINGLE.window=='W4')&(SINGLE.leg=='cs')&(SINGLE.timing=='timed')].iloc[0]['cagr'])}%）。"
              "两个引擎同时顺的 4 年，不能当长期常态。"),
        ("h", "四、下一步（可以立刻做的三件事）"),
        ("p", "① 把推荐权重 60/15/10/15 挂到影子账本跑 1 个月，与现行 45/20/10/25 并行对账（portfolio/shadow.py）。"),
        ("p", "② 在 config.yaml 里把 target_usage 从「占用目标」改成「波动目标 6% + 占用上限 70%」的双约束表达，"
              "并把本周期算出的 k 写进 margin_rule。"),
        ("p", "③ 趋势腿品种池做一次「历史可交易性」审核（27 个品种里有 6 个是 2020 年后上市的），W0 的 20 年数字按审核结果打折。"),
    ]
    para(fig, 0.06, 0.885, blocks, size=8.5, width=106, lh=1.5)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================ 16 附录
def p16(pdf):
    fig = page(pdf, "附录：网格搜索结果（W4 四腿，按资金 Calmar 排序前 22）",
               "5% 步长、允许某条腿为 0；共 1,771 组。三列权重 + 资金口径指标")
    g = GRID["timed"].copy()
    g["w"] = g.apply(lambda r: "/".join(f"{int(r[k]*100)}" for k in
                                        ("w_sv", "w_arb", "w_cs", "w_trend") if r[k] > 0), axis=1)
    rows = [["sv/arb/cs/trend", "年化", "波动", "回撤", "Calmar", "Sharpe", "k", "占用", "前半 Calmar", "后半 Calmar"]]
    for _, r in g.head(22).iterrows():
        rows.append([r["w"], f2(r["cap_cagr"]) + "%", f2(r["cap_vol"]) + "%", f2(r["cap_mdd"]) + "%",
                     f2(r["cap_calmar"]), f2(r["cap_sharpe"]), f2(r["i_k_mean"]) + "×",
                     f2(r["i_use"], 1) + "%", f2(r["h1_calmar"]), f2(r["h2_calmar"])])
    y = table_wrap(fig, 0.06, 0.860, rows, [0.135, 0.07, 0.07, 0.07, 0.07, 0.07, 0.06, 0.07, 0.095, 0.095],
                   ["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=7.4)

    blocks = [
        ("h", "怎么用这张表"),
        ("p", "① 前 22 名里有 18 组把「卖方」放在 45%~75%、把「趋势」放在 10%~20% —— 说明这个区域是「稳」的解空间，"
              "不是某一个点特别幸运。"),
        ("p", "② 把「趋势」加到 25%~35% 的组合会排到 30 名以后（年化上去了、Calmar 下来）："
              "这就是本报告把「稳」和「进攻」分成两条推荐的原因。"),
        ("p", "③ 所有组合的占用都在 50%~70%，没有一组是 70% 以上：再一次说明约束是波动不是保证金。"),
        ("p", "④ 复现：.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\ft4long.py（约 3 分钟，不加载模型），"
              "结果落在 tf_leg_lab/out/long/long_grid_W4_timed.csv；本报告由 ft4long_report.py 生成。"),
    ]
    para(fig, 0.06, y - 0.025, blocks, size=8.6, width=104)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    out_pdf = ARC / "00_多年度四腿组合_最优配比.pdf"
    if out_pdf.exists():                       # 目标被 WPS/阅读器占用时先写临时文件
        try:
            open(out_pdf, "ab").close()
        except PermissionError:
            out_pdf = ARC / "00_多年度四腿组合_最优配比_new.pdf"
            print(f"  [注意] 原 PDF 被占用，改写到 {out_pdf.name}")
    with PdfPages(out_pdf) as pdf:
        for fn in (p1, p_fix, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16):
            fn(pdf)
            print(f"  {fn.__name__} ok", flush=True)
        d = pdf.infodict()
        d["Title"] = "多年度四腿组合 × 资金使用率：最优配比与最佳净值曲线"
        d["Subject"] = "2022-2026 主样本（4.05 年）、2020-2026 长样本（6.57 年）、2006-2026 趋势锚（20.2 年）"
    print(f"→ {out_pdf}")


if __name__ == "__main__":
    main()
