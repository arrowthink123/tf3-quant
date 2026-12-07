"""趋势腿 27 品种池审核 —— A4 PDF + MD（2026-12-05）。

读 tf_leg_lab/out/pool/*（pool_audit.py 生成），输出
    报告归档_20261205b_品种池审核/00_品种池审核.pdf + figs/p*.png + 00_品种池审核.md
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

BASE = Path(__file__).resolve().parents[1]
O = BASE / "tf_leg_lab" / "out" / "pool"
ARC = BASE / "报告归档_20261205b_品种池审核"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
A4 = (8.27, 11.69)


# ---------------------------------------------------------------- 排版小工具
def _tok(s):
    buf = ""
    for ch in s:
        if ord(ch) > 0x2E80 or ch in "，。、；：「」（）%":
            if buf:
                yield buf
                buf = ""
            yield ch
        elif ch == " ":
            if buf:
                yield buf
                buf = ""
            yield ""
        else:
            buf += ch
    if buf:
        yield buf


def wrap(t, width=96):
    lines = []
    for para_ in str(t).replace("**", "").replace("`", "").split("\n"):
        cur, w = "", 0
        for tk in _tok(para_):
            tw = 0 if tk == "" else sum(2 if ord(c) > 0x2E80 else 1 for c in tk)
            if w + tw > width and cur:
                lines.append(cur)
                cur, w = "", 0
            if tk == "":
                if cur:
                    cur += " "
                    w += 1
                continue
            cur += tk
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


def page(title=None, sub=None, foot="趋势腿 27 品种池历史可交易性审核 · 2026-12-05 · 不构成投资建议"):
    fig = plt.figure(figsize=A4)
    if title:
        fig.text(0.06, 0.955, title, fontsize=15, weight="bold", va="top")
    if sub:
        fig.text(0.06, 0.918, sub, fontsize=9.0, color="#555", va="top")
    fig.text(0.5, 0.022, foot, fontsize=7.2, color="#999", ha="center")
    return fig


def para(fig, x, y, blocks, size=8.7, lh=1.55, width=104, gap=1.0):
    for kind, txt in blocks:
        if kind == "h":
            fig.text(x, y, txt, fontsize=size + 1.5, weight="bold", va="top")
            y -= 0.031
            continue
        for ln in wrap(txt, width):
            fig.text(x, y, ln, fontsize=size, color="#222", va="top")
            y -= (size * lh) / 720 * 0.75 + 0.0015
        y -= 0.007 * gap
    return y


def table(fig, x, y, rows, colw, aligns=None, size=7.4, linepad=0.0128):
    aligns = aligns or ["l"] * len(colw)
    unit = size / 72 / 8.27
    yy = y
    for i, row in enumerate(rows):
        cells, mx = [], 1
        for j, cell in enumerate(row):
            lines = wrap(str(cell), max(4, int(colw[j] / unit) - 1))
            cells.append(lines)
            mx = max(mx, len(lines))
        h = mx * linepad
        if i == 0:
            fig.patches.append(plt.Rectangle((x, yy - h + 0.004), sum(colw), h + 0.002,
                                             transform=fig.transFigure, facecolor="#eef1f5",
                                             edgecolor="none"))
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


def f2(v, n=2):
    return "—" if pd.isna(v) else f"{v:.{n}f}".replace("-0.00", "0.00")


# ---------------------------------------------------------------- 数据
def load():
    P = pd.read_csv(O / "pool_products.csv", parse_dates=["first"])
    Y = pd.read_csv(O / "pool_by_year.csv")
    V = pd.read_csv(O / "pool_variants.csv")
    E = pd.read_csv(O / "pool_variants_equity.csv", index_col=0)
    E.index = pd.to_datetime(E.index)
    R = pd.read_csv(O / "pool_variants_yearly.csv", index_col=0)
    R.index = R.index.astype(int)
    return P, Y, V, E, R


# ---------------------------------------------------------------- 页
def p1(pdf, P, V):
    fig = page("趋势腿的 27 品种池：哪些年其实只有 4 个品种能交易",
               "为什么 20 年的漂亮数字要打折，打几折 —— 逐品种上市日期 / 流动性 / 20 年口径对照")
    v = V.set_index("方案")
    va = v.loc["全 27 品种（现行）"]
    vo = v.loc["只做 2019 年前上市的老品种"]
    vn = v.loc["剔除上市前 2 年（min_live=504）"]
    late = P[P.age_bucket != "老品种(2019前)"]
    fig.text(0.06, 0.885, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.855, [
        ("p", f"所谓「27 品种等风险分散」只在 2023 年以后成立：2005 年池子里只有 4 个品种（AL/RU/CF/CU），"
              f"2010 年 12 个，2020 年 19 个。现在的 27 个里，有 {len(late)} 个是 2019 年后才上市的"
              f"（SA/LH/PK/AO/LC/BR/EC/BZ/PL），EC（集运指数）上市仅 2.9 年、BZ/PL 不到 1.5 年。"),
        ("p", f"把「上市满 2 年」作为可交易门槛，20 年年化从 {va.cagr:.2f}% 降到 {vn.cagr:.2f}%（打 "
              f"{vn.cagr / va.cagr:.0%}），Calmar 从 {va.calmar:.2f} 降到 {vn.calmar:.2f}。"
              f"只用 2019 年前的老 18 个品种：年化 {vo.cagr:.2f}%、回撤 {vo.mdd:.2f}%、Calmar {vo.calmar:.2f}。"),
        ("p", f"注意 2023 年：全 27 品种口径 +{va.y2023:.2f}%，老 18 品种口径 {vo.y2023:+.2f}%，"
              f"「上市不满 2 年不交易」口径 +{vn.y2023:.2f}% —— 2023 年的超额几乎全是新品种贡献的"
              f"（EC 红海绕行 + LC 碳酸锂单边），而这一年恰好是样本内。"),
    ], size=9.0)

    fig.text(0.06, 0.700, "逐品种：什么时候真的能交易（按上市日期排序）", fontsize=11, weight="bold", va="top")
    rows = [["品种", "首个交易日", "交易日数", "近 2 年波动", "近 1 年日均成交额(亿)", "分类"]]
    for _, r in P.iterrows():
        rows.append([r["prod"], str(r["first"].date()) if pd.notna(r["first"]) else "—",
                     str(r.live_days), f"{f2(r.vol, 1)}%", f2(r.amt_med_1y), r.age_bucket])
    table(fig, 0.06, 0.672, rows, [0.07, 0.15, 0.11, 0.13, 0.22, 0.19],
          aligns=["l", "l", "r", "r", "r", "l"], size=7.0, linepad=0.0116)
    fig.text(0.06, 0.105,
             "注：LC 的成交额取不到（数据源缺），EC 日均仅 19 亿、BZ 1.9 亿、PL 24 亿 —— 按 10% 波动目标配到 1/27 仓位，"
             "单品种冲击成本仍可忽略；但若资金放大到 5000 万以上，EC/BZ 的实际可交易性要重估。",
             fontsize=7.4, color="#555", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf, Y, E):
    fig = page("每年真正在池里的品种数 —— 分散度被高估了多少",
               "左：在池品种数；右：三条口径的 20 年净值（都缩放到 10% 年化波动）")
    ax = fig.add_axes([0.085, 0.52, 0.40, 0.33])
    ax.bar(Y.year, Y.n_alive, color="#0d9488", alpha=0.85, label="在池品种数（上市满 ~60 交易日）")
    ax.bar(Y.year, Y.n_new, color="#f59e0b", alpha=0.9, label="当年新上市")
    ax.set_title("在池品种数 vs 当年新上市", fontsize=10)
    ax.set_xticks(Y.year[::2])
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25, axis="y")

    ax2 = fig.add_axes([0.58, 0.52, 0.37, 0.33])
    for k, c in zip(E.columns, ["#1d4ed8", "#f59e0b", "#0d9488"]):
        ax2.plot(E.index, E[k].values, lw=1.4, label=k, color=c)
    ax2.set_yscale("log")
    ax2.set_title("20 年净值（起始 1.00，对数轴）", fontsize=10)
    ax2.legend(fontsize=6.6, loc="upper left")
    ax2.grid(alpha=0.25)
    ax2.tick_params(labelsize=7.5)

    fig.text(0.06, 0.465, "按年看在池品种数（这也解释了为什么早年的「等风险分散」是名义上的）",
             fontsize=10.5, weight="bold", va="top")
    rows = [["年份", "在池品种", "新上市", "说明"]]
    notes = {2005: "只有 4 个：AL/RU/CF/CU，任何单品种出事都影响巨大",
             2010: "12 个，黑色系还没上全", 2015: "17 个，此后 6 年几乎不变",
             2021: "LH/PK 上市（生猪、花生）", 2023: "AO/LC/BR/EC 四个同年上市 —— 样本内最顺的一年",
             2025: "BZ/PL 上市，才凑齐 27 个"}
    for _, r in Y.iterrows():
        if r.year in notes:
            rows.append([str(r.year), str(r.n_alive), str(r.n_new) if r.n_new else "—", notes[r.year]])
    table(fig, 0.06, 0.435, rows, [0.09, 0.12, 0.11, 0.55], aligns=["l", "r", "r", "l"], size=7.6)
    para(fig, 0.06, 0.20, [
        ("h", "所以「20 年回测」到底在测什么"),
        ("p", "2005-2012 这个区间，实际上是在测「4~14 个品种的海龟」；2013-2019 是「15~18 个」；"
              "只有 2023 之后才是「25~27 个」。回测把这三个不同的策略拼成了一条曲线，"
              "而实盘今天要跑的是最后那一段（27 个、且新品种占比 1/3）。"),
        ("p", "反向的风险也在：今天的 27 品种池里，EC/LC/BR/AO/BZ/PL 这 6 个的波动（28~70%）远高于老品种（9~20%），"
              "等风险配权会让它们拿走「同样风险预算」，但它们的尾部（涨跌停、流动性骤降）比老品种差得多。"),
    ], size=8.8)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf, V, R):
    fig = page("20 年口径对照：打几折、以及怎么用",
               "同一套海龟引擎（15/15 突破 + 2N 止损）、同一套等风险配权，只改「谁能进池」")
    v = V.set_index("方案")
    short = {"全 27 品种（现行）": "全 27 品种（现行）",
             "只做 2019 年前上市的老品种": "只用老 18 品种",
             "剔除上市前 2 年（min_live=504）": "上市满 2 年才进池"}
    rows = [["口径", "n", "年化", "波动", "最大回撤", "Calmar", "2008", "2015", "2023"]]
    for nm, r in v.iterrows():
        rows.append([short.get(nm, nm), str(r.n_prod), f"{r.cagr:.2f}%", f"{r.vol:.2f}%",
                     f"{r.mdd:.2f}%", f"{r.calmar:.2f}", f"{r.y2008:.1f}%", f"{r.y2015:.1f}%",
                     f"{r.y2023:.1f}%"])
    yy = table(fig, 0.06, 0.862, rows, [0.215, 0.045, 0.075, 0.075, 0.095, 0.075, 0.075, 0.075, 0.075],
               aligns=["l"] + ["r"] * 8, size=7.6)

    fig.text(0.06, yy - 0.012, "逐年收益（%）", fontsize=10.5, weight="bold", va="top")
    yrs = [y for y in R.index if 2007 <= y <= 2026]
    rows = [["年份"] + list(R.columns)]
    for y in yrs:
        rows.append([str(y)] + [f2(R.loc[y, c], 1) for c in R.columns])
    table(fig, 0.06, yy - 0.038, rows, [0.055, 0.125, 0.125, 0.125],
          aligns=["l", "r", "r", "r"], size=6.9, linepad=0.0106)

    para(fig, 0.535, yy - 0.012, [
        ("h", "怎么用这三个数"),
        ("p", "① 配趋势腿时用「上市满 2 年」口径（年化 8.24%、Calmar 0.53）当分母，不要用 11.17% / 0.68 —— 前者才是今天这套 27 品种池在真实可交易性下的历史表现。"),
        ("p", "② 新品种（上市 <2 年）单独记账、只给半仓，满 2 年再并入主池：回测里已经吃到它们的顺风（2023 年），也必须承受逆风。"),
        ("p", "③ ft4long 的 65 个 4 年窗口里，2005-2010 那批的品种数只有 4~12 个，结论应按「品种数 / 27」打折读，不能直接当成今天的策略。"),
        ("h", "局限（必须先说）"),
        ("p", "1. 上市日期用价格表 first_valid 近似，实际挂牌日可能早几天；"),
        ("p", "2. 滑点按 2bp 固定，新品种上市初期真实滑点更高，回测偏乐观；"),
        ("p", "3. LC 缺流动性数据、EC/BZ 流动性很薄，资金 >5000 万要重算容量；"),
        ("p", "4. 「只用老 18 品种」不是建议，只是把「品种数不足」的偏差分离出来的对照。"),
        ("h", "复现"),
        ("p", "python -X utf8 tf_leg_lab/pool_audit.py"),
        ("p", "python -X utf8 tf_leg_lab/pool_audit_report.py"),
    ], size=8.3, width=46)
    pdf.savefig(fig)
    plt.close(fig)


def build_md(P, Y, V, R) -> str:
    v = V.set_index("方案")
    va, vo, vn = (v.loc["全 27 品种（现行）"], v.loc["只做 2019 年前上市的老品种"],
                  v.loc["剔除上市前 2 年（min_live=504）"])
    late = P[P.age_bucket != "老品种(2019前)"]
    rows = "\n".join(f"| {r['prod']} | {r['first'].date() if pd.notna(r['first']) else '—'} | "
                     f"{r.live_days} | {f2(r.vol, 1)}% | {f2(r.amt_med_1y)} | {r.age_bucket} |"
                     for _, r in P.iterrows())
    ytab = "\n".join(f"| {r.year} | {r.n_alive} | {r.n_new or '—'} | {r.new or ''} |" for _, r in Y.iterrows())
    vtab = "\n".join(f"| {nm} | {r.n_prod} | {r.cagr:.2f}% | {r.vol:.2f}% | {r.mdd:.2f}% | "
                     f"{r.calmar:.2f} | {r.y2008:.1f}% | {r.y2015:.1f}% | {r.y2023:.1f}% |"
                     for nm, r in v.iterrows())
    return f"""# 趋势腿 27 品种池：历史可交易性审核

> 2026-12-05 ｜ 代码 `tf_leg_lab/pool_audit.py` + `pool_audit_report.py`
> 数据 `tf_leg_lab/out/pool/*.csv` ｜ 结论：20 年数字按 **×0.74** 打折读

## 0. 结论

1. **「27 品种等风险分散」只在 2023 年后成立**：2005 年在池 4 个品种、2010 年 12 个、2020 年 19 个、2023 年 25 个、2025 年才 27 个。
2. 27 个里有 **{len(late)} 个是 2019 年后上市**：SA(2019-12)、LH(2021-01)、PK(2021-02)、AO/LC/BR/EC(2023)、BZ/PL(2025)。
3. 把「上市满 2 年」作为门槛，20 年年化 **{va.cagr:.2f}% → {vn.cagr:.2f}%（×{vn.cagr / va.cagr:.2f}）**，Calmar **{va.calmar:.2f} → {vn.calmar:.2f}**。
4. 只用 2019 年前的老 18 品种：年化 {vo.cagr:.2f}% / 回撤 {vo.mdd:.2f}% / Calmar {vo.calmar:.2f}。
5. 2023 年（样本内最顺的一年）全 27 品种 +{va.y2023:.2f}%、老 18 品种 {vo.y2023:+.2f}%、min_live=504 +{vn.y2023:.2f}% —— **超额几乎全由新品种贡献**。

## 1. 逐品种可交易起点

| 品种 | 首个交易日 | 交易日数 | 近 2 年波动 | 近 1 年日均成交额(亿) | 分类 |
|---|---|---:|---:|---:|---|
{rows}

## 2. 每年在池品种数

| 年份 | 在池 | 新上市 | 品种 |
|---|---:|---:|---|
{ytab}

## 3. 20 年口径对照

| 口径 | 品种数 | 年化 | 波动 | 最大回撤 | Calmar | 2008 | 2015 | 2023 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{vtab}

## 4. 怎么用

- 组合配趋势腿时用 `min_live=504` 口径（{vn.cagr:.2f}% / Calmar {vn.calmar:.2f}）当分母；
- 新品种（上市 <2 年）单独记账、只给半仓，满 2 年并入主池；
- `ft4long` 的 65 个 4 年窗口里，2005-2010 那批按「品种数 / 27」打折读。

## 5. 局限

1. 上市日期用价格表 first_valid 近似；
2. 滑点 2bp 固定，新品种初期真实滑点更高（回测偏乐观）；
3. LC 缺流动性数据，EC/BZ 流动性薄，资金 >5000 万要重算容量；
4. 「只做老 18」是分离偏差的对照，不是建议。

## 6. 复现

```bat
cd /d D:\\tf3
.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\pool_audit.py
.venv\\Scripts\\python.exe -X utf8 -c "from tf_leg_lab.pool_audit_report import run; run()"
```
"""


def run() -> None:
    P, Y, V, E, R = load()
    out = ARC / "00_品种池审核.pdf"
    with PdfPages(out) as pdf:
        p1(pdf, P, V)
        p2(pdf, Y, E)
        p3(pdf, V, R)
        d = pdf.infodict()
        d["Title"] = "趋势腿 27 品种池历史可交易性审核 2026-12-05"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")
    md = build_md(P, Y, V, R)
    (ARC / "00_品种池审核.md").write_text(md, encoding="utf-8")
    print(f"MD  -> {ARC / '00_品种池审核.md'}")


if __name__ == "__main__":
    run()
