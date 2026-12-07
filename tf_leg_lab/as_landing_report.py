"""D 方案报告：把「修超参后的打分」接进中证1000 三方案 + 四腿（PDF）。

读 tf_leg_lab/out/landing/*.csv 与 cs1000/out/bt_daily_imp_landing_*.parquet
写 报告归档_20261205f_落地测算/00_落地测算.pdf + figs/p*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from tf_leg_lab.pool_audit_report import f2, page, para, table  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

CS = BASE / "cs1000" / "out"
O = BASE / "tf_leg_lab" / "out" / "landing"
ARC = BASE / "报告归档_20261205f_落地测算"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "A股全宇宙 × TimesFM3 落地测算（2024-07~2026-11，中证1000，557 个交易日）｜2026-12-05｜不构成投资建议"
ANN = 244

CN = {"lowvol": "低波动 −σ20", "ftasl2": "修超参 ftasl2", "ftasl": "全宇宙默认超参",
      "base": "零样本 base", "ftas": "12-02 微调 ftas",
      "ftasl2_b31": "修超参 + rev5", "ftasl_b31": "全宇宙默认 + rev5", "base_b31": "零样本 + rev5",
      "lowvol_b31": "低波动 + rev5", "ftas_b31": "12-02 微调 + rev5"}


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna().astype(float)
    if len(r) < 30:
        return {}
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / ANN
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return dict(cagr=cagr * 100, vol=float(r.std() * np.sqrt(ANN)) * 100, mdd=mdd * 100,
                calmar=cagr * 100 / abs(mdd * 100) if mdd < 0 else np.nan, n=len(r))


def h_t(idx: pd.Series, dates) -> pd.Series:
    ma = idx.rolling(250, min_periods=200).mean()
    ab = (idx > ma).astype(float)
    mo = ab.groupby(ab.index.to_period("M")).last().shift(1)
    per = pd.PeriodIndex(pd.DatetimeIndex(dates), freq="M")
    h = pd.Series([mo.get(p, 1.0) for p in per], index=pd.DatetimeIndex(dates))
    return pd.Series(np.where(h.fillna(1.0) > 0.5, 0.5, 1.0), index=pd.DatetimeIndex(dates))


def load_all():
    T = pd.read_csv(O / "landing_schemes.csv")
    C = pd.read_csv(O / "landing_combo.csv")
    M = pd.read_csv(O / "landing_mix.csv") if (O / "landing_mix.csv").exists() else pd.DataFrame()
    L5 = pd.read_parquet(BASE / "portfolio" / "out" / "legs5_all.parquet")
    L5.index = pd.to_datetime(L5.index)
    idx = pd.read_parquet(CS / "index_daily.parquet")["close"]
    series = {}
    for f in sorted(CS.glob("bt_daily_imp_landing_*.parquet")):
        m = f.stem.replace("bt_daily_imp_landing_", "")
        bt = pd.read_parquet(f)
        bt.index = pd.to_datetime(bt.index)
        h = h_t(idx, bt.index)
        series[m] = {"A": bt["r_long"] - bt["r_cost"],
                     "B": bt["r_long"] + bt["r_hedge"] - bt["r_cost"],
                     "C": bt["r_long"] + h * bt["r_hedge"] - bt["r_cost"]}
    return T, C, M, L5, idx, series


def p1(pdf, T, C):
    fig = page("落地测算：IC 从 0.0277 涨到 0.0600，钱多了吗？",
               "同一段篮子、同一套对冲，只换「用哪个分数选股」", foot=FOOT)
    fig.text(0.06, 0.885, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    tbl = T.pivot(index="model", columns="方案", values="calmar")
    cagr = T.pivot(index="model", columns="方案", values="cagr")
    para(fig, 0.06, 0.855, [
        ("p", f"**没有。** 修超参把 IC 从 0.0277 提到 0.0600（+117%），但在真实构造里"
              f"（缓冲带 80% + 前 35% + 指数权重 + IM β 对冲，557 个交易日）："
              f"四腿组合的 Calmar 是 **{C[(C.配比 == '推荐 60/15/10/15') & (C.cs打分 == '修超参 ftasl2') & (C.cs方案 == 'C 趋势半中性')].calmar.iloc[0]:.2f}**，"
              f"而「现有 cs 腿」是 **3.82** —— 也就是 **0 增益**（甚至略低）。"),
        ("p", "更扎心的是：单腿层面，**IC 更高的那只反而更差**。"
              "修超参 ftasl2（IC 0.0600）纯指增年化 12.50%、Calmar 0.61；"
              "而 IC 只有 0.0476 的 ftasl（默认超参）是 13.12% / **0.76**。"),
        ("p", "这不是随机噪声能解释的单点，而是「IC → 钱」这条链子在中间断了两截："
              "① 落地是**月度换仓 + 缓冲带**（只有新进 20% 的票按新分数选）；"
              "② 组合里 cs 只占 10%，而新打分与卖方腿的相关性从 0.09 升到 0.20，**分散性变差**。"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.640, "单腿：三条方案（557 天，1x，未加杠杆）", fontsize=10.5, weight="bold", va="top")
    rows = [["打分", "IC（5日）", "A 纯指增 年化", "A Calmar", "B 严格中性 年化", "B Calmar", "C 半中性 年化", "C Calmar"]]
    ic = {"lowvol": 0.0737, "ftasl2": 0.0600, "ftasl": 0.0476, "base": 0.0275, "ftas": -0.0203}
    for m in ["ftasl2", "ftasl", "base", "lowvol", "ftas"]:
        if m not in tbl.index:
            continue
        rows.append([CN[m], f"{ic[m]:+.4f}",
                     f"{cagr.loc[m, 'A 纯指增']:.2f}%", f"{tbl.loc[m, 'A 纯指增']:.2f}",
                     f"{cagr.loc[m, 'B 严格中性']:.2f}%", f"{tbl.loc[m, 'B 严格中性']:.2f}",
                     f"{cagr.loc[m, 'C 趋势半中性']:.2f}%", f"{tbl.loc[m, 'C 趋势半中性']:.2f}"])
    table(fig, 0.06, 0.612, rows, [0.19, 0.085, 0.115, 0.075, 0.125, 0.075, 0.115, 0.075],
          aligns=["l", "r", "r", "r", "r", "r", "r", "r"], size=7.0)

    fig.text(0.06, 0.400, "四腿组合：把 cs 腿换成各版本（推荐 60/15/10/15）", fontsize=10.5, weight="bold", va="top")
    sub = C[C.配比 == "推荐 60/15/10/15"].sort_values("calmar", ascending=False).head(8)
    rows = [["cs 方案", "cs 打分", "组合年化", "波动", "回撤", "Calmar", "vs 现有"]]
    for _, r in sub.iterrows():
        rows.append([r.cs方案, r.cs打分, f"{r.cagr:.2f}%", f"{r.vol:.2f}%", f"{r.mdd:.2f}%",
                     f"{r.calmar:.2f}", f"{r.calmar - 3.82:+.2f}"])
    rows.append(["（现有 cs 腿）", "官方 signals + rev5", "3.85%", "1.90%", "-1.01%", "3.82", "—"])
    table(fig, 0.06, 0.372, rows, [0.155, 0.215, 0.10, 0.085, 0.085, 0.085, 0.085],
          aligns=["l", "l", "r", "r", "r", "r", "r"], size=7.0)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf, series, L5, C):
    fig = page("为什么「预测更准」没变成「赚得更多」：两处断裂",
               "① 落地构造与 IC 口径不同；② 组合里 cs 只有 10%，且分散性变差", foot=FOOT)
    ax = fig.add_axes([0.09, 0.60, 0.55, 0.27])
    cols = {"ftasl2": "#0d9488", "ftasl": "#1d4ed8", "base": "#94a3b8", "lowvol": "#f59e0b", "ftas": "#c0392b"}
    for m, d in series.items():
        if m in cols:
            eq = (1 + d["C"]).cumprod()
            ax.plot(eq.index, eq.values / eq.iloc[0], lw=1.3, color=cols[m], label=f"C 半中性 · {CN[m]}")
    inc = (1 + L5["cs"].reindex(series["ftasl"]["C"].index).fillna(0)).cumprod()
    ax.plot(inc.index, inc.values / inc.iloc[0], lw=1.8, color="#111", ls="--", label="现有 cs 腿")
    ax.set_title("cs 腿净值（C 趋势半中性口径 vs 现有护栏口径）", fontsize=9.5)
    ax.legend(fontsize=6.6, loc="upper left")
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7)

    fig.text(0.06, 0.545, "2.1 断裂一：IC 的口径 ≠ 落地的口径", fontsize=10.5, weight="bold", va="top")
    rows = [["", "IC 检验（本报告前面几页）", "落地回测（这一页）"],
            ["换仓频率", "每 5 个交易日", "每 21 个交易日（月度）"],
            ["换手", "100%（整篮子重排）", "≤20%（缓冲带 80%：老票留着）"],
            ["选多少", "前 30%（约 300 只）", "前 35%（约 350 只）"],
            ["权重", "等权/秩相关", "中证1000 复刻权重（大票权重大）"],
            ["对冲", "无（纯排序检验）", "IM β 对冲，对冲腿自身年化 −20%~+5%"],
            ["考核", "排序对不对", "扣完成本、扣完对冲之后的净值"]]
    table(fig, 0.06, 0.517, rows, [0.115, 0.235, 0.27], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, 0.235, "2.2 断裂二：组合里的相关性变了", fontsize=10.5, weight="bold", va="top")
    idx = series["ftasl"]["C"].index
    S = pd.DataFrame({"cs_新(C)": series["ftasl"]["C"], "cs_现有": L5["cs"].reindex(idx),
                      "sv 卖方": L5["sv"].reindex(idx), "arb 套利": L5["arb"].reindex(idx),
                      "trend 趋势": L5["trend"].reindex(idx)}).dropna()
    cm = S.corr()
    rows = [["", "cs_新(C)", "cs_现有", "sv 卖方", "arb 套利", "trend 趋势"]]
    for k in cm.index:
        rows.append([k] + [f"{cm.loc[k, j]:+.2f}" for j in cm.columns])
    table(fig, 0.06, 0.207, rows, [0.105, 0.072, 0.075, 0.075, 0.075, 0.078],
          aligns=["l", "r", "r", "r", "r", "r"], size=7.0)
    para(fig, 0.575, 0.205, [
        ("p", "新 cs 腿与卖方腿的相关从 **+0.09 升到 +0.20**。"),
        ("p", "卖方腿占 60%（最大的腿），cs 与它越像，组合分散越少 —— "
              "这正好抵掉了 cs 单腿那点提升。"),
        ("p", "所以「单腿 Calmar 0.74 > 现有 0.58」是真的，但组合层面是 3.81 vs 3.82，打平。"),
    ], size=8.0, width=40)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf, M):
    fig = page("结论：这条线到此为止，钱应该花在别处", "以及一个「不改模型也能用」的小发现", foot=FOOT)
    y = para(fig, 0.06, 0.885, [
        ("h", "3.1 三句话"),
        ("p", "① **IC 提升没有转化成钱**：修超参把 IC 提高 117%，四腿 Calmar 从 3.82（现有）到 3.81（最佳候选）—— 0 增益；"),
        ("p", "② **单腿层面也不支持「IC 越高越好」**：IC 0.0476 的 ftasl 单腿 Calmar 0.76，比 IC 0.0600 的 ftasl2（0.61）更高。"
              "说明这 0.012 的 IC 差距落在噪声里，不足以驱动组合；"),
        ("p", "③ **再加数据/再修超参/换目标函数，都不该指望「翻倍」**：cs 在四腿里只有 10% 权重，"
              "单腿 α 再提 2pp，组合层面最多 +0.1~0.2 Calmar。"),
        ("h", "3.2 那 82 元的多域混合（C 方案）还做吗？"),
        ("p", "建议**不做**。本轮已经证明「截面选股 → 组合收益」的传导效率很低（IC +117% → 钱 +0%）。"
              "多域混合最多把 IC 再推到 0.07~0.08，按本轮实测的传导率，组合层面预期 +0.05~0.1 Calmar，"
              "而回撤与过拟合风险都要跟着上升。"),
        ("h", "3.3 唯一值得继续的一条（不花钱）"),
        ("p", "**现有 cs 腿 + 新 cs 腿「叠加」而不是「替换」**：两者相关性只有 0.05（A 口径），"
              "等权或 7:3 混合后四腿 Calmar 从 3.82 提到 **4.22（+0.40）**、年化 3.85% → 4.55%。"
              "但代价要说清：A 是**裸多头**，2024-07~2026-11 中证1000 大涨，这部分提升含 β；"
              "只用 C（中性）口径混合是 3.84 vs 3.82，基本为零。所以这条是「候选」，不是结论。"),
    ], size=8.8, width=101)

    fig.text(0.06, y - 0.006, "3.4 落地清单", fontsize=10.5, weight="bold", va="top")
    rows = [["动作", "要不要做", "理由"],
            ["把 cs 腿换成 TimesFM 新分数（A/B/C 任一）", "不做", "组合 Calmar 3.81 vs 现有 3.82，0 增益"],
            ["保留现有 cs 腿（官方 signals + rev5 + 缓冲带）", "保留", "目前仍是最好的版本（3.82）"],
            ["cs 腿做成「现有 50% + 新 50%」", "待观察", "A 口径 +0.40 Calmar（含 β）；C 口径无增益"],
            ["继续多域混合微调（C 方案，82 元）", "不做", "传导率太低，预期 +0.05~0.1 Calmar"],
            ["直接用低波动 −σ20 选股", "不推荐", "IC 高，但落地 Calmar 只有 0.69（A 口径）"]]
    y2 = table(fig, 0.06, y - 0.036, rows, [0.32, 0.10, 0.42], aligns=["l", "l", "l"], size=7.4)
    fig.text(0.06, y2 - 0.010, "复现：python -X utf8 tf_leg_lab/as_landing.py  →  tf_leg_lab/as_landing_report.py",
             fontsize=8.2, color="#555", va="top")
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    T, C, M, L5, idx, series = load_all()
    out = ARC / "00_落地测算.pdf"
    with PdfPages(out) as pdf:
        p1(pdf, T, C)
        p2(pdf, series, L5, C)
        p3(pdf, M)
        pdf.infodict()["Title"] = "落地测算 2026-12-05"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
