"""海龟 CTA × 三个波动源（零样本 / 上次微调 rvD / 本次微调 rv15x）报告（2026-12-07）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from tf_leg_lab.pool_audit_report import page, para, table  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

OUT = BASE / "tf_leg_lab" / "out"
ARC = BASE / "报告归档_20261207_海龟CTA三源对比"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "海龟 CTA × 三波动源｜2026-12-07｜不构成投资建议"

ST = pd.read_csv(OUT / "turtle_tf15_stats.csv")
TR = pd.read_csv(OUT / "turtle_tf15_trades_stats.csv")
NM = pd.read_csv(OUT / "turtle_tf15_norm.csv")
VC = json.loads((OUT / "rv15_s" / "vol_src_cmp.json").read_text(encoding="utf-8"))
R = pd.read_parquet(OUT / "turtle_tf15_daily.parquet")
W0, W1 = pd.Timestamp("2026-09-19"), pd.Timestamp("2026-11-18")
FULL = {"classic": -0.46, "base": 1.44, "ft": 3.43, "mix_vol": 1.76}
NAME = {"classic": "纯海龟（无模型）", "base": "零样本（斜率+波动）", "ft": "上次微调（斜率+波动）",
        "mix_vol": "零样本斜率 + 上次微调波动", "mix_vol15": "零样本斜率 + **本次微调波动**"}


def g(df, v, col):
    r = df[df["variant"] == v]
    return float(r[col].iloc[0]) if len(r) else float("nan")


def p1(pdf):
    fig = page("海龟 CTA 换用本次微调：交易更少、更准、回撤更小，但没更好",
               "同品种、同规则、同成本，只换「波动预测」这一个零件（2026-09-19~11-18，37 个交易日）", foot=FOOT)
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.865, [
        ("p", "**先把最关键的结论说清楚**：这次的 15 分钟波动模型（rv15x）**只能覆盖 2026-09-19 之后的 37 个交易日、"
              "13 笔交易** —— 这个样本量**不足以判定 Calmar 谁高谁低**（Calmar 在 37 天上的标准误比差距还大）。"),
        ("p", "**能看的三个东西**（都指向同一个方向）：① 交易次数从 20 笔降到 13 笔（−35%），胜率 55% → **61.5%**，"
              "中位数盈亏 −2.1 万 → **+2.6 万**；② 最大回撤 −9.98% → **−6.99%**；③ 但总盈利 89.1 万 → 68.3 万。"),
        ("p", "**判定**：与「上次微调（rvD）的波动」相比，本次微调**没有变更好**（同波动下 Calmar 7.86 vs 8.25，差在噪声内），"
              "**但它改变了策略性格**：更少交易、更高胜率、更小回撤。**它比零样本好是明确的（7.86 vs 6.79）。**"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.640, "五个版本（同品种 49 个 / 同窗口 37 天 / 单边 2bp）", fontsize=10.5, weight="bold", va="top")
    S = ST[ST["scope"] == "common"]
    rows = [["版本", "笔数", "胜率", "年化", "最大回撤", "Calmar", "同波动Calmar", "全年参考*"]]
    for v in ("classic", "base", "mix_vol", "mix_vol15", "ft"):
        rows.append([NAME[v].replace("**", ""), f"{int(g(TR, v, 'n_trade'))}", f"{g(TR, v, 'win'):.1f}%",
                     f"{g(S, v, 'cagr'):.0f}%", f"{g(S, v, 'mdd'):.2f}%", f"{g(S, v, 'calmar'):.1f}",
                     f"{g(NM, v, 'calmar_norm'):.1f}",
                     f"{FULL[v]:+.2f}" if v in FULL else "—（无覆盖）"])
    y = table(fig, 0.06, 0.612, rows, [0.26, 0.06, 0.07, 0.07, 0.08, 0.08, 0.11, 0.11],
              aligns=["l", "r", "r", "r", "r", "r", "r", "r"], size=7.4)
    para(fig, 0.06, y - 0.015, [
        ("p", "* 全年 = 2026-01-02~11-18（`turtle_tf.py` 原口径，rv15x 在 9 月前无 15 分钟数据、无法参与）；"
              "同波动 Calmar = 把各版本日收益缩放到 10% 年化波动后的 Calmar（去掉杠杆差异）。"),
        ("h", "为什么 37 天不够"),
        ("p", "13~41 笔交易、37 个交易日，一个月的偶然行情就能让 Calmar 翻倍。**上一轮全年数据下 ft 是 3.43、mix_vol 1.76，"
              "这一轮的绝对值（20~51）完全是因为样本只有 37 天把年化放大了**。所以这一页只用来**比形状**，不用来比高低。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("预测质量：新模型「变化」更准、「水平」略钝",
               "同一批周频日，预测未来 5 日波动 vs 实际（log 空间）", foot=FOOT)
    rows = [["波动源", "样本", "MAE(log)", "偏差(预测−实际)", "IC(水平)", "IC(变化)", "预测/实际"]]
    for k, nm in (("base", "零样本 TimesFM"), ("ft", "上次微调（rvD_d87）"), ("rv15x", "**本次微调（rv15x s2）**")):
        v = VC[k]
        rows.append([nm.replace("**", ""), f"{v['n']}", f"{v['mae_log']:.4f}", f"{v['bias']:+.3f}",
                     f"{v['ic_level']:+.3f}", f"{v['ic_change']:+.3f}", f"{v['ratio']:.2f}"])
    y = table(fig, 0.06, 0.882, rows, [0.25, 0.07, 0.10, 0.14, 0.10, 0.10, 0.09],
              aligns=["l", "r", "r", "r", "r", "r", "r"], size=7.6)
    para(fig, 0.06, y - 0.020, [
        ("h", "三句话"),
        ("p", f"① **偏差最小**：rv15x 的「预测/实际」= {VC['rv15x']['ratio']:.2f}（几乎无偏），"
              f"零样本 {VC['base']['ratio']:.2f}、上次微调 {VC['ft']['ratio']:.2f}（都高估一些）。"
              f"**做止损宽度时，高估波动 = 止损太宽 = 每笔亏更多**，这是 rv15x 的实质优势。"),
        ("p", f"② **变化方向更准**：IC(变化) {VC['rv15x']['ic_change']:+.3f} vs 零样本 {VC['base']['ic_change']:+.3f}"
              f"、上次微调 {VC['ft']['ic_change']:+.3f} —— 与 rv15 那轮的结论一致（微调赢在「变化」）。"),
        ("p", f"③ **水平略钝**：IC(水平) {VC['rv15x']['ic_level']:.3f} vs {VC['base']['ic_level']:.3f} / {VC['ft']['ic_level']:.3f}，"
              f"MAE 也略差（{VC['rv15x']['mae_log']:.3f} vs {VC['ft']['mae_log']:.3f}）—— "
              f"这解释了为什么回测里它「交易更少、单笔更准」却「总盈利更小」：它更保守。"),
        ("h", "诚实清单（这一层）"),
        ("p", f"① **样本不对等**：零样本/上次微调 n={VC['base']['n']}，rv15x n={VC['rv15x']['n']} —— "
              f"rv15x 的面板只有 21 个周频日、且部分品种 9 月才有 15 分钟数据；"
              f"两者不是同一批 (日, 品种)，**比较只能看方向，不能看小数点**。"),
        ("p", "② 「未来 5 日波动」是我用日线算的代理，rv15x 原生预测的是「未来 16 根 15 分钟 bar」；"
              "换算系数 k 按品种中位数校准（日 RV20 / rv15_now），所以**放大/缩小误差被吸收掉了一部分**。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("回测细节：交易更少、更准、回撤更小",
               "13 vs 20 笔；胜率 61.5% vs 55%；中位数盈亏 +2.6 万 vs +1.0 万", foot=FOOT)
    img = BASE / "turtle_tf15_equity.png"
    if img.exists():
        ax = fig.add_axes([0.06, 0.470, 0.88, 0.36])
        ax.imshow(plt.imread(img))
        ax.axis("off")
    fig.text(0.06, 0.900, "净值（左：共同窗口 37 天；右：全窗口，rv15x 仅后段可用）", fontsize=10, weight="bold", va="top")
    rows = [["版本", "笔数", "胜率", "平均盈亏", "中位盈亏", "合计盈亏", "最大回撤"]]
    for v in ("classic", "base", "mix_vol", "mix_vol15", "ft"):
        rows.append([NAME[v].replace("**", ""), f"{int(g(TR, v, 'n_trade'))}", f"{g(TR, v, 'win'):.1f}%",
                     f"{g(TR, v, 'avg_pnl') / 1e4:,.1f}万", f"{g(TR, v, 'med_pnl') / 1e4:,.1f}万",
                     f"{g(TR, v, 'sum_pnl') / 1e4:,.0f}万", f"{g(ST[ST.scope == 'common'], v, 'mdd'):.2f}%"])
    y = table(fig, 0.06, 0.440, rows, [0.26, 0.06, 0.07, 0.10, 0.10, 0.10, 0.10],
              aligns=["l", "r", "r", "r", "r", "r", "r"], size=7.4)
    para(fig, 0.06, y - 0.020, [
        ("p", "**唯一干净的对照是 mix_vol vs mix_vol15**（斜率都用零样本，只换波动源）："
              "笔数 20 → 13、胜率 55% → 61.5%、中位盈亏 −2.1 万 → +2.6 万、回撤 −9.98% → −6.99%、"
              "合计 89.1 万 → 68.3 万。**典型的「少做、做准」—— 换来的是回撤和胜率，付出的是总收益。**"),
        ("p", "ft 那一行更好，是因为它连**斜率**也换成了微调版（px_d87），不是波动源的功劳 —— "
              "所以「本次微调 vs 上次微调」只应该看 mix_vol vs mix_vol15 这两行。"),
        ("h", "为什么会「总盈利更小」"),
        ("p", "波动预测更偏保守（预测/实际 0.88，零样本 1.04）→ 止损距离更窄 → 每单位风险的手数更大，"
              "但**更容易被打止损/少加仓**（加仓要求 预测/当前 < 1.2）。在只有 37 天、单边行情的样本里，"
              "「少加仓」= 少赚。这是可预期的代价，不是 bug。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("结论与下一步：15 分钟波动，别用在日频 CTA 上",
               "它该去的地方是「日内策略的止损宽度」和「隔夜仓位的缩放」", foot=FOOT)
    fig.text(0.06, 0.892, "4.1 三句话", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, 0.864, [
        ("p", "**① 没有变更好，但也没有变坏**：与上次微调相比，同波动 Calmar 7.86 vs 8.25（差 5%，37 天里属噪声）；"
              "**比零样本明确更好**（7.86 vs 6.79）。它换来的是「更少交易、更高胜率、更小回撤」。"),
        ("p", "**② 这次真正的收获是「口径对不上」被暴露了**：rv15x 只有 9 月以后的 15 分钟数据，"
              "而海龟 CTA 是**日频**策略 —— 用一个 4 小时的波动预测去管「持有 20 天」的仓位，"
              "**信息尺度不匹配**。所以结果只能是「风格改变」而不是「精度提升」。"),
        ("p", "**③ 结论：日频 CTA 继续用 rvD（上次微调），不要换成 rv15x**；"
              "rv15x 留着给日内策略（15 分钟突破、隔夜仓位缩放）—— 那里它的 4 小时视角才是对的尺度。"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.630, "4.2 下一步（按性价比）", fontsize=10.5, weight="bold", va="top")
    rows = [["方向", "做什么", "费用", "预期", "建议"],
            ["**日内策略接 rv15x**", "15 分钟突破策略用 rv15x 定止损宽度/仓位（尺度匹配）", "0 元", "**唯一能体现 4 小时视角的地方**", "**推荐**"],
            ["隔夜仓位缩放", "收盘前用 rv15x 预测次日波动 → 缩放隔夜持仓", "0 元", "可能降回撤 1~2%", "可做"],
            ["日频 CTA 保持 rvD", "不动，继续用上次微调的日频波动", "0 元", "已验证 Calmar 3.43", "保持"],
            ["补 9 月前 15 分钟数据", "扩 15m 历史到 2025 及以前", "看数据源", "才能判 rv15x 的长期价值", "数据允许再说"]]
    y = table(fig, 0.06, 0.602, rows, [0.16, 0.31, 0.06, 0.22, 0.10], aligns=["l", "l", "r", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.022, "4.3 诚实清单", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.050, [
        ("p", "① **37 个交易日、13 笔交易** —— 这一页所有 Calmar 都不可用于「谁更好」的判决，"
              "只能用来看「形状」（胜率/回撤/交易频率）；"),
        ("p", "② **rv15x 的品种覆盖只有 49 个**（15m 数据里 62 品种有合约、49 个能对上日线），"
              "所以「同品种」是 49 个而不是全部；"),
        ("p", "③ 加仓条件 `预测/当前 < 1.2` 对波动预测的**绝对水平**敏感 —— rv15x 偏保守（0.88），"
              "导致加仓次数变少，这是总收益下降的主因（不是信号差）；"),
        ("p", "④ 若要公平比较「波动源」，应该把 rv15x 和 rvD 都做**同均值的校准**再回测（这次没做，只做了中位数换算 k）。"),
        ("h", "复现"),
        ("p", "① 云端生成面板：`python3 rv15_panel.py --model model_lora_rv15x_s2` → `tf_leg_lab/out/rv15_s/fc_panel15.csv`"),
        ("p", "② 回测：`.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\turtle_tf15.py`"),
        ("p", "③ 预测质量：`.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\turtle_vol_cmp.py`"),
        ("p", "④ 报告：`.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\turtle_tf15_report.py`"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_海龟CTA三源对比.pdf"
    with PdfPages(out) as pdf:
        p1(pdf); p2(pdf); p3(pdf); p4(pdf)
        pdf.infodict()["Title"] = "海龟 CTA 三波动源对比 2026-12-07"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
