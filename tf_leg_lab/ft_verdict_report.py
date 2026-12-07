"""综合评判：这次 rv15x 微调到底有没有用、该怎么用（2026-12-07）。"""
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

S = BASE / "tf_leg_lab" / "out" / "rv15_s"
ARC = BASE / "报告归档_20261207_微调总评判"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "rv15x 微调总评判｜2026-12-07｜不构成投资建议"

EV = json.loads((S / "eval_all.json").read_text(encoding="utf-8"))
BL = json.loads((S / "baselines.json").read_text(encoding="utf-8"))
VC = json.loads((S / "vol_src_cmp.json").read_text(encoding="utf-8"))
T15 = pd.read_csv(BASE / "tf_leg_lab" / "out" / "turtle_tf15_stats.csv")
NORM = pd.read_csv(BASE / "tf_leg_lab" / "out" / "turtle_tf15_norm.csv")
IT = json.loads((BASE / "portfolio" / "out" / "intraday_tf.json").read_text(encoding="utf-8"))
BASE_M = EV["base"]
SEEDS = {k: v for k, v in EV.items() if k.startswith("model_lora")}


def p1(pdf):
    fig = page("总评判：模型是真的学到了东西，但它换不来钱",
               "7 项测试、3 个下游场景、约 3.5 机时（≈8 元）", foot=FOOT)
    fig.text(0.06, 0.892, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    pin = [v["pinball"] for v in SEEDS.values()]
    mae = [v["mae"] for v in SEEDS.values()]
    icc = [v["ic_change"] for v in SEEDS.values()]
    para(fig, 0.06, 0.862, [
        ("p", f"**模型层面：微调确实有效。** 3 个 seed 全部把 MAE 从 {BASE_M['mae']:.4f} 降到 "
              f"{min(mae):.4f}~{max(mae):.4f}（平均 −{(1 - np.mean(mae) / BASE_M['mae']) * 100:.1f}%），"
              f"**IC(变化) 3/3 从 {BASE_M['ic_change']:.3f} 提到 {min(icc):.3f}~{max(icc):.3f}**"
              f"（平均 +{(np.mean(icc) / BASE_M['ic_change'] - 1) * 100:.0f}%）—— 这是真信号，不是噪声。"),
        ("p", f"**策略层面：一分钱没换到。** 三个下游场景：海龟 CTA 同波动 Calmar 7.9 vs 8.2（打平）、"
              f"15m 日内 PF 0.86 vs 0.88（都亏）、隔夜缩放 Calmar 3.99 → 2.12（更差）。"
              f"**没有一个场景因为换成 rv15x 而变好。**"),
        ("p", "**判决**：这次微调**不该上线**，但**不该算失败** —— 它证明了两件更重要的事："
              "① 零样本 TimesFM 本身已经强到「微调只能小幅改善」；② **波动预测的价值在风险预算，不在信号**。"),
        ("p", "**最省事的结论**：现有系统**一行代码都不用改**（三处波动用量都在用 rvD），"
              "rv15x 存盘归档，等「有日内策略」时再拿出来。"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.590, "七项测试，一张表", fontsize=10.5, weight="bold", va="top")
    rows = [["测试", "比什么", "结果", "对钱有用吗"],
            ["① S 基线判决", "照抄 / EWMA / LightGBM", "照抄 pinball 0.0930、LightGBM 0.0885", "—（只是门槛）"],
            ["② 零样本 TimesFM", "vs LightGBM", "**0.0809，好 8.6%**", "**有（免费）**"],
            ["③ 微调 3 seeds", "vs 零样本", "pinball 平均 +2.5%（1/3 赢）；MAE −3.6%；IC(变) +10%", "模型层有效"],
            ["④ 区间校准", "cov80 应 ≈80%", "零样本 79.5% → 微调 41%~62%", "**变差，要重校准**"],
            ["⑤ 海龟 CTA", "同波动 Calmar", "7.9 vs 8.2（rv15x vs rvD）", "否"],
            ["⑥ 15m 日内", "PF", "0.859 vs 0.876（两者都亏）", "否"],
            ["⑦ 隔夜缩放", "Calmar", "3.99 → 2.12（72 天）", "否"]]
    y = table(fig, 0.06, 0.562, [[c.replace("**", "") for c in r] for r in rows],
              [0.16, 0.20, 0.38, 0.16], aligns=["l", "l", "l", "l"], size=7.0)
    para(fig, 0.06, y - 0.026, [
        ("h", "为什么「模型有效」却「换不来钱」"),
        ("p", f"**增益太小，传导损耗太大。** 微调把 IC(变化) 从 {BASE_M['ic_change']:.3f} 提到 {np.mean(icc):.3f}，"
              f"但策略只用得到「波动水平」这一维，而水平维度上它**略差**（IC 0.838 vs 0.851，MAE 0.475 vs 0.415）。"
              f"策略真正在意的东西（止损宽度是否合适、仓位是否过大）恰恰由「水平」决定 —— 于是增益被抵消。"),
        ("p", "**这是所有「预测 → 决策」链条的通病**：预测端 +10% 的改善，经过「止损宽度 → 每笔风险 → 仓位 → "
              "组合收益」四层衰减，到 Calmar 上通常在 ±5% 以内 —— 而组合 Calmar 的抽样误差本身就有 ±20%。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("证据：模型层赢了、校准坏了、策略层没赢",
               "三个层面分开看，结论才不糊", foot=FOOT)
    fig.text(0.06, 0.892, "2.1 模型层（9 分位 × 16 期，3,161 个测试窗）", fontsize=10, weight="bold", va="top")
    rows = [["模型", "pinball", "MAE", "IC(水平)", "IC(变化)", "cov80（应≈80%）"]]
    rows.append(["零样本", f"{BASE_M['pinball']:.5f}", f"{BASE_M['mae']:.5f}",
                 f"{BASE_M['ic_level']:+.3f}", f"{BASE_M['ic_change']:+.3f}", f"{BASE_M['cov80'] * 100:.1f}%"])
    for k in sorted(SEEDS):
        v = SEEDS[k]
        rows.append([k.replace("model_lora_rv15x_", "微调 "), f"{v['pinball']:.5f}", f"{v['mae']:.5f}",
                     f"{v['ic_level']:+.3f}", f"{v['ic_change']:+.3f}", f"{v['cov80'] * 100:.1f}%"])
    y = table(fig, 0.06, 0.864, rows, [0.14, 0.11, 0.11, 0.11, 0.11, 0.18],
              aligns=["l", "r", "r", "r", "r", "r"], size=7.4)

    fig.text(0.06, y - 0.024, "2.2 策略层（三个下游，同品种同窗口）", fontsize=10, weight="bold", va="top")
    rows2 = [["场景", "窗口", "rv15x 的成绩", "对照（rvD / 零样本）", "差"],
             ["海龟 CTA", "37 天 · 13 笔", "同波动 Calmar 7.9 / MDD −6.99%",
              "rvD 8.2 / −9.98%；零样本 6.8 / −10.07%", "−4%"],
             ["15m 日内突破", "85 天 · 1.36 万笔", "PF 0.859 / 年化 −10.0%",
              "零样本 0.876；无模型（ATR）0.979", "−2%"],
             ["隔夜缩放（趋势腿）", "72 天", "Calmar 2.12",
              "零样本 3.74；rvD 3.75；不缩放 3.99", "−43%"]]
    y2 = table(fig, 0.06, y - 0.050, rows2, [0.14, 0.13, 0.24, 0.30, 0.07],
               aligns=["l", "l", "l", "l", "r"], size=7.2)

    fig.text(0.06, y2 - 0.026, "2.3 三个 seed 的一致性（这是判「是不是噪声」的唯一办法）", fontsize=10, weight="bold", va="top")
    pin = [SEEDS[k]["pinball"] for k in sorted(SEEDS)]
    mae = [SEEDS[k]["mae"] for k in sorted(SEEDS)]
    icc = [SEEDS[k]["ic_change"] for k in sorted(SEEDS)]
    cov = [SEEDS[k]["cov80"] * 100 for k in sorted(SEEDS)]
    rows3 = [["指标", "seed s0", "seed s1", "seed s2", "零样本", "3/3 同向？"],
             ["pinball（越低越好）"] + [f"{v:.5f}" for v in pin] + [f"{BASE_M['pinball']:.5f}",
                                                                   "1/3 赢（否）"],
             ["MAE（越低越好）"] + [f"{v:.5f}" for v in mae] + [f"{BASE_M['mae']:.5f}", "3/3 赢（是）"],
             ["IC(变化)（越高越好）"] + [f"{v:+.3f}" for v in icc] + [f"{BASE_M['ic_change']:+.3f}", "3/3 赢（是）"],
             ["cov80（应≈80%）"] + [f"{v:.1f}%" for v in cov] + [f"{BASE_M['cov80'] * 100:.1f}%", "3/3 更差（否）"]]
    y3 = table(fig, 0.06, y2 - 0.052, rows3, [0.24, 0.11, 0.11, 0.11, 0.11, 0.14],
               aligns=["l", "r", "r", "r", "r", "l"], size=7.2)
    para(fig, 0.06, y3 - 0.020, [
        ("p", "**「3/3 同向」是唯一能区分「真增益」和「运气」的标准**（单 seed 变好不算）。"
              "结果是：**MAE 和 IC(变化) 是真增益，pinball 不是，校准是倒退**。"),
        ("p", "校准倒退的原因很清楚：LoRA 把分布收窄了（区间变锐），而没做分位数重校准 —— "
              "cov80 从 79.5% 掉到 41%~62%，意味着「80% 区间」实际上只覆盖了一半多一点。"
              "**如果不重校准就用它定止损，会系统性地「止损太窄」。**"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("推荐用法：用一个「不花钱、不改代码」的方案",
               "结论是「不动」，但把「什么时候该动」写下来", foot=FOOT)
    fig.text(0.06, 0.892, "3.1 三处波动用途，各用什么（现状已是答案）", fontsize=10.5, weight="bold", va="top")
    rows = [["用途", "现在用什么", "要不要换 rv15x", "理由"],
            ["买跨式腿筛单（IV < 0.9×RV）", "rvD（日频，上次微调）", "**不换**", "要的是「未来几日波动水平」，日频才对；已验证 Calmar 0.35→1.10"],
            ["趋势腿板块等风险", "组合层面已实现波动", "**不换**", "要的是「板块间相对风险」，不需要预测"],
            ["海龟 CTA 止损宽度", "rvD（日频）", "**不换**", "持有 20 天，15m 尺度不匹配（本报告 ⑤）"],
            ["15m 日内策略", "—（没有可用的日内策略）", "**留着**", "策略本身 PF<1，先解决「有没有边际」，再谈止损宽度"],
            ["隔夜仓位缩放", "—", "**不用**", "组合层面 IC≈0 甚至为负（本报告 ⑦）"]]
    y = table(fig, 0.06, 0.864, [[c.replace("**", "") for c in r] for r in rows],
              [0.26, 0.22, 0.13, 0.35], aligns=["l", "l", "l", "l"], size=7.1)

    fig.text(0.06, y - 0.026, "3.2 如果哪天要用 rv15x，先做这四件事", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.054, [
        ("p", "**① 分位数重校准**（必须）：在验证集上对 9 个分位各做一次等距/保序回归，把 cov80 拉回 78~82%。"
              "不做这一步，用它定止损会系统性偏窄 —— 这是本次最确定的技术债。"),
        ("p", "**② 只用在「尺度匹配」的地方**：4 小时的预测，用在「持仓 ≤ 1 天」的策略上（日内止损、隔夜仓位的单日风险）。"
              "任何持有 5 天以上的策略，用它都是错配。"),
        ("p", "**③ 只看「变化」不看「水平」**：它的水平维度比零样本略差（IC 0.838 vs 0.851），"
              "但变化维度明显更好（0.542 vs 0.468）。所以正确的用法是**「明天比今天更波动 → 减仓」**，"
              "而不是「明天波动是 1.8% → 按 1.8% 定止损」。"),
        ("p", "**④ 用 s2 的权重**（3 个 seed 里最好：pinball 0.0782 / MAE 0.1916 / cov80 62.3%），"
              "s0 不要用（pinball 0.0898，比零样本还差）。"),
    ], size=8.5, width=101)

    fig.text(0.06, 0.458, "3.3 成本核算与「下次别再做」的清单", fontsize=10.5, weight="bold", va="top")
    rows2 = [["项目", "数量", "折算"],
             ["GPU（优云 4090，2.05 元/时）", "≈3.5 机时（训练 2.7h + 推理 0.8h）", "**≈8 元**"],
             ["本地 CPU（S 基线 + 回测）", "≈40 分钟", "0 元"],
             ["产出：3 个 LoRA 权重 + 4 份报告 + 8 个脚本", "可复现", "沉没成本"],
             ["省下的（没做的多域/多频）", "B 27 元 + E 29 元 + C 37 元", "**省 93 元 + 6 天**"]]
    y2 = table(fig, 0.06, 0.430, rows2, [0.34, 0.32, 0.20], aligns=["l", "l", "r"], size=7.2)
    para(fig, 0.06, y2 - 0.020, [
        ("p", "**下次别再做的（有明确证据）**：① 多频混合（pinball 已接近天花板）；② 换域重训（期货/A股互不迁移）；"
              "③ 「用预测波动改方向」（6 次尝试 0 成功）；④ 追加训练步数（最优在 1~5 千步，2 万步是浪费）。"),
        ("p", "**下次值得做的（按价值排序）**：① 把「风险预算」三处写进实盘接口；② 若真要日内，先花 200 元买 7 年 15m 数据"
              "**验证「有没有边际」**（大概率没有，但结论值钱）；③ 组合层面的「波动+相关性」降杠杆规则（不需要模型）。"),
        ("h", "一句话收尾"),
        ("p", "**这次微调最大的价值，是让我们可以安心地不再折腾波动预测了。**"
              "它在「预测波动」这件事上做到了 SOTA 的一小步，但系统里真正赚钱的三处（买跨式、板块等风险、CTA 止损）"
              "都已经用上了，剩下的地方要么尺度不对、要么策略本身没有边际 —— **边际不在模型，在策略**。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_微调总评判.pdf"
    with PdfPages(out) as pdf:
        p1(pdf); p2(pdf); p3(pdf)
        pdf.infodict()["Title"] = "rv15x 微调总评判 2026-12-07"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
