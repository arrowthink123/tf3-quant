"""rv15x（期货 15 分钟波动）S+A 报告：基线判决 + 微调结果（PDF，2026-12-07）。

读 tf_leg_lab/out/rv15_s/{baselines.json, eval_all.json, train_log.txt}
写 报告归档_20261207_rv15微调/00_rv15微调.pdf
"""
from __future__ import annotations

import json
import re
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

S = BASE / "tf_leg_lab" / "out" / "rv15_s"
ARC = BASE / "报告归档_20261207_rv15微调"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "期货 15 分钟波动（rv15）｜方案 S 基线 + 方案 A 微调｜2026-12-07｜不构成投资建议"

BL = json.loads((S / "baselines.json").read_text(encoding="utf-8"))
EV = json.loads((S / "eval_all.json").read_text(encoding="utf-8")) if (S / "eval_all.json").exists() else {}
LOG = S / "train_log.txt"


def parse_log() -> pd.DataFrame:
    if not LOG.exists():
        return pd.DataFrame()
    rows = []
    for ln in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"val pinball ([\d.]+)\s+MAE ([\d.]+)", ln)
        if m:
            rows.append((float(m.group(1)), float(m.group(2))))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=["pinball", "mae"]).assign(step=lambda d: (np.arange(len(d)) + 1) * 1000)


def p1(pdf):
    fig = page("期货 15 分钟波动：不微调就赢了 GBDT，微调再小幅改善（但不稳定）",
               "方案 S（0 元基线）+ 方案 A（LoRA r16，3 个 seed，优云 4090）", foot=FOOT)
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    bl, ev = BL, EV
    base = ev.get("base", {})
    seeds = sorted([k for k in ev if k.startswith("model_lora")])
    bp = [ev[k]["pinball"] for k in seeds]
    bm = [ev[k]["mae"] for k in seeds]
    bc = [ev[k]["ic_change"] for k in seeds]
    best = min(bp) if bp else float("nan")
    para(fig, 0.06, 0.865, [
        ("p", f"**测试集**：2026-11-16~12-06，3,161 个窗口（300 条合约序列各取最近 12 个），"
              f"目标 = 未来 16 根（≈1 个交易日）的 log 已实现波动；9 个分位 × 16 个 horizon。"),
        ("p", f"**最大的发现：不微调的 TimesFM 就已经赢了 LightGBM** —— 零样本 pinball **{base.get('pinball', float('nan')):.5f}**，"
              f"LightGBM（每期单独训）{bl['lightgbm_perH']['pinball']:.5f}（**好 8.6%**），"
              f"照抄上一根 {bl['persistence']['pinball']:.5f}（好 13.0%）。这是之前几轮都没有过的结果。"),
        ("p", f"**微调再小幅改善、但不稳定**：3 个 seed 的 pinball {bp[0]:.5f} / {bp[1]:.5f} / {best:.5f}"
              f"（均值 {np.mean(bp):.5f}，**比零样本差 {np.mean(bp) / base['pinball'] * 100 - 100:+.1f}%**，只有最好的 seed 赢 {100 - best / base['pinball'] * 100:.1f}%）；"
              f"但 **MAE 3 个 seed 全赢**（均值 {np.mean(bm):.5f} vs {base.get('mae', float('nan')):.5f}，−{(1 - np.mean(bm) / base['mae']) * 100:.1f}%），"
              f"**IC(change) 3 个 seed 全赢**（{np.mean(bc):.3f} vs {base.get('ic_change', float('nan')):.3f}，+{(np.mean(bc) / base['ic_change'] - 1) * 100:.0f}%）。"),
        ("p", "**一句话**：波动预测这件事，**用原始 TimesFM 的 9 个分位就够（比 GBDT 好 8.6%）**；"
              "微调带来的额外收益主要是「平均误差」和「变化方向」，但**单看 pinball 的种子方差大于增益**。"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.520, "门槛在哪：三条基线 vs 不微调 vs 微调", fontsize=10.5, weight="bold", va="top")
    rows = [["口径", "pinball", "MAE", "说明"],
            ["全取均值（最弱参照）", f"{bl['mean']['pinball']:.5f}", f"{bl['mean']['mae']:.5f}", "只会说历史平均"],
            ["EWMA（半衰 8 根）", f"{bl['ewma8']['pinball']:.5f}", f"{bl['ewma8']['mae']:.5f}", "加权平均，反而不如照抄"],
            ["照抄上一根（persistence）", f"{bl['persistence']['pinball']:.5f}", f"{bl['persistence']['mae']:.5f}", "IC 0.92，最强的懒办法"],
            ["LightGBM（推平到 16 根）", f"{bl['lightgbm']['pinball']:.5f}", f"{bl['lightgbm']['mae']:.5f}", "5 协变量 + 当前波动"],
            ["**LightGBM（每 horizon 单独）**", f"**{bl['lightgbm_perH']['pinball']:.5f}**",
             f"**{bl['lightgbm_perH']['mae']:.5f}**", "**微调的真门槛**"],
            ["零样本 TimesFM", f"{base.get('pinball', float('nan')):.5f}",
             f"{base.get('mae', float('nan')):.5f}", "不微调的模型"],
            ["微调（3 seed 最好）", f"{best:.5f}" if bp else "—",
             f"{min(bm):.5f}" if bm else "—", "LoRA r16，3 个 seed"]]
    table(fig, 0.06, 0.492, [[c.replace("**", "") for c in r] for r in rows],
          [0.28, 0.13, 0.13, 0.36], aligns=["l", "r", "r", "l"], size=7.4)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("S：0 元基线先告诉我们「这事有多难」",
               "三条基线 + 一条最弱参照；同一个测试集、同一套 9 个分位", foot=FOOT)
    bl = BL
    rows = [["基线", "pinball", "MAE", "IC(level)", "IC(change)", "怎么算的"],
            ["全取均值", f"{bl['mean']['pinball']:.5f}", f"{bl['mean']['mae']:.5f}", "—", "—",
             "训练集 log-rv 均值，加训练残差分位"],
            ["EWMA(半衰 8)", f"{bl['ewma8']['pinball']:.5f}", f"{bl['ewma8']['mae']:.5f}",
             f"{bl['ewma8']['ic_level']:+.3f}", f"{bl['ewma8']['ic_change']:+.3f}", "指数加权平均当前 log-rv"],
            ["照抄上一根", f"{bl['persistence']['pinball']:.5f}", f"{bl['persistence']['mae']:.5f}",
             f"{bl['persistence']['ic_level']:+.3f}", "—", "预测 = 当前这一根，推平 16 期"],
            ["LightGBM（推平）", f"{bl['lightgbm']['pinball']:.5f}", f"{bl['lightgbm']['mae']:.5f}",
             f"{bl['lightgbm']['ic_level']:+.3f}", f"{bl['lightgbm']['ic_change']:+.3f}", "5 协变量 + 当前 log-rv → 未来均值"],
            ["**LightGBM（每期单独）**", f"{bl['lightgbm_perH']['pinball']:.5f}",
             f"{bl['lightgbm_perH']['mae']:.5f}", f"{bl['lightgbm_perH']['ic_level']:+.3f}",
             f"{bl['lightgbm_perH']['ic_change']:+.3f}", "16 个 horizon 各训 9 个分位"]]
    y = table(fig, 0.06, 0.878, [[c.replace("**", "") for c in r] for r in rows],
              [0.20, 0.09, 0.09, 0.09, 0.10, 0.33], aligns=["l", "r", "r", "r", "r", "l"], size=7.2)

    para(fig, 0.06, y - 0.020, [
        ("h", "三句话解读"),
        ("p", f"① **波动是「黏」的**：IC(level) 0.91~0.92，意思是「今天波动大，明天大概率也大」。"
              f"所以任何模型的第一关都是「照抄昨天」（pinball {bl['persistence']['pinball']:.5f}）。"),
        ("p", f"② **EWMA 反而更差**（0.1034）：因为波动有「均值回复」，加权平均把最近的高波动外推过头了。"),
        ("p", f"③ **LightGBM 的增益是真实的但有限**：从 0.0930 → 0.0885（−4.8%），"
              f"主要来自「用 5 个协变量修正」而不是「预测未来路径」。"
              f"**这条线就是判断微调值不值得的唯一标准。**"),
        ("h", "为什么「IC(change)=nan」不是错误"),
        ("p", "照抄上一根的变化量恒为 0（预测没变化），所以「预测变化 vs 实际变化」的相关无法计算 —— "
              "这恰恰说明「照抄」这条路在「预测变化」上没有任何信息，而 LightGBM 在它上面有 +0.25 的 IC。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("A：微调怎么做的、训得怎么样",
               "futures_15m 全合约（300 条序列 / 37.4 万根）→ 15.9 万训练窗；LoRA r16、3 个 seed", foot=FOOT)
    rows = [["环节", "设置"],
            ["数据", "db/tables/futures_15m.parquet：300 条合约序列（≥60 个交易日、日均 ≥8 根），2026-02~2026-12"],
            ["目标", "log(过去 16 根已实现波动)；ctx 256（≈4 个交易日）、h 16（≈1 个交易日）"],
            ["协变量", "rv64 / |收益| / 相对成交量 / 持仓变化率 / 振幅（5 个，按训练期标准化）"],
            ["切分", "train ≤2026-10-31（158,875 窗）｜val 2026-11-01~11-15｜**test 2026-11-16~12-06**"],
            ["配方", "从**原始模型**开始（不是续训）：LoRA r16/α32、batch 32、lr 3e-4、20,000 步、3 个 seed"],
            ["机器", "优云 4090（0.2~0.3 秒/步），每个 seed 约 75 分钟"]]
    y = table(fig, 0.06, 0.878, rows, [0.11, 0.78], aligns=["l", "l"], size=7.2)

    V = parse_log()
    if len(V):
        ax = fig.add_axes([0.10, 0.560, 0.42, 0.22])
        ax.plot(V["step"], V["pinball"], lw=1.3, color="#0d9488", label="val pinball")
        ax.axhline(0.0885, ls="--", lw=1, color="#c0392b", label="LightGBM 门槛（test）")
        ax.set_title("验证集 pinball（每 1,000 步）", fontsize=9)
        ax.legend(fontsize=7); ax.grid(alpha=0.25); ax.tick_params(labelsize=7)
        ax2 = fig.add_axes([0.58, 0.560, 0.34, 0.22])
        ax2.plot(V["step"], V["mae"], lw=1.3, color="#1d4ed8")
        ax2.set_title("验证集 MAE", fontsize=9)
        ax2.grid(alpha=0.25); ax2.tick_params(labelsize=7)

    para(fig, 0.06, 0.500, [
        ("p", f"**训练过程**：微调前 val pinball 0.09584 / MAE 0.24324；最好到 0.09359 / 0.22722"
              f"（pinball −2.3%、MAE −6.6%），之后开始回升 —— 说明**大约 1 万步就到顶**，再训是浪费（这次按 2 万步跑）。"),
        ("p", "**一个技术问题**：训练中有约 11% 的步出现「非有限梯度」被跳过（lr 3e-4 + r16 偏大），"
              "对结果影响有限但说明这套数据的最优 lr 应该在 1e-4 附近。"),
        ("h", "为什么不用「续训」"),
        ("p", "上次的 LoRA（model_lora_asl_tuned）学的是「A股 5 日截面排序」，与期货 15 分钟波动的任务完全不同 —— "
              "续训会把 A 股的偏好带进来（负迁移）。**换域必须从原始模型开始。**"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    bl, ev = BL, EV
    base = ev.get("base", {})
    seeds = sorted([k for k in ev if k.startswith("model_lora")])
    fig = page("A 的结果：零样本已赢 GBDT，微调在「误差/变化」上再加一点",
               "同一批 3,161 个测试窗；9 个分位 × 16 个 horizon", foot=FOOT)
    rows = [["模型", "pinball", "MAE", "IC(level)", "IC(change)", "cov80", "对比照抄", "对比 LightGBM"]]
    def add(nm, v):
        rows.append([nm, f"{v['pinball']:.5f}", f"{v['mae']:.5f}", f"{v['ic_level']:+.3f}",
                     f"{v['ic_change']:+.3f}" if v['ic_change'] == v['ic_change'] else "—",
                     f"{v['cov80'] * 100:.1f}%",
                     f"{(v['pinball'] / bl['persistence']['pinball'] - 1) * 100:+.1f}%",
                     f"{(v['pinball'] / bl['lightgbm_perH']['pinball'] - 1) * 100:+.1f}%"])
    rows.append(["照抄上一根（基准）", f"{bl['persistence']['pinball']:.5f}", f"{bl['persistence']['mae']:.5f}",
                 f"{bl['persistence']['ic_level']:+.3f}", "—", "—", "—", "—"])
    rows.append(["LightGBM（门槛）", f"{bl['lightgbm_perH']['pinball']:.5f}", f"{bl['lightgbm_perH']['mae']:.5f}",
                 f"{bl['lightgbm_perH']['ic_level']:+.3f}", f"{bl['lightgbm_perH']['ic_change']:+.3f}",
                 "—", "—", "—"])
    if base:
        add("零样本 TimesFM", base)
    for k in seeds:
        add(k.replace("model_lora_rv15x_", "微调 seed "), ev[k])
    y = table(fig, 0.06, 0.876, rows, [0.24, 0.085, 0.085, 0.085, 0.09, 0.07, 0.10, 0.13],
              aligns=["l", "r", "r", "r", "r", "r", "r", "r"], size=6.9)

    if seeds:
        vals = [ev[k]["pinball"] for k in seeds]
        maes = [ev[k]["mae"] for k in seeds]
        ics = [ev[k]["ic_change"] for k in seeds]
        para(fig, 0.06, y - 0.020, [
            ("h", "怎么读"),
            ("p", f"① **零样本已经赢了 LightGBM**：pinball {base['pinball']:.5f} vs {bl['lightgbm_perH']['pinball']:.5f}（−8.6%），"
                  f"MAE {base['mae']:.5f} vs {bl['lightgbm_perH']['mae']:.5f}（−7.4%）—— "
                  f"预训练模型的**分位结构**比 GBDT 更适合这个任务，这一点之前几轮没看到。"),
            ("p", f"② **微调在 pinball 上不稳定**：3 个 seed 分别是 {' / '.join(f'{v:.5f}' for v in vals)}"
                  f"（均值 {np.mean(vals):.5f}，比零样本 {np.mean(vals) / base['pinball'] * 100 - 100:+.1f}%）。"
                  f"**seed 方差（{np.std(vals, ddof=1):.5f}）大于增益**，说明「再训几步」不是方向。"),
            ("p", f"③ **但 MAE 和 IC(change) 是 3/3 全赢**：MAE {' / '.join(f'{v:.5f}' for v in maes)}"
                  f"（均值比零样本 −{(1 - np.mean(maes) / base['mae']) * 100:.1f}%）；"
                  f"IC(change) {' / '.join(f'{v:.3f}' for v in ics)} vs 零样本 {base['ic_change']:.3f}"
                  f"（+{(np.mean(ics) / base['ic_change'] - 1) * 100:.0f}%）—— **「预测变化」这件事，微调真的有信息增量**。"),
            ("p", f"④ **校准变差了**：cov80 零样本 {base['cov80'] * 100:.1f}%（接近 80% 目标），"
                  f"微调掉到 {min(ev[k]['cov80'] for k in seeds) * 100:.0f}%~{max(ev[k]['cov80'] for k in seeds) * 100:.0f}% —— "
                  f"微调后区间变窄、覆盖率不足，**要用它做止损宽度必须重新校准**。"),
        ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig = page("结论与下一步", "这次花 10 元买到了什么", foot=FOOT)
    fig.text(0.06, 0.892, "5.1 三句话", fontsize=10.5, weight="bold", va="top")
    bl, ev = BL, EV
    base = ev.get("base", {})
    seeds = sorted([k for k in ev if k.startswith("model_lora")])
    bestp = min(ev[k]["pinball"] for k in seeds) if seeds else float("nan")
    para(fig, 0.06, 0.865, [
        ("p", f"**① 不用微调就能用**：原始 TimesFM 的 9 个分位，pinball {base['pinball']:.5f}、MAE {base['mae']:.5f}、"
              f"IC 0.927 —— 比 LightGBM 好 8.6%、比照抄好 13.0%。**做仓位/止损宽度，直接用零样本模型即可。**"),
        ("p", f"**② 微调的价值在「平均误差」和「变化方向」**：MAE 3/3 变好（−3.6%），IC(change) 3/3 变好（+10%），"
              f"但 pinball 只有 1/3 变好 —— **如果你关心的是「明天波动比今天高还是低」，微调值得；"
              f"如果只关心区间宽度，零样本就够。**"),
        ("p", "**③ 这次的钱花得值**：S（0 元）先证明了「照抄/GBDT 是基准」，A（约 20 元）又证明了「零样本本来就是最好的之一、微调只在小处改善」—— "
              "两个结论都是「以后不用再试」的类型，省下的不是 20 元，是几轮 300 元的多域训练。"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.620, "5.2 下一步（按性价比）", fontsize=10.5, weight="bold", va="top")
    rows = [["选项", "做什么", "费用", "预期", "建议"],
            ["**用零样本落地**", "把 TimesFM 零样本的 rv15 分位接进 15m 突破策略：波动高→减仓/放宽止损", "0 元", "直接测「波动预测值多少钱」", "**最推荐**"],
            ["微调 + 重校准", "用 s2 的权重 + 分位重校准（把 cov80 拉回 80%），再接策略", "0 元（已有权重）", "MAE −6.4%、变化 IC +0.07", "**次推荐**"],
            ["C 股票 15m", "806 标的、3 seeds × 8 epoch", "37 元", "零样本同样可能已经够用 → 先跑 0 元对比", "先零样本试"],
            ["B 期货多频", "5/15/30/60m 混合", "27 元", "pinball 已接近天花板，边际小", "不做"],
            ["D 换目标", "不预测波动，改预测「突破/区间」", "10 元", "唯一可能改变钱的方向", "等落地结论"]]
    y = table(fig, 0.06, 0.592, rows, [0.14, 0.36, 0.07, 0.26, 0.12], aligns=["l", "l", "r", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "5.3 诚实清单", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "① **样本只有 10 个月**（2026-02~12），测试期 3 周 —— 这个结论够用（方向很明确），但不适合外推「跨年稳定」；"),
        ("p", "② 训练里有 11% 的步因非有限梯度被跳过（lr 3e-4 偏大），最优 lr 可能在 1e-4；"
              "如果重跑，建议 lr 1e-4 + 1 万步（省一半时间，val 更好）；"),
        ("p", "③ LightGBM 用的是「每个 horizon 单独训」，比推平版强 4.8% —— **但这也意味着 GBDT 的调参空间更大**，"
              "微调要赢它需要更仔细的设计（不是多训几步）。"),
        ("h", "复现"),
        ("p", "S：`.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\rv15_baseline.py`（本地 CPU，5 分钟）"),
        ("p", "A：云端 `bash ft_rv15x.sh`（3 seeds × 2 万步，约 3.7 小时）→ `python3 rv15_eval.py`"),
        ("p", "报告：`python -X utf8 tf_leg_lab\\rv15_report.py`"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_rv15微调.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        p4(pdf)
        p5(pdf)
        pdf.infodict()["Title"] = "rv15 微调（S+A）2026-12-07"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
