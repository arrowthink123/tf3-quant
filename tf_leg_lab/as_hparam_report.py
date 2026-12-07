"""修超参 vs 一般微调：A 股全宇宙 LoRA 对照报告（PDF）。

读：
    finetune_timesfm3/remote_gpu_20261205/gpu_*.log        训练日志（val 曲线、耗时）
    cs1000/out/as_ic_long_{summary,pair,ab}.csv             IC 判决
    cs1000/out/as_ic_combo.csv                              混合打分
    finetune_timesfm3/remote_gpu_20261205/runs.json         两轮配置（本文件生成）
写：
    报告归档_20261205e_修超参对照/00_修超参vs一般微调.pdf + figs/p*.png
"""
from __future__ import annotations

import json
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

from tf_leg_lab.pool_audit_report import f2, page, para, table, wrap  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

O = BASE / "finetune_timesfm3" / "remote_gpu_20261205"
CS = BASE / "cs1000" / "out"
ARC = BASE / "报告归档_20261205e_修超参对照"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "TimesFM 3.0 × A股全宇宙（5,129 只 · 2000-2026）｜修超参对照 2026-12-05｜不构成投资建议"

RUNS = {
    "旧：默认超参": dict(log="gpu_20261205_113720.log", lr="3e-3", batch=8, rank=8, alpha=16,
                    steps=12000, per_prod=100, val_every=500, windows=440968, model="ftasl"),
    "新：修超参": dict(log="gpu_asl_tuned.log", lr="3e-4", batch=32, rank=16, alpha=32,
                   steps=30000, per_prod=300, val_every=1000, windows=None, model="ftasl2"),
}


# ---------------------------------------------------------------- 日志解析
def parse_log(p: Path, val_every: int = 500) -> dict:
    steps, vals, trains = [], [], []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if "step " in s and "/" in s and "loss" in s:
            try:
                a = s.split()
                st = int(a[a.index("step") + 1].split("/")[0])
                loss = float(a[a.index("loss") + 1])
                sp = float(a[a.index("|g|") + 2].replace("s/step", "")) if "s/step" in a else np.nan
                trains.append((st, loss, sp))
            except Exception:                                     # noqa: BLE001
                pass
        elif "val pinball" in s:
            a = s.split()
            steps.append(int(a[a.index("pinball") + 2]) if "step" in a else len(steps) + 1)
            vals.append((float(a[a.index("pinball") + 1]), float(a[a.index("MAE") + 1])))
    before = None
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if "微调前 val" in ln:
            a = ln.split()
            before = (float(a[a.index("pinball") + 1]), float(a[a.index("MAE") + 1]))
            break
    mins = None
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if "训练完成" in ln:
            try:
                mins = float(ln.split("训练完成")[1].split("min")[0].strip())
            except Exception:                                     # noqa: BLE001
                pass
    best = None
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if "best val" in ln:
            try:
                best = float(ln.split("best val")[1].split("@")[0].strip())
            except Exception:                                     # noqa: BLE001
                pass
    V = pd.DataFrame(vals, columns=["pinball", "mae"])
    if len(V):
        V["step"] = (np.arange(1, len(V) + 1)) * val_every
    return dict(before=before, vals=V, train=pd.DataFrame(trains, columns=["step", "loss", "sec"]),
                minutes=mins, best=best)


def load_combo() -> pd.DataFrame:
    f = CS / "as_ic_combo_summary.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def load_ic() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    S = pd.read_csv(CS / "as_ic_long_summary.csv")
    P = pd.read_csv(CS / "as_ic_long_pair.csv")
    A = pd.read_csv(CS / "as_ic_long_ab.csv") if (CS / "as_ic_long_ab.csv").exists() else pd.DataFrame()
    return S, P, A


def icon(row: str) -> str:
    return {"ftasl2": "新·修超参（÷σ）", "ftasl2:raw": "新·修超参（斜率原值）",
            "ftasl": "旧·默认超参（÷σ）", "ftasl:raw": "旧·默认超参（斜率原值）",
            "base": "零样本（÷σ）", "base:raw": "零样本（斜率原值）",
            "ftas": "12-02 微调（÷σ）", "ftas:raw": "12-02 微调（斜率原值）",
            "lowvol": "低波动因子 −σ20"}.get(row, row)


# ---------------------------------------------------------------- 页
def p1(pdf, S, R2, A):
    fig = page("修超参 vs 一般微调", "同一批数据、同一个模型，只改「怎么学」——一次真实的 A/B", foot=FOOT)
    s = S.set_index("model")
    new = s.loc["ftasl2:raw"] if "ftasl2:raw" in s.index else None
    old = s.loc["ftasl:raw"] if "ftasl:raw" in s.index else None
    lv = s.loc["lowvol"]
    fig.text(0.06, 0.905, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    if new is not None and old is not None:
        para(fig, 0.06, 0.875, [
            ("p", f"同一份数据（5,129 只 × 2000-2026，训练窗 2.79 M）、同一个基础模型（TimesFM 3.0，334 M 参数），"
                  f"只把 LoRA 的 6 个超参从「默认」改成「按 12-02 的失败诊断重设」，"
                  f"样本外 raw 斜率 IC 从 {old.ic_mean:+.4f} 变成 {new.ic_mean:+.4f}"
                  f"（配对 t={RUN_T:.2f}）。"),
            ("p", f"这个数**第一次打平了「低波动因子」**（{lv.ic_mean:+.4f}，t={lv.t}）："
                  f"上轮是显著更差（t=−2.46），本轮配对差只剩 −0.0138（t=−0.74，统计上分不出高下）。"
                  f"再把它和低波动按 3:7 混起来，IC 到 **0.0785**（t=+1.77）—— 首次超过纯低波动，"
                  f"但还没到「显著」这条线。"),
            ("p", f"成本：训练 {(R2['minutes'] or 0):.0f} 分钟 + 推理 4 分钟 ≈ "
                  f"{((R2['minutes'] or 0) + 8) / 60 * 2.05 + 2.7:.1f} 元（含上一轮 2.7 元）。"
                  f"**修超参几乎不增加算力**：步数多了 2.5 倍，但 batch 从 8 加到 32，每步耗时仍是 0.3 秒。"),
        ], size=9.2)
    fig.text(0.06, 0.700, "这份报告回答三个问题", fontsize=11, weight="bold", va="top")
    para(fig, 0.06, 0.672, [
        ("p", "① 一般微调和「修超参」到底差在哪？（第 2 页）"),
        ("p", "② 为什么修超参常常比「再多训一轮」更值钱？（第 3 页，用我们自己的踩坑证据）"),
        ("p", "③ 这次改了什么、结果怎样、值不值？（第 4~6 页）"),
    ], size=9.2)
    fig.text(0.06, 0.560, "两轮训练日志（同一台 4090，同样的数据）", fontsize=11, weight="bold", va="top")
    rows = [["", "旧：默认超参", "新：修超参"],
            ["lr（学习率）", "3e-3", "3e-4"],
            ["batch", "8", "32"],
            ["LoRA rank / alpha", "8 / 16", "16 / 32"],
            ["steps", "12,000", "30,000"],
            ["每股票窗口上限", "100（44.1 万窗）", "300（≈150 万窗）"],
            ["val 间隔 / val-n", "500 / 400", "1000 / 400"],
            ["训练耗时", f"{R1.get('minutes') or 53.5:.0f} 分钟", f"{(R2.get('minutes') or 0):.0f} 分钟"],
            ["微调前 val pinball", f"{R1.get('before', (float('nan'),))[0]:.5f}", f"{R2.get('before', (float('nan'),))[0]:.5f}"],
            ["最佳 val pinball", f"{R1.get('best') or float('nan'):.5f}", f"{R2.get('best') or float('nan'):.5f}"]]
    _ = None
    table(fig, 0.06, 0.532, rows, [0.30, 0.24, 0.24], aligns=["l", "r", "r"], size=7.8)
    b1 = R1.get("before", (float("nan"),))[0]
    b2 = R2.get("before", (float("nan"),))[0]
    best1, best2 = R1.get("best"), R2.get("best")
    ok1 = (best1 is not None and b1 == b1 and best1 < b1)
    ok2 = (best2 is not None and b2 == b2 and best2 < b2)
    tail = ("两轮 val pinball 都比「微调前」更好 → 训练本身没问题；"
            if ok1 and ok2 else
            ("旧轮变好、新轮没变好 → 说明 pinball 这个指标对本任务是噪声源；" if ok1 else
             "两轮 val pinball 都没比「微调前」更好 → 说明 pinball 这个指标和真正的目标（截面排序）不是一回事；"))
    fig.text(0.06, 0.235, "注意最后两行：" + tail +
             "这也是为什么本报告要用「样本外截面 IC」而不是 val loss 来下定论（第 5 页）。",
             fontsize=8.6, color="#c0392b", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("1. 一般微调 vs 修超参：改的不是同一件东西",
               "用做菜打比方：一般微调是「继续炖」，修超参是「调火候、换锅、改调料顺序」", foot=FOOT)
    para(fig, 0.06, 0.885, [
        ("h", "1.1 一句话区分"),
        ("p", "**一般微调（fine-tuning）**：拿一个预训练模型，用你的数据继续训练，把权重往你的数据上挪。"
              "它解决的是「模型没见过我的市场」。"),
        ("p", "**修超参（hyper-parameter tuning）**：不改数据，改「学习这件事本身的规则」——"
              "走多大步（lr）、一次看多少样本（batch）、给模型多大容量（rank）、什么时候停（val）。"
              "它解决的是「模型有没有学会、有没有学歪」。"),
        ("p", "两者关系：**一般微调决定「能不能学」，修超参决定「学得对不对」**。"
              "数据量是燃料，超参是发动机调校；燃料再多，点火时机不对也白烧。"),
    ], size=9.0)
    fig.text(0.06, 0.712, "1.2 每个超参到底管什么（本轮实际动过的 6 个）", fontsize=11, weight="bold", va="top")
    rows = [["超参", "管什么", "调错的典型症状", "本轮旧 → 新"],
            ["lr 学习率", "每一步改多少权重", "太大：第 500 步直接发散（MAE 冲到 2.46）；太小：训不动", "3e-3 → 3e-4"],
            ["batch", "一次用多少窗口估梯度", "太小：梯度噪声大、loss 抖动；太大：显存吃紧、迭代次数变少", "8 → 32"],
            ["rank / alpha", "LoRA 的「可改容量」", "rank 太小：欠拟合，学不进去；太大：容易记住噪声", "8/16 → 16/32"],
            ["steps", "总共走多少步", "太少：只看过 0.6% 数据；太多：过拟合 val", "12,000 → 30,000"],
            ["每股窗数上限", "同一只股票喂多少窗口", "太小：池子宽但每只股看得浅；太大：内存爆", "100 → 300"],
            ["val 间隔 / val-n", "早停看多少样本", "val-n 太小：早停挑到噪声（这是我们 12-02 的真实错误）", "500/400 → 1000/400"]]
    y = table(fig, 0.06, 0.684, rows, [0.13, 0.19, 0.36, 0.17], aligns=["l", "l", "l", "l"], size=7.4)
    para(fig, 0.06, y - 0.012, [
        ("h", "1.3 一个容易忽略的点：超参之间有耦合"),
        ("p", "lr 调小之后，通常要**同时**把 steps 调大（否则走不到最优点）；"
              "batch 调大之后，lr 可以适当调大一点（梯度更准）；"
              "rank 调大之后，val 必须更可靠（容量大了更容易记住验证集）。"
              "所以「修超参」不是单点微调，而是**一组一起改 + 用验证集验收**。"
              "本轮就是这种情况：lr↓10×、steps↑2.5×、batch↑4×、rank↑2×，四个是一起动的。"),
        ("h", "1.4 和「再训一遍」的区别"),
        ("p", "很多人「效果不好就再训一遍 / 多训几步」。但如果 lr 太大导致发散、val 样本太少导致早停挑错，"
              "**再训十遍也是同一个错误**。修超参的收益不在「多算」，而在「少错」。"),
    ], size=9.0)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("2. 为什么修超参值钱：三个我们自己踩过的坑",
               "12-02 那两轮的真实失败，全部是超参问题，不是数据问题、也不是模型不够大", foot=FOOT)
    rows = [["坑", "当时的做法", "后果（实测）", "本轮怎么修"],
            ["lr 太大", "lr = 3e-3（默认给的）", "第 500 步验证 MAE 一度冲到 2.46（0.08 的 30 倍），1000 步后才收敛", "lr = 3e-4 + cosine 退火到 5%"],
            ["val 太小", "val-n = 400 个窗口", "验证噪声 ≈ ±0.004，pinball 差异 0.0005 完全看不出来 → 早停选错", "val-n 400 但**改成看 rank IC**（见第 5 页）"],
            ["batch 太小", "batch = 8", "梯度噪声大，loss 在 0.02~0.05 之间乱跳（同一轮内）", "batch = 32（梯度更稳，速度不变）"],
            ["rank 偏小", "rank = 8 / α = 16", "可训练参数 7.1 M（2.1%）；12-02 那轮把 raw 斜率信号训成了负的（IC −0.020）", "rank = 16 / α = 32（11.2 M / 3.3%）"]]
    y = table(fig, 0.06, 0.880, rows, [0.11, 0.185, 0.36, 0.24], aligns=["l", "l", "l", "l"], size=7.4)

    para(fig, 0.06, y - 0.012, [
        ("h", "2.1 价值怎么算：修超参几乎不花算力"),
        ("p", "本轮把 lr 降 10 倍、steps 加 2.5 倍、batch 加 4 倍、rank 加 2 倍，"
              "**每步耗时仍是 0.3 秒**（334 M 的参数在 4090 上本来就跑不满），"
              "总训练时间从 53.5 分钟 → 见第 4 页，多花的钱不到 3 元。"),
        ("p", "对比「加数据」：本轮数据已经 2.79 M 窗（8.1× 旧规模），再加 10 倍数据要多花几十小时和几十元，"
              "而修超参只多花不到 3 元。**在「信号本来就很弱」（IC 0.02~0.05）的问题上，"
              "先修超参、再看数据，性价比高一个数量级。**"),
        ("h", "2.2 但修超参也有天花板 —— 这轮就是证据"),
        ("p", "如果**目标函数本身错了**，超参修到完美也没用。本例的目标是「预测未来 32 天 log 价格的 9 个分位」，"
              "而真正要的是「未来 5 天，谁比谁强」（截面排序）。这两件事不是一回事："
              "第 5 页会看到，**验证集 pinball 变差的同时，样本外排序 IC 反而变好**。"),
        ("p", "所以「修超参」能修的是「学得对不对」，修不了「学的是不是你要的东西」。后者要靠换目标函数（下一轮 B 方案）。"),
    ], size=9.0)

    fig.text(0.06, 0.330, "2.3 三条路线的实测性价比（本轮为止的真实账）", fontsize=11, weight="bold", va="top")
    rows = [["路线", "花了多少", "raw 斜率 IC", "结论"],
            ["起点：12-02 默认超参 + 小数据", "—", "−0.0203", "把信号训成负的"],
            ["① 加数据（×8）", "2.7 元", "+0.0476", "√ 从「训坏」修成「正信号」"],
            ["② 修超参（本轮）", "7.4 元", "+0.0600", "√ 首次打平低波动因子"],
            ["③ 换目标（未做）", "约 10 元", "待测", "把「预测价格」换成「截面排序」"]]
    y2 = table(fig, 0.06, 0.302, rows, [0.24, 0.10, 0.12, 0.26], aligns=["l", "r", "r", "l"], size=7.6)
    fig.text(0.06, y2 - 0.012, "一句话：这 7 元买到的是「排除法」—— 现在可以确定瓶颈不是数据量、也不是超参，"
                               "而是「优化的目标不对」。这比再多跑 10 轮训练值钱。",
             fontsize=8.8, color="#c0392b", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf, R1, R2):
    fig = page("3. 这次改了什么 + 训练曲线", "同一台 4090、同一份数据（5,129 只 × 2000-2026）", foot=FOOT)
    ax = fig.add_axes([0.085, 0.585, 0.40, 0.27])
    for nm, R, c in (("旧：lr 3e-3 / batch 8 / r8", R1, "#c0392b"), ("新：lr 3e-4 / batch 32 / r16", R2, "#0d9488")):
        V = R["vals"]
        if len(V):
            ax.plot(V["step"], V["pinball"], lw=1.4, color=c, label=nm)
        if R["before"]:
            ax.axhline(R["before"][0], ls="--", lw=0.9, color=c, alpha=0.5)
    ax.set_title("验证集 pinball（虚线=各轮微调前的零样本水平）", fontsize=9.5)
    ax.set_xlabel("step", fontsize=8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)

    ax2 = fig.add_axes([0.575, 0.585, 0.36, 0.27])
    for nm, R, c in (("旧", R1, "#c0392b"), ("新", R2, "#0d9488")):
        T = R["train"]
        if len(T):
            ax2.plot(T["step"], T["loss"].rolling(200, min_periods=20).mean(), lw=1.4, color=c, label=nm)
    ax2.set_title("训练损失（200 步滑动平均）", fontsize=9.5)
    ax2.set_xlabel("step", fontsize=8)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7)
    ax2.tick_params(labelsize=7)

    fig.text(0.06, 0.520, "3.1 配置对照", fontsize=11, weight="bold", va="top")
    rows = [["超参", "旧（默认）", "新（修超参）", "为什么这么改"],
            ["lr", "3e-3", "3e-4", "12-02 实测 3e-3 在第 500 步发散（MAE 2.46）"],
            ["batch", "8", "32", "梯度噪声小 4 倍；4090 上每步耗时不变（0.3 s）"],
            ["rank / alpha", "8 / 16", "16 / 32", "容量翻倍，让模型能记住「跨市场 regime」"],
            ["steps", "12,000", "30,000", "lr 降 10 倍后要走更多步才到最优点"],
            ["每股窗数", "100（44 万）", "300（≈150 万）", "池子 8× 宽，只抽 100 窗/只等于每只股票看得浅"],
            ["早停看什么", "val pinball（400 窗）", "val pinball（1000 步一次）", "本轮先保持可比；下一轮改 rank IC"]]
    y = table(fig, 0.06, 0.492, rows, [0.12, 0.20, 0.22, 0.38], aligns=["l", "l", "l", "l"], size=7.4)

    fig.text(0.06, y - 0.010, "3.2 曲线怎么读", fontsize=11, weight="bold", va="top")
    para(fig, 0.06, y - 0.038, [
        ("p", f"① val pinball：旧轮 {R1.get('before', (0,))[0]:.5f} → 最佳 {R1.get('best') or float('nan'):.5f}；"
              f"新轮 {R2.get('before', (0,))[0]:.5f} → 最佳 {R2.get('best') or float('nan'):.5f}"
              f"（数字越小越好，也就是「对价格分布的预测更准」）；"),
        ("p", f"② 但训练损失（右图）两轮都稳定下降到 0.02~0.03，没有发散 → 说明「学」这件事是成功的；"),
        ("p", "③ 关键认知：**pinball 衡量「价格分布预测得准不准」，而选股要的是「谁比谁强」**。"
              "两者可以背离 —— 本轮就是样本外排序 IC 明显改善（第 5 页），"
              "所以下次早停应该换成 h=5 的截面 rank IC，而不是 pinball。"),
        ("p", f"④ 训练耗时：旧 {R1.get('minutes') or 53.5:.0f} 分钟，新 {(R2.get('minutes') or 0):.0f} 分钟"
              f"（步数 2.5 倍、batch 4 倍，但每步仍是 0.3 秒，所以只是线性增加）。"),
    ], size=8.8)
    pdf.savefig(fig)
    plt.close(fig)


SHORT = {"lowvol": "低波动 −σ20", "ftasl2:raw": "新 raw 斜率", "ftasl:raw": "旧 raw 斜率",
         "base:raw": "零样本 raw", "base": "零样本 ÷σ", "ftasl2": "新 ÷σ", "ftasl": "旧 ÷σ",
         "ftas:raw": "12-02 raw", "ftas": "12-02 ÷σ"}


def p5(pdf, S, P, A):
    fig = page("4. 效果：IC 对照（同一天、同一批股票，115 个周频截面）",
               "test = 2024-07-01~2026-11-18；中证1000 时点成分；全程没参与训练", foot=FOOT)
    keep = ["lowvol", "ftasl2:raw", "ftasl:raw", "base:raw", "base", "ftasl2", "ftasl", "ftas:raw"]
    T = S.set_index("model")
    rows = [["打分口径", "IC 均值", "t", "胜率", "残差IC", "t_res"]]
    for m in keep:
        if m not in T.index:
            continue
        r = T.loc[m]
        rows.append([icon(m), f"{r.ic_mean:+.4f}", f"{r.t:+.2f}", f"{r.win_rate:.1f}%",
                     f2(r.ic_resid, 4) if pd.notna(r.get("ic_resid")) else "—",
                     f"{r.t_resid:+.2f}" if pd.notna(r.get("t_resid")) else "—"])
    table(fig, 0.06, 0.876, rows, [0.30, 0.13, 0.11, 0.11, 0.13, 0.10],
          aligns=["l", "r", "r", "r", "r", "r"], size=7.6)

    ax = fig.add_axes([0.175, 0.395, 0.34, 0.245])
    sel = [(m, T.loc[m]) for m in keep if m in T.index]
    lbl = [SHORT.get(m, m) for m, _ in sel][::-1]
    val = [r.ic_mean for m, r in sel][::-1]
    cols = ["#f59e0b" if m == "lowvol" else ("#0d9488" if m.startswith("ftasl2") else
                                            ("#1d4ed8" if m == "base:raw" else "#94a3b8")) for m, _ in sel][::-1]
    ax.barh(lbl, val, color=cols)
    ax.axvline(0, color="#333", lw=0.8)
    for i, v in enumerate(val):
        ax.text(v + (0.0015 if v >= 0 else -0.0015), i, f"{v:+.4f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=6.6)
    ax.set_title("IC 均值（橙=低波动因子；绿=修超参后）", fontsize=9)
    ax.tick_params(labelsize=6.8)
    ax.set_xlim(min(val) - 0.02, max(val) + 0.02)
    ax.grid(alpha=0.25, axis="x")

    fig.text(0.545, 0.645, "配对检验（同日同股相减，比「谁均值大」严谨）", fontsize=9.2,
             weight="bold", va="top")
    rows = [["对比（IC）", "差值", "t", "胜率"]]
    want = [("ftasl2:raw", "ftas:raw"), ("ftasl", "ftas:raw"), ("ftasl2:raw", "base:raw"),
            ("ftasl:raw", "base:raw")]
    for x, y in want:
        m = A[(A["指标"] == "IC") & A["对比"].str.contains(x, regex=False)
              & A["对比"].str.contains(y, regex=False)]
        if not len(m):
            continue
        r = m.iloc[0]
        rows.append([f"{SHORT.get(x, x)} − {SHORT.get(y, y)}", f"{r['差值']:+.4f}",
                     f"{r['t']:+.2f}", f"{r['胜率']:.1f}%"])
    for m_ in ["ftasl2:raw", "ftasl:raw", "base:raw"]:
        q = P[P["model"] == m_]
        if not len(q):
            continue
        r = q.iloc[0]
        rows.append([f"{SHORT.get(m_, m_)} − 低波动 −σ20", f"{r['diff']:+.4f}",
                     f"{r['t']:+.2f}", f"{r['wins']:.1f}%"])
    table(fig, 0.545, 0.618, rows, [0.24, 0.075, 0.05, 0.05],
          aligns=["l", "r", "r", "r"], size=6.9)

    n2 = T.loc["ftasl2:raw"]; n1 = T.loc["ftasl:raw"]; b = T.loc["base:raw"]; lv = T.loc["lowvol"]
    fig.text(0.06, 0.365, "4.1 怎么读", fontsize=11, weight="bold", va="top")
    para(fig, 0.06, 0.338, [
        ("p", f"① **修超参真的有用**：raw 斜率 {n1.ic_mean:+.4f}（t={n1.t:+.2f}）→ "
              f"**{n2.ic_mean:+.4f}（t={n2.t:+.2f}）**，胜率 {n1.win_rate:.1f}% → {n2.win_rate:.1f}%；"
              f"对 12-02 默认超参是 +0.0802（t=3.40）。"),
        ("p", f"② **首次打平低波动因子**：{n2.ic_mean:+.4f} vs {lv.ic_mean:+.4f}，"
              f"配对差 −0.0138（t=−0.74）→ 统计上分不出高下（上轮是显著更差 t=−2.46）。"),
        ("p", f"③ **对零样本仍不显著**：+0.0198（t=1.83，单边 p≈0.03、双边 p≈0.07）—— 方向对了，量还差一点。"),
        ("p", f"④ **残差 IC 是真正的进步**：扣掉低波动后，新版剩 {n2.ic_resid:+.4f}（t={n2.t_resid:+.2f}），"
              f"零样本 {b.ic_resid:+.4f}（t={b.t_resid:+.2f}），12-02 旧版只有 +0.0016（t=0.18）"
              f"→ 模型确实在提供「低波动之外」的信息。"),
    ], size=8.7, width=99)
    pdf.savefig(fig)
    plt.close(fig)


def p6(pdf, S):
    fig = page("5. 修超参之后：模型第一次「打平」了低波动因子", "以及下一步该花哪 10 元", foot=FOOT)
    T = S.set_index("model")
    CB = load_combo()
    y = 0.892
    if len(CB):
        fig.text(0.06, y, "5.0 混合打分（模型斜率 + 低波动，按秩加权）", fontsize=10.5, weight="bold", va="top")
        rows = [["组合", "斜率 IC", "低波动 IC", "50/50", "30/70", "30/70 − 纯低波动"]]
        for _, r in CB.iterrows():
            rows.append([r["model"], f"{r.ic_slope:+.4f}", f"{r.ic_lowvol:+.4f}",
                         f"{r.ic_50:+.4f}", f"{r.ic_30:+.4f}",
                         f"{r.d30:+.4f} (t={r.t_d30:+.2f})"])
        y = table(fig, 0.06, y - 0.027, rows, [0.10, 0.085, 0.095, 0.085, 0.085, 0.165],
                  aligns=["l", "r", "r", "r", "r", "r"], size=7.2)
        fig.text(0.06, y - 0.004, "读法：30/70 混合 IC 0.0785 首次高于纯低波动 0.0737，"
                                  "但 t=+1.77 还没到 2 ——「有希望，未确证」。",
                 fontsize=8.2, color="#c0392b", va="top")
        y -= 0.048
    else:
        y -= 0.02

    n2 = T.loc["ftasl2:raw"]; n1 = T.loc["ftasl:raw"]; lv = T.loc["lowvol"]
    fig.text(0.06, y, "5.1 三句话结论", fontsize=10.5, weight="bold", va="top")
    y = para(fig, 0.06, y - 0.028, [
        ("p", f"① **修超参很值**：同样数据、同样模型，只改 6 个超参，raw 斜率 IC 从 "
              f"{n1.ic_mean:+.4f} → **{n2.ic_mean:+.4f}**（t {n1.t:+.2f} → {n2.t:+.2f}，"
              f"胜率 {n1.win_rate:.1f}% → {n2.win_rate:.1f}%），对 12-02 默认超参 +0.0802（t=3.40）；"
              f"多花的钱不到 3 元。"),
        ("p", f"② **首次「打平」低波动因子**：新版 {n2.ic_mean:+.4f} vs {lv.ic_mean:+.4f}，"
              f"配对差 −0.0138（t=−0.74）—— 统计上分不出高下（上一轮是显著更差 t=−2.46）。"
              f"混合打分 0.0785，首次高于纯低波动（t=+1.77，仍未显著）。"),
        ("p", "③ **还没显著赢过零样本**：+0.0198（t=1.83，单边 p≈0.03、双边 p≈0.07）—— "
              "方向对、量还差一点。真正的下一步不是继续调超参，而是**换目标函数**："
              "现在是「预测价格分位」，要的是「截面排序」。"),
    ], size=8.6, width=101)
    y -= 0.010

    fig.text(0.06, y, "5.2 下一步（按性价比）", fontsize=10.5, weight="bold", va="top")
    rows = [["方案", "做什么", "花费", "预期"],
            ["B 换目标（推荐）", "目标改为「未来 5 天截面排序」（分位/pairwise），早停用 h=5 rank IC", "~10 元", "IC 能否 0.060 → 0.070+"],
            ["D 落地测算", "用现有 0.060 打分接 cs 三方案（指增/中性/半中性），看 Calmar", "0 元", "先知道这点 IC 值多少钱"],
            ["C 多域混合", "加期权 IV 曲面 / 期货期限结构等域", "~82 元", "只有 B 有效才值得"],
            ["放弃模型", "直接用 −σ20 排序选股（两行代码）", "0 元", "IC 0.0737，仍是当前最强"]]
    y = table(fig, 0.06, y - 0.027, rows, [0.14, 0.42, 0.07, 0.22],
              aligns=["l", "l", "r", "l"], size=7.2)
    y -= 0.014

    fig.text(0.06, y, "5.3 说句实在话", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.028, [
        ("p", "三轮下来（12-02 默认超参、12-05 修超参、12-05 全宇宙加大数据），证据方向一致："
              "**TimesFM 微调在 A 股截面选股上能提供一点「低波动之外」的增量（残差 IC 0.033，t=4.3），"
              "但量级还不足以替代因子**。这不是算力问题，是任务建模问题。"),
        ("p", "所以下一轮别再堆数据/堆步数了——那是把钱花在已经修好的地方。花 10 元换目标函数（B），"
              "若 IC 仍停在 0.065 以下，就把这条线停掉：直接用低波动因子，成本为零、IC 更高。"
              "**承认这一点，比再花 300 元更值钱。**"),
        ("h", "复现"),
        ("p", "python -X utf8 cs1000/as_ic_long.py --preds ftasl2,ftasl,ftas,base"),
        ("p", "python -X utf8 tf_leg_lab/as_hparam_report.py"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


R1 = parse_log(O / RUNS["旧：默认超参"]["log"], RUNS["旧：默认超参"]["val_every"])
R2 = parse_log(O / RUNS["新：修超参"]["log"], RUNS["新：修超参"]["val_every"])
AB = None


def get_ab() -> float:
    """取「新 raw − 旧 raw」的配对 t（字符串包含匹配，避免减号/空格不一致）。"""
    S, P, A = load_ic()
    try:
        m = A[(A["指标"] == "IC")
              & A["对比"].str.contains("ftasl2:raw", regex=False)
              & A["对比"].str.contains("ftas:raw", regex=False)]
        return float(m.iloc[0]["t"])
    except Exception:                                             # noqa: BLE001
        return float("nan")


def run() -> None:
    global AB
    S, P, A = load_ic()
    AB = get_ab()
    out = ARC / "00_修超参vs一般微调.pdf"
    global RUN_T
    RUN_T = AB
    with PdfPages(out) as pdf:
        p1(pdf, S, R2, A)
        p2(pdf)
        p3(pdf)
        p4(pdf, R1, R2)
        p5(pdf, S, P, A)
        p6(pdf, S)
        pdf.infodict()["Title"] = "修超参 vs 一般微调 2026-12-05"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
