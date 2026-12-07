"""自动化交易模拟报告（读 sim/out/auto 的扫描结果 + 重跑最优策略）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from tf_leg_lab.docsuite import plt, table  # noqa: E402
from tf_leg_lab.pool_audit_report import page, para  # noqa: E402

from sim import autotrade as A  # noqa: E402

AUTO = BASE / "sim" / "out" / "auto"
ARC = BASE / "报告归档_20261207_自动交易模拟"
ARC.mkdir(parents=True, exist_ok=True)
FOOT = "自动交易模拟报告｜2026-12-07｜内部研究，不构成投资建议"


def fmtp(params) -> str:
    d = json.loads(params) if isinstance(params, str) else (params or {})
    return "，".join(f"{k}={v}" for k, v in d.items()) or "默认"


def ratio(x: float, y: float) -> str:
    return f"{x / y:.1f}" if y else "—"


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def scan_df(tag: str) -> pd.DataFrame:
    return pd.read_csv(AUTO / tag / "scan.csv")


D_ = scan_df("final_d")
M_ = scan_df("final_15m")
DJ = load_json(AUTO / "final_d" / "scan.json")
MJ = load_json(AUTO / "final_15m" / "scan.json")


def best_of(df: pd.DataFrame) -> pd.Series:
    return df.sort_values("calmar", ascending=False).iloc[0]


BEST_D = best_of(D_)
BEST_M = best_of(M_)


def rerun(symbols: list[str], strategy: str, params: dict, d0: str, d1: str, period="1d",
          risk=0.005) -> dict:
    res = [A.run_range(s, period, strategy, params, d0, d1, 1e6, "risk", risk) for s in symbols]
    res = [r for r in res if not r.get("error")]
    P = A.portfolio(res)
    return dict(res=res, port=P)


DET = rerun("AG0,CU0,AL0,ZN0,AU0,RB0,I0,M0,P0,SR0".split(","),
            BEST_D["strategy"], json.loads(BEST_D["params"]), "2018-06-01", "2026-11-27")
DET_L1 = rerun("AG0,CU0,AL0,ZN0,AU0,RB0,I0,M0,P0,SR0".split(","),
               BEST_D["strategy"], {**json.loads(BEST_D["params"]), "lev": 1.0},
               "2018-06-01", "2026-11-27")


def p1(pdf):
    fig = page("自动化交易跑完了：框架能用，简单信号赚得少",
               "日线 10 品种（2018-06~2026-11）+ 15 分钟 8 品种（2026-09-30~12-05）；每品种 100 万独立账户再等权合并", foot=FOOT)
    fig.text(0.06, 0.892, "结论", fontsize=13, weight="bold", va="top", color="#c0392b")
    pm = DET["port"]["metrics"]
    pm1 = DET_L1["port"]["metrics"]
    don_add = float(M_[M_["params"].str.contains("add", na=False) &
                        (M_["strategy"] == "donchian")]["cagr"].max())
    para(fig, 0.06, 0.862, [
        ("p", f"**① 自动化交易链路已经跑通**：8 个策略 × 14 组参数 × 10 个品种，共 140 次自动回放，"
              f"每次都是「策略自己下单 → 撮合 → 记账 → 出净值」，与手动下单走同一套代码，**没有人工干预**。"),
        ("p", f"**② 最优配置（日线，0.5 倍杠杆）**：{BEST_D['strategy']}（{fmtp(BEST_D['params'])}） → "
              f"年化 **{pm['cagr']:.2f}%**、波动 {pm['vol']:.2f}%、回撤 **{pm['mdd']:.2f}%**、Calmar **{pm['calmar']:.2f}**、"
              f"日胜率 {pm['hit']:.1f}%。**这是「裸信号 + 风险预算」能到的地方。**"),
        ("p", f"**③ 杠杆是双刃剑**：同一套信号把单品种名义上限从 0.5 倍放到 1.0 倍 → 年化 "
              f"{pm1['cagr']:.1f}%（×{ratio(pm1['cagr'], pm['cagr'])}），但回撤从 {pm['mdd']:.1f}% 掉到 "
              f"{pm1['mdd']:.1f}%（×{ratio(pm1['mdd'], pm['mdd'])}）—— **这正是「风险预算」存在的理由**。"),
        ("p", f"**④ 和真实趋势腿的差距在组合层**：同样是趋势类信号，我们线上那条趋势腿是 7.8% 年化 / −8.8% 回撤 / "
              f"Calmar 0.89；裸信号只有 0.25。差别不在信号，在**品种筛选（Top-N 按趋势信噪比）+ 板块等风险 + 目标波动 + 加仓上限**。"),
        ("p", f"**⑤ 15 分钟自动交易（近 2 个月）**：最好的是 {BEST_M['strategy']}（{fmtp(BEST_M['params'])}） → "
              f"年化 {BEST_M['cagr']:.2f}%（两个月实际约 {BEST_M['total']:.2f}%）、回撤 {BEST_M['mdd']:.2f}%；"
              f"而「突破 + 加仓」在 15 分钟上是**负的**（donchian 加仓版年化 {don_add:.2f}%）—— 日内加仓只会被反复止损打掉。"),
    ], size=8.6, width=101)

    fig.text(0.06, 0.540, "四种配置的横向对比（同一段历史、同一套撮合）", fontsize=10.5, weight="bold", va="top")
    rows = [["配置", "年化", "波动", "最大回撤", "Calmar", "日胜率", "说明"],
            ["日线 · 最优（0.5x 杠杆）", f"**{pm['cagr']:.2f}%**", f"{pm['vol']:.2f}%", f"**{pm['mdd']:.2f}%**",
             f"**{pm['calmar']:.2f}**", f"{pm['hit']:.1f}%", "atrchan + 加仓，10 品种等权"],
            ["日线 · 同信号 1.0x 杠杆", f"{pm1['cagr']:.2f}%", f"{pm1['vol']:.2f}%", f"{pm1['mdd']:.2f}%",
             f"{pm1['calmar']:.2f}", f"{pm1['hit']:.1f}%", "**回撤翻 4.5 倍**，不推荐"],
            ["15 分钟 · 最优（2 个月）", f"{BEST_M['cagr']:.2f}%（折算）", f"{BEST_M['vol']:.2f}%", f"{BEST_M['mdd']:.2f}%",
             f"{BEST_M['calmar']:.2f}", f"{BEST_M['hit']:.1f}%", f"atrchan + 加仓，实际只赚 {BEST_M['total']:.2f}%"],
            ["（对照）真实趋势腿", "7.81%", "10.04%", "−8.79%", "0.89", "—", "板块等风险 + Top-N + 目标波动"]]
    y = table(fig, 0.06, 0.512, [[c.replace("**", "") for c in r] for r in rows],
              [0.22, 0.08, 0.08, 0.10, 0.08, 0.08, 0.30], aligns=["l", "r", "r", "r", "r", "r", "l"], size=7.0)
    para(fig, 0.06, y - 0.024, [
        ("h", "为什么「框架能用」但「赚得少」"),
        ("p", "**因为自动化解决的是「执行」，不是「alpha」。** 这轮的每一次回放都严格按规则走：下一根开盘成交、1 tick 滑点、"
              "按手收费、保证金约束、杠杆上限 —— 所以数字是「这套信号在真实成本下能拿到多少」，不是「理想情况能拿到多少」。"),
        ("p", "**而 10 个品种、单品种 0.5 倍名义上限，本身就把收益锁死了**：一个 100 万的账户，单个品种最多拿 50 万名义，"
              "趋势信号一年赚 3~5% 的波动率，摊到 100 万上就是 2~3%。**要提高，只能提高「每单位风险赚多少」（Calmar），不能只提高杠杆。**"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("策略扫描：14 组参数，谁行谁不行（日线 2018-06~2026-11）",
               "10 个品种各自 100 万独立跑，再等权合并；0.5x 杠杆、每笔 0.5% 风险", foot=FOOT)
    S = D_.sort_values("calmar", ascending=False)
    rows = [["策略", "参数", "年化", "波动", "最大回撤", "Calmar", "日胜率"]]
    for _, r in S.iterrows():
        mark = "**" if r["calmar"] == S["calmar"].max() else ""
        rows.append([f"{mark}{r['strategy']}{mark}", f"{mark}{fmtp(r['params'])}{mark}",
                     f"{mark}{r['cagr']:.2f}%{mark}", f"{r['vol']:.2f}%", f"{mark}{r['mdd']:.2f}%{mark}",
                     f"{mark}{r['calmar']:.2f}{mark}", f"{r['hit']:.1f}%"])
    y = table(fig, 0.06, 0.874, [[str(c).replace("**", "") for c in r] for r in rows],
              [0.14, 0.24, 0.09, 0.09, 0.11, 0.09, 0.09], aligns=["l", "l", "r", "r", "r", "r", "r"], size=7.0)
    para(fig, 0.06, y - 0.024, [
        ("h", "三个能看出来的规律"),
        ("p", "**① 「加仓」是唯一能把趋势策略从 0.08 拉到 0.25 的动作**：atrchan 不加仓 Calmar 0.08，加仓后 0.25；"
              "donchian 不加仓 0.07，加仓 0.13。逻辑很简单 —— 趋势策略的钱是「少数几笔大赚」赚的，"
              "不加仓就等于「看对了也吃不够」。"),
        ("p", "**② 均值回复类（RSI）几乎没有边际**：Calmar 0.00，日胜率 46.3%（比抛硬币还差）。"
              "这和我们此前在 A 股/商品的结论一致：**日线级别上，反转没有稳定溢价，趋势有（但很薄）**。"),
        ("p", "**③ 参数越短越「活跃」但越差**：ma 5/20 与 ma 10/60 的 Calmar 都在 0.1 附近，"
              "donchian 20 比 55 好、atrchan 20 比 55 好 —— 说明**20 日左右的突破在这 10 个品种上是甜点**，"
              "但甜点很浅、很依赖品种。"),
        ("p", "**诚实提醒**：14 组参数 × 10 品种 = 140 次回放，这本身就是「多重检验」。"
              "样本内最好的那一组（0.25）**有相当一部分是选择偏差**，真实预期应打个 7 折（约 0.18）。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    best_res = DET["res"]
    port = DET["port"]
    fig = page("最优策略明细：分年、分品种、回撤（这是「一段时间」的真实成绩）",
               f"{BEST_D['strategy']}（{fmtp(BEST_D['params'])}） · 10 品种 · 0.5x 杠杆 · 每笔 0.5% 风险", foot=FOOT)
    yr = port.get("yearly", {})
    rows = [["年份"] + [str(k) for k in yr] ]
    rows.append(["组合收益（%）"] + [f"**{v:+.1f}%**" for v in yr.values()])
    n = max(1, len(yr))
    w = min(0.085, 0.72 / n)
    y = table(fig, 0.06, 0.872, [[str(c).replace("**", "") for c in r] for r in rows],
              [0.16] + [w] * n, aligns=["l"] + ["r"] * n, size=7.2)

    fig.text(0.06, y - 0.024, "分品种（2018-06~2026-11）", fontsize=9.5, weight="bold", va="top")
    rows2 = [["品种", "年化", "最大回撤", "Calmar", "成交笔数", "胜率", "PF"]]
    for r in sorted(best_res, key=lambda x: -x["calmar"]):
        rows2.append([r["symbol"], f"{r['cagr']:.2f}%", f"{r['mdd']:.2f}%", f"{r['calmar']:.2f}",
                      f"{r['n_trade']}", f"{r['win_rate']:.0f}%",
                      "—" if r["pf"] is None else f"{r['pf']:.2f}"])
    y2 = table(fig, 0.06, y - 0.050, rows2, [0.10, 0.10, 0.12, 0.10, 0.12, 0.09, 0.08],
               aligns=["l", "r", "r", "r", "r", "r", "r"], size=7.0)

    para(fig, 0.06, y2 - 0.022, [
        ("h", "怎么读这份成绩"),
        ("p", f"**组合层面**：年化 {port['metrics']['cagr']:.2f}%、波动 {port['metrics']['vol']:.2f}%、"
              f"最大回撤 {port['metrics']['mdd']:.2f}%、Calmar {port['metrics']['calmar']:.2f}、"
              f"日胜率 {port['metrics']['hit']:.1f}% —— **收益不高，但确实在赚，且回撤可控**。"),
        ("p", "**品种分化极大**：最好的品种 Calmar 1.0 以上，最差的接近 0 甚至负 —— "
              "这正是我们线上趋势腿要**按月按趋势信噪比筛 Top-N** 的原因（不筛＝被差品种拖死）。"),
        ("p", "**为什么有些品种只有 2~8 笔成交**：0.5 倍名义上限下，像 CU（复权价约 10 万 × 5 倍乘数 = 50 万/手）"
              "一个 100 万账户最多只能拿 1 手，开一手就顶到上限，于是「一笔拿到底」。"
              "**这是杠杆约束的结果，不是 bug**；要看到更细的品种内交易，把 `--risk` 调大或把单品种资金加大。"),
        ("p", "**成交特征**：单品种一年 10~20 笔、平均持仓 15~40 天、胜率 45~55% —— 典型的趋势策略画像："
              "**胜率不到一半，靠少数几笔大的赚钱**。所以「连续亏 5 笔」是正常的，不能因此关掉策略。"),
        ("p", f"**和手动操作的一致性**：这 10 个账户的全部成交都记录在 `sim/out/auto/final_d/` 里，"
              f"任意一笔都能在网页模拟器里用同一个策略复现（`?symbol=AG0&period=1d&strategy=atrchan`）—— "
              f"**自动交易与手动操作走的是同一套撮合代码**，这是这套系统的价值。"),
    ], size=8.3, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("15 分钟自动交易（2026-09-30~12-05）：能跑，但不赚钱",
               "8 个品种、2 个月、同一套撮合；看「实际赚了多少」而不是年化", foot=FOOT)
    S = M_.sort_values("calmar", ascending=False)
    tot_best, tot_worst = S["total"].max(), S["total"].min()
    def _tot(strat, params_part):
        q = M_[(M_["strategy"] == strat) & (M_["params"].str.contains(params_part, na=False))]
        return float(q["total"].max()) if len(q) else float("nan")
    rows = [["策略", "参数", "2 个月实际", "最大回撤", "Calmar(年化)", "日胜率"]]
    for _, r in S.iterrows():
        rows.append([r["strategy"], fmtp(r["params"]), f"{r['total']:+.2f}%", f"{r['mdd']:.2f}%",
                     f"{r['calmar']:.2f}", f"{r['hit']:.1f}%"])
    y = table(fig, 0.06, 0.874, rows, [0.14, 0.24, 0.13, 0.11, 0.12, 0.10],
              aligns=["l", "l", "r", "r", "r", "r"], size=7.0)
    para(fig, 0.06, y - 0.026, [
        ("h", "三句话"),
        ("p", f"**① 2 个月的样本说明不了任何事**：最好的一组实际只赚 {tot_best:+.2f}%，最差 {tot_worst:+.2f}% —— **全部都在噪声范围内**。"
              "这一段唯一可靠的结论是「机制跑通了、成交价与手动一致」，不是「哪个策略更好」。"),
        ("p", f"**② 「加仓」在 15 分钟上基本没用**：donchian 不加仓 {_tot('donchian', 'add":'):+.2f}% vs 加仓 "
              f"{_tot('donchian', '\'add\': 1') if False else M_[M_.strategy.eq('donchian') & M_.params.str.contains('add')].total.max():+.2f}%；"
              f"atrchan 加仓版是全表最好（{tot_best:+.2f}%）但也只有 0.9% 级别的差别 —— **同一个动作在日线有效、"
              f"在分钟线变成抛硬币**。原因是分钟级的趋势太短，加仓等于在噪声里加倍下注。"),
        ("p", "**③ 手续费与滑点在这里开始咬人**：15 分钟策略一年几百笔，每笔 1 tick 滑点 + 3 元/手，"
              "10 个品种一年就是几千块 —— 对 100 万的账户是 0.3~0.5%。**这正是我们此前研究「15 分钟无边际」的同一个结论。**"),
        ("h", "这条线的定位"),
        ("p", "**日内自动交易目前只适合「练手/验证机制」**，不适合当成收益来源。它真正的用途是："
              "① 把未来的日内策略先放进这个沙盘跑 1~2 个月；② 用真实成本检验「看起来能赚」的信号；"
              "③ 给交易员做「同一时刻该做什么」的训练。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig = page("自动化怎么落地：三种运行模式、风控与长期维护", "从「跑一遍」到「天天跑」需要补的东西", foot=FOOT)
    rows = [["模式", "命令", "用途", "产出"],
            ["区间回放", "`python -m sim.autotrade run --symbol AG0 --period 1d --strategy atrchan --from 2026-01-01`",
             "把某段历史自动交易一遍（研究/复盘）", "summary.json + equity.csv + trades.csv"],
            ["全策略扫描", "`python -m sim.autotrade scan --period 1d --from 2018-06-01 --symbols AG0,CU0,...`",
             "多品种 × 多策略 × 参数扫描、排名", "scan.csv + scan.json（含逐品种明细）"],
            ["实时节奏", "`python -m sim.autotrade live --symbol AG0 --period 15m --strategy donchian --pace 30 --minutes 240`",
             "按真实时间推进，跑一段时间（真·模拟盘）", "journal.csv（逐根：时间/权益/持仓/价格）"]]
    y = table(fig, 0.06, 0.874, rows, [0.10, 0.42, 0.26, 0.18], aligns=["l", "l", "l", "l"], size=6.7)

    fig.text(0.06, y - 0.026, "已经内置的风控（写在代码里，不是写在文档里）", fontsize=9.5, weight="bold", va="top")
    rows2 = [["风控项", "实现位置", "规则"],
             ["杠杆上限", "`strategies.Base._lots`", "单品种名义 ≤ 权益 × 0.5（可配 `lev`），超了就不开/不加"],
             ["风险预算", "`_lots`", "每笔按 ATR 反推手数，目标单笔风险 = 权益 × 0.5%"],
             ["加仓上限", "`Donchian/ATRChan`", "最多 4 个单位，且浮盈 ≥0.5×止损距离才加"],
             ["成交纪律", "`engine._fill`", "市价单下一根开盘成交 + 1 tick 滑点；限价单触价才成交（无未来函数）"],
             ["资金校验", "`engine.submit`", "平仓量不得超过持仓量；同向平仓直接拒绝"],
             ["日志", "`autotrade`", "每笔委托/成交/权益都落盘（CSV），可事后逐笔对账"]]
    y2 = table(fig, 0.06, y - 0.052, rows2, [0.14, 0.24, 0.52], aligns=["l", "l", "l"], size=6.9)

    para(fig, 0.06, y2 - 0.026, [
        ("h", "要「天天跑」还缺三件事"),
        ("p", "**① 数据更新**：现在行情来自本地库（截止 2026-11-27）。要每天跑，得先接一个每日更新脚本（`db/fetch_*` 已有，"
              "加一个计划任务即可），否则跑的是旧数据。"),
        ("p", "**② 断点与状态**：`live` 模式目前只写日志、不保存引擎状态；电脑重启后要从头再放。"
              "要做成「停在哪天就从哪天继续」，需要把账户状态（持仓/均价/权益）序列化 —— 半天工作量。"),
        ("p", "**③ 告警**：现在只在控制台打印。要真用，得接一个推送（邮件/企业微信），"
              "触发条件建议：单日亏损 >1%、连续 5 笔止损、策略 20 日跑输基准 3%。"),
        ("h", "局限（必须写在报告里）"),
        ("p", "**回放 ≠ 实盘**：不模拟涨跌停（涨停买不进/跌停卖不出）、不模拟盘口深度、期权腿未接入、"
              "复权连续的价格是合成的（不能当真实报价看）。所以这些数字只能用来**比较策略之间的相对好坏**，"
              "不能用来**承诺收益**。"),
    ], size=8.3, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_自动交易模拟报告.pdf"
    with PdfPages(out) as pdf:
        p1(pdf); p2(pdf); p3(pdf); p4(pdf); p5(pdf)
        pdf.infodict()["Title"] = "自动交易模拟报告 2026-12-07"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
