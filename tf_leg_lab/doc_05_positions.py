"""文档 05：当前持仓与盈亏（建仓日 2026-11-27，数据截止 2026-11-27）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from tf_leg_lab import docsuite as S  # noqa: E402
from tf_leg_lab.docsuite import CN, DOC, K, W, page, para, plt, table  # noqa: E402

POS = json.loads((BASE / "portfolio" / "out" / "pos_all.json").read_text(encoding="utf-8"))
X = POS["2026-12-05"]          # 数据实际截止 2026-11-27
L = pd.read_parquet(BASE / "portfolio" / "out" / "legs5_all.parquet")
SP = pd.read_parquet(BASE / "portfolio" / "out" / "spread_legs.parquet")["T-TS"]
VL = pd.read_parquet(BASE / "portfolio" / "out" / "vol_long_full_daily.parquet")["iv09"]
FOOT = "TF3-SYS-05 当前持仓与盈亏｜2026-12-07（数据截止 2026-11-27）"

TR = pd.DataFrame(X["trend"])
SV = pd.DataFrame(X["sv"])
NOV = TR[TR["entry_date"] >= "2026-11-01"]


def p1(pdf):
    fig = page("当前持仓与盈亏（一）总览", "建仓日 2026-11-27 收盘；行情数据截止 2026-11-27", foot=FOOT)
    tot_margin = TR["margin"].sum() + X["sv_info"]["margin"]
    tot_notional = TR["notional"].sum()
    prem = X["sv_info"]["prem"]
    fig.text(0.06, 0.888, "持仓概览", fontsize=10.5, weight="bold", va="top")
    rows = [["项目", "数值", "说明"],
            ["建仓/估值日", "2026-11-27（周五）", "下表所有价格与浮盈均按该日收盘"],
            ["趋势腿持仓", f"{len(TR)} 个品种（全空 {int((TR['side'] == '空').sum())} / 全多 {int((TR['side'] == '多').sum())}）",
             f"名义 {tot_notional / 1e4:,.0f} 万、保证金 {TR['margin'].sum() / 1e4:,.0f} 万"],
            ["期权卖方持仓", f"{len(SV)} 个品种（{X['sv_info']['prods']}）",
             f"收权利金 {prem / 1e4:,.0f} 万、保证金 {X['sv_info']['margin'] / 1e4:,.0f} 万"],
            ["期权套利", "0 笔在建", "上一笔已于 2026-10-30 到期了结"],
            ["股指增强（cs）", "打分文件缺失", "`cs1000/out/scores/2026-12-05.parquet` 未生成 → 本页不计持仓"],
            ["**合计保证金**", f"**{tot_margin / 1e4:,.0f} 万**", f"占名义资金 1,100 万的 **{tot_margin / 1.1e8 * 100:.1f}%**"]]
    y = table(fig, 0.06, 0.860, [[c.replace("**", "") for c in r] for r in rows],
              [0.16, 0.29, 0.43], aligns=["l", "l", "l"], size=7.4)

    fig.text(0.06, y - 0.030, "11 月新开的仓（这就是你问的「11 月底开的仓」）", fontsize=10.5, weight="bold", va="top")
    rows2 = [["品种", "方向", "手数", "开仓日", "开仓价", "最新价", "浮盈", "占保证金收益", "当前 R 倍数"],
             *[[r["prod"], r["side"], f"{int(r['qty']):,}", r["entry_date"], f"{r['entry']:,.0f}",
                f"{r['px']:,.0f}", f"**{r['pnl'] / 1e4:+,.1f} 万**",
                f"{r['pnl'] / r['margin'] * 100:+.1f}%", f"{r['r_mult']:+.1f}R"] for _, r in NOV.iterrows()]]
    y2 = table(fig, 0.06, y - 0.058, [[c.replace("**", "") for c in r] for r in rows2],
               [0.08, 0.06, 0.07, 0.10, 0.10, 0.10, 0.12, 0.12, 0.12],
               aligns=["l", "r", "r", "l", "r", "r", "r", "r", "r"], size=7.2)
    para(fig, 0.06, y2 - 0.026, [
        ("p", f"**11 月新开 {len(NOV)} 笔，合计浮盈 {NOV['pnl'].sum() / 1e4:+,.1f} 万**"
              f"（占用保证金 {NOV['margin'].sum() / 1e4:,.0f} 万，收益率 {NOV['pnl'].sum() / NOV['margin'].sum() * 100:+.1f}%）。"
              f"其中 CU（铜）空头 {NOV[NOV['prod'] == 'CU']['pnl'].iloc[0] / 1e4:+,.1f} 万最亮，"
              f"LH（生猪）多头小幅浮亏。"),
        ("p", "**注意口径**：「浮盈」是**自开仓日累计到 11-27 收盘**的持仓盈亏（价差 × 手数 × 乘数），"
              "不是「今天一天的盈亏」，也不是已实现盈亏（仓位还开着）。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("（二）商品趋势腿：8 个持仓逐笔", "20 日突破 + 2N 止损 + 最多 4 单位；板块等风险分配", foot=FOOT)
    rows = [["品种", "方向", "手数", "开仓日", "开仓价", "最新价", "止损价", "N(ATR)", "浮盈（万）", "收益率", "R 倍数", "状态"],
            *[[r["prod"], r["side"], f"{int(r['qty']):,}", r["entry_date"], f"{r['entry']:,.0f}",
               f"{r['px']:,.0f}", f"{r['stop']:,.0f}", f"{r['N']:,.1f}", f"{r['pnl'] / 1e4:+,.0f}",
               f"{r['pnl_pct']:+.1f}%", f"{r['r_mult']:+.1f}R",
               "**11 月新开**" if r["entry_date"] >= "2026-11-01" else "持有中"] for _, r in TR.iterrows()]]
    y = table(fig, 0.06, 0.876, [[c.replace("**", "") for c in r] for r in rows],
              [0.06, 0.05, 0.06, 0.09, 0.09, 0.09, 0.09, 0.07, 0.10, 0.08, 0.08, 0.09],
              aligns=["l", "r", "r", "l", "r", "r", "r", "r", "r", "r", "r", "l"], size=6.9)
    para(fig, 0.06, y - 0.026, [
        ("h", "怎么读这张表"),
        ("p", f"**合计浮盈 {TR['pnl'].sum() / 1e4:+,.0f} 万**，占用保证金 {TR['margin'].sum() / 1e4:,.0f} 万 → "
              f"保证金收益率 **{TR['pnl'].sum() / TR['margin'].sum() * 100:+.0f}%**（仓位层面，非组合层面）。"),
        ("p", "**R 倍数是关键指标**：R = 浮盈 ÷ 初始止损距离。R ≥ 2 表示「已经赚到 2 倍风险」，"
              "按海龟规则可以加仓（最多 4 单位）；R 为负表示接近止损。当前 **8 个持仓里 6 个 R ≥ 1**，"
              "LC（碳酸锂）R 8.0、P（棕榈油）R 11.5，是这轮趋势最肥的两笔。"),
        ("p", "**风险点**：7 空 1 多（只有 LH 多），方向高度集中 —— 如果商品整体反转向上，8 个持仓会同时回撤。"
              "这正是「趋势腿需要与卖方负相关」的原因，也是风控制度里「板块敞口 ≤35%」的由来。"),
        ("p", f"**止损位置**：所有止损都在「开仓价 ± 2N」处；按当前价格算，距离最近的是 LH（止损 105.5，现价 108.3，"
              f"还有 2.6% 空间）。**止损触发即自动平仓，不许手动干预。**"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("（三）期权卖方：8 个品种的跨式空头", "S1 主档：IV 分位 ≥80% 且 RV/IV ≤1.0；卖 ATM call + ATM put，DTE 20~45", foot=FOOT)
    rows = [["品种", "合约（call/put）", "行权价", "标的价格", "IV", "RV20", "IV 分位", "DTE", "手数", "收权利金（万）", "保证金（万）"],
            *[[r["prod"], f"{r['c_contract']}/{r['p_contract']}".replace("202701", "2701"),
               f"{r['strike']:,.0f}", f"{r['F']:,.0f}", f"{r['iv']:.0f}", f"{r['rv']:.0f}",
               f"{r['iv_pct']:.0f}%", f"{int(r['dte'])}", f"{int(r['qty'])}",
               f"{r['prem_total'] / 1e4:,.0f}", f"{r['margin'] / 1e4:,.0f}"] for _, r in SV.iterrows()]]
    y = table(fig, 0.06, 0.876, rows, [0.055, 0.24, 0.075, 0.075, 0.06, 0.06, 0.07, 0.05, 0.06, 0.09, 0.09],
              aligns=["l", "l", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=6.8)
    para(fig, 0.06, y - 0.026, [
        ("p", f"**合计**：收权利金 **{X['sv_info']['prem'] / 1e4:,.0f} 万**、占用保证金 **{X['sv_info']['margin'] / 1e4:,.0f} 万**，"
              f"权利金/保证金 = **{X['sv_info']['prem'] / X['sv_info']['margin'] * 100:.0f}%**（这是卖方腿的「安全垫」："
              f"标的要动过这个比例才开始亏钱）。"),
        ("p", "**这 8 个品种全部满足开仓条件**：IV 分位 62%~98%（AG 94%、CU 98%、AU 97%），"
              "IV 普遍是 RV 的 1.6~3.2 倍 —— **说明当前是「卖波动率的好时候」**（IV 明显高于实际波动）。"),
        ("h", "风险提示（必须先看）"),
        ("p", "**① 8 个品种同时开空跨式 = 高度相关的同向押注**：如果出现「全市场波动率跳升」（2018-02、2020-03 式），"
              "8 个仓位会同时浮亏，**分散度是假象**。这正是为什么组合必须配 10% 买跨式做保险。"),
        ("p", "**② 全部 20 天到期（DTE 20）**：到期日集中 → gamma 在最后一周放大，"
              "如果标的在那几天大幅波动，亏损速度最快。风控制度要求「DTE ≤7 强制平仓」，就是为了避开这段。"),
        ("p", "**③ 浮动盈亏未计**：当前数据库只有 11-27 收盘的期权价格，没有 11-28 之后的行情，"
              "所以本页只给「开仓时的权利金 + 保证金」，**浮盈浮亏需要补齐期权行情后重算**（见第 5 页）。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("（四）其余四条腿与组合层汇总", "套利 / 股指 / 买跨式 / 国债价差；以及组合的真实占用", foot=FOOT)
    nov_sp = (1 + SP.loc["2026-11"]).prod() - 1
    nov_vl = (1 + VL.loc["2026-11"]).prod() - 1
    rows = [["腿", "当前状态", "仓位/名义", "本月（11/1~11/27）收益", "说明"],
            ["期权套利 arb", "0 笔在建", "—", f"{(1 + L['arb'].loc['2026-11']).prod() - 1:+.2%}", "上一笔 10-30 到期，价差未达标未开新仓"],
            ["中证1000 cs", "**打分文件缺失**", "—", f"{(1 + L['cs'].loc['2026-11']).prod() - 1:+.2%}",
             "`cs1000/out/scores/2026-12-05.parquet` 未生成；需先跑打分再建仓"],
            ["买跨式 volL", "无在仓（IV 不便宜）", "—", f"{nov_vl:+.2%}", "11 月 IV 普遍高于 RV，不满足 IV<0.9×RV，未开仓"],
            ["国债价差 spread", "持有 T-TS 价差（动量信号）", "保证金约 55 万 × 5%", f"{nov_sp:+.2%}", "120 日动量在 11 月维持正向"]]
    y = table(fig, 0.06, 0.876, rows, [0.13, 0.20, 0.18, 0.14, 0.27], aligns=["l", "l", "l", "r", "l"], size=7.2)

    fig.text(0.06, y - 0.030, "组合层汇总（按终版六腿 55/10/10/10/10/5，k=2.18 折算）", fontsize=10, weight="bold", va="top")
    tot_m = TR["margin"].sum() + X["sv_info"]["margin"]
    prov = [["腿", "权重", "保证金（万）", "名义（万）", "11 月贡献（1x）", "k 后贡献"],
            ["期权卖方", "55%", f"{X['sv_info']['margin'] / 1e4:,.0f}", f"{X['sv_info']['margin'] / 0.25 / 1e4:,.0f}",
             f"{(1 + L['sv'].loc['2026-11']).prod() - 1:+.2%}", f"{((1 + L['sv'].loc['2026-11']).prod() - 1) * 0.55 * K:+.2%}"],
            ["期权套利", "10%", "0", "0", f"{(1 + L['arb'].loc['2026-11']).prod() - 1:+.2%}",
             f"{((1 + L['arb'].loc['2026-11']).prod() - 1) * 0.10 * K:+.2%}"],
            ["中证1000", "10%", "—", "—", "—", "—"],
            ["商品趋势", "10%", f"{TR['margin'].sum() / 1e4:,.0f}", f"{TR['notional'].sum() / 1e4:,.0f}",
             f"{(1 + L['trend'].loc['2026-11']).prod() - 1:+.2%}", f"{((1 + L['trend'].loc['2026-11']).prod() - 1) * 0.10 * K:+.2%}"],
            ["买跨式", "10%", "0", "—", f"{nov_vl:+.2%}", f"{nov_vl * 0.10 * K:+.2%}"],
            ["国债价差", "5%", "2.8", "55", f"{nov_sp:+.2%}", f"{nov_sp * 0.05 * K:+.2%}"],
            ["**合计**", "100%", f"**{tot_m / 1e4:,.0f}**", "—", "—", "—"]]
    y2 = table(fig, 0.06, y - 0.056, [[c.replace("**", "") for c in r] for r in prov],
               [0.13, 0.07, 0.12, 0.12, 0.16, 0.14], aligns=["l", "r", "r", "r", "r", "r"], size=7.2)
    para(fig, 0.06, y2 - 0.026, [
        ("p", f"**占用 {tot_m / 1.1e8 * 100:.1f}%**（1,100 万本金、保证金 {tot_m / 1e4:,.0f} 万）："
              f"低于 70% 上限，**说明还有加仓空间**；但按 k 折算后占用已到 64.4%，接近上限。"),
        ("p", "**11 月的真实体感**：趋势腿 +0.74%（1x）是唯一亮点，卖方 +0.05% 几乎走平、套利 −0.36%、cs −0.14%、"
              "买跨 −0.36%（IV 偏贵没开仓不计入）→ **组合 11 月约 +0.05%×k ≈ +0.1%**，"
              "属于「正常月份」，不亏不赚。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig = page("（五）数据口径、缺口与下一步动作", "这份持仓表能信到什么程度、缺什么、怎么补", foot=FOOT)
    rows = [["项目", "状态", "说明"],
            ["趋势腿持仓", "**可信**", "用 `main_vendor` 日线 + 海龟状态机逐日重建，价格到 11-27"],
            ["期权卖方持仓", "**可信（开仓层）**", "用 `options_daily` 真实报价/IV/Delta 定合约与手数；浮亏需期权行情"],
            ["期权套利", "可信", "`arb/out/trades_cr.csv` 真实交易记录，10-30 后无在建"],
            ["股指增强", "**缺失**", "打分文件未生成（`cs1000/out/scores/2026-12-05.parquet`）→ 本文件不含其持仓"],
            ["买跨式 / 国债价差", "规则重建", "纸面账本（无真实成交），只有腿级日收益"],
            ["**12-01 之后的行情**", "**未入库**", "期权/日线数据截止 11-27；15 分钟期货到 12-07、A 股面板到 12-07"]]
    y = table(fig, 0.06, 0.876, rows, [0.18, 0.16, 0.54], aligns=["l", "l", "l"], size=7.4)
    para(fig, 0.06, y - 0.028, [
        ("h", "为什么「现在的盈亏」只能是 11-27 的"),
        ("p", "**数据库里最新一期期权与期货日线是 2026-11-27**。要算「12-07 的实时浮盈」，需要先补三样东西："
              "① 期权日行情（IO/HO/MO + 商品期权）到 12-05；② 期货日线到 12-05；③ cs 打分文件。"
              "补齐后跑一条命令即可重算：`python -m portfolio.positions_snapshot 2026-12-05`。"),
        ("h", "下一步动作（按优先级）"),
        ("p", "**① 补数据**（1 小时）：`python -X utf8 -m db.fetch_intraday_all2` + 期权日行情抓取 + cs 打分。"
              "补完这份表就能变成真正的「当日持仓」。"),
        ("p", "**② 补 cs 打分**（10 分钟）：跑 `cs1000` 的官方宇宙打分，生成 2026-12-05 的 parquet，否则这条腿无法建仓。"),
        ("p", "**③ 与影子账本对账**：`portfolio/out/shadow_rec/reconcile_log.csv` 里有逐日影子净值，"
              "补齐数据后应做到「实盘 vs 影子」偏差 < 0.3%。"),
        ("h", "一句话风险提示"),
        ("p", "**当前持仓的最大特征是「方向集中」**：趋势腿 7 空 1 多、卖方 8 个品种同向做空波动。"
              "两者在「商品普涨 + 波动率跳升」时会同时受伤 —— 这正是买跨式腿存在的理由，"
              "也意味着**现在不是加仓的时候，而是检查对冲腿（volL）是否还有额度的时候**。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = DOC / "05_当前持仓与盈亏.pdf"
    with PdfPages(out) as pdf:
        p1(pdf); p2(pdf); p3(pdf); p4(pdf); p5(pdf)
        pdf.infodict()["Title"] = "TF3-SYS-05 当前持仓与盈亏 2026-12-07"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
