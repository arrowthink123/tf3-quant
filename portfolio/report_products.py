"""产品/策略明细 + 普适性 + 优化空间报告。"""
from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data as D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

P = D.OUT / "products"
REP = D.OUT / "report_products"
FIG = REP / "figs"
REP.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


def tbl(df, cls=""):
    return df.to_html(index=False, classes=f"data {cls}", border=0, escape=False,
                      float_format=lambda v: f"{v:,.2f}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    prod = pd.read_csv(P / "product_summary.csv")
    strat = pd.read_csv(P / "strategy_list.csv")
    mat = pd.read_csv(P / "product_strategy_matrix.csv")
    svt = pd.read_csv(P / "trades_option_sell.csv", parse_dates=["signal_date", "fill_date", "planned_exit"])
    art = pd.read_csv(P / "trades_arb.csv", parse_dates=["entry", "expiry"])
    fut = pd.read_csv(P / "futures_current.csv")
    futm = pd.read_csv(P / "futures_monthly.csv")
    atgt = pd.read_csv(P / "arb_current_target.csv", parse_dates=["entry", "expiry"])

    # 表 1 品种
    t1 = prod.copy()
    for c in ("hist_pnl_wan",):
        t1[c] = t1[c].map(lambda x: f"{x:,.1f}")
    t1["win"] = (t1["win"] * 100).map(lambda x: f"{x:.1f}%")
    t1["hold_avg"] = t1["hold_avg"].map(lambda x: f"{x:.0f}")
    for c in ("weight_raw", "weight_sv"):
        t1[c] = (t1[c] * 100).map(lambda x: f"{x:.1f}%")
    t1 = t1[["prod", "hist_trades", "hist_pnl_wan", "win", "hold_avg", "weight_raw", "weight_sv", "n_sleeves", "current"]]
    t1.columns = ["品种", "历史笔数", "单笔盈亏(万)", "胜率", "平均持有天", "当前W", "当前卖方W", "卖方策略数", "当前卖方匹配策略"]

    # 表 2 策略
    t2 = strat.head(16).copy()
    t2["pnl_unit_wan"] = t2["pnl_unit_wan"].map(lambda x: f"{x:,.1f}")
    t2["win"] = (t2["win"] * 100).map(lambda x: f"{x:.1f}%")
    t2["hold_avg"] = t2["hold_avg"].map(lambda x: f"{x:.0f}")
    t2["weight_latest"] = (t2["weight_latest"] * 100).map(lambda x: f"{x:.1f}%")
    # 使用该策略的当前产品
    used = []
    for c in t2["code"]:
        ps = mat[(mat["code"] == c) & (mat["weight_latest"] > 0)]["prod"].tolist()
        used.append("、".join(ps) if ps else "—")
    t2["products"] = used
    t2 = t2[["code", "name", "arch", "trades", "pnl_unit_wan", "win", "hold_avg", "weight_latest", "products"]]
    t2.columns = ["代码", "策略", "类型", "历史笔数", "单笔盈亏(万)", "胜率", "持有天", "当前W", "当前产品"]

    # 表 3 当前期货
    t3 = fut.copy()
    t3["w"] = (t3["w"] * 100).map(lambda x: f"{x:+.2f}%")
    t3["mom60"] = (t3["mom60"] * 100).map(lambda x: f"{x:+.1f}%")
    t3["vol20"] = (t3["vol20"] * 100).map(lambda x: f"{x:.1f}%")
    t3.columns = ["品种", "方向", "权重", "60日动量", "20日波动"]

    # 表 4 套利目标
    t4 = atgt.copy()
    def legs(r):
        if r["kind"] == "conversion":
            return f"买{r['c_contract']} / 卖{r['p_contract']} / 卖{r['fut_contract']}"
        return f"卖{r['c_contract']} / 买{r['p_contract']} / 买{r['fut_contract']}"
    t4["legs"] = t4.apply(legs, axis=1)
    t4["edge"] = t4["edge"].round(2)
    t4["net"] = t4["net"].map(lambda x: f"{x:,.0f}")
    t4["margin0"] = t4["margin0"].map(lambda x: f"{x/1e4:,.1f}")
    t4 = t4[["entry", "expiry", "prod", "kind", "K", "legs", "edge", "net", "margin0"]]
    t4.columns = ["开仓", "到期", "品种", "方向", "行权价", "三腿", "edge(点)", "净收益(元)", "保证金(万)"]

    sv_target = "、".join(
        f"{r.prod} {r.weight_sv*50:.1f}%"
        for r in prod[prod["weight_sv"] > 0].sort_values("weight_sv", ascending=False).itertuples())
    # 表 5 SV 交易样例
    s = svt.nlargest(15, "pnl").copy()
    s["signal_date"] = s["signal_date"].dt.strftime("%Y-%m-%d")
    s["fill_date"] = s["fill_date"].dt.strftime("%Y-%m-%d")
    s["planned_exit"] = s["planned_exit"].dt.strftime("%Y-%m-%d")
    s["pnl"] = s["pnl"].map(lambda x: f"{x:,.0f}")
    s["weight"] = (s["weight"] * 100).map(lambda x: f"{x:.1f}%")
    s = s[["product", "sleeve", "signal_date", "fill_date", "planned_exit", "units", "weight", "pnl", "status"]]
    s.columns = ["品种", "策略", "信号日", "成交日", "计划了结", "手数", "权重", "盈亏(元)", "状态"]

    # 表 6 套利交易样例
    a = art.nlargest(12, "pnl").copy()
    a["entry"] = a["entry"].dt.strftime("%Y-%m-%d")
    a["expiry"] = a["expiry"].dt.strftime("%Y-%m-%d")
    a["pnl"] = a["pnl"].map(lambda x: f"{x:,.0f}")
    a["edge"] = a["edge"].round(2)
    a = a[["entry", "expiry", "prod", "kind", "K", "edge", "pnl"]]
    a.columns = ["开仓", "到期", "品种", "方向", "行权价", "edge(点)", "盈亏(元)"]

    # 图 1 品种历史盈亏
    fig, ax = plt.subplots(figsize=(9, 3.6))
    p = prod.sort_values("hist_pnl_wan")
    ax.bar(p["prod"], p["hist_pnl_wan"],
           color=["#c53030" if v < 0 else "#2f855a" for v in p["hist_pnl_wan"]])
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("单笔累计盈亏（万元）")
    ax.set_title("期权卖方：18 个品种历史贡献（1 单位口径）")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    save(fig, "fig_products.png")

    # 图 2 当前卖方权重
    fig, ax = plt.subplots(figsize=(8, 3.2))
    q = prod[prod["weight_sv"] > 0].sort_values("weight_sv")
    ax.barh(q["prod"], q["weight_sv"] * 100, color="#2b6cb0")
    ax.set_xlabel("卖方内部权重（%）")
    ax.set_title("当前期权卖方品种权重（20% 上限后）")
    save(fig, "fig_sv_weights.png")

    # 图 3 策略权重
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    q = strat.head(12).sort_values("weight_latest")
    ax.barh(q["code"], q["weight_latest"] * 100, color="#2f855a")
    ax.set_xlabel("当前权重（%）")
    ax.set_title("当前 Top12 策略（全策略库 W）")
    save(fig, "fig_strategy_weights.png")

    # 图 4 期货当前
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    q = fut.sort_values("w")
    ax.barh(q["prod"], q["w"] * 100,
            color=["#c53030" if v < 0 else "#2f855a" for v in q["w"]])
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("方向权重（%）")
    ax.set_title("期货趋势：当前 top25 方向与权重")
    ax.tick_params(axis="y", labelsize=7)
    save(fig, "fig_futures.png")

    css = """
    body{font-family:"Microsoft YaHei",sans-serif;font-size:10.2pt;line-height:1.65;color:#1a202c;max-width:1080px;margin:0 auto;padding:24px 30px;}
    h1{font-size:19pt;border-bottom:3px solid #2b6cb0;padding-bottom:8px;}
    h2{font-size:14pt;margin-top:24px;color:#2b6cb0;border-left:5px solid #2b6cb0;padding-left:8px;}
    h3{font-size:11pt;margin-top:16px;color:#2d3748;}
    table.data{border-collapse:collapse;width:100%;font-size:7.4pt;margin:8px 0 14px;}
    table.data th{background:#2b6cb0;color:#fff;padding:4px 4px;text-align:center;}
    table.data td{border-bottom:1px solid #e2e8f0;padding:3px 4px;text-align:right;}
    table.data td:first-child{text-align:left;white-space:nowrap;}
    .note{background:#ebf8ff;border-left:4px solid #3182ce;padding:8px 12px;margin:10px 0;font-size:9.3pt;}
    .warn{background:#fffaf0;border-left:4px solid #dd6b20;padding:8px 12px;margin:10px 0;font-size:9.3pt;}
    .kpi{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0;}
    .kpi div{flex:1;min-width:140px;background:#f7fafc;border:1px solid #e2e8f0;border-radius:6px;padding:8px 10px;}
    .kpi b{display:block;font-size:14pt;color:#2b6cb0;}
    img{max-width:100%;margin:6px 0 14px;border:1px solid #e2e8f0;}
    code{background:#f1f5f9;padding:1px 4px;border-radius:3px;font-size:8.6pt;}
    .small{font-size:8.2pt;color:#718096;}
    """

    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>品种、策略与交易明细 + 普适性评估</title><style>{css}</style><body>
<h1>品种、策略与交易明细 + 普适性评估</h1>
<p class="small">数据 2021-01 ~ 2026-10 · 组合示例 50% 期权卖方 + 30% 期货趋势 + 20% 严格套利 · 1,000 万</p>

<h2>0. 摘要</h2>
<div class="kpi">
<div>期权卖方品种<b>18 个</b><span class="small">28 条策略，当前 W 选中 40 条</span></div>
<div>期货趋势品种<b>41 核心 / 25 当前</b><span class="small">60 日动量 + 逆波动率</span></div>
<div>严格套利品种<b>3 个</b><span class="small">IO/HO/MO ↔ IF/IH/IM</span></div>
<div>完整交易明细<b>1,067 + 188 笔</b><span class="small">期权卖方 + 套利，CSV 全量</span></div>
</div>
<p>本报告回答四件事：①哪些品种参与、各自匹配什么策略；②给出一份可核对的交易明细（全量 CSV + 报告内样例）；③这套“趋势 + 卖方 + 套利”组合模式是否具有普适性；④还有哪些可优化的空间。</p>

<h2>1. 品种与策略总览</h2>
<table class="data">
<tr><th>腿</th><th>品种数</th><th>品种</th><th>策略/信号</th></tr>
<tr><td>期权卖方</td><td>18</td><td>MO/IO/HO/CU/AL/ZN/AU/AG/RB/SC/MA/TA/SA/CF/SR/RM/PK/OI</td><td>28 条 sleeve：卖跨式/宽跨/铁鹰/卖 put/卖次月跨式等；当前 W 选中 40 条</td></tr>
<tr><td>期货趋势</td><td>41 核心 / 25 当前</td><td>41 核心池按 60 日动量取前 25；当前多头 fu/lu/MA/PF/ru/OI/cu，空头 AP/IC/CJ/IM/ag/ni/SA/IF/FG/ao/ss/CF/PK/RM/UR/au/hc/rb</td><td>截面动量 + 逆波动率配权 + 8% 目标波动 + 21 日调仓</td></tr>
<tr><td>严格套利</td><td>3</td><td>IO/HO/MO 对应 IF/IH/IM</td><td>期权合成远期 vs 同到期月期货：conversion / reversal，每个到期月 1 包</td></tr>
</table>

<h2>2. 期权卖方：品种 × 策略</h2>
{tbl(t1, "compact")}
<img src="figs/fig_products.png">
<div class="note">“单笔盈亏”是研究底稿的 1 单位口径，不是组合实际金额；“当前W”是 final_system 最新一期全策略权重，“当前卖方W”是只取卖方 sleeve、重新归一且单品种 20% 上限后的权重。历史 18 个品种都交易过；当前全策略 W 配置 10 个品种（AG/AL/AU/CF/CU/IO/MO/OI/RB/ZN），纯卖方子集配置 9 个（AG/AL/AU/CF/CU/IO/OI/RB/ZN）；HO/MA/MO/PK/RM/SA/SC/SR/TA 当前卖方权重为 0（MO 的 W 来自 I4 日内，不属于卖方 sleeve）。</div>
<img src="figs/fig_sv_weights.png">

<h3>2.1 当前 Top 策略</h3>
{tbl(t2, "compact")}
<img src="figs/fig_strategy_weights.png">
<p class="small">全量 28 条策略的清单和“产品×策略”矩阵（504 行）见 <code>portfolio/out/products/strategy_list.csv</code>、<code>product_strategy_matrix.csv</code>。</p>

<h2>3. 期货趋势：当前持仓</h2>
<img src="figs/fig_futures.png">
{tbl(t3, "compact")}
<p class="small">期货是截面策略，不按“单品种开平仓”记账；上表是 2026-10-30 的目标方向/权重。过去 24 个月的月度目标见 <code>futures_monthly.csv</code>（按当前规则重算，不是历史成交回报）。</p>

<h2>4. 当前组合目标（示例 50/30/20）</h2>
<table class="data">
<tr><th>腿</th><th>组合权重</th><th>具体目标</th></tr>
<tr><td>期权卖方</td><td>50%</td><td>{sv_target}</td></tr>
<tr><td>期货趋势</td><td>30%</td><td>当前 top25，方向/内部权重见表 3；组合权重 = 内部权重 × 30%</td></tr>
<tr><td>严格套利</td><td>20%</td><td>2 包：MO 2026-12 reversal + IO 2026-12 conversion，保证金约 93 万</td></tr>
<tr><td>合计</td><td>100%</td><td>示意保证金约 453 万（45%）：卖方 300 + 期货 60 + 套利 93</td></tr>
</table>
<div class="note">如果采用最低回撤版 50/25/25，把卖方权重换成 50%、期货 25%、套利 25%（套利约 3 包）。当前目标按最近交易日 2026-10-30 计算，换月/换品种后需重跑 <code>portfolio/strategy_card.py</code> 与 <code>portfolio/products.py</code>。</div>

<h2>5. 严格套利：当前目标</h2>
{tbl(t4, "compact")}
<p class="small">全量 188 笔套利交易（2020-2026，含 legs/edge/net/pnl）见 <code>trades_arb.csv</code>。</p>

<h2>6. 交易明细（样例 + 全量 CSV）</h2>
<h3>5.1 期权卖方：按盈亏 Top15</h3>
{tbl(s, "compact")}
<h3>5.2 严格套利：按盈亏 Top12</h3>
{tbl(a, "compact")}
<div class="note">组合账本全量：期权卖方 <b>1,067 笔</b>（<code>trades_option_sell.csv</code>，为 final_system W 选中的交易；研究库全量 15,333 笔未全部进入组合；字段：tid/品种/策略/信号日/成交日/计划了结/手数/权重/预估保证金/成本/盈亏）；严格套利 <b>188 笔</b>（<code>trades_arb.csv</code>，字段：开仓/到期/品种/方向/行权价/三腿合约/edge/净收益/保证金/盈亏）。这两份 CSV 可直接用 Excel 打开核对。</div>

<h2>7. 这个组合模式有普适性吗？</h2>
<h3>7.1 结论</h3>
<p><b>结构有普适性，参数和实现没有。</b>“趋势跟踪 + 卖出波动 + 套利/相对价值”是全球多策略基金常见的三条收益来源：趋势提供凸性、卖方提供 carry、套利提供低相关稳定收益。它们的低相关/互补来自经济机制，不是中国市场的偶然。但具体能不能赚钱，取决于当地品种池、期权流动性、保证金、交易成本和监管。</p>
<h3>7.2 哪些能复制，哪些不能</h3>
<table class="data">
<tr><th>维度</th><th>是否普适</th><th>条件/差异</th></tr>
<tr><td>趋势 + 卖波动的互补</td><td><b>是</b></td><td>经济机制通用：趋势策略在震荡期被反复止损，卖方在震荡期收 theta；但两者都不是“必赚”，尾部会同时受伤</td></tr>
<tr><td>严格转换/反转套利</td><td><b>有条件</b></td><td>需要欧式期权 + 同到期期货/远期 + 可融资；股指期权（SPX/FTSE/DAX）可复制，美股个股期权（美式）不能直接套</td></tr>
<tr><td>商品期权卖方</td><td><b>有条件</b></td><td>需要足够深的期权链和 IV 曲面；中国商品期权深度有限，美国/欧洲商品期权更成熟但竞争更激烈</td></tr>
<tr><td>41 核心品种 top25</td><td><b>否</b></td><td>这是中国市场的流动性/历史筛选结果；换市场要重建品种池，不能照搬代码/参数</td></tr>
<tr><td>收益/回撤数字</td><td><b>否</b></td><td>5.1 年、单一市场、研究口径；t+1 执行会把卖方年化从 5.85% 压到 1.88%</td></tr>
</table>
<div class="warn">这套模式不是“全天候无脑套利”。它依赖：①期权市场有足够的 IV 溢价；②趋势品种池有持续的趋势；③套利腿有可执行的欧式期权/期货；④保证金和融资成本可控。四个条件缺一个，收益/回撤会明显变差。</div>
<h3>7.3 复制到新市场的检查清单</h3>
<ol>
<li>期权：是否有欧式、现金交割、同到期期货的指数期权？链深度/买卖价差/保证金公式？</li>
<li>期货：品种池是否≥30 个、上市≥3 年、主力连续无断档？趋势参数是否需重新校准？</li>
<li>成本：期权手续费/滑点/行权费；期货手续费/冲击；融资利率；组合保证金是否可用？</li>
<li>监管：程序化报备、持仓限额、穿透式监管、期权权限。</li>
<li>数据：至少 5 年日频 + 1 年 tick/盘口；否则无法校准滑点与腿间风险。</li>
</ol>

<h2>8. 还能优化什么</h2>
<table class="data">
<tr><th>优先级</th><th>方向</th><th>具体动作</th><th>预期影响</th><th>难度</th></tr>
<tr><td>P0</td><td>执行</td><td>尾盘信号/收盘前下单；期权+期货腿同步；CTP 组合报单/30 秒回滚</td><td>卖方年化 5.85%→1.88% 的折损可收回一半以上</td><td>中</td></tr>
<tr><td>P0</td><td>保证金/资本</td><td>组合保证金、期权卖方组合优惠、动态杠杆 1.4-1.5×</td><td>同样回撤下收益 +40%-50%</td><td>中</td></tr>
<tr><td>P0</td><td>品种选择</td><td>动态流动性池；剔除新上市/低 OI；每季度重排 41 核心</td><td>避免 64 池 Calmar 3.04→0.72 的塌陷</td><td>低</td></tr>
<tr><td>P1</td><td>风险</td><td>波动率目标 4%-5%；回撤 >3% 降杠杆；尾部 put 保护</td><td>Bootstrap 5% 回撤 -5.0% 可压到 -3.5% 左右</td><td>低</td></tr>
<tr><td>P1</td><td>相对价值</td><td>改进日历/偏斜：每日 delta 重平衡、z 回归退出、straddle 结构</td><td>当前试点年化 -0.84%，改进后力争 >3%</td><td>中</td></tr>
<tr><td>P1</td><td>套利库</td><td>box/vertical/butterfly 静态边界；跨期/跨品种相对价值</td><td>增加低相关收益，但容量小、数据噪声大</td><td>中</td></tr>
<tr><td>P2</td><td>数据</td><td>期权分钟/tick、DCE 期权、2018-2020 历史</td><td>校准滑点/腿间风险；验证 2020 COVID</td><td>高</td></tr>
<tr><td>P2</td><td>模型</td><td>TimesFM/ML 做波动率/regime，而不是价格方向</td><td>改善卖方门控与仓位，不指望价格 alpha</td><td>中</td></tr>
<tr><td>P2</td><td>运维</td><td>CTP 仿真、每日对账、告警、Kill Switch</td><td>上线必需</td><td>高</td></tr>
<tr><td>P3</td><td>合规/许可</td><td>TimesFM 权重 non-commercial；商用需替换/自训</td><td>否则不能对外产品化</td><td>—</td></tr>
</table>

<h2>9. 文件</h2>
<table class="data">
<tr><th>文件</th><th>说明</th></tr>
<tr><td><code>portfolio/out/products/product_summary.csv</code></td><td>18 品种：历史笔数/盈亏/胜率/当前 W/当前卖方 W/当前策略</td></tr>
<tr><td><code>product_strategy_matrix.csv</code></td><td>504 行：品种 × 28 策略的权重/笔数/盈亏/胜率/持有天</td></tr>
<tr><td><code>strategy_list.csv</code></td><td>28 条策略：类型/笔数/单笔盈亏/胜率/当前权重</td></tr>
<tr><td><code>trades_option_sell.csv</code></td><td>1,067 笔期权卖方交易明细</td></tr>
<tr><td><code>trades_arb.csv</code></td><td>188 笔严格套利交易明细</td></tr>
<tr><td><code>futures_current.csv</code> / <code>futures_monthly.csv</code></td><td>当前 top25 目标 / 过去 24 个月目标</td></tr>
<tr><td><code>arb_current_target.csv</code></td><td>当前 2 包套利目标（含三腿）</td></tr>
<tr><td><code>portfolio/out/report_products/品种策略与普适性_详细报告.pdf</code></td><td>本报告</td></tr>
</table>
</body></html>"""
    (REP / "report.html").write_text(html, encoding="utf-8")
    md = f"""# 品种、策略与交易明细 + 普适性（摘要）

- 期权卖方：18 品种 × 28 策略，当前 W 选中 40 条；全量交易 1,067 笔
- 期货趋势：41 核心品种，当前 top25（多头 7、空头 18）
- 严格套利：IO/HO/MO，全量 188 笔
- 当前组合示例 50/30/20：卖方 50%、期货 30%、套利 20%
- 普适性：结构（趋势+卖方+套利）可复制；品种池/参数/执行/监管不可照搬
- 优化优先级：执行、保证金、品种池 > 风险叠加 > 相对价值 > 数据/模型/运维
"""
    (REP / "report.md").write_text(md, encoding="utf-8")
    print(md)
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    pdf = REP / "品种策略与普适性_详细报告.pdf"
    if edge.exists():
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", (REP / "report.html").as_uri()],
                       check=False, timeout=120)
        print("PDF:", pdf)


if __name__ == "__main__":
    main()
