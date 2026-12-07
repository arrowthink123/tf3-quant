"""稳健性报告：扩展历史、权重网格、品种池、成本、Bootstrap、滚动 Calmar。"""
from __future__ import annotations

import json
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

OUT = D.OUT
REP = OUT / "report_robust"
FIG = REP / "figs"
REP.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
CAP = 10_000_000.0


def pct(x):
    return f"{x * 100:.2f}%"


def tbl(df):
    return df.to_html(index=False, classes="data", border=0, escape=False,
                      float_format=lambda v: f"{v:,.3f}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ext = pd.read_csv(OUT / "ext_summary.csv")
    yr = pd.read_csv(OUT / "ext_yearly.csv")
    daily = pd.read_csv(OUT / "ext_daily.csv", index_col=0, parse_dates=True)
    grid = pd.read_csv(OUT / "robust_weight_grid.csv")
    pools = pd.read_csv(OUT / "robust_fut_pools.csv")
    caps = pd.read_csv(OUT / "robust_sv_cap.csv")
    cost = pd.read_csv(OUT / "robust_cost.csv")
    boot = pd.read_csv(OUT / "robust_bootstrap.csv")
    roll = pd.read_csv(OUT / "robust_rolling.csv", index_col=0, parse_dates=True)
    rs = json.loads((OUT / "robust_summary.json").read_text(encoding="utf-8"))

    # 50/30/20 扩展口径
    p5020 = 0.50 * daily["sv"] + 0.30 * daily["fut"] + 0.20 * daily["arb"]
    eq5020 = CAP + p5020.cumsum()

    # 表 1 扩展
    t1 = ext.copy()
    for c in ("total", "ann", "vol", "dd"):
        t1[c] = t1[c].map(lambda x: f"{x*100:.2f}%")
    t1["sharpe"] = t1["sharpe"].map(lambda x: f"{x:.2f}")
    t1["calmar"] = t1["calmar"].map(lambda x: f"{x:.2f}")
    t1 = t1[["区间", "组合", "n", "ann", "vol", "sharpe", "dd", "calmar"]]
    t1.columns = ["区间", "组合", "交易日", "年化", "波动", "夏普", "最大回撤", "Calmar"]

    t2 = yr.copy()
    t2["ret"] = (t2["ret"] * 100).round(2).astype(str) + "%"
    t2["dd"] = (t2["dd"] * 100).round(2).astype(str) + "%"
    t2.columns = ["年份", "年度收益", "年内最大回撤"]

    # 表 3 权重 top
    g = grid.sort_values("calmar", ascending=False).head(10).copy()
    for c in ("ann", "vol", "dd"):
        g[c] = g[c].map(lambda x: f"{x*100:.2f}%")
    g["sharpe"] = g["sharpe"].map(lambda x: f"{x:.2f}")
    g["calmar"] = g["calmar"].map(lambda x: f"{x:.2f}")
    g["opt"] = (g["opt"] * 100).map(lambda x: f"{x:.0f}%")
    g["fut"] = (g["fut"] * 100).map(lambda x: f"{x:.0f}%")
    g["arb"] = (g["arb"] * 100).map(lambda x: f"{x:.0f}%")
    g.columns = ["期权", "期货", "套利", "年化", "波动", "夏普", "最大回撤", "Calmar", "累计"]

    # 表 4 期货池
    p = pools.copy()
    for c in ("ann", "vol", "dd"):
        p[c] = p[c].map(lambda x: f"{x*100:.2f}%")
    p["sharpe"] = p["sharpe"].map(lambda x: f"{x:.2f}")
    p["calmar"] = p["calmar"].map(lambda x: f"{x:.2f}")
    p.columns = ["期货池", "年化", "波动", "夏普", "最大回撤", "Calmar", "累计"]

    # 表 5 品种上限
    c = caps.copy()
    for col in ("ann", "vol", "dd"):
        c[col] = c[col].map(lambda x: f"{x*100:.2f}%")
    c["sharpe"] = c["sharpe"].map(lambda x: f"{x:.2f}")
    c["calmar"] = c["calmar"].map(lambda x: f"{x:.2f}")
    c["单品种上限"] = c["单品种上限"].map(lambda x: "无上限" if x >= 1 else f"{x*100:.0f}%")
    c.columns = ["单品种上限", "年化", "波动", "夏普", "最大回撤", "Calmar", "累计"]

    # 表 6 成本
    cc = cost.copy()
    for col in ("ann", "vol", "dd"):
        cc[col] = cc[col].map(lambda x: f"{x*100:.2f}%")
    cc["sharpe"] = cc["sharpe"].map(lambda x: f"{x:.2f}")
    cc["calmar"] = cc["calmar"].map(lambda x: f"{x:.2f}")
    cc.columns = ["情景", "年化", "波动", "夏普", "最大回撤", "Calmar", "累计"]

    # 表 7 bootstrap
    bt = pd.DataFrame([
        dict(指标="年化", p5=np.nan, 中位数=np.nan, p95=np.nan),
    ])
    def q_pct(s):
        return f"{s.quantile(0.05)*100:.2f}% / {s.median()*100:.2f}% / {s.quantile(0.95)*100:.2f}%"

    def q_ratio(s):
        return f"{s.quantile(0.05):.2f} / {s.median():.2f} / {s.quantile(0.95):.2f}"
    bsum = pd.DataFrame([dict(指标="Calmar", 分位=q_ratio(boot["calmar"])),
                         dict(指标="最大回撤", 分位=q_pct(boot["dd"])),
                         dict(指标="年化", 分位=q_pct(boot["ann"])),
                         dict(指标="波动", 分位=q_pct(boot["vol"]))])
    bsum.columns = ["指标（5% / 中位 / 95%）", "分位"]

    # 图 1 扩展净值/回撤
    fig, ax = plt.subplots(2, 1, figsize=(9.2, 5.8), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    for col, lab, colr in [("稳健版 50/35/15|3leg", "50/35/15", "#2b6cb0"),
                           ("稳健版 55/30/15|3leg", "55/30/15", "#2f855a"),
                           ("平衡版 40/40/20|3leg", "40/40/20", "#dd6b20")]:
        eq = CAP + daily[col].cumsum()
        ax[0].plot(eq.index, eq / 1e6, label=lab, color=colr, lw=1.3)
        ax[1].plot(eq.index, (eq / eq.cummax() - 1) * 100, color=colr, lw=1.0)
    ax[0].plot(eq5020.index, eq5020 / 1e6, label="50/30/20", color="#718096", lw=1.0, ls=":")
    ax[0].set_ylabel("权益（百万元）")
    ax[0].legend(fontsize=8)
    ax[0].set_title("扩展期 2021-09 ~ 2026-10（1,000 万起点）")
    ax[1].set_ylabel("回撤（%）")
    save(fig, "fig_ext.png")

    # 图 2 滚动 Calmar
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(roll.index, roll["calmar_252"], color="#2b6cb0", lw=1.2, label="滚动 252 日 Calmar")
    ax.axhline(rs["weight_best"]["calmar"], color="#2f855a", ls="--", lw=1,
               label=f"全期最优 {rs['weight_best']['calmar']:.2f}")
    ax.axhline(1.0, color="#c53030", ls=":", lw=1, label="Calmar=1")
    ax.set_ylabel("Calmar")
    ax.legend(fontsize=7)
    ax.set_title("滚动 252 日 Calmar：最低 0.74，中位 3.26")
    save(fig, "fig_rolling.png")

    # 图 3 权重热力图
    piv = grid.pivot_table(index="opt", columns="fut", values="calmar")
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    im = ax.imshow(piv.values, cmap="YlGn", aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{x*100:.0f}%" for x in piv.columns], fontsize=8)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{x*100:.0f}%" for x in piv.index], fontsize=8)
    ax.set_xlabel("期货趋势权重")
    ax.set_ylabel("期权卖方权重")
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("三腿权重网格：Calmar 平台宽，不是单点最优")
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "fig_grid.png")

    # 图 4 bootstrap
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(boot["calmar"].clip(-1, 8), bins=40, color="#2b6cb0", alpha=0.85)
    ax[0].axvline(boot["calmar"].median(), color="#c53030", lw=1)
    ax[0].set_title("Bootstrap 3 年 Calmar（5 日块）")
    ax[0].set_xlabel("Calmar")
    ax[1].hist(boot["dd"] * 100, bins=40, color="#c53030", alpha=0.85)
    ax[1].axvline(boot["dd"].median() * 100, color="#2b6cb0", lw=1)
    ax[1].set_title("Bootstrap 3 年最大回撤")
    ax[1].set_xlabel("%")
    save(fig, "fig_boot.png")

    # 图 5 分年
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(yr["year"].astype(str), yr["ret"] * 100, color="#2f855a")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("年度收益（%）")
    ax.set_title("扩展期分年：每年为正，2022 年压力年 +3.56%")
    save(fig, "fig_ext_year.png")

    css = """
    body{font-family:"Microsoft YaHei",sans-serif;font-size:10.5pt;line-height:1.7;color:#1a202c;max-width:1020px;margin:0 auto;padding:24px 30px;}
    h1{font-size:20pt;border-bottom:3px solid #2b6cb0;padding-bottom:8px;}
    h2{font-size:14.5pt;margin-top:26px;color:#2b6cb0;border-left:5px solid #2b6cb0;padding-left:8px;}
    h3{font-size:11.5pt;margin-top:18px;color:#2d3748;}
    table.data{border-collapse:collapse;width:100%;font-size:8.2pt;margin:10px 0 16px;}
    table.data th{background:#2b6cb0;color:#fff;padding:5px 6px;text-align:center;}
    table.data td{border-bottom:1px solid #e2e8f0;padding:4px 6px;text-align:right;}
    table.data td:first-child{text-align:left;white-space:nowrap;}
    .note{background:#ebf8ff;border-left:4px solid #3182ce;padding:8px 12px;margin:10px 0;font-size:9.5pt;}
    .warn{background:#fffaf0;border-left:4px solid #dd6b20;padding:8px 12px;margin:10px 0;font-size:9.5pt;}
    .kpi{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0;}
    .kpi div{flex:1;min-width:150px;background:#f7fafc;border:1px solid #e2e8f0;border-radius:6px;padding:10px 12px;}
    .kpi b{display:block;font-size:15pt;color:#2b6cb0;}
    img{max-width:100%;margin:8px 0 16px;border:1px solid #e2e8f0;}
    code{background:#f1f5f9;padding:1px 4px;border-radius:3px;font-size:9pt;}
    .small{font-size:8.5pt;color:#718096;}
    """

    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>三腿组合稳健性报告</title><style>{css}</style><body>
<h1>三腿组合稳健性报告：扩展历史、参数、成本、Bootstrap</h1>
<p class="small">主区间 2022-01 ~ 2026-10；扩展期 2021-09 ~ 2026-10 · 1,000 万账户 · 代码 <code>D:\\tf3\\portfolio</code></p>

<h2>0. 结论摘要</h2>
<div class="kpi">
<div>扩展期 50/35/15<b>6.24%</b><span class="small">回撤 -2.06% / Calmar 3.03</span></div>
<div>50/30/20（低回撤）<b>5.85%</b><span class="small">回撤 -1.83% / Calmar 3.20</span></div>
<div>滚动 252 日 Calmar 最低<b>0.74</b><span class="small">中位 3.26，最大 7.31</span></div>
<div>Bootstrap 3 年 Calmar<b>0.76 / 2.32 / 5.24</b><span class="small">5% / 中位 / 95%</span></div>
</div>
<ol>
<li><b>扩展期结果与主区间一致</b>：2021-09 ~ 2026-10 稳健版 50/35/15 年化 6.24%、回撤 -2.06%、Calmar 3.03；主区间 2022-2026 为 6.31%/-2.08%/3.04，没有出现“换一段历史就失效”。</li>
<li><b>2022 压力年仍为正</b>：+3.56%、年内回撤 -2.00%；2023 +5.83%、2024 +6.89%、2025 +4.79%、2026 +6.62%。</li>
<li><b>权重不是单点最优</b>：网格中 Calmar 中位数 2.85、10% 分位 2.24；50/25/25 最高 3.29，50/30/20 为 3.20，50/35/15 为 3.03。平台足够宽，参数微调不会把结果打回 0。</li>
<li><b>期货品种池最敏感</b>：41 核心 top25 的 Calmar 3.04；换成 64 品种 top25/top40/全部，组合 Calmar 掉到 0.72/0.93/0.38；多因子投票 2.22、投票 vol6 2.58。品种池选错，三腿组合也救不回来。</li>
<li><b>成本与品种上限可承受</b>：额外 1% 年化摩擦 → Calmar 2.49；套利成本 ×3 → 2.96；期权卖方单品种上限 20% → Calmar 2.82（略降但更稳）。</li>
<li><b>Bootstrap 尾部可控但不为零</b>：3 年 Calmar 5% 分位 0.76、最大回撤 5% 分位 -5.02%；滚动 252 日 Calmar 最低 0.74。策略不是“无回撤”，极端窗口仍可能接近 Calmar 1。</li>
</ol>

<h2>1. 数据扩展到了哪里</h2>
<table class="data">
<tr><th>腿</th><th>可用起点</th><th>扩展说明</th></tr>
<tr><td>期权卖方</td><td>2021-01-20</td><td>2021 年 W 尚未生成，用 60 日逆波动率权重；2022+ 用 final_system.W 重新归一</td></tr>
<tr><td>期货趋势</td><td>2021-09-28</td><td>qiquan 41 核心品种 top25；受 60 日动量 + 60 日波动目标预热限制</td></tr>
<tr><td>严格套利</td><td>2020-01-02</td><td>从 2020 起重建，188 笔；2020-2021 只有 IO，2022+ 加入 HO/MO</td></tr>
<tr><td><b>三腿共同区间</b></td><td><b>2021-09-28</b></td><td>1,153 个交易日（约 5.1 年）；主区间 2022-01 起 1,167 日</td></tr>
</table>
<div class="warn">官方 final_system 的期权账本在 2022 年前为 0，不能用来做 2018-2021 长历史；本报告只把<b>可验证</b>的部分往前推：期权卖方 2021+、套利 2020+、期货 2021-09+。再往前（2018/2020）缺少可比的期权/期货账本，不做外推。</div>

<h2>2. 扩展期结果</h2>
{tbl(t1)}
<img src="figs/fig_ext.png">
{tbl(t2)}
<img src="figs/fig_ext_year.png">
<div class="note">扩展期 50/35/15：年化 6.24%、回撤 -2.06%、Calmar 3.03；55/30/15 为 6.08%/-1.90%/3.20；50/30/20 为 5.85%/-1.83%/3.20；50/25/25 为 5.46%/-1.66%/3.29。收益与回撤的取舍很清楚：想更低回撤就把期货权重从 35% 降到 25-30%，Calmar 略升、年化降 0.3-0.8 个百分点。</div>

<h2>3. 参数稳健性</h2>
<h3>3.1 三腿权重网格</h3>
{tbl(g)}
<img src="figs/fig_grid.png">
<p class="small">网格范围：期权 30%-60%、期货 20%-50%、套利 5%-30%，步长 5%。Calmar 中位数 {rs['weight_median']:.2f}、10% 分位 {rs['weight_p10']:.2f}；最差组合（30/50/20）Calmar {rs['weight_worst']['calmar']:.2f}，仍大于 1。</p>

<h3>3.2 期货品种池</h3>
{tbl(p)}
<div class="warn">41 核心 top25 是唯一 Calmar > 3 的期货池；扩到 64 品种后，即使三腿组合也只能力挽到 0.38-0.93。低流动性/新上市品种的“趋势”是噪声，且冲击成本高。品种选择规则：上市≥3 年、日均成交/持仓达标、主力连续无断档；只做 |60 日动量| 前 25，不补空位。</div>

<h3>3.3 期权卖方品种上限</h3>
{tbl(c)}
<p class="small">单品种上限从 20% 收紧到 15% 会让 Calmar 从 3.04 降到 2.78；上限 20%-25% 是“降集中度”和“保收益”的平衡点。建议 20%，并在 CU/AU/RB 单品种 IV 极端时临时降到 15%。</p>

<h3>3.4 成本压力</h3>
{tbl(cc)}
<p class="small">额外年化摩擦 1% 后 Calmar 仍有 2.49；套利成本 ×3 后 2.96。成本不是这套策略的主要脆弱点，期货品种池和腿间相关性才是。</p>

<h2>4. 时间维度稳健性</h2>
<img src="figs/fig_rolling.png">
<p>滚动 252 日 Calmar 中位 3.26、最低 0.74、最高 7.31；最低窗口为 {roll['calmar_252'].idxmin():%Y-%m} 前后（商品趋势震荡/反转期）。这说明策略在压力窗口仍能保持 Calmar > 0.7，但并非“任何时候都高 Calmar”。</p>
{tbl(bsum)}
<img src="figs/fig_boot.png">
<div class="note">5 日块 Bootstrap（1,000 次、3 年路径）：Calmar 5% 分位 0.76、中位 2.32、95% 分位 5.24；最大回撤中位 -2.84%、5% 分位 -5.02%。按 3 年持有期看，出现 Calmar <1 的概率约 10%-15%，需要接受“有些年份就是平/小亏”。</div>

<h2>5. 结论与建议</h2>
<ol>
<li><b>策略在 2021-09 ~ 2026-10 是稳健的</b>：扩展期 6.24%/-2.06%/3.03，与主区间几乎一致；每年为正，2022 压力年 +3.56%。</li>
<li><b>推荐配置</b>：若以 Calmar/低回撤为先，<b>50/30/20</b>（5.85%/-1.83%/3.20）或 <b>50/25/25</b>（5.46%/-1.66%/3.29）；若想多一点收益，维持 50/35/15（6.31%/-2.08%/3.04）。</li>
<li><b>不要动期货品种池</b>：41 核心 top25 是这套策略的“命门”；扩池前先做 6 个月仿真，确认新品种的滑点和趋势质量。</li>
<li><b>成本/品种上限可接受</b>：额外 1% 摩擦、期权单品种 20% 上限都不会把 Calmar 打到 1 以下。</li>
<li><b>尾部仍有风险</b>：Bootstrap 5% 分位 Calmar 0.76、回撤 -5.02%；实盘要保留现金/保证金缓冲，不要按中位 2.32 加杠杆。</li>
</ol>

<h2>6. 局限</h2>
<ul>
<li>真正的 3 腿共同历史只有 2021-09 起（5.1 年），没有覆盖 2018 贸易战、2020 COVID；这两段只用单腿/2 腿做了参考，不能算完整 3 腿验证。</li>
<li>期权卖方与期货趋势是 qiquan 研究账本；t+1 执行折损见主报告（卖方年化 5.85% → 1.88%），实盘应按执行保守版打折。</li>
<li>权重网格/Bootstrap 都是历史重采样，不保证未来；品种池的 41 核心名单本身也有选择偏差。</li>
<li>严格套利腿的腿间压力、保证金追保未纳入本报告的 Bootstrap。</li>
</ul>

<h2>7. 文件</h2>
<table class="data">
<tr><th>文件</th><th>说明</th></tr>
<tr><td><code>portfolio/extend.py</code></td><td>扩展数据（期权 2021+、套利 2020+、3 腿 2021-09+）</td></tr>
<tr><td><code>portfolio/robust.py</code></td><td>权重网格、期货池、品种上限、成本、Bootstrap、滚动 Calmar</td></tr>
<tr><td><code>portfolio/out/ext_summary.csv</code></td><td>扩展期指标</td></tr>
<tr><td><code>portfolio/out/robust_weight_grid.csv</code></td><td>权重网格</td></tr>
<tr><td><code>portfolio/out/robust_bootstrap.csv</code></td><td>1,000 条 Bootstrap 路径</td></tr>
<tr><td><code>portfolio/out/report_robust/三腿组合_稳健性报告.pdf</code></td><td>本报告</td></tr>
</table>
</body></html>"""
    (REP / "report.html").write_text(html, encoding="utf-8")
    md = f"""# 三腿组合稳健性（摘要）

- 扩展期 2021-09 ~ 2026-10，50/35/15：年化 6.24%、回撤 -2.06%、Calmar 3.03
- 50/30/20：5.85% / -1.83% / 3.20；50/25/25：5.46% / -1.66% / 3.29
- 权重网格 Calmar 中位 2.85、10% 分位 2.24；最差 30/50/20 仍 2.00
- 期货池：41 top25 Calmar 3.04；64 top25 0.72、64 all 0.38；多因子 2.22
- 成本 +1% → Calmar 2.49；套利成本×3 → 2.96；期权单品种 20% → 2.82
- Bootstrap 3 年 Calmar：5% / 中位 / 95% = 0.76 / 2.32 / 5.24；回撤 5% 分位 -5.02%
- 滚动 252 日 Calmar：最低 0.74、中位 3.26、最高 7.31
"""
    (REP / "report.md").write_text(md, encoding="utf-8")
    print(md)
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    pdf = REP / "三腿组合_稳健性报告.pdf"
    if edge.exists():
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", (REP / "report.html").as_uri()],
                       check=False, timeout=120)
        print("PDF:", pdf)


if __name__ == "__main__":
    main()
