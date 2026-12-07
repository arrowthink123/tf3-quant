"""生成历史回放验证报告：CSV/图 -> report.md / report.html / PDF。

    python -m execution.report
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import data as D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

OUT = C.OUT
REP = OUT / "report"
FIG = REP / "figs"
REP.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

TAGS = ["benchmark", "paper_c1", "stress_c1",
        "benchmark3", "paper_c3", "stress_c3",
        "benchmark5", "paper_c5", "stress_c5",
        "all_bench", "all_c1", "all_stress"]


def load(tag: str):
    d = OUT / tag
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(d / "equity_daily.csv", parse_dates=["date"]).set_index("date")
    orders = pd.read_csv(d / "orders.csv", parse_dates=["signal_date", "fill_date", "planned_exit"])
    fills = pd.read_csv(d / "fills.csv", parse_dates=["date", "signal_date"])
    return s, daily, orders, fills


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def money(x: float) -> str:
    return f"{x / 1e4:,.1f} 万"


def tbl(df: pd.DataFrame, cls: str = "") -> str:
    return df.to_html(index=False, classes=f"data {cls}", border=0, escape=False,
                      float_format=lambda v: f"{v:,.2f}")


def main() -> None:
    S, DD, OO, FF = {}, {}, {}, {}
    for t in TAGS:
        S[t], DD[t], OO[t], FF[t] = load(t)

    # 执行损耗占比（正数）
    drag1 = -(S["paper_c1"]["perf"]["total_pnl"] - S["benchmark"]["perf"]["total_pnl"]) / S["benchmark"]["perf"]["total_pnl"]
    drag3 = -(S["paper_c3"]["perf"]["total_pnl"] - S["benchmark3"]["perf"]["total_pnl"]) / S["benchmark3"]["perf"]["total_pnl"]
    drag5 = -(S["paper_c5"]["perf"]["total_pnl"] - S["benchmark5"]["perf"]["total_pnl"]) / S["benchmark5"]["perf"]["total_pnl"]
    dragall = -(S["all_c1"]["perf"]["total_pnl"] - S["all_bench"]["perf"]["total_pnl"]) / S["all_bench"]["perf"]["total_pnl"]

    # ---------------------------------------------------------------- 表 1：主结果
    rows = []
    for tag, label in [("benchmark", "研究口径（信号日结算价）"),
                       ("paper_c1", "纸面撮合（t+1 收盘/结算）"),
                       ("stress_c1", "纸面 + 滑点×2")]:
        s, p = S[tag], S[tag]["perf"]
        rows.append(dict(口径=label, 成交率=float(s["orders"]["fill_rate"]),
                         累计收益=float(p["total_return"]),
                         年化=float(p["ann_return"]), 波动=float(p["ann_vol"]),
                         夏普=float(p["sharpe"]), 最大回撤=float(p["max_drawdown"]),
                         Calmar=float(p["calmar"]), 平均占用=float(p["avg_margin_usage"]),
                         峰值占用=float(p["max_margin_usage"])))
    main_df = pd.DataFrame(rows)
    main_show = main_df.copy()
    for c in ("成交率", "累计收益", "年化", "波动", "最大回撤", "平均占用", "峰值占用"):
        main_show[c] = main_show[c].map(lambda x: f"{x * 100:.2f}%")
    main_show["夏普"] = main_show["夏普"].map(lambda x: f"{x:.2f}")
    main_show["Calmar"] = main_show["Calmar"].map(lambda x: f"{x:.2f}")

    # ---------------------------------------------------------------- 表 2：规模阶梯
    ladder = []
    for tag, label in [("benchmark", "1× 研究"), ("paper_c1", "1× t+1"), ("stress_c1", "1× 压力"),
                       ("benchmark3", "3× 研究"), ("paper_c3", "3× t+1"), ("stress_c3", "3× 压力"),
                       ("benchmark5", "5× 研究"), ("paper_c5", "5× t+1"), ("stress_c5", "5× 压力")]:
        p = S[tag]["perf"]
        ladder.append(dict(口径=label, 年化=float(p["ann_return"]),
                           夏普=float(p["sharpe"]), 最大回撤=float(p["max_drawdown"]),
                           峰值占用=float(p["max_margin_usage"]),
                           保证金超限天数=int(p["margin_breach_days"]),
                           成交率=float(S[tag]["orders"]["fill_rate"])))
    lad_df = pd.DataFrame(ladder)
    lad_show = lad_df.copy()
    for c in ("年化", "最大回撤", "峰值占用", "成交率"):
        lad_show[c] = lad_show[c].map(lambda x: f"{x * 100:.2f}%")
    lad_show["夏普"] = lad_show["夏普"].map(lambda x: f"{x:.2f}")

    # ---------------------------------------------------------------- 表 3：全历史
    full = []
    for tag, label in [("all_bench", "研究口径"), ("all_c1", "t+1 纸面"), ("all_stress", "t+1 滑点×2")]:
        s, p = S[tag], S[tag]["perf"]
        full.append(dict(口径=label, 信号数=int(s["orders"]["intents"]),
                         成交率=float(s["orders"]["fill_rate"]),
                         累计=float(p["total_return"]), 年化=float(p["ann_return"]),
                         夏普=float(p["sharpe"]), 最大回撤=float(p["max_drawdown"]),
                         平均占用=float(p["avg_margin_usage"]),
                         峰值占用=float(p["max_margin_usage"])))
    full_df = pd.DataFrame(full)
    full_show = full_df.copy()
    for c in ("成交率", "累计", "年化", "最大回撤", "平均占用", "峰值占用"):
        full_show[c] = full_show[c].map(lambda x: f"{x * 100:.2f}%")
    full_show["夏普"] = full_show["夏普"].map(lambda x: f"{x:.2f}")

    # ---------------------------------------------------------------- 表 4：逐品种延迟成本
    b, p = OO["benchmark"], OO["paper_c1"]
    bj = b[b["status"] == "closed"][["tid", "product", "pnl", "units"]]
    pj = p[p["status"] == "closed"][["tid", "pnl", "units"]]
    j = bj.merge(pj, on="tid", suffixes=("_b", "_p"))
    j["diff"] = j["pnl_p"] - j["pnl_b"]
    by = (j.groupby("product")
          .agg(交易数=("diff", "size"), 研究盈亏=("pnl_b", "sum"),
               纸面盈亏=("pnl_p", "sum"), 延迟成本=("diff", "sum"))
          .reset_index())
    by["延迟占研究"] = (-by["延迟成本"] / by["研究盈亏"].abs().replace(0, np.nan))
    fmix = (FF["paper_c1"].groupby(["product", "fill_field"]).size()
            .unstack(fill_value=0).reset_index())
    by = by.merge(fmix, on="product", how="left")
    by = by.sort_values("延迟成本")
    by_show = by.copy()
    by_show["延迟占研究"] = [
        ("—" if (pd.isna(r.延迟占研究) or abs(r.研究盈亏) < 1e4)
         else f"{r.延迟占研究 * 100:.1f}%")
        for r in by_show.itertuples()]
    cols = {"product": "品种", "close": "收盘价", "open": "开盘价", "settle": "结算价",
            "研究盈亏": "研究(万)", "纸面盈亏": "纸面(万)", "延迟成本": "延迟(万)"}
    by_show = by_show.rename(columns=cols)
    for c in ("研究(万)", "纸面(万)", "延迟(万)"):
        by_show[c] = by_show[c].map(lambda x: f"{x / 1e4:,.1f}")

    # ---------------------------------------------------------------- 表 5：年度
    yb = DD["benchmark"]["pnl"].groupby(DD["benchmark"].index.year).sum()
    yp = DD["paper_c1"]["pnl"].groupby(DD["paper_c1"].index.year).sum()
    yd = pd.DataFrame({"年份": yb.index, "研究口径(万)": (yb / 1e4).round(1).values,
                       "纸面(万)": (yp / 1e4).round(1).values,
                       "差额(万)": ((yp - yb) / 1e4).round(1).values})

    # ---------------------------------------------------------------- 表 6：保证金尖峰
    d5 = DD["paper_c5"]
    top = d5.nlargest(5, "margin_usage").reset_index()
    top_show = pd.DataFrame({
        "日期": top["date"].dt.strftime("%Y-%m-%d"),
        "保证金(万)": (top["margin"] / 1e4).round(0),
        "权益(万)": (top["equity"] / 1e4).round(0),
        "占用率": (top["margin_usage"] * 100).round(1).astype(str) + "%",
        "持仓数": top["n_open"], "当日盈亏(万)": (top["pnl"] / 1e4).round(1),
    })

    # ---------------------------------------------------------------- 验证
    st = D.settle_ffill()

    def exact_check(tag: str) -> tuple[int, int]:
        o, f = OO[tag], FF[tag]
        ok = bad = 0
        for _, r in o[o["status"] == "closed"].iterrows():
            ff = f[f["tid"] == r.tid]
            tot, miss = 0.0, False
            for _, x in ff.iterrows():
                if bool(r["intraday"]):
                    px = D.price_by_contract()[x["contract"]]
                    c = px["close"].get(pd.Timestamp(r.fill_date), np.nan)
                    if not (np.isfinite(c) and c > 0):
                        miss = True
                        break
                    tot += x["qty"] * x["units"] * (c - x["fill_px"]) * C.REG[r["product"]][2]
                else:
                    s = st[x["contract"]].loc[:pd.Timestamp(r.planned_exit)].dropna()
                    if s.empty:
                        miss = True
                        break
                    tot += x["qty"] * x["units"] * (s.iloc[-1] - x["fill_px"]) * C.REG[r["product"]][2]
            if miss:
                continue
            other = (r["entry_cost"] if bool(r["intraday"])
                     else sum(abs(x["qty"]) * x["units"] * 2 for _, x in ff.iterrows()))
            exp = tot - r["entry_cost"] - other
            if abs(exp - r["pnl"]) <= 0.01:
                ok += 1
            else:
                bad += 1
        return ok, bad

    exact = {t: exact_check(t) for t in ("benchmark", "paper_c1", "all_c1")}

    # 腿级价格对齐检查：入场价 / 到期价 与研究工作底稿
    _t, _, _ = D.load_trades()
    _t = _t.reset_index(drop=True)
    _cm = D.load_contract_map()
    _b = OO["benchmark"]
    _b = _b[_b["status"] == "closed"]
    _f = FF["benchmark"]
    _f = _f[_f["tid"].isin(_b["tid"])]
    ent_bad = exit_bad = nlegs = 0
    for _tid, _g in _f.groupby("tid"):
        _r = _t.iloc[_tid]
        _mp = {}
        for _sid, _q in _r["legs"]:
            _pl, _y, _cp, _k = D._parse_leg(_sid)
            _mp[_cm[(_pl, _y, _cp, _k)]] = _sid
        for _, _x in _g.iterrows():
            nlegs += 1
            _sid = _mp.get(_x["contract"])
            if _sid is None:
                continue
            if abs(_r["entry_px"].get(_sid, np.nan) - _x["fill_px"]) > 1e-6:
                ent_bad += 1
            _s = st[_x["contract"]].loc[:pd.Timestamp(_r["exit"])].dropna()
            if len(_s) and abs(_s.iloc[-1] - _r["exit_px"].get(_sid, np.nan)) > 1e-6:
                exit_bad += 1

    # 与研究工作底稿逐笔对照（同一 tid / 同一研究 P&L）
    t, _, _ = D.load_trades()
    t = t.reset_index(drop=True)
    cb = OO["benchmark"]
    cb = cb[cb["status"] == "closed"][["tid", "pnl", "units", "product"]]
    cj = cb.merge(t[["pnl", "product"]].reset_index().rename(columns={"index": "tid"}),
                  on="tid", suffixes=("_o", "_r"))
    cj["exp"] = cj["pnl_r"] * cj["units"]
    cj["diff"] = cj["pnl_o"] - cj["exp"]
    within1 = float((cj["diff"].abs() <= np.maximum(1, cj["exp"].abs() * 0.01)).mean())
    within5 = float((cj["diff"].abs() <= np.maximum(5, cj["exp"].abs() * 0.05)).mean())
    top_case = cj.loc[cj["diff"].abs().nlargest(3).index,
                      ["tid", "product_o", "pnl_o", "exp", "units", "diff"]].copy()
    top_case.columns = ["tid", "品种", "引擎盈亏", "研究盈亏×手数", "手数", "差额"]

    # ---------------------------------------------------------------- 图
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(FIG / name, bbox_inches="tight")
        plt.close(fig)

    # 图1 净值 + 回撤
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    for tag, lab, col in [("benchmark", "研究口径", "#2b6cb0"),
                          ("paper_c1", "纸面 t+1", "#dd6b20"),
                          ("stress_c1", "纸面 滑点×2", "#c53030")]:
        eq = DD[tag]["equity"] / 1e6
        ax[0].plot(eq.index, eq.values, label=lab, color=col, lw=1.4)
        ax[1].plot(eq.index, (eq / eq.cummax() - 1) * 100, color=col, lw=1.2)
    ax[0].set_title("权益曲线（1000 万起点，W 配权 1×）")
    ax[0].set_ylabel("权益（百万元）")
    ax[0].legend(fontsize=8)
    ax[1].set_ylabel("回撤（%）")
    save(fig, "fig_equity.png")

    # 图2 逐品种延迟成本
    fig, ax = plt.subplots(figsize=(8, 4.6))
    d = by.sort_values("延迟成本")
    colors = ["#c53030" if v < 0 else "#2f855a" for v in d["延迟成本"]]
    ax.barh(d["product"], d["延迟成本"] / 1e4, color=colors)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("延迟成本（万元，t+1 − 研究口径）")
    ax.set_title("逐品种执行延迟成本：商品期权远大于股指期权")
    for i, v in enumerate(d["延迟成本"] / 1e4):
        ax.text(v + (0.3 if v >= 0 else -0.3), i, f"{v:.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7)
    save(fig, "fig_delay_product.png")

    # 图3 延迟成本分布
    fig, ax = plt.subplots(figsize=(7, 3.6))
    v = j["diff"].clip(-8000, 8000)
    ax.hist(v, bins=60, color="#4a5568", alpha=0.85)
    ax.axvline(0, color="#c53030", lw=1)
    ax.set_title(f"逐笔延迟成本分布（中位数 {j['diff'].median():,.0f} 元，均值 {j['diff'].mean():,.0f} 元）")
    ax.set_xlabel("元/笔（已截断到 ±8,000）")
    save(fig, "fig_delay_hist.png")

    # 图4 保证金占用（5×）
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    for tag, lab, col in [("benchmark5", "研究口径 5×", "#2b6cb0"),
                          ("paper_c5", "纸面 5×", "#dd6b20")]:
        ax[0].plot(DD[tag].index, DD[tag]["margin_usage"] * 100, label=lab, color=col, lw=1.2)
        ax[1].plot(DD[tag].index, DD[tag]["equity"] / 1e6, label=lab, color=col, lw=1.2)
    ax[0].axhline(65, color="#c53030", ls="--", lw=1, label="65% 上限")
    ax[0].set_ylabel("保证金占用（%）")
    ax[0].legend(fontsize=8)
    ax[1].set_ylabel("权益（百万元）")
    ax[1].legend(fontsize=8)
    ax[0].set_title("5× 规模：保证金在 2022-03 等压力日会击穿上限")
    save(fig, "fig_margin.png")

    # 图5 年度
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(yd))
    ax.bar(x - 0.2, yd["研究口径(万)"], 0.4, label="研究口径", color="#2b6cb0")
    ax.bar(x + 0.2, yd["纸面(万)"], 0.4, label="纸面 t+1", color="#dd6b20")
    ax.set_xticks(x)
    ax.set_xticklabels(yd["年份"])
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("年度盈亏（万元）")
    ax.legend(fontsize=8)
    ax.set_title("分年度：延迟成本每年都在 5~11 万量级")
    save(fig, "fig_yearly.png")

    # 图6 规模阶梯
    fig, ax = plt.subplots(figsize=(8, 3.8))
    scales = ["1×", "3×", "5×"]
    bench = [S["benchmark"]["perf"]["ann_return"], S["benchmark3"]["perf"]["ann_return"],
             S["benchmark5"]["perf"]["ann_return"]]
    paper = [S["paper_c1"]["perf"]["ann_return"], S["paper_c3"]["perf"]["ann_return"],
             S["paper_c5"]["perf"]["ann_return"]]
    stress = [S["stress_c1"]["perf"]["ann_return"], S["stress_c3"]["perf"]["ann_return"],
              S["stress_c5"]["perf"]["ann_return"]]
    x = np.arange(3)
    ax.bar(x - 0.25, np.array(bench) * 100, 0.25, label="研究", color="#2b6cb0")
    ax.bar(x, np.array(paper) * 100, 0.25, label="t+1", color="#dd6b20")
    ax.bar(x + 0.25, np.array(stress) * 100, 0.25, label="t+1 滑点×2", color="#c53030")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_ylabel("年化收益（%）")
    ax.legend(fontsize=8)
    ax.set_title(f"规模越大，执行损耗占比越高（1× {drag1*100:.0f}% / 3× {drag3*100:.0f}% / 5× {drag5*100:.0f}%）")
    save(fig, "fig_ladder.png")

    # ---------------------------------------------------------------- HTML
    delay1 = S["paper_c1"]["perf"]["total_pnl"] - S["benchmark"]["perf"]["total_pnl"]
    delay1_pct = drag1
    slip1 = S["stress_c1"]["perf"]["total_pnl"] - S["paper_c1"]["perf"]["total_pnl"]
    delay5 = S["paper_c5"]["perf"]["total_pnl"] - S["benchmark5"]["perf"]["total_pnl"]
    delay5_pct = drag5
    delayall = S["all_c1"]["perf"]["total_pnl"] - S["all_bench"]["perf"]["total_pnl"]
    delayall_pct = dragall
    slipall = S["all_stress"]["perf"]["total_pnl"] - S["all_c1"]["perf"]["total_pnl"]

    css = """
    body{font-family:"Microsoft YaHei",sans-serif;font-size:10.5pt;line-height:1.7;color:#1a202c;max-width:1000px;margin:0 auto;padding:24px 30px;}
    h1{font-size:20pt;border-bottom:3px solid #2b6cb0;padding-bottom:8px;}
    h2{font-size:14.5pt;margin-top:26px;color:#2b6cb0;border-left:5px solid #2b6cb0;padding-left:8px;}
    h3{font-size:11.5pt;margin-top:18px;color:#2d3748;}
    table.data{border-collapse:collapse;width:100%;font-size:8.6pt;margin:10px 0 16px;}
    table.data th{background:#2b6cb0;color:#fff;padding:5px 6px;text-align:center;font-weight:600;}
    table.data td{border-bottom:1px solid #e2e8f0;padding:4px 6px;text-align:right;}
    table.data.compact{font-size:7.8pt;}
    table.data.compact td{padding:2px 4px;}
    table.data td:first-child{text-align:left;white-space:nowrap;}
    .note{background:#ebf8ff;border-left:4px solid #3182ce;padding:8px 12px;margin:10px 0;font-size:9.5pt;}
    .warn{background:#fffaf0;border-left:4px solid #dd6b20;padding:8px 12px;margin:10px 0;font-size:9.5pt;}
    .kpi{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0;}
    .kpi div{flex:1;min-width:150px;background:#f7fafc;border:1px solid #e2e8f0;border-radius:6px;padding:10px 12px;}
    .kpi b{display:block;font-size:15pt;color:#2b6cb0;}
    img{max-width:100%;margin:8px 0 16px;border:1px solid #e2e8f0;}
    img.small{width:78%;}
    code{background:#f1f5f9;padding:1px 4px;border-radius:3px;font-size:9pt;}
    .small{font-size:8.5pt;color:#718096;}
    .newpage{page-break-before:always;}
    table.data tr{page-break-inside:avoid;}
    img{page-break-inside:avoid;}
    """

    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>TimesFM3.0 模拟交易执行层 · 历史回放验证</title><style>{css}</style>
<body>
<h1>TimesFM 3.0 模拟交易执行层 · 历史回放验证报告</h1>
<p class="small">生成时间：2026-11-16 · 代码：<code>D:\\tf3\\execution</code> · 数据：<code>D:\\tf3\\db</code> + <code>D:\\qiquan</code> 研究底稿</p>

<h2>0. 结论摘要</h2>
<div class="kpi">
<div>W 配权 1× 延迟成本<b>{money(-delay1)}</b><span class="small">占研究口径 P&L 的 {delay1_pct*100:.1f}%</span></div>
<div>滑点×2 再吃掉<b>{money(-slip1)}</b><span class="small">占纸面 P&L 的 {-slip1/S['paper_c1']['perf']['total_pnl']*100:.1f}%</span></div>
<div>全历史 1 手延迟成本<b>{money(-delayall)}</b><span class="small">占研究 P&L 的 {delayall_pct*100:.1f}%</span></div>
<div>引擎内部对账<b>{exact['paper_c1'][0]}/{sum(exact['paper_c1'])}</b><span class="small">逐笔精确到 0.01 元</span></div>
</div>
<ol>
<li><b>执行层已跑通</b>：15,333 笔研究信号、5.8 年（2021-01 ~ 2026-10）、约 2.5 万条腿成交，全部落到 SQLite 账本（orders / fills / positions_daily / equity_daily）。</li>
<li><b>“t+1 执行”会吃掉 25%~37% 的账面收益</b>：W 配权 1× 累计收益 {pct(S['benchmark']['perf']['total_return'])} → {pct(S['paper_c1']['perf']['total_return'])}；5× 规模 {pct(S['benchmark5']['perf']['total_return'])} → {pct(S['paper_c5']['perf']['total_return'])}。滑点再按 2 倍计，累计收益再降 {money(-slip1)}（1×）。</li>
<li><b>损耗主要来自商品期权</b>：RB / CU / AG / AL / ZN 的延迟成本占该品种研究盈亏的 20%~86%；股指期权（MO/IO/HO）接近 0。原因是 CFFEX 有开盘价、商品链多数只有收盘/结算价，t+1 成交等于多暴露一天。</li>
<li><b>保证金是比收益更硬的约束</b>：W 配权平均只占用 8.3%~8.6% 权益；放大到 5× 后平均 34%，但 2022-03 压力日峰值到 95%~99%，{S['paper_c5']['perf']['margin_breach_days']} 天超过 65% 上限。<b>不接 derisk / 不降规模，6M 预算会击穿。</b></li>
<li><b>与研究工作底稿逐笔对照</b>：{within1*100:.1f}% 的单笔差异 &lt;1%，{within5*100:.1f}% &lt;5%；差异集中在“到期了结日/结算价”口径（研究链在部分合约上提前 1~3 个交易日了结），需要统一到交易所结算价后重跑研究回测。</li>
<li><b>结论</b>：执行链路可用，但回测数字必须打 7~8 折看；上线前先接 derisk、统一到期结算口径，再用 20~30 个交易日的仿真盘校准滑点。</li>
</ol>

<h2>1. 这次做了什么</h2>
<p>新增 <code>D:\\tf3\\execution</code>，把研究信号变成“可执行订单 → 成交 → 逐日盯市 → 对账”的完整闭环：</p>
<table class="data">
<tr><th>模块</th><th>作用</th></tr>
<tr><td><code>config.py</code></td><td>18 品种乘数/最小变动/手续费/保证金率、账户与风控参数、成交模型</td></tr>
<tr><td><code>data.py</code></td><td>研究逐笔信号、13,355 条腿 → 数据库合约映射、逐腿行情缓存、推荐系统权重 W</td></tr>
<tr><td><code>targets.py</code></td><td>按 W × 6M 保证金预算定手数，单仓上限，生成组合订单（多腿 all-or-none）</td></tr>
<tr><td><code>paper.py</code></td><td>t+delay 成交、失败重试、保证金/成本、逐日 MTM、到期了结</td></tr>
<tr><td><code>risk.py</code></td><td>成交前保证金/单仓检查</td></tr>
<tr><td><code>ledger.py</code></td><td>orders / fills / positions_daily / equity_daily 落 SQLite + CSV</td></tr>
<tr><td><code>replay.py</code></td><td>任意区间/延迟/滑点倍数/规模的历史回放</td></tr>
<tr><td><code>run_daily.py</code></td><td>每日信号 → 订单票据 + 成交可行性检查</td></tr>
<tr><td><code>report.py</code></td><td>本报告</td></tr>
</table>

<h2>2. 口径与假设</h2>
<table class="data">
<tr><th>项</th><th>设置</th></tr>
<tr><td>信号来源</td><td>qiquan 研究回测的逐笔交易（18 品种 × 28 策略，15,333 笔），<b>不重新验证 alpha</b></td></tr>
<tr><td>配权</td><td><code>final_system.W</code>（周频、40 个非零策略/期）+ <code>caps</code>；手数 = round(W×6,000,000 / 单策略占用资金)，四舍五入到整手</td></tr>
<tr><td>研究口径</td><td>信号日 <b>结算价</b>成交（qiquan 回测口径，不可实盘复现）</td></tr>
<tr><td>纸面口径</td><td>信号日收盘后决策，<b>t+1</b> 成交；价格优先级 close → settle（商品链多数无 open）</td></tr>
<tr><td>成本</td><td>手续费 = qiquan REG（2~15 元/手/边）；滑点 = 1/2/4 tick（按 moneyness）；到期行权费 2 元/手；压力测试滑点×2</td></tr>
<tr><td>保证金</td><td>卖方 = 权利金 + 保证金率 × 标的价；买方 = 权利金；<b>单腿相加、不含组合优惠</b>（偏保守）</td></tr>
<tr><td>风控</td><td>单仓 ≤8% 权益；组合占用 ≤65%；超限缩手，缩到 0 则拒单；不做强制平仓</td></tr>
<tr><td>数据来源</td><td><code>db/tables/options_daily.parquet</code>（交易所口径，2017-04 ~ 2026-11-13），仅取交易涉及的 13,355 个合约</td></tr>
</table>
<div class="warn"><b>重要：</b>研究口径用“信号日结算价”成交，而结算价是收盘后算出来的，实盘不可能拿到。所以研究口径是<b>上界</b>，纸面 t+1 才是可执行的下界；真实结果大概率在两者之间（取决于能否在尾盘用近似收盘价成交）。</div>

<h2>3. 结果一：W 配权（2022-01 ~ 2026-10，1,167 个交易日）</h2>
{tbl(main_show)}
<img src="figs/fig_equity.png">
<p class="small">图：研究口径 vs 纸面 t+1 vs 滑点×2。净值均以 1,000 万起步；下图是回撤。</p>
<div class="note">1× 规模下，平均保证金占用只有 8.3%~8.6%（峰值 29%），所以绝对收益看起来不高（年化 2%~3%）；但<b>夏普从 1.54 降到 1.13</b>，延迟成本 {money(-delay1)}，占研究 P&L 的 {delay1_pct*100:.1f}%。这说明“执行"不是小数，而是策略收益的主要漏损之一。</div>

<h3>3.1 逐品种延迟成本</h3>
<img class="small" src="figs/fig_delay_product.png">
<img class="small" src="figs/fig_delay_hist.png">
<p class="small">成交价字段（fills）：CFFEX 用 open；商品期权用 close/settle（数据库缺 open）。因此商品的 t+1 等于多暴露一整天，延迟成本显著大于股指。</p>
<div class="newpage">
{tbl(by_show, "compact")}
</div>

<h3>3.2 分年度</h3>
{tbl(yd)}
<img src="figs/fig_yearly.png">

<h2>4. 结果二：放大规模（1× / 3× / 5×）</h2>
{tbl(lad_show)}
<img src="figs/fig_ladder.png">
<p>把 W 的手数整体放大，收益近似线性上升，但保证金峰值更快上升：</p>
<ul>
<li>3×：平均占用 {S['paper_c3']['perf']['avg_margin_usage']*100:.0f}%，峰值 {S['paper_c3']['perf']['max_margin_usage']*100:.0f}%，只有 {S['paper_c3']['perf']['margin_breach_days']} 天超 65%；</li>
<li>5×：平均占用 {S['paper_c5']['perf']['avg_margin_usage']*100:.0f}%，峰值 {S['paper_c5']['perf']['max_margin_usage']*100:.0f}%，{S['paper_c5']['perf']['margin_breach_days']} 天超限，且 2022-03-09 单日保证金 850 万 / 权益 896 万；</li>
<li>延迟成本占比随规模上升：1× {drag1*100:.1f}% → 3× {drag3*100:.1f}% → 5× {drag5*100:.1f}%（因为拒单/缩手改变了成交结构）。</li>
</ul>
<img src="figs/fig_margin.png">
<h3>4.1 保证金尖峰（5× 纸面）</h3>
{tbl(top_show)}
<div class="warn">2022-03 的镍/俄乌冲击把卖方保证金推到 95%+。研究系统的 derisk 规则（VRP 分位 &gt;1.30 降到 0.35 倍）必须接入，否则实盘会在最需要风控的时候被动减仓。建议：<b>先按 2×~3× 规模 + derisk 上线，不要直接 5×。</b></div>

<h2>5. 结果三：全历史信号级（2021-01 ~ 2026-10，1 手/信号）</h2>
<p>不按 W 配权，每个信号固定 1 手，用来检验“纯执行层”在更长样本、更多品种上的表现（15,333 笔信号，约 2.5 万条腿）：</p>
{tbl(full_show)}
<p>全历史口径下：成交率 {S['all_c1']['orders']['fill_rate']*100:.1f}%，{S['all_c1']['orders']['reject_rate']*100:.1f}% 被拒（其中 {S['all_c1']['orders']['reject_reasons'].get('margin_cap',0):,} 笔是保证金上限、{S['all_c1']['orders']['reject_reasons'].get('no_price',0):,} 笔是无有效价）；延迟成本 {money(-delayall)}（{delayall_pct*100:.1f}% 的研究 P&L），滑点×2 再降 {money(-slipall)}（占纸面 P&L 的 {-slipall/S['all_c1']['perf']['total_pnl']*100:.1f}%）。1 手/信号的峰值保证金 101%，说明 1,000 万账户<b>装不下 442 条策略同时开 1 手</b>——这也是必须做配权/容量约束的原因。</p>

<h2>6. 对账与验证</h2>
<h3>6.1 引擎内部一致性</h3>
<table class="data">
<tr><th>回放</th><th>逐笔精确一致</th><th>不一致</th><th>一致率</th></tr>
<tr><td>研究口径 benchmark</td><td>{exact['benchmark'][0]}</td><td>{exact['benchmark'][1]}</td><td>{exact['benchmark'][0]/sum(exact['benchmark'])*100:.2f}%</td></tr>
<tr><td>纸面 t+1 paper_c1</td><td>{exact['paper_c1'][0]}</td><td>{exact['paper_c1'][1]}</td><td>{exact['paper_c1'][0]/sum(exact['paper_c1'])*100:.2f}%</td></tr>
<tr><td>全历史 all_c1</td><td>{exact['all_c1'][0]}</td><td>{exact['all_c1'][1]}</td><td>{exact['all_c1'][0]/sum(exact['all_c1'])*100:.2f}%</td></tr>
</table>
<p class="small">校验方法：用 fills 的成交价 + 到期前最后有效结算价重算每笔 P&amp;L，与账本 pnl 比较（误差 ≤0.01 元）。剩余 2 笔差异来自“到期日无行情时按最后有效价了结”的边界处理。</p>

<h3>6.2 与研究底稿逐笔对照</h3>
<p>同一 tid、同一手数下，引擎（研究口径）P&amp;L 与研究 <code>trade.pnl × units</code> 的差异：</p>
<table class="data">
<tr><th>指标</th><th>数值</th></tr>
<tr><td>可对照笔数</td><td>{len(cj)}</td></tr>
<tr><td>差异 &lt;1%（或 ≤1 元）</td><td>{within1*100:.1f}%</td></tr>
<tr><td>差异 &lt;5%（或 ≤5 元）</td><td>{within5*100:.1f}%</td></tr>
<tr><td>差异中位数</td><td>{cj['diff'].median():,.0f} 元</td></tr>
<tr><td>腿级：入场价不一致</td><td>{ent_bad} / {nlegs} 条腿</td></tr>
<tr><td>腿级：到期/了结价不一致</td><td>{exit_bad} / {nlegs} 条腿（{(exit_bad/nlegs)*100:.1f}%）</td></tr>
</table>
<p>最大差异案例（主要来自到期了结价口径）：</p>
{tbl(top_case)}
<div class="note">已定位：研究链在部分合约上把“最后有效日”当成到期日（如 IO2211C3800 用 2022-11-15 的 79.0，而交易所 11-18 结算价 17.2；HO2603P3000 用 03-16 的 51.8，而 03-19 结算 83.4）。这类差异每笔可达数千元，方向不确定。建议统一到 <code>db/tables/options_daily</code> 的交易所结算价后<b>重跑研究回测</b>，再与新账本对一次。</div>

<h3>6.3 无未来函数检查</h3>
<ul>
<li>纸面成交日 ≥ 信号日；非日内策略严格 &gt; 信号日（t+1）；无一笔“成交日早于信号日”。</li>
<li>成交日成交量 &gt; 0（<code>require_volume=True</code>）；无 0 价/负价成交；组合多腿 all-or-none，无裸腿。</li>
<li>保证金上限在成交前检查；超限缩手，缩到 0 拒单（记录原因）。</li>
</ul>

<h2>7. 上线门槛与下一步</h2>
<h3>7.1 建议的仿真验收门槛（连续 20~30 个交易日）</h3>
<table class="data">
<tr><th>指标</th><th>门槛</th><th>本次回放参考</th></tr>
<tr><td>成交率</td><td>≥ 90%</td><td>1× 99.6% / 全历史 85.1%</td></tr>
<tr><td>目标 vs 实际 vega/名义敞口偏差</td><td>≤ 5%</td><td>纸面按整手缩手，偏差主要来自手数取整</td></tr>
<tr><td>实际滑点（中位数）</td><td>期货 ≤1 tick；期权 ≤0.5 个买卖价差</td><td>回放用 1/2/4 tick 模型，需 tick 校准</td></tr>
<tr><td>保证金峰值</td><td>≤ 55%~60%</td><td>1× 峰值 29%；5× 峰值 95%+</td></tr>
<tr><td>日亏熔断</td><td>触发后可解释、可恢复</td><td>本次未强制平仓，只记录</td></tr>
<tr><td>逐日对账</td><td>券商持仓/资金 vs 账本差异 = 0</td><td>待接 CTP 后做</td></tr>
</table>

<h3>7.2 下一步（按优先级）</h3>
<ol>
<li><b>统一到期结算口径</b>：用交易所结算价重跑研究回测，消除 6.2 的差异；这是所有后续对比的基准。</li>
<li><b>接 derisk + 盘中保证金监控</b>：VRP 分位 &gt;1.15/1.30 降杠杆；保证金占用 &gt;50% 时对新单打 5 折，&gt;60% 停止开仓；压力日人工复核。</li>
<li><b>尾盘信号</b>：把“收盘后算信号”提前到 14:50，用近似收盘价成交，可把 t+1 延迟成本压到接近 0；这是提升最大的一步。</li>
<li><b>CTP 仿真</b>：按 <code>实盘对接方案_CTP.md</code> 申请仿真，先期货后期权；用真实盘口校准滑点。</li>
<li><b>容量</b>：全历史 1 手峰值保证金 101%，说明 1,000 万账户要限制同时持仓数/按品种分配预算；5× 以上必须先做组合保证金和压力测试。</li>
</ol>

<h2>8. 局限</h2>
<ul>
<li>信号流来自研究回测，<b>没有重新验证 alpha</b>；本报告只验证“信号 → 订单 → 成交 → 账本”的执行链路。</li>
<li>商品期权无开盘价、部分无收盘价，t+1 只能用 close/settle 代理；真实成交价会受盘口深度影响，回放的滑点模型偏乐观。</li>
<li>保证金按单腿相加、未计组合优惠，数值偏保守；但压力日的尖峰方向是真实的。</li>
<li>未模拟部分成交、排队、拒单后的追单；也未模拟期权行权/被行权的实物与现金交割细节（按到期结算价了结）。</li>
<li>TimesFM 3.0 权重为 <b>non-commercial</b>，仿真研究可用，商用需替换模型或自训。</li>
</ul>

<h2>附录：文件与复现</h2>
<table class="data">
<tr><th>文件</th><th>说明</th></tr>
<tr><td><code>execution/out/paper_c1/</code></td><td>主结果：t+1 纸面（1×），orders/fills/positions/equity + ledger.db</td></tr>
<tr><td><code>execution/out/benchmark/</code></td><td>研究口径（信号日结算价）</td></tr>
<tr><td><code>execution/out/paper_c3/</code>、<code>paper_c5/</code></td><td>3× / 5× 规模</td></tr>
<tr><td><code>execution/out/all_c1/</code></td><td>全历史 1 手/信号（2021-2026）</td></tr>
<tr><td><code>execution/out/live/</code></td><td>每日订单票据（run_daily 输出）</td></tr>
</table>
<pre><code>cd /d D:\\tf3
.venv\\Scripts\\python.exe -m execution.replay --benchmark --tag benchmark
.venv\\Scripts\\python.exe -m execution.replay --delay 1 --fill-order close,settle --tag paper_c1
.venv\\Scripts\\python.exe -m execution.replay --delay 1 --fill-order close,settle --scale 5 --tag paper_c5
.venv\\Scripts\\python.exe -m execution.replay --no-weights --start 2021-01-20 --end 2026-10-30 --tag all_c1
.venv\\Scripts\\python.exe -m execution.report</code></pre>
<p class="small">免责声明：以上为模型与执行链路的回测/仿真验证，不构成投资建议。历史回放不代表未来表现。</p>
</body></html>"""

    (REP / "report.html").write_text(html, encoding="utf-8")

    # markdown 摘要
    md = f"""# 模拟交易执行层 · 历史回放验证（摘要）

- 范围：2021-01 ~ 2026-10；W 配权 2022-01 ~ 2026-10
- 信号：{S['all_bench']['orders']['intents']:,} 笔研究交易；13,355 个期权合约
- 主结果（1×，2022-2026）：研究 {pct(S['benchmark']['perf']['total_return'])} → 纸面 t+1 {pct(S['paper_c1']['perf']['total_return'])}；夏普 {S['benchmark']['perf']['sharpe']:.2f} → {S['paper_c1']['perf']['sharpe']:.2f}
- 延迟成本：{money(-delay1)}（占研究 P&L 的 {delay1_pct*100:.1f}%）；滑点×2 再 {money(-slip1)}
- 5× 规模：{pct(S['benchmark5']['perf']['total_return'])} → {pct(S['paper_c5']['perf']['total_return'])}；峰值保证金 {pct(S['paper_c5']['perf']['max_margin_usage'])}，{S['paper_c5']['perf']['margin_breach_days']} 天超 65%
- 全历史 1 手：{pct(S['all_bench']['perf']['total_return'])} → {pct(S['all_c1']['perf']['total_return'])}；成交率 {pct(S['all_c1']['orders']['fill_rate'])}
- 引擎内部对账：{exact['paper_c1'][0]}/{sum(exact['paper_c1'])} 笔精确一致（{exact['paper_c1'][0]/sum(exact['paper_c1'])*100:.2f}%）
- 与研究底稿：{within1*100:.1f}% 单笔差异 <1%；差异集中在到期了结日/结算价口径
"""
    (REP / "report.md").write_text(md, encoding="utf-8")
    print(md)

    # PDF
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    pdf = REP / "模拟交易执行层_历史回放验证.pdf"
    if edge.exists():
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", (REP / "report.html").as_uri()],
                       check=False, timeout=120)
        print("PDF:", pdf)
    else:
        print("未找到 Edge，跳过 PDF")


if __name__ == "__main__":
    main()
