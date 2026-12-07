"""把三条腿的持仓快照写成一份 PDF（2026-12-01）。

读 `portfolio/out/pos_all.json`（`positions_snapshot.py` 的产物），不重跑计算。
产出：报告归档_20261201_下一步全流程/09_持仓快照.{md,html,pdf} + 根目录 持仓快照_20261201.pdf
用法：python -m portfolio.report_positions
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.rpt import FIG, plot_bars, save_report, say

OUT = Path(__file__).resolve().parents[1] / "portfolio" / "out"
CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲", "trend": "海龟趋势"}
SLEEVE = {"sv": 0.45, "arb": 0.20, "cs": 0.10, "trend": 0.25}
CAP = 1.1e8


def money(x) -> str:
    try:
        x = float(x)
    except Exception:      # noqa: BLE001
        return "—"
    if not np.isfinite(x):
        return "—"
    return f"{x/1e4:,.1f} 万" if abs(x) >= 1e4 else f"{x:,.0f}"


def tbl(df: pd.DataFrame, cols: list[tuple[str, str, str]], fmts: dict | None = None) -> str:
    """cols = [(字段, 表头, 对齐)]，fmts = {字段: 格式}"""
    fmts = fmts or {}
    head = "| " + " | ".join(c[1] for c in cols) + " |"
    align = "|" + "|".join("---:" if c[2] == "r" else "---" for c in cols) + "|"
    rows = []
    for _, r in df.iterrows():
        cells = []
        for key, _, al in cols:
            v = r.get(key, "—")
            f = fmts.get(key)
            if f == "money":
                cells.append(money(v))
            elif f == "pct1":
                cells.append(f"{float(v):.4f}%" if np.isfinite(float(v)) else "—")
            elif f == "x2":
                cells.append(f"{float(v):.2f}" if np.isfinite(float(v)) else "—")
            elif f == "x1":
                cells.append(f"{float(v):.1f}" if np.isfinite(float(v)) else "—")
            elif f == "num1s":
                cells.append(f"{float(v):,.1f}" if np.isfinite(float(v)) else "—")
            elif f == "int":
                cells.append(f"{int(v):,}" if pd.notna(v) else "—")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return head + "\n" + align + "\n" + "\n".join(rows)


def main():
    D = json.load(open(OUT / "pos_all.json", encoding="utf-8"))
    dates = list(D)

    # ---- 图：三个日期的分腿当日盈亏 + 保证金占用
    pnl_rows = []
    for d in dates:
        p = D[d]["pnl"]
        for k in SLEEVE:
            pnl_rows.append({"date": d, "leg": CN[k], "pnl": p.get(k, 0) / 1e4})
    P = pd.DataFrame(pnl_rows)
    fig1 = None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        piv = P.pivot(index="date", columns="leg", values="pnl")
        ax = piv.plot(kind="bar", figsize=(9.4, 3.8), width=0.78)
        ax.set_title("三个交易日的当日盈亏，按腿拆开（万元）", fontsize=10.5)
        ax.set_ylabel("万元")
        ax.axhline(0, color="#334155", lw=0.8)
        ax.grid(alpha=0.25, axis="y")
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=0)
        fig1 = FIG / "fig_pos_pnl.png"
        plt.tight_layout()
        plt.savefig(fig1, dpi=140)
        plt.close()
        # 保证金占比
        marg = {}
        for d in dates:
            tr = pd.DataFrame(D[d]["trend"])
            mg = float(tr["margin"].sum()) if len(tr) else 0.0
            mg += float(D[d]["sv_info"].get("margin", 0))
            ar = pd.DataFrame(D[d]["arb"])
            mg += 0.25 * (float(ar["margin"].sum()) if len(ar) else 0.0)
            mg += float(D[d]["cs"].get("hedge_notional", 0)) * 0.12
            marg[d] = mg / CAP * 100
        fig2 = plot_bars(list(marg), list(marg.values()), FIG / "fig_pos_margin.png",
                         "三个日期的总保证金占用（占本金 %）", ylabel="占用 %", color="#0d9488")
    except Exception as e:                  # noqa: BLE001
        say(f"[warn] 画图失败 {e}")
        fig2 = None

    # ---- 逐日章节
    secs = []
    for d in dates:
        v = D[d]
        p = v["pnl"]
        tr = pd.DataFrame(v["trend"])
        sv = pd.DataFrame(v["sv"])
        ar = pd.DataFrame(v["arb"])
        cs = v["cs"]

        tr_margin = float(tr["margin"].sum()) if len(tr) else 0.0
        tr_notional = float(tr["notional"].sum()) if len(tr) else 0.0
        tr_pnl = float(tr["pnl"].sum()) if len(tr) else 0.0
        sv_margin = float(v["sv_info"].get("margin", 0))
        ar_margin = float(ar["margin"].sum()) if len(ar) else 0.0
        cs_notional = float(cs.get("invested", 0)) if cs.get("ok") else 0.0
        cs_margin = float(cs.get("hedge_notional", 0)) * 0.12 if cs.get("ok") else 0.0
        total_margin = tr_margin + sv_margin + 0.25 * ar_margin + cs_margin

        sec = [f"## {d} 的持仓（{p.get('date', d)}）", ""]
        sec += ["| 项目 | 数值 |", "|---|---:|",
                f"| 组合权益 | {money(p.get('equity', CAP))}（累计 {p.get('cum_pct', 0):+.2f}%）|",
                f"| 当期回撤 | {p.get('dd_pct', 0):.2f}% |",
                f"| **当日盈亏** | **{money(p.get('total', 0))}（{p.get('total_pct', 0):+.3f}%）** |",
                f"| 持仓数量 | 期货 {len(tr)} 个品种 / 期权卖方 {len(sv)} 个品种 / 期权套利 {len(ar)} 笔 / 股票 {cs.get('n', 0)} 只 + IM {cs.get('contracts', 0)} 手 |",
                f"| 保证金占用 | 约 {total_margin/CAP*100:.1f}%（期货 {tr_margin/CAP*100:.1f}%、卖方 {sv_margin/CAP*100:.1f}%、套利 {(0.25*ar_margin)/CAP*100:.1f}%、股指 {(cs_margin/CAP)*100:.1f}%）|",
                f"| 若按 2.03x 杠杆 | 当日盈亏约 {money(p.get('total', 0)*2.03)}（{p.get('total_pct', 0)*2.03:+.3f}%），保证金占用约 {total_margin/CAP*2.03*100:.0f}% |",
                ""]
        sec += ["### ① 海龟趋势（Top10 选品）", ""]
        if len(tr):
            sec.append(tbl(tr, [("prod", "品种", "l"), ("side", "方向", "l"),
                                ("qty", "手数", "r"), ("entry", "开仓价", "r"),
                                ("entry_date", "开仓日", "l"), ("px", "当前价", "r"),
                                ("pnl", "浮动盈亏", "r"), ("r_mult", "R 倍数", "r"),
                                ("stop", "止损位", "r"), ("N", "N(波幅)", "r"),
                                ("notional", "名义市值", "r"), ("margin", "保证金", "r")],
                           dict(entry="x1", px="x1", stop="x1", N="x1", pnl="money",
                                notional="money", margin="money", r_mult="x2", qty="int")))
            sec.append("")
            sec.append(f"> 合计：名义 {money(tr_notional)}、保证金 {money(tr_margin)}、"
                       f"浮动盈亏 {money(tr_pnl)}；每笔开仓风险 = 趋势腿本金的 0.5%（约 "
                       f"{0.005*CAP*SLEEVE['trend']/1e4:.0f} 万），止损为 2N。")
        else:
            sec.append("> 当天没有持仓（没有品种同时满足「在 Top10 内」和「刚突破 15 日通道」）。")
        sec.append("")

        sec += ["### ② 期权卖方（S1：IV>实际波动且 IV 分位偏高 → 卖平值跨式）", ""]
        if len(sv):
            sec.append(tbl(sv, [("prod", "品种", "l"), ("expiry", "到期日", "l"),
                                ("dte", "DTE", "r"), ("c_contract", "卖出 call", "l"),
                                ("p_contract", "卖出 put", "l"), ("strike", "行权价", "r"),
                                ("iv", "IV%", "r"), ("rv", "实际波动%", "r"),
                                ("iv_pct", "IV分位%", "r"), ("prem", "权利金/吨", "r"),
                                ("qty", "手数", "r"), ("prem_total", "收权利金", "r"),
                                ("margin", "保证金", "r")],
                           dict(strike="x1", iv="x1", rv="x1", iv_pct="x1", prem="x1",
                                qty="int", prem_total="money", margin="money")))
            sec.append("")
            sec.append(f"> 合计：收权利金 {money(v['sv_info'].get('prem', 0))}、"
                       f"保证金 {money(sv_margin)}（卖方腿本金的 {sv_margin/(CAP*SLEEVE['sv'])*100:.0f}%）。"
                       "卖跨式的意思是「同时卖出一个 call 和一个 put」，只要到期时价格不大幅离开行权价，就赚权利金。")
        else:
            sec.append("> 当天没有品种满足「IV > 实际波动 + IV 分位 ≥50%」——**不便宜就不卖**，空仓也是仓位。")
        sec.append("")

        sec += ["### ③ 期权套利（日历/反向价差，套的是同一品种不同月份的不合理价差）", ""]
        if len(ar):
            sec.append(tbl(ar, [("prod", "品种", "l"), ("kind", "类型", "l"),
                                ("expiry", "到期日", "l"), ("strike", "行权价", "r"),
                                ("n", "手数", "r"), ("sgn", "方向", "r"),
                                ("c0", "开仓 call", "r"), ("p0", "开仓 put", "r"),
                                ("c_now", "现 call", "r"), ("p_now", "现 put", "r"),
                                ("left_days", "剩余天", "r"), ("margin", "保证金", "r"),
                                ("mtm", "浮动盈亏(价差)", "r")],
                           dict(strike="x1", c0="x1", p0="x1", c_now="x1", p_now="x1",
                                n="int", margin="money", mtm="money")))
            sec.append("")
            sec.append(f"> 合计保证金 {money(ar_margin)}（按 25% 折成占用 {money(0.25*ar_margin)}）。"
                       "浮动盈亏只按期权价差重估，未计期货对冲腿。")
        else:
            sec.append("> 当天没有在建的套利头寸。")
        sec.append("")

        sec += ["### ④ 股指对冲（中证1000 选股多头 + IM 空头）", ""]
        if cs.get("ok"):
            sec.extend(["| 项目 | 数值 |", "|---|---:|",
                       f"| 股票只数 | {cs['n']} 只 |",
                       f"| 股票市值 | {money(cs['invested'])}（现金 {cs['cash_pct']*100:.1f}%）|",
                       f"| 组合 β（80日） | {cs['beta']:.2f} |",
                       f"| IM 空头 | {cs['contracts']} 手（名义 {money(cs['hedge_notional'])}）|",
                       f"| 对冲比例 | {cs['hedge_ratio']*100:.1f}% |",
                       f"| 前 10 大权重合计 | {cs['top10']*100:.1f}%（单票最大 {cs['max_single']*100:.2f}%）|",
                       ""])
            st = pd.DataFrame(cs["stocks"]).sort_values("amount", ascending=False)
            sec.append(tbl(st, [("code", "代码", "l"), ("name", "名称", "l"),
                               ("price", "价格", "r"), ("shares", "股数", "r"),
                               ("amount", "金额", "r"), ("w_actual", "权重%", "r")],
                           dict(price="x2", shares="int", amount="money",
                                w_actual=lambda v: f"{float(v)*100:.2f}%")))
            sec.append("")
            sec.append(f"> 其余 {cs['rest_n']} 只合计 {money(cs['rest_amount'])}，不逐只列出。"
                       "对冲腿的做法是「买一篮子股票、同时空 IM 股指期货」，赚的是选股相对指数的超额。")
        else:
            sec.append(f"> 这一天的股票打分不可用（{cs.get('msg', '缺数据')}），只列其余三条腿。")
        sec.append("")

        sec += ["### ⑤ 当日盈亏归因", ""]
        pn = [(CN[k], p.get(k, 0)) for k in SLEEVE]
        sec.extend(["| 腿 | 当日盈亏 | 占本金 |", "|---|---:|---:|"])
        for nm, x in pn:
            sec.append(f"| {nm} | {money(x)} | {x/CAP*100:+.3f}% |")
        sec.append(f"| **合计** | **{money(p.get('total', 0))}** | **{p.get('total_pct', 0):+.3f}%** |")
        sec.append("")
        secs.append("\n".join(sec))

    # ---- 对比
    cmp_rows = []
    for d in dates:
        v = D[d]
        p = v["pnl"]
        tr = pd.DataFrame(v["trend"])
        cmp_rows.append({
            "日期": d, "权益": p.get("equity", CAP), "当日盈亏": p.get("total", 0),
            "累计": p.get("cum_pct", 0), "回撤": p.get("dd_pct", 0),
            "期货持仓": len(tr), "卖方品种": len(pd.DataFrame(v["sv"])),
            "套利笔数": len(pd.DataFrame(v["arb"])), "股票只数": v["cs"].get("n", 0),
            "期货保证金": float(tr["margin"].sum()) if len(tr) else 0,
            "卖方保证金": float(v["sv_info"].get("margin", 0))})
    C = pd.DataFrame(cmp_rows)

    md = f"""# 持仓长什么样：期权卖方 + 期权套利 + 股指对冲 + 海龟 Top10

> 2026-12-01 ｜ 本金 **1.1 亿**（= 1100 万的 10 倍，只为让手数是整数；比例完全一致）
> 四条腿配比：期权卖方 45% / 期权套利 20% / 股指对冲 10% / 海龟趋势 25%
> 三个交易日：**2023-02-28**（趋势腿最难受的时候）、**2026-06-30**（年中）、**2026-11-18**（最近一期）
> 代码 `portfolio/positions_snapshot.py`、`portfolio/report_positions.py`

## 0. 先说清楚：这是什么、不是什么

**是什么**：按四条腿各自公开的规则，用当天真实报价重建出来的**纸面持仓**——
每张合约、每个行权价、每个品种的手数，都是能对着盘面核对的。

**不是什么**：不是券商/期货公司的实盘回报单，也不是 2023 年当时真的下了这些单。
（股指对冲用的是当期打分生成的股票清单；2023 年那期打分是复刻宇宙口径。）

![三天的分腿盈亏](figs/fig_pos_pnl.png)

## 1. 三天一览

{tbl(C, [("日期", "日期", "l"), ("权益", "权益", "r"), ("当日盈亏", "当日盈亏", "r"),
         ("累计", "累计%", "r"), ("回撤", "回撤%", "r"), ("期货持仓", "期货品种", "r"),
         ("卖方品种", "卖方品种", "r"), ("套利笔数", "套利笔数", "r"),
         ("股票只数", "股票只数", "r"), ("期货保证金", "期货保证金", "r"),
         ("卖方保证金", "卖方保证金", "r")],
     dict(权益="money", 当日盈亏="money", 累计="x2", 回撤="x2", 期货保证金="money",
          卖方保证金="money", 期货持仓="int", 卖方品种="int", 套利笔数="int", 股票只数="int"))}

**三个日期看下来，最重要的三件事：**

1. **平时真正占保证金的是趋势腿和期权卖方**，选股腿/套利腿名义大但保证金小；
2. **期权卖方经常是「空仓」**（2023-02-28 和 2026-06-30 只有 1~2 个品种合格）——
   因为规则是「IV 不高于实际波动就不卖」，不便宜就不干活；
3. **趋势腿一天能亏掉 −19 万（2023-02-28）**，也能一天赚 +26 万（2026-11-18）——
   这就是为什么它必须按 N（波幅）算手数，而不是按「买多少钱」。

---

{secs[0]}

---

{secs[1]}

---

{secs[2]}

---

## 2. 三天的保证金占用对比

![保证金占用](figs/fig_pos_margin.png)

> 占用在 **20%~30%** 之间：这就是 1x 的实际水平（配置里的「70% 资金使用率」是再乘 2.03 倍杠杆之后的事）。

## 3. 怎么读这些表（大白话版）

| 名词 | 什么意思 |
|---|---|
| 手数 | 期货/期权的「张数」。1 手螺纹钢 = 10 吨，1 手 IM = 200 元/点 |
| 名义市值 | 手数 × 价格 × 合约乘数。这是「你管着多少钱的货」，不是「你花了多少钱」|
| 保证金 | 名义市值 × 12% 左右。这是「你实际被锁住的钱」|
| N / 2N | 20 日平均真实波幅；海龟用 2N 当止损距离，所以「每笔亏多少」是固定的 0.5% |
| R 倍数 | 当前浮盈相当于「几个 2N」。+2R = 赚了两个止损的距离 |
| IV / 实际波动 | 期权贵不贵：IV 是报价里隐含的波动，实际波动是过去 20 天真的走了多少 |
| IV 分位 | 今天的 IV 在过去一年里排第几（90% = 比过去 90% 的日子都贵）|
| 卖跨式 | 同时卖一个 call + 一个 put，赚时间价值；价格大涨大跌都亏 |
| 对冲比例 | 空头 IM 的名义 ÷ 股票市值。100% = 完全对冲掉大盘涨跌，只留选股超额 |

## 4. 局限（必须看）

1. **趋势腿的手数是按「0.5% 风险 / 2N」算的**，所以名义市值占比会很大（单品种 20~30% 名义），
   但保证金只有 12%，合计占用 ~25%；
2. **期权卖方只按规则重建**（S1：卖平值跨式、DTE 20~40、IV>实际波动、IV 分位 ≥50%），
   和真实 9 个 sleeve 的组合不完全一样；
3. **期权套利的浮动盈亏只算期权价差**，没把期货对冲腿算进去，所以它不是完整的当日损益；
4. **股指对冲的股票清单**在 2026-06-30 用的是「复刻宇宙」打分（官方宇宙打分只有 10-30 与 11-18 两期），
   2023-02-28 更是用当期打分 + 2026 年官方权重做的示意，**不代表当年的真实持仓**；
5. 所有当日盈亏（表格里的「当日盈亏」）用的是**回测腿收益**（`legs5_all.parquet`），
   所以它是「这套仓位当天应该赚/亏多少」，而不是从持仓明细逐笔相加出来的
   （两者方向一致，数值会有小差异，因为明细是重建的）。

## 5. 复现

```bat
cd /d D:\\tf3
set PYTHONIOENCODING=utf-8
.venv\\Scripts\\python.exe -m portfolio.positions_snapshot
.venv\\Scripts\\python.exe -m portfolio.report_positions
```

想换日期：改 `portfolio/positions_snapshot.py` 里的 `DATES = ["2023-02-28", "2026-06-30", "2026-11-18"]`。
"""
    pdf = save_report(md, "09_持仓快照", root_copy="持仓快照_20261201.pdf")
    say(f"-> {pdf}")
    return pdf


if __name__ == "__main__":
    main()
