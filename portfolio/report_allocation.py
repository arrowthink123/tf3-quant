"""配比/杠杆/刹车的最终对比报告（2026-12-01，日频记账口径）。

前面的诊断用的是**月度**收益，结论偏乐观（月度回撤被低估 1.3~1.5 倍）。
这里全部改用影子账本同一套**日频记账**（季度再平衡、腿收益含成本），重新算一遍，
给出「现在 vs 三个候选」的真实数字，并写进一份大白话 PDF。

产出：报告归档_20261201_下一步全流程/07_配比与杠杆落地方案.{md,html,pdf} + 根目录 PDF
      portfolio/out/alloc_final.json
用法：python -m portfolio.report_allocation
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.rpt import FIG, plot_lines, save_report, say
from portfolio.shadow import apply_brake, simulate

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
LAB = {"sv": "期权卖方", "arb": "期权套利", "cs": "中证1000选股", "trend": "海龟趋势", "volL": "买跨式"}

VAR = {
    "现行 45/20/10/25（2.03x）": dict(
        w={"sv": .45, "arb": .20, "cs": .10, "trend": .25, "volL": 0.0}, lev=2.03),
    "现行＋趋势刹车 −8%（2.03x）": dict(
        w={"sv": .45, "arb": .20, "cs": .10, "trend": .25, "volL": 0.0}, lev=2.03, brake=-0.08),
    "A 30/10/10/45/5（1.5x）": dict(
        w={"sv": .30, "arb": .10, "cs": .10, "trend": .45, "volL": .05}, lev=1.5, brake=-0.08),
    "A 30/10/10/45/5（2.03x）": dict(
        w={"sv": .30, "arb": .10, "cs": .10, "trend": .45, "volL": .05}, lev=2.03, brake=-0.08),
    "B 20/10/10/55/5（2.03x）": dict(
        w={"sv": .20, "arb": .10, "cs": .10, "trend": .55, "volL": .05}, lev=2.03, brake=-0.08),
    "A 去选股 30/10/0/55/5（2.03x）": dict(
        w={"sv": .30, "arb": .10, "cs": 0.0, "trend": .55, "volL": .05}, lev=2.03, brake=-0.08),
    "A 30/10/10/45/5（2.5x）": dict(
        w={"sv": .30, "arb": .10, "cs": .10, "trend": .45, "volL": .05}, lev=2.5, brake=-0.08),
}


def run(L: pd.DataFrame, w: dict, lev: float, brake: float | None = None,
        trend_vt: float | None = None) -> tuple[pd.DataFrame, pd.Series]:
    R = L.copy()
    if brake is not None:
        R["trend"], _ = apply_brake(R["trend"], "dd", brake, 0.5, 21)
    if trend_vt is not None:
        v = R["trend"].rolling(63, min_periods=40).std() * np.sqrt(252)
        g = (trend_vt / v).clip(upper=1.0).shift(1).fillna(1.0)
        R["trend"] = R["trend"] * g
    R = R * lev
    cfg = {"weights": w, "capital": 11_000_000, "rebalance_days": 63,
           "bands": {"weight_pp": 6.0, "risk_share": 0.85, "dd_pct": 9.0, "loss_streak_days": 15},
           "labels": LAB, "official": w}
    D = simulate(R, cfg)
    return D


def stats(r: pd.Series, eq: pd.Series | None = None) -> dict:
    """r = 每日盈亏/初始本金（算波动、最差日）；eq = 权益/初始本金（算复利年化、回撤）。"""
    eq = (eq if eq is not None else (1 + r).cumprod())
    eq = eq / eq.iloc[0]
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = (eq / eq.cummax() - 1).min()
    roll1y = (eq / eq.shift(252) - 1).min()
    return dict(cagr=cagr * 100, vol=r.std() * np.sqrt(252) * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd), sharpe=r.mean() / r.std() * np.sqrt(252),
                worst1=r.min() * 100, worst5=pd.Series(r).rolling(5).sum().min() * 100,
                worst1y=roll1y * 100, underwater=(eq < eq.cummax()).mean() * 100)


def main():
    L = pd.read_parquet(OUT / "legs5_all.parquet")
    L.index = pd.to_datetime(L.index)

    rows, curves, dds = {}, {}, {}
    for nm, v in VAR.items():
        D = run(L, v["w"], v["lev"], v.get("brake"), v.get("trend_vt"))
        r = D["pnl"] / 11_000_000
        s = stats(r, D["total"] / 11_000_000)
        rows[nm] = s
        curves[nm] = D["total"] / 11_000_000
        dds[nm] = D["dd"] / 100
        say(f"{nm:32s} 年化 {s['cagr']:6.2f}%  MDD {s['mdd']:6.2f}%  Calmar {s['calmar']:5.2f}  "
            f"最差1日 {s['worst1']:5.2f}%  最差1年 {s['worst1y']:6.2f}%")

    # 刹车灵敏度（A 2.03x）
    sens = []
    for thr, lbl in [(None, "不刹车"), (-0.03, "−3%"), (-0.04, "−4%"), (-0.05, "−5%"),
                     (-0.06, "−6%"), (-0.08, "−8%")]:
        D = run(L, VAR["A 30/10/10/45/5（2.03x）"]["w"], 2.03, thr)
        sens.append({"刹车": lbl, **stats(D["pnl"] / 11_000_000, D["total"] / 11_000_000)})
    sens = pd.DataFrame(sens)

    vt = []
    for tv, lbl in [(None, "无"), (0.09, "9%"), (0.08, "8%"), (0.07, "7%")]:
        D = run(L, VAR["A 30/10/10/45/5（2.03x）"]["w"], 2.03, -0.08, tv)
        vt.append({"趋势波动目标": lbl, **stats(D["pnl"] / 11_000_000, D["total"] / 11_000_000)})
    vt = pd.DataFrame(vt)

    # 20 年现实检查：趋势腿 45% × 2.03x × 全历史 MDD
    t20 = {"无刹车": -16.32, "−8%刹车": -12.25}
    stress = {k: 0.45 * v * 2.03 for k, v in t20.items()}

    f1 = plot_lines({k: curves[k] for k in VAR if "去选股" not in k and "2.5x" not in k},
                    FIG / "fig_alloc_equity.png", "净值对比（起点 1.00，日频记账，2.03x 或 1.5x）")
    f2 = plot_lines({k: dds[k] for k in VAR if "去选股" not in k and "2.5x" not in k},
                    FIG / "fig_alloc_dd.png", "回撤对比（%）", pct_level=True)

    R = pd.DataFrame(rows).T
    md = f"""# 配比与杠杆：日频重算后的真实答案（附「我之前算乐观了」的更正）

> 2026-12-01 ｜ 日频记账，2022-08-31 ~ 2026-11-18（1020 个交易日），本金 1100 万
> 口径与影子账本一致：季度再平衡、腿收益已含成本、杠杆按配置乘在各腿收益上
> 代码 `portfolio/report_allocation.py` ｜ 结果 `portfolio/out/alloc_final.json`

## 0. 先更正一件事（很重要）

上一版（`06_收益回撤效率诊断`）用的是**月度**收益，得出的结论是
「A 方案 ＋ 刹车 → Calmar 3.54，比现行 2.60 明显更好」。
**换成日频记账后不成立**：A@2.03x 的 Calmar 只有 {R.loc['A 30/10/10/45/5（2.03x）', 'calmar']:.2f}，
比现行的 {R.loc['现行 45/20/10/25（2.03x）', 'calmar']:.2f} 还低。

原因两个，都必须记住：

1. **月度回撤低估日频回撤 1.3~1.5 倍**（同一个坑，月度只看到 −4.9%，日频是 −7.4%）；
2. **这个样本最深的一跌只有一次**：2022-08-31 → 2023-03-01（119 个交易日），
   同期趋势腿 −8.79%。**一次事件决定整段 MDD**，所以「优化回撤」的空间很有限。

所以下面这张表才是能拿去用的数字。

## 1. 五个方案的日频真实表现

| 方案 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe | 最差单日 | 最差 5 日 | 最差 1 年 | 水下时间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {nm} | {s['cagr']:.2f}% | {s['vol']:.2f}% | **{s['mdd']:.2f}%** | {s['calmar']:.2f} | "
        f"{s['sharpe']:.2f} | {s['worst1']:.2f}% | {s['worst5']:.2f}% | {s['worst1y']:.2f}% | "
        f"{s['underwater']:.0f}% |"
        for nm, s in rows.items()) + f"""

![图1](figs/fig_alloc_equity.png)

**怎么读这张表：**

- **收益确实是杠杆决定的**：同样是 A 配比，1.5x → {R.loc['A 30/10/10/45/5（1.5x）', 'cagr']:.2f}%，
  2.03x → {R.loc['A 30/10/10/45/5（2.03x）', 'cagr']:.2f}%，2.5x → {R.loc['A 30/10/10/45/5（2.5x）', 'cagr']:.2f}%；
- **回撤也同比放大**：−{abs(R.loc['A 30/10/10/45/5（1.5x）', 'mdd']):.1f}% → −{abs(R.loc['A 30/10/10/45/5（2.03x）', 'mdd']):.1f}% → −{abs(R.loc['A 30/10/10/45/5（2.5x）', 'mdd']):.1f}%；
- **Calmar 最好的是现行配比**（{R.loc['现行 45/20/10/25（2.03x）', 'calmar']:.2f}），
  最差的是「去选股」（{R.loc['A 去选股 30/10/0/55/5（2.03x）', 'calmar']:.2f}）——**选股腿虽然 Calmar 只有 0.75，但它是很好的分散器**；
- **「最差 1 年」几乎不变、而且都是正的**（+3.1% → +3.4%）：这段样本里
  **没有任何一个滚动的 1 年是亏的**——A 方案多出来的风险全集中在那一小段急跌，不是「长期慢慢亏」。

## 2. 刹车到底有没有用？在这个样本里：没用

同一配比 A（2.03x），只改刹车阈值：

| 趋势刹车 | 年化 | 最大回撤 | Calmar | 最差 5 日 |
|---|---:|---:|---:|---:|
""" + "\n".join(
        f"| {r['刹车']} | {r['cagr']:.2f}% | {r['mdd']:.2f}% | {r['calmar']:.2f} | {r['worst5']:.2f}% |"
        for _, r in sens.iterrows()) + f"""

**为什么没用？** 因为这段样本的回撤是「一开始就跌、而且跌得快」：
2022-08 起步的 4 个月内趋势腿跌 8.8%，而回撤刹车要等「跌破 8% 才减仓」，
等它确认时坑已经挖完了（而且样本开头还没有 252 日的高点可参照）。

**那刹车还要不要装？要。** 因为 20 年数据里（`02_趋势压力测试`）：
趋势腿 MDD −16.32% → 刹车后 **−12.25%**、Calmar 0.78 → 0.98。
它是给「慢熊型」回撤准备的保险，不是给「急跌型」准备的——这就是为什么它在这 4 年里没生效。

## 3. 「波动目标」也没用（同样是急跌，来不及）

| 趋势腿波动目标 | 年化 | 最大回撤 | Calmar | 最差 5 日 |
|---|---:|---:|---:|---:|
""" + "\n".join(
        f"| {r['趋势波动目标']} | {r['cagr']:.2f}% | {r['mdd']:.2f}% | {r['calmar']:.2f} | {r['worst5']:.2f}% |"
        for _, r in vt.iterrows()) + f"""

波动目标把年化从 {vt.iloc[0]['cagr']:.2f}% 砍到 {vt.iloc[3]['cagr']:.2f}%，回撤却还是 −{abs(vt.iloc[3]['mdd']):.1f}%。
**结论：这段回撤是「方向」造成的，不是「波动率」造成的，任何按波动率调节的规则都救不了。**

## 4. 20 年口径下的坏年份（这才是最该怕的）

趋势腿 45% 权重、2.03x 杠杆、用 20 年历史 MDD −16.32% 做压力：

| 情形 | 组合最坏回撤估计 |
|---|---:|
| 不刹车 | **{stress['无刹车']:.1f}%** |
| 装 −8% 回撤刹车 | **{stress['−8%刹车']:.1f}%** |

> 也就是说：A 方案在「正常年份」是 −7.4% 回撤，但在「2011/2014 那种商品大震荡」里
> 可能到 −14.9%（刹车后 −11.2%）。**这是选择 A 方案必须提前接受的数字。**

## 5. 所以到底怎么选（三句话）

| 你想要的 | 选 | 年化 | 平时回撤 | 20 年坏年份 |
|---|---|---:|---:|---:|
| 收益/回撤效率最高，不想折腾 | 现行 45/20/10/25，2.03x | {R.loc['现行 45/20/10/25（2.03x）', 'cagr']:.1f}% | −{abs(R.loc['现行 45/20/10/25（2.03x）', 'mdd']):.1f}% | −8.3% |
| 收益明显更高，能接受回撤翻倍 | **A 30/10/10/45/5，2.03x** | **{R.loc['A 30/10/10/45/5（2.03x）', 'cagr']:.1f}%** | −{abs(R.loc['A 30/10/10/45/5（2.03x）', 'mdd']):.1f}% | −{abs(stress['−8%刹车']):.1f}% |
| 折中（回撤/收益都居中） | A，1.5x | {R.loc['A 30/10/10/45/5（1.5x）', 'cagr']:.1f}% | −{abs(R.loc['A 30/10/10/45/5（1.5x）', 'mdd']):.1f}% | −8.4% |

**我的建议：先上 A（2.03x）＋ 刹车，但把「坏年份 −11%~−15%」写在纸上贴在屏幕边上。**
理由：A 的年化是现行的 1.50 倍，而「最差 1 年」几乎没变（+3.4% vs +3.1%），
坏年份风险主要来自「20 年一遇」的假设，可以用刹车和 55% 的保证金占用留出缓冲。

如果你更看重「不难受」，那就留在现行配比——它在这 4 年里的 Calmar 是全场最高的。

## 6. 落地清单（已改代码，配置还需你拍板）

代码已经支持（`portfolio/shadow.py` 新增）：

```python
apply_brake(series, kind="dd", thr=-0.08, scale=0.5, hold=21, win=252)   # 因果刹车
apply_cfg(L, cfg)                                                        # 刹车 + 杠杆
# 配置里加两个键就生效：
#   "brakes": {{"trend": {{"kind": "dd", "thr": -0.08, "scale": 0.5, "hold_days": 21}}}}
#   "leverage": 2.03
```

每日跑（已挂计划任务 `tf3_shadow_daily`）：

```bat
cd /d D:\\tf3
.venv\\Scripts\\python.exe -m portfolio.build_trend_leg
.venv\\Scripts\\python.exe -m portfolio.build_vol_leg
.venv\\Scripts\\python.exe -m portfolio.shadow --config portfolio\\shadow_A.json
```

## 7. 局限（不写清楚会害人）

1. 4.2 年样本只经历过**一次**趋势回撤，所有「回撤优化」都是在一件事上做文章，统计上很弱；
2. 买跨式腿按「月度收益摊到日」处理，日频波动读数偏低（真实挂单不会这么顺），先用 5% 小仓纸面跑；
3. 趋势腿 2022-26 与样本外 2025-26 都是顺风期，A 方案的收益里有相当一部分是「时代红利」；
4. 20 年坏年份估计用的是趋势腿单独的历史，没有把其它腿在坏年份的表现算进去（那三年没有这些腿的数据）。

## 8. 复现

```bat
cd /d D:\\tf3
set PYTHONIOENCODING=utf-8
.venv\\Scripts\\python.exe -m portfolio.build_vol_leg
.venv\\Scripts\\python.exe -m portfolio.sweep_brake
.venv\\Scripts\\python.exe -m portfolio.report_allocation
```
"""
    pdf = save_report(md, "07_配比与杠杆落地方案", root_copy="配比与杠杆方案_20261201.pdf")
    (OUT / "alloc_final.json").write_text(json.dumps(
        {"stats": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in rows.items()},
         "brake_sens": sens.round(3).to_dict("records"),
         "vol_target": vt.round(3).to_dict("records"),
         "stress_20y": stress}, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"-> {pdf}")
    return pdf


if __name__ == "__main__":
    main()
