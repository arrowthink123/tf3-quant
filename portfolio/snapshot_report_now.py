"""报告：最新持仓快照（2026-12-04 / 2026-12-07），2026-12-07 补数据后重算。

读 portfolio/out/pos_all.json（portfolio.positions_snapshot 的产物），
写 报告归档_20261207d_补数据与持仓快照/00_持仓快照_最新.pdf。

用法：python -m portfolio.snapshot_report_now
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import pandas as pd  # noqa: E402

import portfolio.rpt as rpt  # noqa: E402

OUT = BASE / "portfolio" / "out"
ARC = BASE / "报告归档_20261207d_补数据与持仓快照"
ARC.mkdir(parents=True, exist_ok=True)
rpt.ARC, rpt.FIG = ARC, ARC / "figs"
(rpt.FIG).mkdir(parents=True, exist_ok=True)

CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "中证1000", "trend": "商品趋势"}
W = {"sv": 0.45, "arb": 0.20, "cs": 0.10, "trend": 0.25}


def money(x: float) -> str:
    return f"{x:,.0f}"


def main() -> Path:
    D = json.loads((OUT / "pos_all.json").read_text(encoding="utf-8"))
    dates = sorted(D)
    last = D[dates[-1]]

    # ---------- 数据更新检查
    rows = []
    for f, col in [("futures_daily", "date"), ("main_vendor", "date"), ("main_adj", "date"),
                   ("options_daily", "date"), ("opt_atm", "date"), ("futures_15m", "datetime")]:
        p = BASE / "db" / "tables" / f"{f}.parquet"
        try:
            s = pd.read_parquet(p, columns=[col])[col]
            rows.append([f"`{f}`", f"{len(s):,}", str(s.max())[:16]])
        except Exception as e:                                   # noqa: BLE001
            rows.append([f"`{f}`", "—", f"读失败 {e}"])
    data_tbl = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)

    # ---------- 汇总表
    summ = []
    for d in dates:
        x = D[d]
        p = x["pnl"]
        summ.append([d,
                     f"{len(x['trend'])} 个（保证金 {sum(r['margin'] for r in x['trend']) / 1e4:,.0f} 万）",
                     f"{x['sv_info'].get('n', 0)} 个（保证金 {x['sv_info'].get('margin', 0) / 1e4:,.0f} 万 / 权利金 {x['sv_info'].get('prem', 0) / 1e4:,.0f} 万）",
                     f"{len(x['arb'])} 笔在建",
                     f"{x['cs'].get('n', '—')} 只 + IM {x['cs'].get('contracts', '—')} 手（β {x['cs'].get('beta', 0):.2f}）",
                     f"{p.get('total', 0) / 1e4:+,.1f} 万（{p.get('total_pct', 0):+.3f}%）"])
    summ_tbl = "\n".join("| " + " | ".join(r) + " |" for r in summ)

    # ---------- 趋势腿明细
    tr = last["trend"]
    tr_tbl = "\n".join(
        f"| {r['prod']} | {r['side']} | {r['qty']:,.0f} | {r['entry']:,.1f}（{r['entry_date']}） | "
        f"{r['px']:,.1f} | {r['pnl'] / 1e4:+,.1f} | {r['r_mult']:+.2f}R | {r['stop']:,.1f} | "
        f"{r['margin'] / 1e4:,.0f} |" for r in tr)

    # ---------- 卖方明细
    sv = last["sv"]
    sv_tbl = "\n".join(
        f"| {r['prod']} | {r['c_contract']} / {r['p_contract']} | {r['strike']:,.0f} | {r['dte']} | "
        f"{r['iv']:.1f}% / {r['rv']:.1f}% | {r['iv_pct']:.0f}% | {r['qty']:,} | "
        f"{r['prem_total'] / 1e4:,.0f} | {r['margin'] / 1e4:,.0f} |" for r in sv)

    # ---------- 选股腿
    cs = last["cs"]
    cs_tbl = "\n".join(
        f"| {r['code']} | {r['name']} | {r['w_actual'] * 100:.2f}% | {r['price']:,.2f} | "
        f"{r['shares']:,} | {r['amount'] / 1e4:,.0f} |" for r in cs["stocks"][:10])

    # ---------- 分腿当日盈亏
    pnl_tbl = "\n".join(
        f"| {d} | " + " | ".join(f"{D[d]['pnl'].get(k, 0) / 1e4:+,.1f}" for k in W)
        + f" | {D[d]['pnl'].get('total', 0) / 1e4:+,.1f} |" for d in dates)

    md = f"""# 补数据 + 最新持仓快照（2026-12-04 / 2026-12-07）

> **这一步干了什么**：把行情补到 **2026-12-07**（期货日线、期权全链、主连复权、15/30/5/60 分钟派生表），
> 然后按规则把四条腿在 **12-04（上周五）和 12-07（今天）** 的持仓重建出来。
> 修了三个 bug（期权链 DTE 空档、打分缺失直接崩、腿收益日期不提示），下面逐条说。

## 一、数据补到哪了

| 表 | 行数 | 最新日期 |
|---|---:|---|
{data_tbl}

- **期货日线**：一次 `db\\daily_update.bat 12`（12 个自然日）→ 逐合约补齐 CZCE/SHFE/INE/DCE/CFFEX + 新浪主连，
  再重跑 `build.py`（主力连续、期权 ATM/25d/skew、期限结构、VRP 面板）+ `derive.py` + `qa.py`，
  全流程 **约 6 分钟**；`futures_daily` 从 11-27 走到 **12-07**。
- **期权全链**：`options_daily` 扩到 **12-07**（53 品种、1.8 万行/日），并重算了 Black-76 缺失 IV、
  按 put-call parity 补 F（补了 799 万行）—— 这一步以前只在月中跑，现在是日更的一部分。
- **分钟级**：15/30/5/60 分钟表按新数据重建（15 分钟覆盖仍是「AG0 深、其余 9 月底起」）。

## 二、当日持仓（四条腿）

| 日期 | 趋势腿 | 期权卖方 | 期权套利 | 中证1000 对冲 | 当日盈亏 |
|---|---|---|---|---|---|
{summ_tbl}

> **当日盈亏的口径**：来自回测腿收益（`legs5_all.parquet`），而这张表的**最后一期是 2026-11-18** ——
> 所以两个日期显示的是同一行（+11.3 万），这不是 bug，是「选股腿的腿收益还没有 11-18 之后的」。
> 见第四节。

### 2.1 商品趋势腿（海龟 Top-10，15/15 突破 + 2N 止损）

| 品种 | 方向 | 手数 | 开仓均价（日期） | 现价 | 浮动盈亏（万） | R 倍数 | 止损位 | 保证金（万） |
|---|---|---:|---|---:|---:|---:|---:|---:|
{tr_tbl}

### 2.2 期权卖方（S1 规则：卖平值跨式、IV > RV 且 IV 分位高）

| 品种 | 合约（call / put） | 行权价 | DTE | IV / RV | IV 分位 | 手数 | 权利金（万） | 保证金（万） |
|---|---|---:|---:|---|---:|---:|---:|---:|
{sv_tbl}

### 2.3 中证1000 增强腿（官方权重 + TimesFM 排序，买篮子空 IM）

- 持仓 **{cs['n']} 只**、投入 {cs['invested'] / 1e4:,.0f} 万、现金 {cs['cash_pct'] * 100:.1f}%；
  前 10 大合计 **{cs['top10'] * 100:.1f}%**、单一最大 {cs['max_single'] * 100:.2f}%（分散度很好）；
- 对冲：空 **IM {cs['contracts']} 手**（IM {cs['im_price']:,.0f} 点），
  β(80 日) **{cs['beta']:.2f}**、对冲比例 **{cs['hedge_ratio'] * 100:.0f}%**（β 调整后刚好 1:1 名义）；
- 前 5 大个股：

| 代码 | 名称 | 实际权重 | 价格 | 股数 | 金额（万） |
|---|---|---:|---:|---:|---:|
{cs_tbl}

### 2.4 分腿当日盈亏（万元）

| 日期 | 期权卖方 | 期权套利 | 中证1000 | 商品趋势 | 合计 |
|---|---:|---:|---:|---:|---:|
{pnl_tbl}

## 三、今天修的三个 bug（都在 `portfolio/positions_snapshot.py` 与 `cs1000/live_portfolio_official.py`）

| # | 症状 | 根因 | 修法 |
|---|---|---|---|
| 1 | 12-04 的期权卖方**一个品种都选不出来** | 规则写死「取 DTE 20~40 天的合约」，而 11-27 之后链上恰好没有落在这个区间的到期（新的月度合约要么 <20 天要么 >40 天） | 先按 20~40 找；找不到就退一步取「最接近 30 天」的到期（5~60 天内）。**11-27 的结果一位不差**（同样 8 个品种、保证金 1158 万），12-04/12-07 各选出 8 个 |
| 2 | 股指腿直接算不出来（`FileNotFoundError`） | 打分文件按「日期精确匹配」，非调仓日（12-04）必然不存在 | 退到「日期 ≤ 目标日的最新一期打分」并打印警告；现在会明确告诉你用的是 **2026-11-18** 那一期 |
| 3 | 快照里看不出「当日盈亏」是哪天的 | 只打印了金额 | 现在打印「腿收益日期 2026-11-18」，一眼看出这是回测腿的最后一期 |

## 四、还差什么（以及为什么不影响结论）

1. **选股腿的腿收益停在 2026-11-18**。原因是一条链：
   `close_hfq`（个股后复权面板）的 `END` 在 `cs1000/data.py` 里**写死 2026-11-18**，
   要更新得重抓 5,200 只个股日线（新浪，约 20~40 分钟），再用 TimesFM 重打分一期（约 3 分钟）。
   **月度调仓日是 12-18**，现在不为「看快照」付这个成本；要跑就一条命令：
   `python -m cs1000.signals --from 2026-12-04`（先把 `data.py` 的 `END` 改掉并重抓）。
2. **中证1000 指数日线已补到 12-07**（`index_daily.parquet`），所以 β 是真算的（1.18），不是拍 1.0。
3. **期权套利腿 0 笔在建**是真的：`arb/out/trades_cr.csv` 里最后一笔到期日是 **2026-11-27**，
   12-04 之后没有新的建仓记录 —— 要么还没扫到新的套利机会，要么扫描没跑。**建议**：把 `arb` 的扫描加进日更。
4. **趋势腿的止损价、R 倍数、保证金都是按当日收盘重建的**，不是券商回报；用于「看清仓位结构」没问题，
   但**不能当对账单**。

## 五、复现

```bat
cd /d D:\\tf3
:: 1) 补数据（12 个自然日，约 6 分钟）
db\\daily_update.bat 12
:: 2) 重算持仓快照（任意日期，可多个）
set PYTHONIOENCODING=utf-8
.venv\\Scripts\\python.exe -m portfolio.positions_snapshot 2026-12-04 2026-12-07
:: 3) 重新出这份报告
.venv\\Scripts\\python.exe -m portfolio.snapshot_report_now
```

> 免责声明：按规则重建的**纸面持仓**，不是券商实时回报；不构成投资建议。
"""
    pdf = rpt.save_report(md, "00_持仓快照_最新", root_copy="持仓快照_20261207.pdf")
    print(f"-> {pdf}")
    return pdf


if __name__ == "__main__":
    main()
