"""趋势 Top10 报告（2026-11-29i）的数字重算 —— 因为「上市前 0 填充」权重 bug 已修。

2026-12-05 的修正（tf_leg_lab/ft4long.build_trend_long 同口径）：
    turtle_products_pnl 在品种上市前是 0 填充，旧代码 pnl.tail(126).std() 会把
    新上市品种（LC/EC/AO/BR/SA/PK）的波动低估 → 风险单位 1/sd 虚高 → 权重虚高。
    修正：品种需在 px 有 ≥60 个交易日；波动只用上市后的历史。

本脚本只重算「腿」与「组合」两张表（与 trend_top10.py 完全同一套选品/配权逻辑），
把修正后的数字写到 报告归档_20261205c_趋势Top10重算/，**不动 11-29 的历史归档**。

用法：python -X utf8 tf_leg_lab/trend_top10_refix.py
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portfolio.trend_top10 import build_leg, load, marks_of, perf  # noqa: E402

OUT = BASE / "tf_leg_lab" / "out" / "top10fix"
OUT.mkdir(parents=True, exist_ok=True)
ARC = BASE / "报告归档_20261205c_趋势Top10重算"
ARC.mkdir(parents=True, exist_ok=True)


def main() -> None:
    pnl, px, legs = load()
    idx = legs.index
    marks = [d for d in marks_of(idx) if d >= pd.Timestamp("2022-08-01")]
    marks_all = [d for d in marks_of(pnl.index) if d >= pd.Timestamp("2006-01-01")]

    # ---------- 两张对照：旧口径 vs 新口径（同一个选品规则）
    variants = [("全27品种", 99, "all"), ("Top10(趋势信噪比)", 10, "snr"),
                ("Top10(过去半年盈亏)", 10, "pnl"), ("随机10个(安慰剂)", 10, "random"),
                ("Top5(趋势信噪比)", 5, "snr"), ("Top15(趋势信噪比)", 15, "snr")]
    rows = []
    for nm, n, mode in variants:
        rec = {"腿": nm}
        for tag, kw in (("旧口径(0填充bug)", dict(min_live=0, live_sd=False)),
                        ("新口径(已修)", dict(min_live=60, live_sd=True))):
            leg, _ = build_leg(px, pnl, marks, n, mode, **kw)
            p = perf(leg.reindex(idx).dropna())
            full, _ = build_leg(px, pnl, marks_all, n, mode, **kw)
            pf = perf(full)
            for k, v in p.items():
                rec[f"{tag}_{k}"] = round(v, 3)
            rec[f"{tag}_full_cagr"] = round(pf.get("cagr", np.nan), 3)
            rec[f"{tag}_full_mdd"] = round(pf.get("mdd", np.nan), 3)
        rows.append(rec)
    L = pd.DataFrame(rows)

    # ---------- 组合层（趋势权重用「全27品种」腿）
    combos = {"v2基线 50/30/10/5": (0.50, 0.30, 0.10, 0.05),
              "11-29推荐 45/20/10/25": (0.45, 0.20, 0.10, 0.25),
              "12-05推荐 60/15/10/15": (0.60, 0.15, 0.10, 0.15),
              "趋势40% 40/15/5/40": (0.40, 0.15, 0.05, 0.40)}
    P = []
    for tag, kw in (("旧口径", dict(min_live=0, live_sd=False)),
                    ("新口径", dict(min_live=60, live_sd=True))):
        trend, _ = build_leg(px, pnl, marks, 99, "all", **kw)
        trend = trend.reindex(idx).fillna(0.0)
        R = np.column_stack([legs["sv"], legs["arb"], legs["cs"], trend])
        for nm, w in combos.items():
            p = perf(R @ np.array(w))
            P.append(dict(口径=tag, 方案=nm, **{k: round(v, 3) for k, v in p.items()}))
    PT = pd.DataFrame(P)

    L.to_csv(OUT / "top10_refix_legs.csv", index=False, encoding="utf-8-sig")
    PT.to_csv(OUT / "top10_refix_port.csv", index=False, encoding="utf-8-sig")
    print("\n=== 腿（2022-08~2026-11）===")
    print(L[["腿", "旧口径(0填充bug)_cagr", "新口径(已修)_cagr",
             "旧口径(0填充bug)_calmar", "新口径(已修)_calmar"]].to_string(index=False))
    print("\n=== 组合 ===")
    print(PT.pivot(index="方案", columns="口径",
                   values=["cagr", "mdd", "calmar"]).to_string())

    def row(nm):
        r = L.set_index("腿").loc[nm]
        return r

    a = row("全27品种")
    t = row("Top10(趋势信噪比)")
    r0 = row("随机10个(安慰剂)")
    po = perf(legs["fut"])
    md = f"""# 趋势 Top10 报告的数字重算（因「上市前 0 填充」权重 bug）

> 2026-12-05 ｜ 代码 `tf_leg_lab/trend_top10_refix.py`
> **本文取代 `报告归档_20261129i_趋势Top10` 里的绝对数字**（那份的定性结论仍成立，见 §2）。

## 0. 为什么重算

`portfolio/out/turtle_products_pnl.parquet` 在品种**上市前是 0 填充**。旧代码用
`pnl.tail(126).std()` 估每个品种的盈亏波动，新品种（LC/EC/AO/BR/SA/PK/LH…）前一段全是 0，
波动被严重低估 → 风险单位 `1/sd` 虚高 → 等风险配权时新品种权重虚高。

修正（已落地到 `portfolio/trend_top10.build_leg` 的默认参数）：
① 品种必须在价格表里有 ≥60 个交易日才进池；② 波动只用**上市后**的窗口估。

## 1. 重算结果（2022-08 ~ 2026-11，都缩放到 10% 年化波动）

| 腿 | 旧年化 | 新年化 | 旧Calmar | 新Calmar | 旧回撤 | 新回撤 |
|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {r['腿']} | {r['旧口径(0填充bug)_cagr']:.2f}% | {r['新口径(已修)_cagr']:.2f}% | "
        f"{r['旧口径(0填充bug)_calmar']:.2f} | {r['新口径(已修)_calmar']:.2f} | "
        f"{r['旧口径(0填充bug)_mdd']:.2f}% | {r['新口径(已修)_mdd']:.2f}% |"
        for _, r in L.iterrows()) + f"""
| 原趋势腿(21相位) | {po['cagr']:.2f}% | — | {po['calmar']:.2f} | — | {po['mdd']:.2f}% | — |

**全 27 品种：{a['旧口径(0填充bug)_cagr']:.2f}% → {a['新口径(已修)_cagr']:.2f}%**，
Calmar {a['旧口径(0填充bug)_calmar']:.2f} → {a['新口径(已修)_calmar']:.2f}。
差的这 {a['旧口径(0填充bug)_cagr'] - a['新口径(已修)_cagr']:.1f}pp 几乎全部来自 2023 年
（旧 +44.67% / 新 +9.55%，见 `portfolio/out/trend_fix_audit.csv`）。

> 注：本表「2022-08 起」的月度网格从 2022-08-01 开始；`portfolio/out/legs_trend.parquet`
> 用的是从 2022-01 起的网格（多 7 个月热身），同一条腿在 2022-08-31~2026-11-18 上是
> 年化 7.81% / 波动 10.04% / MDD -8.79%。两者微差只来自波动缩放的热身长度，不影响「旧 vs 新」的对照。

## 2. 定性结论没变

- **Top10 仍然不如全 27 品种**：Top10 修正后 {t['新口径(已修)_cagr']:.2f}% /
  Calmar {t['新口径(已修)_calmar']:.2f}，全 27 品种 {a['新口径(已修)_cagr']:.2f}% /
  Calmar {a['新口径(已修)_calmar']:.2f}；
- **随机 10 个（安慰剂）仍然不差于「趋势 Top10」**（{r0['新口径(已修)_cagr']:.2f}% /
  Calmar {r0['新口径(已修)_calmar']:.2f}）→ 按趋势强度选品**依然没有 alpha**；
- 「趋势腿赚钱靠覆盖面广、每品种小仓」这句话不变，只是**幅度小了一大截**。

## 3. 组合层（同一套腿，只换趋势腿口径）

| 方案 | 旧年化 | 新年化 | 旧Calmar | 新Calmar |
|---|---:|---:|---:|---:|
""" + "\n".join(
        f"| {nm} | {PT[(PT.方案 == nm) & (PT.口径 == '旧口径')].cagr.iloc[0]:.2f}% | "
        f"{PT[(PT.方案 == nm) & (PT.口径 == '新口径')].cagr.iloc[0]:.2f}% | "
        f"{PT[(PT.方案 == nm) & (PT.口径 == '旧口径')].calmar.iloc[0]:.2f} | "
        f"{PT[(PT.方案 == nm) & (PT.口径 == '新口径')].calmar.iloc[0]:.2f} |"
        for nm in combos) + """

结论：**「趋势 25% 能把组合年化从 6.6% 拉到 8%+」这句话要打折**——旧口径的高收益有相当部分是
2023 年新品种贡献的虚增；修正后趋势加权的边际贡献变小，但仍为正（趋势腿与卖方腿相关性接近 0）。

## 4. 连带修了什么

| 文件 | 影响 |
|---|---|
| `portfolio/out/legs_trend.parquet` | 已按新口径重建（2022-08~2026-11：年化 7.81%/波动 10.04%/MDD -8.79%） |
| `portfolio/out/legs5_all.parquet` | 已重建（影子账本 / 报表 / cs_enh 都读这张） |
| `portfolio/config.yaml` | 资金约束改为「波动 6% + 占用 70%」双约束，并写入各档当期 k |
| `tf_leg_lab/out/long/*`（ft4long） | **11-29~12-05 之前就是修正口径**，无需重跑 |

## 5. 复现

```bat
cd /d D:\\tf3
.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\trend_top10_refix.py
.venv\\Scripts\\python.exe -X utf8 portfolio\\_audit_trend_fix.py
```
"""
    (ARC / "00_趋势Top10重算.md").write_text(md, encoding="utf-8")
    print(f"\n-> {ARC / '00_趋势Top10重算.md'}")


if __name__ == "__main__":
    main()
