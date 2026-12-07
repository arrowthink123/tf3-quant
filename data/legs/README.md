# data/legs — 派生腿收益快照（derived, 不含原始行情）

这四个文件是**回测的输出**，不是行情数据。放在仓库里只有一个目的：**clone 之后不用灌数据，
就能把组合回测跑出和报告一样的数字**。

| 文件 | 内容 | 行数 | 来源 |
|---|---|---:|---|
| `legs5_all.parquet` | 5 条腿的日收益（sv / arb / cs / trend / volL） | 1,020 | `portfolio/build_trend_leg.py` + `portfolio/build_vol_leg.py` |
| `spread_legs.parquet` | 6 条价差的日收益（T-TS / Y-P / IF-IM / RB-HC / M-RM / OI-Y） | 2,159 | `portfolio/spread_legs.py` |
| `legs4.parquet` | 早期四腿口径（sv / arb / cs / trend） | 1,020 | `portfolio/combine4.py` 的输入 |
| `arb_trades_cr.csv` | 期权套利的 **165 笔真实成交记录**（品种/到期/行权价/成交价/成本/盈亏） | 165 | `arb/` 扫描器输出 |

区间：**2022-08-31 → 2026-11-18**（组合腿）／2018-01-03 → 2026-11-27（价差腿）。

## 能直接跑出什么

```bash
python -m portfolio.vol_brake            # 波动刹车判决：Calmar 3.60 → 3.42，判死
python -m portfolio.four_leg_opt         # 633 组配比全枚举 + 资金层 k
python -m tf_leg_lab.doc_01_combo        # 生成「模型组合说明书」PDF
```

这些脚本会优先读 `portfolio/out/`，找不到就退回本目录（见 `tf_leg_lab/docsuite.py`）。
如果你自己重跑了 `db/` → `portfolio/` 的完整流水线，`portfolio/out/` 里的版本会覆盖本目录。

## 为什么只放这些

- 原始行情（期货/期权/分钟/A股面板，约 6.5 GB）**不在仓库**：版权与体积都不允许，见 `docs/DATA.md`；
- 但这几条腿的日收益一共只有 **250 KB**，是"结论"而不是"数据"，放进来让复现成本从「几小时 + 一堆抓数权限」
  降到「一条命令」；
- 它们**是样本内结果**，包含当时的口径与简化（见 `docs/METHODS.md` 的 haircut 一节），不是未来收益。

## 口径提醒

`legs5_all` 是**已按目标波动缩放过**的腿收益（每条腿单独缩放到 10% 年化波动），直接乘权重再乘 `k` 就是组合收益；
不要再对它做二次波动缩放。`cs` 列是「买中证1000 篮子 + 空 IM」的对冲后收益。
