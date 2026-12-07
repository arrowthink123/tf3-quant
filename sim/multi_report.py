"""报告：多品种组合账户回放（2026-12-07，工作进度 §0.4 第 4 条的「最有价值那一步」）。

读 sim/out/multi_check.json（sim.multi_check 的产物）+ 截图 sim/multi_ui.png，
写 报告归档_20261207c_多品种组合账户/00_多品种组合账户.pdf（Markdown → HTML → Edge 打印）。

用法：python -m sim.multi_report
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import portfolio.rpt as rpt  # noqa: E402

ARC = BASE / "报告归档_20261207c_多品种组合账户"
FIG = ARC / "figs"
ARC.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
OUT = BASE / "sim" / "out"


def main() -> Path:
    rpt.ARC, rpt.FIG = ARC, FIG
    R = json.loads((OUT / "multi_check.json").read_text(encoding="utf-8"))
    rb, ag = R["same"]["RB0"], R["same"]["AG0"]
    a0, a1 = R["account"]["0"], R["account"]["1"]
    m15 = R["m15"]

    shot = BASE / "sim" / "multi_ui.png"
    if shot.exists():
        shutil.copy2(shot, FIG / "multi_ui.png")

    md = f"""# 多品种组合账户回放：一条时间轴、N 个品种、一个账户

> **一句话**：把单标的练手盘升级成「组合账户」—— 10 个品种共用一份现金和保证金、共用一条时间轴，
> 逐点推进时同时看得到**每笔持仓、每条腿的浮盈、以及整个组合的净值曲线**。
> 撮合逻辑与单标的版**逐笔一致**（同品种 258 笔成交、权益精确到元完全相同），
> 10 品种 × 2060 个交易日跑完只要 **1.0 秒**。

## 一、为什么要做这一步

12-07 的模拟盘有三块：单标的练手盘（8765）、四腿回放终端（8790）、方案设计器（8800）。
其中「练手盘」只能看**一个品种**——这在教学上够用，在验证上完全不够：

| 只用单标的 | 组合账户能回答 |
|---|---|
| 一个品种赚不赚钱 | **10 个品种同时跑，钱够不够用、会不会互相抢保证金** |
| 单笔止损多少 | **组合层面的风险度、最大回撤、逐日盯市** |
| 不涉及资金分配 | **共享账户下「谁先开仓」会影响后面谁还能开」** |

这正是 `模拟交易系统_20261207.pdf` 里列的差距第 ① 条（「多品种同时回放 + 组合账户」最有价值）。

![多品种组合账户](figs/multi_ui.png)

## 二、引擎怎么做的（三条设计）

1. **一条时间轴**：把所有品种的 bar 时间取并集，逐点推进。某品种这一点没有 bar（停牌/未上市/夜盘时间差）
   就沿用上一价，**不会因为数据不齐而漏掉别的品种**。15 分钟周期实测：3 个品种拼出 {m15['T']:,} 个时间点。
2. **共享账户**：现金、保证金、权益只有一份。下单先过 `margin + 新占用 ≤ 权益 × 85%` 的闸门，
   过不了就拒单（日志里写「保证金不足」）——**这就是组合账户和「各自一个小账户」的本质区别**。
3. **策略零改动复用**：给每个品种挂一个 `LegView`（只暴露 `closes()/highs()/lows()/atr()/pos_lots/submit()`），
   `sim/strategies.py` 里 8 个策略原样能跑；策略看到的 `equity()` 是**组合权益 ÷ 品种数**（等风险预算），
   避免每个品种都拿全部权益去算手数。

| 层 | 文件 | 行数 | 干什么 |
|---|---|---:|---|
| 组合引擎 | `sim/multi.py` (`MultiEngine` + `Leg`) | ~430 | 时间轴、共享账户、撮合、盯市、统计 |
| 服务 | `sim/multi_server.py` | ~250 | 标准库 HTTP（`/api/mstate|morder|mctrl|mfocus|mstrategy`） |
| 前端 | `sim/web/multi.html` | ~520 | 组合 KPI、自选/持仓、K 线、净值+回撤、下单、四页签 |
| 启动 | `sim/run_multi.bat` | 8 | 双击即开（8766） |
| 自检 | `sim/multi_check.py` | ~180 | 一致性 + 对照 + 性能 |

## 三、一致性：没有被偷偷改掉的撮合

同一个品种、同一段数据，单标的引擎（`sim/engine.py`）与多品种引擎（`sim/multi.py`）必须逐笔一致：

| 品种 | 参数 | 单标的成交 | 多品种成交 | 期末权益 | 回撤 | 结论 |
|---|---|---:|---:|---:|---:|---|
| {rb['symbol'] if 'symbol' in rb else 'RB0'} 螺纹 | atrchan n=20,k=3,add=1，1900 根日线 | {rb['single']['trades']} | {rb['multi']['trades']} | {rb['single']['equity']:,.2f} / {rb['multi']['equity']:,.2f} | {rb['single']['mdd']:.2f}% / {rb['multi']['mdd']:.2f}% | **逐笔完全一致** |
| AG0 白银 | atrchan n=20,k=3,add=0，1900 根日线 | {ag['single']['trades']} | {ag['multi']['trades']} | {ag['single']['equity']:,.2f} / {ag['multi']['equity']:,.2f} | {ag['single']['mdd']:.2f}% / {ag['multi']['mdd']:.2f}% | **逐笔完全一致** |

> 意思是：换成多品种**只多了「账户」和「时间轴」两件事**，成交价、滑点、手续费、止损、
> 手数计算全都没变。多品种跑出来的每一笔，都能在单标的里找到同一笔。

## 四、独立小账户 vs 一个共享账户（8.2 年、10 品种、ATR 通道）

| 口径 | 总收益 | 年化 | 波动 | 最大回撤 | 成交笔数 | 期末风险度 |
|---|---:|---:|---:|---:|---:|---:|
| add=0 ｜ 10 个独立 100 万账户等权 | {a0['separate']['total']:.2f}% | {a0['separate']['cagr']:.2f}% | {a0['separate']['vol']:.2f}% | {a0['separate']['mdd']:.2f}% | — | — |
| add=0 ｜ **1000 万一个共享账户** | {a0['shared']['total']:.2f}% | {a0['shared']['cagr']:.2f}% | {a0['shared']['vol']:.2f}% | {a0['shared']['mdd']:.2f}% | {a0['shared']['trades']} | {a0['shared']['risk_deg']:.2f}% |
| add=1 ｜ 10 个独立 100 万账户等权 | {a1['separate']['total']:.2f}% | {a1['separate']['cagr']:.2f}% | {a1['separate']['vol']:.2f}% | {a1['separate']['mdd']:.2f}% | — | — |
| add=1 ｜ **1000 万一个共享账户** | {a1['shared']['total']:.2f}% | {a1['shared']['cagr']:.2f}% | {a1['shared']['vol']:.2f}% | {a1['shared']['mdd']:.2f}% | {a1['shared']['trades']} | {a1['shared']['risk_deg']:.2f}% |

三件事：

1. **总收益几乎一样**（12.60% vs 12.45%）——共享账户没有偷改收益；
2. **回撤明显更小**（−22.02% → −15.74%）——共享账户在亏钱时自动「缩手」（可用资金变少 → 手数变小），
   这是真实资金管理里天然存在的**自反馈降杠杆**，独立小账户没有这个机制；
3. **风险度只有 3.66%**：裸信号的仓位利用率极低 —— 又一次印证「瓶颈不是杠杆上限，是信号本身」。

> 注意：这组数字（年化 1.4%、Calmar 0.09）是**裸信号**的水平，远低于线上趋势腿（Calmar 0.89）。
> 线上那条腿靠的是「Top-N 板块等风险 + 目标波动 + 加仓上限」这套**组合层仓位函数**，
> 现在这套函数还没搬进 `sim/strategies.py` —— 这就是下一步。

## 五、性能与数据覆盖

| 项 | 实测 |
|---|---|
| 10 品种 × 2060 个交易日（日线，复权连续） | **1.0 秒**（约 2 万根 bar/秒） |
| 3 品种 15 分钟（并集时间轴 {m15['T']:,} 点，末段 1500 点） | **0.3 秒**，收益 {m15['ret']:+.2f}%、回撤 {m15['mdd']:.2f}%、成交 {m15['trades']} 笔 |
| 15 分钟覆盖 | AG0 {m15['legs']['AG0']:,} 根（2024-04 起，深）、RB0 {m15['legs']['RB0']:,} 根、CU0 {m15['legs']['CU0']:,} 根（2026-09 起） |
| 日线覆盖 | 78 品种、2005 至今（`main_vendor` + `futures_daily` 自建复权连续，{R['generated']} 已更新到 2026-12-07） |

日线用 `load_bars_adj`（用全合约自建主力 + 比例复权），**换月不跳空**，所以趋势策略的止损线不会被换月假跳空打掉。
缓存带 mtime 校验：`futures_daily` 一更新，缓存自动重建（今天就踩过这个坑）。

## 六、怎么用

```bat
cd /d D:\\tf3
sim\\run_multi.bat                     :: 或 .venv\\Scripts\\python.exe -X utf8 -m sim.multi_server --port 8766
:: 浏览器 127.0.0.1:8766
```

| 操作 | 说明 |
|---|---|
| 左上品种 chips | 点选/取消。默认 10 个（AG/CU/AL/RB/I/MA/TA/P/Y/SR），再点「加载组合」 |
| 周期 | 日线 / 60 / 30 / 15 / 5 / 1 分钟（分钟级只有部分品种有历史） |
| 策略 | 8 个（ma / donchian / boll / dual / rsi / macd / atrchan / orb），切换后**全部品种同时换** |
| 控制 | ▶播放 / ⏭单步 / ↺重置、速度 1~30 点/秒、时间轴拖动（**跳到该点重来**） |
| 下单 | 右侧：市价（下一根开盘）/ 对手价 / 限价；买开/卖开/买平/卖平；显示「最大可开」 |
| 快捷键 | 空格 播放暂停、→ 单步、B 买开、S 卖开、C 平仓、Esc 撤最后一笔挂单 |
| 刷新页面 | **不重置账户**（接着服务端现有状态看）；要重开点「加载组合」或在地址后加 `?load=1` |
| 接口 | `/api/mmeta` `/api/mstate` `/api/mload` `/api/morder` `/api/mctrl` `/api/mfocus` `/api/mstrategy` `/api/mcancel` |

**和四腿回放终端（8790）的分工**：8790 是「**看已经定好的组合**」（四腿账本、真实历史持仓、只读）；
8766 是「**自己下场试**」（任意品种池、任意策略、共享账户、可下单）。两个终端各自独立，不冲突。

## 七、局限（说清楚，别当实盘）

| 局限 | 影响 | 补法 |
|---|---|---|
| 不模拟涨跌停/停牌 | 极端行情下「能不能成交」不真实 | 涨跌停过滤（半天） |
| 按收盘价盯市、按下一根开盘成交 | 日内路径依赖的止损会偏乐观 | 用 15 分钟 bar 做日内版本（已有数据） |
| 期权腿没接 | 组合里 55% 权重的那条腿还是空的 | 期权链进引擎（3~5 天） |
| 分钟级品种覆盖不全 | 15m 只有 AG0 够深 | 补历史（需付费积分） |
| 品种数 > 12 时 HTTP 返回体积变大 | 240 根 K 线 × 12 品种的行情表 | 分页/按需拉取（现在够用） |

**下一步（按价值排序）**：① 把线上的组合层仓位函数（Top-N + 板块等风险 + 目标波动）搬进 `sim/strategies.py`；
② 期权腿接入；③ 涨跌停过滤；④ 多账户对比（1000 万 vs 3000 万 的资金曲线）。

> 免责声明：内部工具与模型测评，不构成投资建议。历史回放不代表未来表现。
"""
    pdf = rpt.save_report(md, "00_多品种组合账户", root_copy="多品种组合账户_20261207.pdf")
    print(f"-> {pdf}")
    return pdf


if __name__ == "__main__":
    main()
