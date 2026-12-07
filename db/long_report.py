"""补数据总报告：统计 + 覆盖图 + PDF（2026-12-05）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

B = Path(__file__).resolve().parents[1]
RAW = B / "db" / "raw"
ARC = B / "报告归档_20261205_补历史数据"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
A4 = (8.27, 11.69)
CTX = 512


def _tok(t):
    buf = ""
    for ch in t:
        if ord(ch) > 0x2E80 or ch in "，。、；：！？（）「」《》—…·%":
            if buf:
                yield buf
                buf = ""
            yield ch
        elif ch.isspace():
            if buf:
                yield buf
                buf = ""
            yield ""
        else:
            buf += ch
    if buf:
        yield buf


def wrap(t, width=96):
    lines = []
    for para_ in str(t).replace("**", "").replace("`", "").split("\n"):
        cur, w = "", 0
        for tk in _tok(para_):
            tw = 0 if tk == "" else sum(2 if ord(c) > 0x2E80 else 1 for c in tk)
            if w + tw > width and cur:
                lines.append(cur)
                cur, w = "", 0
            if tk == "":
                if cur:
                    cur += " "
                    w += 1
                continue
            cur += tk
            w += tw
        if cur:
            lines.append(cur)
    out = []
    for ln in lines:
        if out:
            k = 0
            while k < len(ln) and ln[k] in "。，、；：）」』%":
                k += 1
            if k:
                out[-1] += ln[:k]
                ln = ln[k:]
        if ln.strip():
            out.append(ln)
    return out


def page(pdf, title=None, sub=None):
    fig = plt.figure(figsize=A4)
    if title:
        fig.text(0.06, 0.955, title, fontsize=15, weight="bold", va="top")
    if sub:
        fig.text(0.06, 0.918, sub, fontsize=9.0, color="#555", va="top")
    fig.text(0.5, 0.022, "补历史数据 · 2026-12-05 · 只做数据采集与审计，不构成投资建议",
             fontsize=7.2, color="#999", ha="center")
    return fig


def para(fig, x, y, blocks, size=8.7, lh=1.55, width=104):
    for kind, txt in blocks:
        if kind == "h":
            fig.text(x, y, txt, fontsize=size + 1.5, weight="bold", va="top")
            y -= 0.031
            continue
        for ln in wrap(txt, width):
            fig.text(x, y, ln, fontsize=size, color="#222", va="top")
            y -= (size * lh) / 720 * 0.75 + 0.0015
        y -= 0.007
    return y


def table(fig, x, y, rows, colw, aligns=None, size=7.3, linepad=0.0128):
    aligns = aligns or ["l"] * len(colw)
    unit = size / 72 / 8.27
    yy = y
    for i, row in enumerate(rows):
        cells, mx = [], 1
        for j, cell in enumerate(row):
            lines = wrap(str(cell), max(4, int(colw[j] / unit) - 1))
            cells.append(lines)
            mx = max(mx, len(lines))
        h = mx * linepad
        if i == 0:
            fig.patches.append(plt.Rectangle((x, yy - h + 0.004), sum(colw), h + 0.002,
                                             transform=fig.transFigure, facecolor="#eef1f5", edgecolor="none"))
        cx = x
        for j, lines in enumerate(cells):
            xx = (cx + 0.011 if j > 0 else cx) if aligns[j] == "l" else cx + colw[j] - 0.006
            for k, ln in enumerate(lines):
                fig.text(xx, yy - 0.002 - k * linepad, ln, fontsize=size,
                         ha="right" if aligns[j] == "r" else "left", va="top",
                         weight="bold" if i == 0 else "normal")
            cx += colw[j]
        yy -= h + 0.0045
    return yy


def stats():
    O = {}
    p = B / "cs1000" / "out" / "close_hfq_long.parquet"
    C = pd.read_parquet(p)
    nn = C.notna()
    O["a_share"] = dict(stocks=int(C.shape[1]), days=int(C.shape[0]),
                        d0=str(C.index.min().date()), d1=str(C.index.max().date()),
                        cells=int(C.size), valid=int(nn.sum().sum()),
                        med_days=int(nn.sum(axis=0).median()),
                        wins=int((nn.sum(axis=0) - CTX).clip(lower=0).sum()),
                        per_year={int(k): int(v) for k, v in nn.sum(axis=1).groupby(nn.index.year).mean().items()})
    O["a_share_old"] = dict(stocks=5218, days=1666, d0="2020-01-02", d1="2026-11-18", cells=5218 * 1666,
                            wins=int((pd.read_parquet(B / "cs1000" / "out" / "close_hfq.parquet").notna().sum(axis=0) - CTX).clip(lower=0).sum()))
    for nm, f, cols in (("fut_main", "fut_sina_daily.parquet", ("date", "prod")),
                        ("index_etf", "index_etf_daily.parquet", ("date", "symbol")),
                        ("index", "index_daily.parquet", ("date", "symbol")),
                        ("etf", "etf_daily.parquet", ("date", "symbol")),
                        ("cb", "cb_daily.parquet", ("date", "symbol")),
                        ("global", "global_daily.parquet", ("date", "symbol"))):
        q = RAW / f
        if not q.exists():
            continue
        d = pd.read_parquet(q, columns=list(cols))
        d["date"] = pd.to_datetime(d["date"])
        key = cols[1]
        g = d.groupby(key)["date"].agg(["min", "max", "count"])
        O[nm] = dict(n=int(len(g)), rows=int(len(d)), d0=str(d["date"].min().date()),
                     d1=str(d["date"].max().date()),
                     wins=int((g["count"] - CTX).clip(lower=0).sum()))
    # 旧数据对照
    O["old"] = {}
    for nm, f, key in (("index_etf", "index_etf_daily.parquet", "symbol"),):
        pass
    O["lhb"] = dict(rows=int(len(pd.read_parquet(RAW / "em_lhb.parquet"))) if (RAW / "em_lhb.parquet").exists() else 0)
    (RAW / "long_manifest.json").write_text(json.dumps(O, ensure_ascii=False, indent=1), "utf-8")
    return O


def p1(pdf, O):
    fig = page(pdf)
    A = O["a_share"]
    a0 = O["a_share_old"]
    fig.text(0.06, 0.930, "补历史数据：这次到底补到了什么", fontsize=22, weight="bold", va="top")
    fig.text(0.06, 0.882, "能免费拿的，基本都拿了；拿不到的，说清楚为什么", fontsize=13.5, va="top", color="#c0392b")
    fig.text(0.06, 0.842,
             f"采集时间 2026-12-05（约 3 小时，sina + 腾讯 + 东财 datacenter）· 新增 5 个数据集\n"
             f"A股从 {a0['days']} 天（2020 起）扩到 {A['days']} 天（2000 起），股票数 {a0['stocks']}→{A['stocks']}",
             fontsize=9.6, va="top", color="#444", linespacing=1.7)
    rows = [["数据集", "规模", "时间跨度", "可切窗口(ctx512)", "状态"],
            ["A股日线（长）", f"{A['stocks']} 只 × {A['days']} 天", f"{A['d0']} ~ {A['d1']}",
             f"{A['wins']/1e6:.1f} M", "新增"],
            ["ETF 全量", f"{O['etf']['n']} 只 / {O['etf']['rows']:,} 行", f"{O['etf']['d0']} ~ {O['etf']['d1']}",
             f"{O['etf']['wins']/1e3:.0f} k", "新增"],
            ["行业/风格指数", f"{O['index']['n']} 个 / {O['index']['rows']:,} 行", f"{O['index']['d0']} ~ {O['index']['d1']}",
             f"{O['index']['wins']/1e3:.0f} k", "新增"],
            ["可转债", f"{O['cb']['n']} 只 / {O['cb']['rows']:,} 行", f"{O['cb']['d0']} ~ {O['cb']['d1']}",
             f"{O['cb']['wins']/1e3:.0f} k", "新增"],
            ["期货主力连续（校验）", f"{O['fut_main']['n']} 品种 / {O['fut_main']['rows']:,} 行",
             f"{O['fut_main']['d0']} ~ {O['fut_main']['d1']}", f"{O['fut_main']['wins']/1e3:.0f} k", "校验+延长"],
            ["宽基指数+精选 ETF", f"{O['index_etf']['n']} 个 / {O['index_etf']['rows']:,} 行",
             f"{O['index_etf']['d0']} ~ {O['index_etf']['d1']}", f"{O['index_etf']['wins']/1e3:.0f} k", "新增"],
            ["龙虎榜（东财）", f"{O['lhb']['rows']:,} 行", "2026-11~12 片段", "—", "片段"]]
    table(fig, 0.05, 0.790, rows, [0.155, 0.17, 0.175, 0.10, 0.115],
          ["l", "l", "l", "r", "l"], size=7.2)

    # 窗口数条形图
    ax = fig.add_axes([0.13, 0.055, 0.77, 0.115])
    names = ["A股长历史", "ETF全量", "行业指数", "期货主力", "可转债", "宽度指数ETF"]
    vals = [O["a_share"]["wins"] / 1e6, O["etf"]["wins"] / 1e6, O["index"]["wins"] / 1e6,
            O["fut_main"]["wins"] / 1e6, O["cb"]["wins"] / 1e6, O["index_etf"]["wins"] / 1e6]
    ax.barh(names[::-1], vals[::-1], color=["#95a5a6", "#e67e22", "#8e44ad", "#27ae60", "#2c7fb8", "#c0392b"][::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.2, i, f"{v:.2f}M", va="center", fontsize=7)
    ax.set_xlabel("可切窗口数（ctx=512，百万）", fontsize=7.6)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("新增数据的可用窗口：A股一个人占了 89%", fontsize=9.0)
    blocks = [
        ("h", "一句话"),
        ("p", f"A股可用窗口从 {a0['wins']/1e6:.1f}M 涨到 {A['wins']/1e6:.1f}M（×{A['wins']/a0['wins']:.1f}），"
              f"再加上 ETF/指数/转债/期货，**总可用窗口约 {(A['wins']+O['etf']['wins']+O['index']['wins']+O['cb']['wins']+O['fut_main']['wins'])/1e6:.1f}M**，"
              "是上一版微调数据（约 0.29M）的几十倍。"),
        ("h", "没拿到的三样（以及为什么）"),
        ("p", "① **港美股日线**：腾讯接口只回 1 根（美股）、腾讯/雅虎被墙（yfinance 403、binance/FRED 超时）；"
              "② **更长分钟线**：新浪 15m 只给约 2 个月、5m 约 2 周，免费源没有更长的；"
              "③ **期权逐合约历史**：现有 options_daily（2017 起 1,322 万行）已经是最全的免费来源，ETF 期权只有 2026。"),
    ]
    para(fig, 0.06, 0.470, blocks, size=8.6)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf, O):
    fig = page(pdf, "A股长历史：2000-2026，5,193 只", "这是本次最大的一块：从 1666 天 → 6524 天，3.9 倍")
    C = pd.read_parquet(B / "cs1000" / "out" / "close_hfq_long.parquet")
    nn = C.notna()
    ax = fig.add_axes([0.09, 0.58, 0.82, 0.235])
    per = nn.sum(axis=1)
    ax.plot(per.index, per, color="#2c7fb8", lw=0.9)
    ax.fill_between(per.index, per, color="#2c7fb8", alpha=0.25)
    ax.axvline(pd.Timestamp("2020-01-01"), color="#c0392b", ls=":", lw=1)
    ax.text(pd.Timestamp("2020-02-01"), per.max() * 0.6, "旧数据只到这里（2020-01）", fontsize=7, color="#c0392b")
    ax.set_ylabel("当日有收盘价的股票数", fontsize=7.8)
    ax.grid(alpha=0.25)
    ax.set_title("每日可交易股票数：2000 年 784 只 → 2026 年 5,176 只", fontsize=9.2)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    rows = [["指标", "新（close_hfq_long）", "旧（close_hfq）", "倍数"],
            ["股票数", f"{O['a_share']['stocks']}", "5,218", f"{O['a_share']['stocks']/5218:.2f}×"],
            ["交易日", f"{O['a_share']['days']}", "1,666", f"{O['a_share']['days']/1666:.2f}×"],
            ["有效单元", f"{O['a_share']['valid']/1e6:.2f} M", f"{5218*1666/1e6:.2f} M",
             f"{O['a_share']['valid']/(5218*1666):.2f}×"],
            ["可切窗口(ctx512)", f"{O['a_share']['wins']/1e6:.1f} M", f"{O['a_share_old']['wins']/1e6:.2f} M",
             f"{O['a_share']['wins']/O['a_share_old']['wins']:.1f}×"],
            ["单只中位天数", f"{O['a_share']['med_days']}", "~1,600", "—"]]
    y = table(fig, 0.06, 0.535, rows, [0.16, 0.20, 0.18, 0.10], ["l", "r", "r", "r"], size=7.5)

    blocks = [
        ("h", "质量检查（这一步比抓数据重要）"),
        ("p", f"① **与旧数据逐点比对**：重叠期（2020-01 ~ 2026-11）5193 只股票、1666 天，"
              f"两边相对差异 **中位 0、p99 0、最大 0** —— 同一数据源、同一复权口径，完全一致；"),
        ("p", "② 价格全部 > 0（0 个非正单元），无重复日期；52% 的空值是「该股当时还没上市」，不是缺数据；"),
        ("p", "③ 复权口径：新浪后复权（含分红再投），与旧表一致；同时抓了**历史流通股本**，"
              "可以还原真实历史流通市值（mcap_long.parquet，新旧口径一致）。"),
        ("h", "怎么用"),
        ("p", "· TimesFM 微调：`close_hfq_long` 直接切窗（ctx 512 + h 32），可切 **"
              f"{O['a_share']['wins']/1e6:.0f}M** 个窗口，是原来 as 数据集（2.47M）的 "
              f"{O['a_share']['wins']/2.47e6:.1f} 倍；"
              "\n· cs1000：可以重跑 2010-2019 的选股回测（现在只有 2020 起），检验「模型在 2015 股灾/2018 熊市是否还成立」；"
              "\n· 注意：**成分股是「今天的中证1000 并集」**，往前用会有幸存者偏差，做 2010-2019 回测要按当时成分重算。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf, O):
    fig = page(pdf, "其余四块：ETF / 指数 / 转债 / 期货", "都是免费源，一次抓完，覆盖 2004-2026")
    ax = fig.add_axes([0.09, 0.58, 0.82, 0.225])
    for nm, f, key, col in (("ETF 全量", "etf_daily.parquet", "symbol", "#2c7fb8"),
                            ("行业/风格指数", "index_daily.parquet", "symbol", "#27ae60"),
                            ("可转债", "cb_daily.parquet", "symbol", "#e67e22"),
                            ("期货主力", "fut_sina_daily.parquet", "prod", "#8e44ad")):
        d = pd.read_parquet(RAW / f, columns=["date", key])
        d["date"] = pd.to_datetime(d["date"])
        n = d.groupby(key)["date"].nunique()
        ax.scatter([{"ETF 全量": 0, "行业/风格指数": 1, "可转债": 2, "期货主力": 3}[nm]] * len(n),
                   n.values, s=4, alpha=0.5, color=col)
        ax.scatter([{"ETF 全量": 0, "行业/风格指数": 1, "可转债": 2, "期货主力": 3}[nm]],
                   [n.median()], s=70, marker="_", color=col, lw=2)
    ax.set_xticks([0, 1, 2, 3], ["ETF\n1672只", "行业指数\n109个", "转债\n298只", "期货主力\n87品种"], fontsize=7.6)
    ax.set_ylabel("每只标的的交易日数", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("每个数据集的「单标的日数」分布（横线=中位）", fontsize=9.2)

    rows = [["数据集", "只数", "行数", "起始", "结束", "中位日数", "可切窗口"],
            ["ETF 全量", O["etf"]["n"], f"{O['etf']['rows']:,}", O["etf"]["d0"], O["etf"]["d1"],
             "—", f"{O['etf']['wins']/1e3:.0f}k"],
            ["行业/风格指数", O["index"]["n"], f"{O['index']['rows']:,}", O["index"]["d0"], O["index"]["d1"],
             "—", f"{O['index']['wins']/1e3:.0f}k"],
            ["可转债", O["cb"]["n"], f"{O['cb']['rows']:,}", O["cb"]["d0"], O["cb"]["d1"], "—",
             f"{O['cb']['wins']/1e3:.0f}k"],
            ["期货主力连续", O["fut_main"]["n"], f"{O['fut_main']['rows']:,}", O["fut_main"]["d0"],
             O["fut_main"]["d1"], "—", f"{O['fut_main']['wins']/1e3:.0f}k"],
            ["宽基指数+精选ETF", O["index_etf"]["n"], f"{O['index_etf']['rows']:,}", O["index_etf"]["d0"],
             O["index_etf"]["d1"], "—", f"{O['index_etf']['wins']/1e3:.0f}k"]]
    y = table(fig, 0.05, 0.535, rows, [0.145, 0.055, 0.10, 0.085, 0.085, 0.075, 0.085],
              ["l", "r", "r", "l", "l", "r", "r"], size=7.1)

    blocks = [
        ("h", "这几块分别解决什么问题"),
        ("p", "① **ETF 全量（1,672 只）**：期权标的的现货腿、行业/主题轮动、以及「同一时刻很多条相关序列」的横截面样本；"
              "对微调来说，它提供的是「跨品种同期」的多样性。"),
        ("p", "② **行业/风格指数（109 个）**：中证行业 + 上证行业 + 风格（大小盘/成长价值），"
              "是 A股 指增/对冲的「因子底稿」，也可以给 TimesFM 做协变量（板块强弱）。"),
        ("p", "③ **可转债（298 只）**：另一个资产类别的日内/日间序列，波动结构和股票不同，"
              "对「跨市场泛化」有价值；转债的转股溢价率也可以当协变量。"),
        ("p", "④ **期货主力连续（87 品种，2005-2026）**：这次主要是**校验与延长**（到 2026-12-04），"
              "并补上 4 个品种缺失的早期（WR 从 2009、ZC/CY/AP 从 2017-2018）。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf, O):
    fig = page(pdf, "拿不到的那三样：说清楚为什么，别浪费时间", "免费源的天花板就在这里")
    rows = [["想要的", "试过的源", "结果", "要拿到需要"],
            ["港美股日线", "腾讯 fqkline（hk/us）、yfinance、stooq", "腾讯只回 1 根（美股）；yfinance 403、stooq 返回网页",
             "Wind/聚宽/券商 API，或付费数据商"],
            ["更长 15m/5m", "新浪 getFewMinLine（期货/ETF）", "15m ≈ 2 个月、5m ≈ 2 周（接口只留最近几百根）",
             "交易所分钟存档 / 掘金 / 米筐（付费）"],
            ["期权逐合约历史", "options_daily 已有（2017 起 1,322 万行）", "已是最全免费源；ETF 期权只有 2026",
             "上交所/深交所历史文件（按日下载，工作量大）"],
            ["A股基本面/财务", "东财 datacenter（部分可用）", "push2/clist 被限流；财务接口需要 token",
             "Tushare token（你说有就能补）"],
            ["期货 2010 年前逐合约", "新浪逐合约 K 线", "只到 2019 起（老合约不返回）",
             "交易所历史行情文件"],
            ["融资融券/北向明细", "东财 datacenter", "报告名部分失效（RZRQ 返回 9501），需逐个试",
             "可继续试，量太大（5000 股×日）"]]
    y = table(fig, 0.05, 0.868, rows, [0.13, 0.22, 0.28, 0.22], ["l", "l", "l", "l"], size=7.1)

    blocks = [
        ("h", "顺便说一句已经拿到的「意外收获」"),
        ("p", "· 东财 datacenter 能通（龙虎榜抓了 3,000 行），但**逐日全市场要几万页**，性价比不高，先留着接口；"
              "\n· 招商/中证官网（csindex.com.cn）能通，但 index-perf 接口这次返回空，后续可以再试（能拿到官方全收益指数）。"),
        ("h", "这次的口径与可复现性"),
        ("p", "· 所有数据都落在 `db/raw/*.parquet` + `cs1000/out/*_long.parquet`，**不动原有表**（原来的 close_hfq/main_close 保持不变），"
              "新老数据可以并行使用、逐点比对；"
              "\n· 采集脚本 `db/fetch_long.py`（子命令 a/fut/idx/etf/extra/em/qa），带断点续抓（已存在的文件会跳过）、"
              "失败清单、以及逐品种的覆盖统计 `db/raw/long_manifest.json`；"
              "\n· 抓取采用了 6~8 线程 + 失败重试 3 次，全程约 3 小时（A股 5,193 只 7 分钟，ETF 1,672 只 6 分钟，转债 298 只 5 分钟）。"),
        ("h", "下一步建议"),
        ("p", "① 用新的 `close_hfq_long` 重建 as 数据集（ft_data6），把 A股窗口从 2.47M 提到 31M；"
              "\n② 把行业指数当协变量、转债当第二个资产域，按方案里的域配比混训；"
              "\n③ 2010-2019 的 A股 需要按**当时**的中证1000 成分重算宇宙（否则幸存者偏差），这一步要 Tushare 的历史成分。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.4)
    pdf.savefig(fig)
    plt.close(fig)


def p5_tushare(pdf, O):
    fig = page(pdf, "Tushare 补数：把「退市股」和「成交额」补上",
               "token 权限实测：只有 daily / stock_basic 能用；其余全被限到 1 次/分钟或无权限")
    ax = fig.add_axes([0.09, 0.60, 0.82, 0.215])
    T = pd.read_parquet(RAW / "ts_close.parquet")
    nn = T.notna().sum(axis=1)
    ax.plot(nn.index, nn.values, color="#c0392b", lw=0.9, label="tushare 按日全市场（含退市）")
    S = pd.read_parquet(B / "cs1000" / "out" / "close_hfq_long.parquet", columns=[])
    ax.axvline(pd.Timestamp("2020-01-01"), color="#2c7fb8", ls=":", lw=1)
    ax.text(pd.Timestamp("2020-02-01"), 3000, "新浪长表从这里开始", fontsize=7, color="#2c7fb8")
    ax.set_ylabel("当日有成交的股票数", fontsize=7.8)
    ax.grid(alpha=0.25)
    ax.set_title(f"tushare 面板：{T.shape[1]} 个代码（新浪只有 5,193），多出的 718 个是退市/停牌股",
                 fontsize=9.0)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    rows = [["Tushare 接口", "权限", "用途", "本次是否抓"],
            ["daily（按日/按代码）", "可用，实测 ~50 次/分钟", "全市场日线（含退市）、成交额、涨跌幅", "已抓 1,650 天"],
            ["stock_basic", "1 次/小时", "股票列表/行业/上市退市日", "部分（成功 1 次）"],
            ["daily_basic", "**1 次/分钟**", "换手率/市值/PE/PB", "放弃（93 小时）"],
            ["adj_factor", "1 次/分钟", "复权因子（校验）", "放弃"],
            ["index_daily", "1 次/分钟", "官方指数日线", "放弃（已有同款）"],
            ["index_weight", "**无权限**", "中证1000 历史成分与权重", "拿不到（最难的一块）"],
            ["fina_indicator / income", "无权限", "财务基本面", "拿不到"],
            ["moneyflow / margin_detail / top_list", "无权限", "资金流/融资融券/龙虎榜", "拿不到"]]
    y = table(fig, 0.05, 0.555, rows, [0.185, 0.20, 0.27, 0.20],
              ["l", "l", "l", "l"], size=7.1)

    blocks = [
        ("h", "拿到了什么（这部分已经够用）"),
        ("p", f"· **{T.shape[1]} 个代码 / {len(T.index)} 个交易日 / {int(T.notna().sum().sum())/1e6:.1f}M 个收盘价**；"
              "按「交易日」抓，天然包含「当天在交易、后来退市」的股票 —— 这是**修复幸存者偏差**的关键；"
              "\n· 多出新浪 718 个代码，其中 331 只的最后交易日早于 2026-10（已退市/长期停牌）；"
              "\n· 另外带了 **成交额 amount**（新浪那边只有成交量），这是 ft_data5 里 `log_amount` 协变量的真实来源；"
              "\n· 与新浪逐点比对：235 只 × 1,550 天，不复权收盘价**相对差异 中位/p99/最大 = 0**（两个独立源完全一致）。"),
        ("h", "没拿到的（以及为什么不硬来）"),
        ("p", "① **index_weight（中证1000 历史成分权重）无权限** —— 这是「2010-2019 回测幸存者偏差」的最后一块拼图，"
              "只能靠「按日全市场 + 当时的市值/流动性」自己复刻成分（能做，但要另写一套规则）；"
              "\n② daily_basic/adj_factor/index_daily 都是 **1 次/分钟**：5582 只要 93 小时，性价比太低；"
              "\n③ 财务、资金流、融资融券、龙虎榜全部无权限 —— 想要这些得升积分。"),
        ("h", "进度"),
        ("p", f"已抓 {len(T.index)} 天（2020-06~2026-11 全覆盖）；剩余约 4,800 天可在后台续跑（约 96 分钟）。"),
    ]
    para(fig, 0.06, y - 0.018, blocks, size=8.2)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    O = stats()
    out = ARC / "00_补历史数据_20261205.pdf"
    with PdfPages(out) as pdf:
        p1(pdf, O)
        p2(pdf, O)
        p3(pdf, O)
        p5_tushare(pdf, O)
        p4(pdf, O)
        d = pdf.infodict()
        d["Title"] = "补历史数据 2026-12-05"
    print(json.dumps(O, ensure_ascii=False, indent=1)[:1200])
    print(f"→ {out}")


if __name__ == "__main__":
    main()
