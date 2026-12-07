"""数据补齐报告（PDF，2026-12-06）：股票/指数/期货分钟 + 期货日线 + 期权。

读 db/tables/{intraday_coverage.json, stock_min_coverage.json} 与各表实际行数
写 报告归档_20261206_数据补齐/00_数据补齐.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from tf_leg_lab.pool_audit_report import f2, page, para, table  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

T = BASE / "db" / "tables"
R = BASE / "db" / "raw"
ARC = BASE / "报告归档_20261206_数据补齐"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "数据补齐（股票/指数/期货分钟 + 期权）｜2026-12-06｜不构成投资建议"

FUT = json.loads((T / "intraday_coverage.json").read_text(encoding="utf-8"))
STK = json.loads((T / "stock_min_coverage.json").read_text(encoding="utf-8"))


def p1(pdf):
    fig = page("数据补齐：期货小周期 ×3.6、股票分钟从 0 到 635 万行",
               "4 小时里能补的都补了；补不到的说清原因（不是『以后再补』）", foot=FOOT)
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.865, [
        ("p", f"**期货小周期**：标的数从 84（只主连）扩到 **313~611 个（主连 + 每品种前 3 个当前合约 + 前 5 个合约）**，"
              f"总根数从 114 万 → **206 万根**；15 分钟中位覆盖 92 天、60 分钟 248 天。"),
        ("p", f"**股票/指数分钟（原来完全没有）**：沪深300 + 中证500 成分 **806 个标的** × 5/15/30/60 分钟 = "
              f"**635 万根**（5m 57 天 / 15m 182 天 ≈ 9 个月 / 30m 371 天 / 60m 739 天 ≈ 2 年）。"),
        ("p", f"**指数日线**：20 个指数、**9.4 万行**（上证自 1990-12、沪深300 自 2002-01、中证500 自 2005-01、"
              f"中证1000 自 2014-10）。"),
        ("p", f"**期权**：库里有 **1,322 万行 / 53 个品种 / 2017-2026**（CZCE 21、SHFE 19、GFEX 5、INE 4、CFFEX 3）。"
              f"缺的只有**大商所（DCE）**：东财被墙、大商所官网返回 412、新浪不给大商所期权合约列表。"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.575, "数据资产清单（补齐后）", fontsize=10.5, weight="bold", va="top")
    rows = [["数据", "文件", "规模", "覆盖区间", "状态"],
            ["A股日线（后复权，全宇宙）", "cs1000/out/close_hfq_long.parquet", "5,193 × 6,524", "2000-01~2026-12", "已有"],
            ["A股日线（含退市，Tushare）", "db/raw/ts_close.parquet", "5,928 × 6,524", "2000-01~2026-12", "已有"],
            ["A股 5 分钟", "db/tables/stock_5m.parquet", f"806 标的 / {STK['5']['rows']:,} 根", "2026-09~2026-12", "**本次新增**"],
            ["A股 15 分钟", "db/tables/stock_15m.parquet", f"806 标的 / {STK['15']['rows']:,} 根", "2026-05~2026-12", "**本次新增**"],
            ["A股 30 分钟", "db/tables/stock_30m.parquet", f"806 标的 / {STK['30']['rows']:,} 根", "2025-10~2026-12", "**本次新增**"],
            ["A股 60 分钟", "db/tables/stock_60m.parquet", f"806 标的 / {STK['60']['rows']:,} 根", "2024-09~2026-12", "**本次新增**"],
            ["指数日线", "db/raw/index_daily_all.parquet", "20 指数 / 93,886 行", "1990-12~2026-12", "**本次新增**"],
            ["期货日线（主力连续）", "db/tables/main_close.parquet", "87 品种 / 235,700 行", "2005-01~2026-11", "已有"],
            ["期货日线（全合约）", "db/tables/futures_daily.parquet", "135 万行", "2010~2026", "已有"],
            ["期货 1/5/15/30/60 分钟", "db/tables/futures_{1,5,15,30,60}m.parquet",
             f"{FUT['1']['symbols']}/{FUT['5']['symbols']}/{FUT['15']['symbols']}/{FUT['30']['symbols']}/{FUT['60']['symbols']} 标的",
             "2019-04~2026-12", "**本次扩充 3.6×**"],
            ["期权日线（逐合约）", "db/tables/options_daily.parquet", "1,322 万行 / 53 品种", "2017-04~2026-11", "已有（缺 DCE）"],
            ["ETF / 行业指数 / 转债", "db/raw/{etf_daily,index_daily,cb_daily}.parquet", "1,672 / 109 / 298", "2005~2026", "12-05 新增"]]
    table(fig, 0.06, 0.547, rows, [0.175, 0.28, 0.155, 0.14, 0.11], aligns=["l", "l", "l", "l", "l"], size=6.6)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("期货小周期：从 84 个标的扩到 313~611 个",
               "同一份规则（主连 + 每品种前 3 个当前合约 + 前 5 个合约），5 个周期全抓", foot=FOOT)
    rows = [["周期", "标的数（前→后）", "总根数（前→后）", "品种数", "起始", "中位覆盖", "单标的中位根数"]]
    before = {"1": (84, 85932, 3), "5": (84, 84868, 18), "15": (606, 666340, 78),
              "30": (84, 83452, 127), "60": (238, 218806, 256)}
    for p in ("1", "5", "15", "30", "60"):
        c = FUT[p]
        b = before[p]
        rows.append([f"{p} 分钟", f"{b[0]} → **{c['symbols']}**".replace("**", ""),
                     f"{b[1]:,} → **{c['rows']:,}**".replace("**", ""), f"{c['prods']}",
                     c["d0"][:10], f"{c['median_days']:.0f} 天", f"{c['median_bars']}"])
    y = table(fig, 0.06, 0.878, rows, [0.09, 0.16, 0.20, 0.08, 0.11, 0.11, 0.13],
              aligns=["l", "r", "r", "r", "l", "r", "r"], size=7.2)

    ax = fig.add_axes([0.10, 0.395, 0.38, 0.18])
    ps = ["1", "5", "15", "30", "60"]
    b = [before[p][1] / 1e4 for p in ps]
    a = [FUT[p]["rows"] / 1e4 for p in ps]
    x = np.arange(5)
    ax.bar(x - 0.19, b, width=0.36, color="#94a3b8", label="补齐前")
    ax.bar(x + 0.19, a, width=0.36, color="#0d9488", label="补齐后")
    ax.set_xticks(x); ax.set_xticklabels([f"{p}m" for p in ps], fontsize=8)
    ax.set_ylabel("万根", fontsize=8)
    ax.set_title("各周期总根数（万根）", fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.25, axis="y"); ax.tick_params(labelsize=7)

    para(fig, 0.52, 0.582, [
        ("h", "为什么只能到这里"),
        ("p", "**新浪 `getFewMinLine` 每次硬上限 1,023 根**（1m≈4 天 / 5m≈16 天 / 15m≈46 天 / 30m≈127 天 / 60m≈248 天）。"
              "想更长只有两条路：每天收盘后跑一次累积，或者买数据。"),
        ("p", "**其它免费源都试过、都不行**：东财 push2his（`klt=15`）本机 `RemoteDisconnected`；"
              "腾讯 `web.ifzq.gtimg.cn` DNS 解析失败；通达信（mootdx）期货返回空（上游已废）；"
              "大商所官网 412（WAF）。"),
        ("p", "**所以「补全」的实际含义**：把所有能抓的标的（主连 + 当前主力 ×3 + 前 5 合约）都抓一遍，"
              "并把每次抓到的窗口**增量合并**（`fetch` 会去重合并），这样每天跑一次就会越来越长。"),
    ], size=8.0, width=46)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("股票与指数分钟：从 0 到 317 万根",
               "沪深300 + 中证500 成分（806 个标的）× 15/60 分钟 + 20 个指数日线", foot=FOOT)
    rows = [["数据", "标的数", "总根数", "起始", "中位覆盖", "说明"],
            ["A股 15 分钟", f"{STK['15']['symbols']}", f"{STK['15']['rows']:,}", STK["15"]["d0"][:10],
             f"{STK['15']['median_days']:.0f} 天", "新浪给 1,970 根（比期货的 1,023 多）≈9 个月"],
            ["A股 60 分钟", f"{STK['60']['symbols']}", f"{STK['60']['rows']:,}", STK["60"]["d0"][:10],
             f"{STK['60']['median_days']:.0f} 天", "≈2 年"],
            ["A股 5 分钟", f"{STK['5']['symbols']}", f"{STK['5']['rows']:,}", STK["5"]["d0"][:10],
             f"{STK['5']['median_days']:.0f} 天", "≈2 个月（含 6 个指数）"],
            ["A股 30 分钟", f"{STK['30']['symbols']}", f"{STK['30']['rows']:,}", STK["30"]["d0"][:10],
             f"{STK['30']['median_days']:.0f} 天", "≈1 年（含 6 个指数）"],
            ["指数日线", "20", "93,886", "1990-12", "36 年", "上证/深成/300/500/1000/科创50/创业板…"]]
    y = table(fig, 0.06, 0.876, rows, [0.14, 0.08, 0.12, 0.11, 0.10, 0.33], aligns=["l", "r", "r", "l", "r", "l"], size=7.2)

    para(fig, 0.06, y - 0.020, [
        ("h", "有什么用"),
        ("p", "① **日内研究终于有股票数据**：806 个标的 × 9 个月的 15 分钟线，可以做「日内动量 / 开盘区间突破 / 尾盘反转」"
              "这类策略在个股上的检验（之前只有期货）。"),
        ("p", "② **60 分钟有 2 年**：够做「隔夜跳空 / 小时动量」的样本外验证，也能给股指对冲腿做「日内择时」。"),
        ("p", "③ **指数日线补到 1990**：以前 000905 只有 2005 起、000852 只有 2014 起，现在 sh000001 自 1990-12、"
              "沪深300 自 2002-01 —— 做长历史 regime 分析（2008/2015/2020）不用再找数据。"),
        ("h", "覆盖的标的"),
        ("p", "沪深300 代理池（市值前 300）+ 中证500 代理池（301~800），按最新一个月取；"
              "指数 6 个：上证、深成、300、500、1000、创业板。"),
        ("h", "局限"),
        ("p", "① 15 分钟只有 9 个月（新浪 1,970 根上限），60 分钟 2 年；② 只有 800 只（不是全 5,193 只，"
              "全量要 1 万+ 次请求 ≈ 1 小时，可后续补）；③ 没有成交量以外的字段（无复权因子、无逐笔）。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("期权与「拿不到的数据」：说清缺口",
               "期权已有 1,322 万行 / 53 品种；缺口只有大商所", foot=FOOT)
    fig.text(0.06, 0.892, "4.1 期权覆盖（db/tables/options_daily.parquet，1,322 万行）", fontsize=10.5, weight="bold", va="top")
    rows = [["交易所", "品种数", "起始", "品种"],
            ["CZCE（郑商所）", "21", "2017-04", "AP CF CJ FG MA OI PF PK PL PR PX RM SA SF SH SM SO SR TA UR ZC"],
            ["SHFE（上期所）", "19", "2018-09", "ad ag al ao au br bu cu fu hc ni op pb rb ru sn sp ss zn"],
            ["GFEX（广期所）", "5", "2022-12", "lc pd ps pt si"],
            ["INE（能源中心）", "4", "2021-06", "bc lu nr sc"],
            ["CFFEX（中金所）", "3", "2019-12", "HO IO MO"],
            ["**DCE（大商所）**", "**0**", "—", "**m y p a b c i l v pp eg eb pg lg ← 全部缺**"]]
    y = table(fig, 0.06, 0.864, rows, [0.15, 0.08, 0.10, 0.60], aligns=["l", "r", "l", "l"], size=6.9)

    fig.text(0.06, y - 0.020, "4.2 为什么大商所补不到（三个源都试过）", fontsize=10.5, weight="bold", va="top")
    rows = [["尝试的源", "结果", "原因"],
            ["akshare `option_hist_dce`（走东财）", "JSONDecodeError", "东财接口在本机被网络层掐断（同期货分钟）"],
            ["大商所官网 `dayQuotes` POST", "HTTP 412", "WAF 拦截（需要 JS cookie）"],
            ["新浪 `option_commodity_contract_sina`", "只返回期货合约", "不提供大商所期权合约列表"],
            ["MCP `get_options_chain`", "403", "Yahoo 接口被封（美股期权专用）"]]
    y = table(fig, 0.06, y - 0.048, rows, [0.27, 0.17, 0.45], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "4.3 明确拿不到的（别再花时间）", fontsize=10.5, weight="bold", va="top")
    rows = [["数据", "状况", "说明"],
            ["逐笔 tick 历史", "免费源不提供", "新浪/东财只给当日分笔；历史 tick 需付费（掘金/米筐/Wind）"],
            ["A股财务（三表/指标）", "Tushare 无权限", "`fina_indicator`/`income`/`balancesheet` 需 2000 积分"],
            ["历史成分权重 index_weight", "Tushare 无权限", "中证1000/500 官方权重只能自己复刻（已用市值代理）"],
            ["北向资金", "接口已死", "2024-08-30 HKEX 改披露规则后，东财净流入字段全 0"],
            ["A股 1 分钟长历史", "免费只有 1,970 根", "≈9 个月；要 3 年必须每天累积或买"],
            ["商品期权分钟线", "免费源没有", "只有 ETF 期权（sina）且仅当日"],
            ["Tushare `index_daily`", "1 次/小时", f"23 个指数要 23 小时 → 已改用新浪（20 个指数已补）"]]
    table(fig, 0.06, y - 0.048, rows, [0.20, 0.17, 0.52], aligns=["l", "l", "l"], size=6.9)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig = page("日更方案与复现", "这套数据要每天滚一次才会变长；下面是可以直接挂到收盘后脚本的命令", foot=FOOT)
    rows = [["时间", "跑什么", "作用"],
            ["15:35（A股收盘后）", "`python -X utf8 -m db.fetch_stock_minute --periods 5 15 30 60`",
             "A股 15/60 分钟窗口往后滚（1,970 根 ≈ 9 个月，漏一天丢一天）"],
            ["15:40（期货日盘后）", "`python -X utf8 -m db.fetch_intraday_all2`",
             "期货 1/5/15/30/60 分钟（主连 + 当前合约）"],
            ["23:35（夜盘后）", "`python -X utf8 -m db.fetch_intraday_all2`", "补夜盘 bar（同上，增量合并）"],
            ["周末", "`python -X utf8 -m db.fetch_ts bydate`（若有未抓的交易日）", "Tushare 全市场日线（含退市）"],
            ["月末", "`python -X utf8 -m db.fetch_long etf/idx/cb`", "ETF / 行业指数 / 转债"],
            ["每季", "`python -X utf8 -m cs500.universe`", "重算沪深300/500 代理池（分钟抓取用）"]]
    y = table(fig, 0.06, 0.876, rows, [0.16, 0.44, 0.34], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "数据字典（新增表）", fontsize=10.5, weight="bold", va="top")
    rows = [["表", "列", "说明"],
            ["`stock_15m` / `stock_60m`", "datetime, symbol, open, high, low, close, volume, amount",
             "symbol 带交易所前缀（sh600519 / sz000001 / sh000300）"],
            ["`futures_{1,5,15,30,60}m`", "datetime, prod, symbol, contract, open, high, low, close, volume, oi, period, source",
             "symbol=主连(RB0)或合约(RB2701)；contract 列兼容旧脚本"],
            ["`index_daily_all`", "date, open, high, low, close, volume, symbol", "symbol = sh000300 等"]]
    table(fig, 0.06, y - 0.048, rows, [0.24, 0.42, 0.30], aligns=["l", "l", "l"], size=6.9)

    para(fig, 0.06, y - 0.170, [
        ("h", "一句实在话"),
        ("p", "免费源的天花板就在这里：**能补的是「标的覆盖面」和「多周期并行」，补不了的是「时间长度」**。"
              "如果后面要做「日内 t+0 / 分钟级微调」，唯一的正解是**从今天开始每天滚一次**，"
              "或者花 1~3 万买 2~3 年的分钟历史 —— 这比再多跑 20 次抓取有用。"),
        ("h", "本次耗时与产出"),
        ("p", f"约 3.5 小时（期货 1,700+ 次请求、股票 1,600 次请求、指数 20 次）；新增 "
              f"**期货 92 万根 + 股票 635 万根 + 指数 9.4 万行（约 8.5M 行 / 1.1 GB）**。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_数据补齐.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        p4(pdf)
        p5(pdf)
        pdf.infodict()["Title"] = "数据补齐 2026-12-06"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
