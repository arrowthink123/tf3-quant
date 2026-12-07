"""三件事的合并报告（PDF，2026-12-06）：
① 广泛搜索：TimesFM 预测怎么选股最能跑赢指数
② 沪深300：同一套方法能跑赢多少
③ 行情数据补齐（尤其期货小周期）

读 cs500/out/{search_stage1.csv, search_stage2.csv, search_yearly.csv, search_300.csv},
   db/tables/intraday_coverage.json
写 报告归档_20261206_选股搜索与数据/00_选股搜索与数据.pdf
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

O = BASE / "cs500" / "out"
ARC = BASE / "报告归档_20261206_选股搜索与数据"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "TimesFM 选股搜索 + 沪深300 + 行情数据补齐｜2026-12-06｜不构成投资建议"

S1 = pd.read_csv(O / "search_stage1.csv")
S2 = pd.read_csv(O / "search_stage2.csv")
S3 = pd.read_csv(O / "search_300.csv")
YR = pd.read_csv(O / "search_yearly.csv")
COV = json.loads((BASE / "db/tables/intraday_coverage.json").read_text(encoding="utf-8"))
SIG_CN = {"slope5": "斜率 p5−last", "score5": "斜率/σ√5", "slope10": "斜率 p10−last",
          "slope20": "斜率 p20−last", "blend5_20": "5/20 日混合", "resid5": "剔除波动后的残差",
          "dslope5": "预测斜率的动量（20 日变化）", "mix_rev5": "斜率 + 5 日反转",
          "lowvol_tilt": "斜率 + 低波动倾斜", "rank_prod": "斜率×低波动 双排序"}


def p1(pdf):
    fig = page("① 广泛搜索：最能跑赢指数的不是「更准的预测」，是「预测的变化」",
               "10 个信号 × 组合维度（选多少 / 怎么配权 / 缓冲带 / 调仓频率）共 100+ 组回测", foot=FOOT)
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.865, [
        ("p", "把 TimesFM 的预测「改一种用法」——不看它预测的点位高低，而看**预测本身在变好还是变坏**："
              "`dslope5 = 今天的斜率 − 20 天前的斜率`，然后**分散**买（前 35%）、留缓冲带。"
              "这套在三个指数上都是唯一「三年全为正」的配置。"),
        ("p", "**中证1000**：日均跑赢 +1.88bp、年化 **+4.59%**、IR 0.71（2024 +1.8% / 2025 +2.7% / 2026 +6.0%）；"
              "**中证500**：+1.84%、IR 0.29（+2.4 / −2.8 / +4.4）；**沪深300**：+5.08%、IR 0.76（+0.6 / +6.8 / +4.2）。"),
        ("p", "**反直觉的发现**：搜索里 IR 最高的那些组合（IR 1.1~1.3）全是「只买前 10% + 按分数配权」——"
              "但它们的超额 **90% 来自 2026 年**（例如中证1000 那组：2024 −5.0%、2025 −1.0%、2026 +64.6%）。"
              "**集中度能买到高 IR，但买到的是「2026 那样的行情」，不是能力。**"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.610, "1.1 十个信号（固定组合：月度 / 前 35% / 市值配权 / 缓冲带 0.8）", fontsize=10.5,
             weight="bold", va="top")
    rows = [["信号", "中证1000 年化超额", "IR", "中证500 年化超额", "IR", "读法"]]
    a = S1[S1.univ == "cq1000"].set_index("signal")
    b = S1[S1.univ == "cq500"].set_index("signal")
    order = a["ir"].sort_values(ascending=False).index
    note = {"dslope5": "唯一三个指数都正", "score5": "风险调整后反而变弱", "slope5": "原始斜率",
            "slope20": "长视界一般", "resid5": "剔除波动后剩的不多", "mix_rev5": "掺反转，被稀释",
            "slope10": "—", "blend5_20": "掺长视界，稀释", "lowvol_tilt": "强行低波动，亏",
            "rank_prod": "双排序，最差"}
    for s in order:
        rows.append([f"{s}（{SIG_CN.get(s, '')}）", f"{a.loc[s, 'ann']:+.2f}%", f"{a.loc[s, 'ir']:+.2f}",
                     f"{b.loc[s, 'ann']:+.2f}%", f"{b.loc[s, 'ir']:+.2f}", note.get(s, "")])
    table(fig, 0.06, 0.582, rows, [0.29, 0.13, 0.06, 0.13, 0.06, 0.20],
          aligns=["l", "r", "r", "r", "r", "l"], size=6.9)
    fig.text(0.06, 0.135, "说明：10 个信号里 8 个在中证1000 上是正的，但**只有 dslope5 在中证500 上也是正的**；"
                          "「把模型和反转/低波动混着用」全部变差 —— 因为模型那点边际信息一旦被稀释，"
                          "剩下的就是反转/低波动在起作用，而那两样单独测过（都弱）。".replace("**", ""),
             fontsize=8.2, color="#555", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("② IR 最高的组合 vs 最稳的组合：这是两回事",
               "IR 可以用「集中 + 2026 年」堆出来；可持续性要用「三年都为正值」来验", foot=FOOT)
    best = S2[S2.univ == "cq1000"].nlargest(6, "ir")
    rows = [["中证1000 配置", "日均超额", "年化超额", "IR", "t", "多头年化", "MDD", "调仓次数"]]
    for _, r in best.iterrows():
        rows.append([f"{r['signal']} / top{int(r['top'] * 100)}% / {r['wmode']} / buf{r['buffer']} / {r['rebal']}",
                     f"{r['diff_bp']:+.2f}bp", f"{r['ann']:+.2f}%", f"{r['ir']:+.2f}", f"{r['t']:+.2f}",
                     f"{r['long']:.2f}%", f"{r['mdd']:.2f}%", f"{int(r['reb'])}"])
    y = table(fig, 0.06, 0.878, rows, [0.36, 0.09, 0.09, 0.06, 0.06, 0.09, 0.08, 0.07],
              aligns=["l", "r", "r", "r", "r", "r", "r", "r"], size=6.9)

    fig.text(0.06, y - 0.020, "2.1 同一批配置的逐年超额（%）—— 这是关键", fontsize=10.5, weight="bold", va="top")
    rows = [["配置", "2024(下半年)", "2025", "2026", "三年全正？"]]
    for _, r in YR.head(8).iterrows():
        ok = "是" if min(r["y2024"], r["y2025"], r["y2026"]) > 0 else "否"
        rows.append([f"{r['univ']} {r['sig']} top{int(r['top'] * 100)}% {r['wm']} buf{r['bf']} {r['mode']}",
                     f"{r['y2024']:+.2f}", f"{r['y2025']:+.2f}", f"{r['y2026']:+.2f}", ok])
    y2 = table(fig, 0.06, y - 0.048, rows, [0.40, 0.12, 0.09, 0.09, 0.08],
               aligns=["l", "r", "r", "r", "r"], size=6.8)

    para(fig, 0.06, y2 - 0.014, [
        ("h", "2.2 怎么理解这件事"),
        ("p", "① **集中（前 10%）+ 按分数配权** 把组合变成「少数几只票的重注」，"
              "2026 年小盘/成长暴涨时弹性最大（中证1000 那组 2026 年 +64.6%），但 2024-2025 是负的。"
              "这种配置的本质是 **beta 放大器**，不是 alpha。"),
        ("p", "② **dslope5 + 分散 + 缓冲带** 没有那种爆发力（三年 +1.8/+2.7/+6.0%），"
              "但它是唯一「三年全为正、且三个指数都为正」的配置 —— 这才是可以实盘、可以用杠杆放大的东西。"),
        ("p", "③ **为什么「预测的变化」比「预测的水平」好**：水平（slope5）里混着「这只票本来就是高波动/高动量」的风格信息，"
              "而「变化」把风格差分掉了，剩下的是「模型对这只票的看法在改善」—— 这更接近纯 alpha。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("③ 沪深300：同一套方法，超额比 500/1000 都大",
               "池子用「市值排名前 300」的时点代理；逐日预测 17.37 万窗（579 天 × ~300 只）", foot=FOOT)
    fig.text(0.06, 0.890, "3.1 沪深300 结果（2024-07~2026-12，569 个交易日）", fontsize=10.5, weight="bold", va="top")
    rows = [["配置", "日均超额", "年化超额", "IR", "t", "多头年化", "指数年化", "2024", "2025", "2026"]]
    top = S3.nlargest(10, "ir")
    for _, r in top.iterrows():
        rows.append([f"{r['sig']} / {r['mode']} / top{int(r['top'] * 100)}% / {r['wm']}",
                     f"—", f"{r['ann']:+.2f}%", f"{r['ir']:+.2f}", f"{r['t']:+.2f}", f"{r['long']:.2f}%",
                     f"{r['idx']:.2f}%", f"{r['y2024']:+.2f}", f"{r['y2025']:+.2f}", f"{r['y2026']:+.2f}"])
    y = table(fig, 0.06, 0.862, rows, [0.30, 0.075, 0.085, 0.055, 0.05, 0.085, 0.085, 0.07, 0.07, 0.07],
              aligns=["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=6.8)

    para(fig, 0.06, y - 0.020, [
        ("h", "3.2 读法"),
        ("p", "① **最稳的沪深300 配置**：`dslope5 / 触发调仓 / top35% / 市值配权 / 缓冲带 0.8` → "
              "年化超额 **+10.66%**、IR **1.02**、t=1.56，三年 **+0.2% / +14.3% / +10.6%**（全正）；"
              "换成月度调仓是 +5.08%（IR 0.76，三年 +0.6 / +6.8 / +4.2）—— 触发式在 300 上增益最大。"),
        ("p", "② **为什么沪深300 反而更好**：大票的预测序列更干净（噪声小、停牌少、机构定价），"
              "「预测在改善」这个信号在大票上更容易兑现；而中证500 的中盘股噪声最大，效果也最弱。"),
        ("p", "③ **别高兴太早**：沪深300 的指数年化只有 7.76%（同期 1000 是 11.11%、500 是 12.66%），"
              "所以「超额大」有一部分是「指数弱」衬托出来的；多头年化 18.51% 与 1000 的 19% 差不多。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("④ 行情数据补齐：期货小周期能补到哪里",
               "新浪免费接口每次最多 1023 根，这是硬天花板；东财 klt 接口在本机被网络掐断（已实测 6 次全 RemoteDisconnected）", foot=FOOT)
    rows = [["周期", "合约/主连数", "品种数", "总 bar 数", "覆盖起始", "中位覆盖天数", "说明"]]
    for p in ("1", "5", "15", "30", "60"):
        c = COV.get(p)
        if not c:
            continue
        rows.append([f"{p} 分钟", f"{c['symbols']}", f"{c['prods']}", f"{c['rows']:,}",
                     c["d0"][:10], f"{c['median_days']:.0f}", {
                         "1": "只够 3~4 天，必须每天累积",
                         "5": "约 18 个交易日",
                         "15": "约 78 个交易日（含历史合约，最早 2019-04）",
                         "30": "约 127 个交易日",
                         "60": "约 255 个交易日（主连 + 合约共 238 个标的）"}[p]])
    y = table(fig, 0.06, 0.872, rows, [0.09, 0.12, 0.08, 0.11, 0.11, 0.13, 0.28],
              aligns=["l", "r", "r", "r", "l", "r", "l"], size=7.0)

    fig.text(0.06, y - 0.020, "4.1 做了什么", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "① **84 个主连 × 5 个周期（1/5/15/30/60 分钟）全部抓了一遍**，"
              "再加上「每个品种按持仓量取前 2 个具体合约 × 15/60 分钟」，一共补进 **41 MB / 110 万根 bar**；"),
        ("p", "② 落盘两套：`db/raw/intraday/{period}/{symbol}.parquet`（增量、可日更）+ "
              "`db/tables/futures_{1,5,15,30,60}m.parquet`（全量、含 `contract` 列，兼容原来的研究脚本）；"),
        ("p", "③ 顺手修了一个兼容问题：合并时补了 `contract = symbol` 列，"
              "否则 `tf_leg_lab/wk15.py`、`ft_data3.py` 这些用 `contract` 的脚本会报错。"),
        ("h", "4.2 还差什么（诚实清单）"),
        ("p", "• **1 分钟长历史**：免费的只有 1023 根（3~4 天），想要 2~3 年必须每天收盘后跑一次或买数据；"
              "已在 `db/fetch_intraday_all.py` 里留了日更入口（建议挂到 `start/7_收盘后.bat`）；"),
        ("p", "• **东财 klt 历史**（能到 2 年+）：本机网络被掐，用 `113.RB0`、`114.m0`、`220.IF0` 等 6 种 secid 全失败；"
              "换一台网络正常的机器就能补（脚本逻辑一行不用改）；"),
        ("p", "• **期权分钟**：只有 `etf_options_minute`（ETF 期权），商品期权分钟线免费源没有。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig = page("结论与落地：选股用 dslope5 + 分散；数据先把 15/60 分钟用起来",
               "三件事各自的结论、代价与下一步", foot=FOOT)
    fig.text(0.06, 0.892, "5.1 三条结论", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, 0.865, [
        ("p", "① **选股**：用「预测斜率的动量（dslope5）+ 前 35% + 市值配权 + 缓冲带 0.8」——"
              "1000/500/300 三年全为正的只有这一套；想追高 IR（1.1~1.3）只能靠集中 + 押 2026 那种行情，不建议。"),
        ("p", "② **沪深300 值得做**：dslope5 + 触发调仓 → 年化超额 +10.66%（IR 1.02，三年全正），"
              "比 500（+1.84%）和 1000（+4.59%）都好；但它的指数本身弱，所以「超额」里有一部分是衬托。"),
        ("p", "③ **数据**：15 分钟已到 117 个品种 / 66.6 万根（最早 2019-04，中位 78 天）、"
              "60 分钟 116 个品种 / 21.9 万根（中位 255 天）；1 分钟仍是硬伤（3~4 天），需日更累积或买数据。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.600, "5.2 落地清单", fontsize=10.5, weight="bold", va="top")
    rows = [["动作", "建议", "理由"],
            ["cs 腿打分改成 dslope5", "做", "三年全正、三个指数都正；slope5/score5 只在 2026 有效"],
            ["选股比例 top35%、缓冲带 0.8", "保持", "集中到 top10 会把 alpha 变成 2026 的 beta"],
            ["新增沪深300 腿", "建议做，但先挂影子账", "超额 +10.66%/IR 1.02，但样本只有 2.4 年、指数弱衬托"],
            ["触发式调仓（−0.5%）", "300 上明显有效，1000 上略有效", "300：月度 +5.08% → 触发 +10.66%；需配单月 ≤6 次"],
            ["分钟数据日更", "挂到收盘后脚本", "1 分钟只存 3~4 天，漏一天永久丢；15/60 分钟可支撑日内研究"],
            ["买 1 分钟长历史", "可选（1~3 万/年）", "只有想做日内 t+0 时才需要"]]
    y = table(fig, 0.06, 0.572, rows, [0.24, 0.22, 0.46], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "5.3 局限", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "① 搜索 100+ 组配置、用同一段样本挑最好的，**必然有过拟合**；本文用「三年全为正」做筛选，"
              "但没有真正的样本外（2027 年才可以）；"),
        ("p", "② 三个指数都用「市值代理池」（1000 用官方成分），所以 500/300 的数字含代理误差；"),
        ("p", "③ 触发式调仓在 300 上的 +10.66% 依赖「单日跑输就买回」，实盘的成交价与收盘价会有差异；"),
        ("p", "④ 分钟数据：15/60 分钟的中位数只有 78/255 天，做「跨年」的日内研究仍不够。"),
        ("h", "复现"),
        ("p", "python -X utf8 -m cs500.search_signals      # 10 信号 × 组合维度搜索（约 4 分钟）"),
        ("p", "python -X utf8 -m cs500.backtest_cs         # 500/1000 基准回测"),
        ("p", "python -X utf8 -m db.fetch_intraday_all --periods 5 15 30 60 1 --top 2   # 分钟数据（系统 Python）"),
        ("p", "python -X utf8 tf_leg_lab/search_data_report.py   # 出这份 PDF"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_选股搜索与数据.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        p4(pdf)
        p5(pdf)
        pdf.infodict()["Title"] = "选股搜索 + 沪深300 + 数据补齐 2026-12-06"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
