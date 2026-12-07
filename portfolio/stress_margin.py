"""B3：资金占用 / 保证金压力测试（2026-12-01）。

70% 资金使用率（约 2x 杠杆）从来没在「跳空 + 交易所提保证金 + 涨跌停平不掉」下测过。
这里把三件事算清楚：
1. 现在的 45/20/10/25 到底占多少保证金（按分腿占用率）。
2. 保证金上调 20/30/50% 时，占用会冲到多少、什么时候必须减仓。
3. 历史上最差的 1/5/20 天，叠 2.03x 后权益跌多少、占用涨到多少、要不要被动砍仓。

产出：out/next_stress_margin.json、figs/fig_b3_*.png、报告 03
用法：python -m portfolio.stress_margin
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.rpt import FIG, perf, plot_bars, plot_lines, say

OUT = Path(__file__).resolve().parents[1] / "portfolio" / "out"
W = {"sv": 0.45, "arb": 0.20, "cs": 0.10, "trend": 0.25}
MARGIN = {"sv": 0.25, "arb": 0.29, "cs": 1.14, "trend": 0.12}   # 每 1 元仓位的资金占用（combine4 口径）
LEV = 2.03
SELF_CAP = 0.75        # 自查线（配置里 max_capital_usage）
HARD = 1.00            # 追保线


def main():
    say("B3 资金占用与保证金压力测试")
    legs = pd.read_parquet(OUT / "legs_trend.parquet")
    legs.index = pd.to_datetime(legs.index)
    r = legs[list(W)] @ np.array([W[k] for k in list(W)])

    occ1 = sum(W[k] * MARGIN[k] for k in W)
    lev70 = 0.70 / occ1
    say(f"1x 口径占用 {occ1 * 100:.2f}%（sv {W['sv'] * MARGIN['sv'] * 100:.1f}% / "
        f"arb {W['arb'] * MARGIN['arb'] * 100:.1f}% / cs {W['cs'] * MARGIN['cs'] * 100:.1f}% / "
        f"trend {W['trend'] * MARGIN['trend'] * 100:.1f}%）")
    say(f"按本口径，70% 占用对应杠杆 {lev70:.2f}x（配置用的 {LEV}x 是按 34.4% 口径，两套都算）")

    # ---------------- 1) 历史最差日 → 权益与占用
    eq = (1 + r).cumprod()
    worst = {
        "最差1日": r.min() * 100,
        "最差5日": r.rolling(5).sum().min() * 100,
        "最差20日": r.rolling(20).sum().min() * 100,
        "最差1日日期": str(r.idxmin().date()),
        "最差20日结束": str(r.rolling(20).sum().idxmin().date()),
    }
    say(f"\n组合（1x）最差：1日 {worst['最差1日']:.2f}%  5日 {worst['最差5日']:.2f}%  "
        f"20日 {worst['最差20日']:.2f}%")

    rows = []
    for lev in (1.0, lev70, LEV):
        occ0 = min(occ1 * lev, 3.0)
        for nm in ("最差1日", "最差5日", "最差20日"):
            shock = worst[nm] / 100 * lev
            eq_after = 1 + shock
            occ_after = occ1 * lev / eq_after
            rows.append({"杠杆": round(lev, 2), "冲击": nm,
                         "组合盈亏%": round(shock * 100, 2),
                         "冲击后占用%": round(occ_after * 100, 1),
                         "超自查线(75%)": "是" if occ_after > SELF_CAP else "否",
                         "要减仓%": round(max(0.0, 1 - SELF_CAP / occ_after) * 100, 1)})
    S = pd.DataFrame(rows)
    say("\n历史最差日冲击（仓位不动）：")
    say(S.to_string(index=False))

    # ---------------- 2) 提保证金情形
    rows = []
    for hike in (0.0, 0.20, 0.30, 0.50, 1.00):
        for lev in (lev70, LEV):
            occ = occ1 * lev * (1 + hike)
            rows.append({"保证金上调": f"+{hike * 100:.0f}%", "杠杆": round(lev, 2),
                         "静态占用%": round(occ * 100, 1),
                         "超75%": occ > SELF_CAP,
                         "超100%(追保)": occ > HARD,
                         "需减仓%": round(max(0.0, 1 - SELF_CAP / occ) * 100, 1)})
    H = pd.DataFrame(rows)
    say("\n只提保证金、不动仓位：")
    say(H.to_string(index=False))

    # ---------------- 3) 提保证金 + 行情同向打击（极端组合）
    rows = []
    for hike in (0.30, 0.50):
        for nm in ("最差5日", "最差20日"):
            for lev in (lev70, LEV):
                shock = worst[nm] / 100 * lev
                eq_after = 1 + shock
                occ_after = occ1 * lev * (1 + hike) / eq_after
                rows.append({"情形": f"{nm} + 提保{hike * 100:.0f}%", "杠杆": round(lev, 2),
                             "组合盈亏%": round(shock * 100, 2),
                             "冲击后占用%": round(occ_after * 100, 1),
                             "需减仓%": round(max(0.0, 1 - SELF_CAP / occ_after) * 100, 1),
                             "会否追保": "会" if occ_after > HARD else "不会"})
    X = pd.DataFrame(rows)
    say("\n提保证金 + 行情同向（最难的情形）：")
    say(X.to_string(index=False))

    # ---------------- 4) 占用路径：不主动减仓会怎样
    for lev, tag in ((LEV, "2.03x"), (lev70, f"{lev70:.2f}x(70%口径)")):
        occ_path = occ1 * lev / (1 + r * lev).cumprod() if False else None
    eqp = (1 + r * LEV).cumprod()
    occ_path = occ1 * LEV / eqp
    above75 = int((occ_path > SELF_CAP).sum())
    above100 = int((occ_path > HARD).sum())
    say(f"\n不主动减仓时（2.03x）：占用最高 {occ_path.max() * 100:.1f}%"
        f"（{occ_path.idxmax().date()}），超过 75% 的天数 {above75}，超过 100% 的天数 {above100}")

    # 月度回归 70% 的政策
    month = r.index.to_period("M")
    lev_t = pd.Series(LEV, index=r.index)
    for p in month.unique()[:-1]:
        m = month == p
        eq_end = (1 + (r[m] * lev_t[m])).prod()
        lev_t[month > p] *= 1 / eq_end      # 下月起把占用拉回目标
    r_m = r * lev_t
    pm = perf(r_m)
    say(f"每月把占用拉回目标后：年化 {pm['cagr']:.2f}%  回撤 {pm['mdd']:.2f}%  "
        f"Calmar {pm['calmar']:.2f}  平均杠杆 {lev_t.mean():.2f}x")

    f1 = plot_lines({"占用%（2.03x，不主动减仓）": occ_path * 100,
                     "占用%（每月拉回 70%）": (occ1 * lev_t.replace(0, np.nan)) * 100},
                    FIG / "fig_b3_occ.png", "保证金占用路径：主动减仓 vs 躺着不动",
                    ylabel="占用 %", pct_level=False)
    f2 = plot_bars([f"提保{h['保证金上调']}" for h in H.iloc[5:].to_dict("records")],
                   [h["静态占用%"] for h in H.iloc[5:].to_dict("records")],
                   FIG / "fig_b3_hike.png", f"保证金上调后的静态占用（{LEV}x）",
                   ylabel="占用 %", color="#b45309")

    res = dict(occ1=occ1 * 100, lev70=lev70, worst=worst,
               worst_table=S.to_dict("records"), hike=H.to_dict("records"),
               joint=X.to_dict("records"),
               occ_max=float(occ_path.max() * 100),
               occ_max_date=str(occ_path.idxmax().date()),
               days_above75=above75, days_above100=above100,
               relever=pm, relever_avg_lev=float(lev_t.mean()),
               figs=[str(f1), str(f2)])
    (OUT / "stress_margin.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                       default=str), encoding="utf-8")
    say("\n-> " + str(OUT / "stress_margin.json"))
    return res


if __name__ == "__main__":
    main()
