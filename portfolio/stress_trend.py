"""B2：趋势腿「坏年份」压力测试 + 刹车（2026-12-01）。

背景：11-29 把趋势腿权重从 5% 提到 25%。但趋势腿只有在 2022-26 这种
「大波动趋势市」才好看；2006-2026 全历史它 Calmar 只有 0.75、MDD −16.3%。
叠 2.03x 杠杆，坏年份组合回撤能到 −33%。所以必须先给这条腿装刹车。

做什么
1. 用 27 个商品的全历史重建趋势腿（2006-01 ~ 2026-11，10% 目标波动）。
2. 逐年收益、最大的三次回撤（时间+幅度+恢复天数）。
3. 「坏 regime」识别：过去 126 日收益分档 → 未来 63 日的收益/回撤分布。
4. 装刹车（回撤刹车/波动刹车/连亏刹车），看少亏多少、少赚多少。
5. 映射到组合：25% 权重 × 1x/2.03x 下的坏年份回撤，给出杠杆开关阈值。

产出：out/stress_trend.json、figs/fig_b2_*、报告 02
用法：python -m portfolio.stress_trend
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.rpt import FIG, perf, plot_bars, plot_lines, say
from portfolio.trend_top10 import build_leg, load, marks_of

OUT = Path(__file__).resolve().parents[1] / "portfolio" / "out"
TARGET_VOL = 0.10


def overlay(r: pd.Series, kind: str, thr: float, scale=0.5, hold=21, win=252,
            target=None) -> tuple[pd.Series, pd.Series]:
    r = r.astype(float)
    eq = (1 + r).cumprod()
    if kind == "dd":
        trig = ((eq / eq.rolling(win, min_periods=120).max() - 1) < thr).shift(1).fillna(False).to_numpy()
    elif kind == "vol":
        v = r.rolling(63, min_periods=40).std() * np.sqrt(252)
        trig = (v.shift(1) > thr).fillna(False).to_numpy()
    elif kind == "streak":
        trig = (r.rolling(5).sum().shift(1).fillna(0.0) < thr).to_numpy()
    elif kind == "vt":
        v = r.rolling(63, min_periods=40).std() * np.sqrt(252)
        g = (target / v).clip(upper=1.0).fillna(1.0).shift(1).fillna(1.0)
        return r * g, g
    else:
        raise SystemExit(kind)
    active = np.zeros(len(r), dtype=bool)
    left = 0
    for i in range(len(r)):
        if trig[i]:
            left = hold
        if left > 0:
            active[i] = True
            left -= 1
    g = pd.Series(np.where(active, scale, 1.0), index=r.index)
    return r * g, g


def mdd_episodes(eq: pd.Series, top=3) -> list[dict]:
    peak = eq.cummax()
    dd = eq / peak - 1
    eps, in_dd, start = [], False, None
    for t, v in dd.items():
        if v < -1e-9 and not in_dd:
            in_dd, start = True, t
        elif v >= -1e-9 and in_dd:
            in_dd = False
            seg = dd.loc[start:t]
            eps.append(dict(start=str(start.date()), trough=str(seg.idxmin().date()),
                            end=str(t.date()), mdd=float(seg.min() * 100),
                            days=int(len(seg))))
    if in_dd:
        seg = dd.loc[start:]
        eps.append(dict(start=str(start.date()), trough=str(seg.idxmin().date()),
                        end="未恢复", mdd=float(seg.min() * 100), days=int(len(seg))))
    return sorted(eps, key=lambda x: x["mdd"])[:top]


def main():
    say("B2 趋势腿压力测试（2006-2026）")
    pnl, px, legs = load()
    marks = marks_of(pnl.index)
    leg, _ = build_leg(px, pnl, marks, 99, "all")
    leg = leg[leg.index >= pd.Timestamp("2006-01-01")]
    say(f"趋势腿全历史：{leg.index.min().date()} → {leg.index.max().date()}  n={len(leg)}")
    p_full = perf(leg)
    say(f"年化 {p_full['cagr']:.2f}%  波动 {p_full['vol']:.2f}%  MDD {p_full['mdd']:.2f}%  "
        f"Calmar {p_full['calmar']:.2f}  最差单日 {p_full['worst1']:.2f}%  最差5日 {p_full['worst5']:.2f}%")

    yearly = leg.groupby(lambda i: i.year).apply(lambda r: (1 + r).prod() - 1) * 100
    say("\n逐年（%）：")
    say(yearly.round(1).to_string())

    eq = (1 + leg).cumprod()
    eps = mdd_episodes(eq)
    say("\n最大三次回撤：")
    for e in eps:
        say(f"  {e['start']} → {e['trough']}  {e['mdd']:.2f}%  持续 {e['days']} 日  恢复 {e['end']}")

    # ---------- 坏 regime 识别
    tr126 = (1 + leg).rolling(126).apply(np.prod, raw=True) - 1
    fwd63 = (1 + leg).rolling(63).apply(np.prod, raw=True).shift(-63) - 1
    d = pd.DataFrame({"tr126": tr126, "fwd63": fwd63,
                      "fwd63_min": leg.rolling(63).sum().shift(-63)}).dropna()
    bins = [-1, -0.15, -0.05, 0.05, 0.15, 1]
    d["bucket"] = pd.cut(d["tr126"], bins,
                         labels=["过去半年跌>15%", "跌5~15%", "横盘±5%", "涨5~15%", "涨>15%"])
    regime = d.groupby("bucket", observed=True).agg(
        样本数=("fwd63", "size"), 未来63日均值=("fwd63", "mean"),
        未来63日最差=("fwd63", "min"),
        正收益概率=("fwd63", lambda s: (s > 0).mean()))
    regime[["未来63日均值", "未来63日最差"]] *= 100
    regime["正收益概率"] *= 100
    say("\n坏 regime 表（过去半年涨跌 → 未来 63 日）：")
    say(regime.round(1).to_string())

    # ---------- 刹车
    cfgs = {
        "原样（不刹车）": None,
        "回撤刹车 −8%": ("dd", -0.08, dict(scale=0.5)),
        "回撤刹车 −12%": ("dd", -0.12, dict(scale=0.5)),
        "波动刹车 >14%": ("vol", 0.14, dict(scale=0.5)),
        "波动刹车 >18%": ("vol", 0.18, dict(scale=0.5)),
        "连亏刹车 −4%": ("streak", -0.04, dict(scale=0.5)),
        "波动目标 8%（只减）": ("vt", 0.0, dict(target=0.08)),
        "波动目标 6%（只减）": ("vt", 0.0, dict(target=0.06)),
    }
    rows, series = [], {}
    for nm, cf in cfgs.items():
        if cf is None:
            r = leg
        else:
            r, _ = overlay(leg, cf[0], cf[1], **cf[2])
        p = perf(r)
        rows.append({"方案": nm, **p})
        series[nm] = (1 + r).cumprod()
    T = pd.DataFrame(rows)
    T["年化/原样"] = T["cagr"] / p_full["cagr"]
    say("\n刹车效果（全历史）：")
    say(T.round(2).to_string(index=False))
    T.to_csv(OUT / "stress_trend_brakes.csv", index=False, encoding="utf-8-sig")

    # 顺风期（2022-08 起）的代价
    sub = leg[leg.index >= pd.Timestamp("2022-08-31")]
    rows2 = []
    for nm, cf in cfgs.items():
        r = sub if cf is None else overlay(sub, cf[0], cf[1], **cf[2])[0]
        rows2.append({"方案": nm, **perf(r)})
    T2 = pd.DataFrame(rows2)
    say("\n顺风期（2022-08 起）：")
    say(T2.round(2).to_string(index=False))

    # ---------- 映射到组合
    w_tr = 0.25
    other = legs[["sv", "arb", "cs"]].copy()
    other = other.reindex(leg.index).fillna(0.0)      # 2006-2022 其他腿无数据 → 只算趋势部分
    combo = w_tr * leg
    levers = [1.0, 2.03]
    mapping = []
    for lv in levers:
        for nm in ["原样（不刹车）", "回撤刹车 −8%", "回撤刹车 −12%", "波动刹车 >18%",
                   "波动目标 6%（只减）"]:
            p = perf(combo * lv if nm == "原样（不刹车）" else
                     (w_tr * overlay(leg, *[cfgs[nm][0], cfgs[nm][1]], **cfgs[nm][2])[0]) * lv)
            mapping.append({"杠杆": lv, "刹车": nm,
                            "趋势部分年化%": p["cagr"], "趋势部分回撤%": p["mdd"],
                            "推算组合回撤%": p["mdd"]})   # 只看趋势分量
    M = pd.DataFrame(mapping)
    say("\n只算趋势腿那 25% 的分量（其他腿另算）：")
    say(M.round(2).to_string(index=False))

    f1 = plot_bars([str(i) for i in yearly.index], yearly.values.tolist(),
                   FIG / "fig_b2_yearly.png", "趋势腿逐年收益（%）：2006-2026，27 个商品全上",
                   color="#0d9488")
    f2 = plot_lines({k: series[k] for k in ["原样（不刹车）", "回撤刹车 −12%",
                                            "波动刹车 >18%", "波动目标 6%（只减）"]},
                    FIG / "fig_b2_brakes.png", "趋势腿加刹车：20 年净值（都按 10% 目标波动）")
    dd = {k: (series[k] / series[k].cummax() - 1) for k in
          ["原样（不刹车）", "回撤刹车 −12%", "波动目标 6%（只减）"]}
    f3 = plot_lines(dd, FIG / "fig_b2_dd.png", "趋势腿回撤（%）", pct_level=True)

    res = dict(full=p_full, yearly=yearly.round(2).to_dict(),
               episodes=eps,
               regime=regime.round(2).reset_index().astype(str).to_dict("records"),
               brakes=T.round(4).to_dict("records"),
               brakes_hc=T2.round(4).to_dict("records"),
               mapping=M.round(3).to_dict("records"),
               figs=[str(f1), str(f2), str(f3)])
    (OUT / "stress_trend.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                      default=str), encoding="utf-8")
    say("\n-> " + str(OUT / "stress_trend.json"))
    return res


if __name__ == "__main__":
    main()
