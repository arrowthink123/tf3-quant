"""生成大白话报告用的图表（中文，Microsoft YaHei）。

用法：python -m cs1000.figs
产出：cs1000/out/figs/*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
FIG = OUT / "figs"
FIG.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["axes.edgecolor"] = "#888"

C = {"model": "#1f6feb", "rev": "#f0883e", "mom": "#3fb950", "rand": "#d1242f",
     "idx": "#000000", "rep": "#8b949e", "pos": "#2ea043", "neg": "#d1242f"}


def say(*a):
    print(*a, flush=True)


def load():
    d = {}
    for k in ["model", "rev", "mom", "rand"]:
        p = OUT / f"bt_daily_{k}.parquet"
        if p.exists():
            d[k] = pd.read_parquet(p)
    d["idx"] = pd.read_parquet(OUT / "index_daily.parquet")
    d["rep"] = pd.read_parquet(OUT / "replica_ret.parquet")["rep"]
    d["rebal"] = pd.read_parquet(OUT / "rebal.parquet")
    return d


def nav(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0)).cumprod()


# ---------------------------------------------------------------- 1 净值对比
def fig_nav(d):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    names = {"model": "TimesFM 选股（策略净值）", "rev": "对照：20日反转",
             "mom": "对照：20日动量", "rand": "对照：随机选股"}
    for k in ["model", "rev", "mom", "rand"]:
        if k in d:
            v = nav(d[k]["r_tot"])
            ax.plot(v.index, v.values, label=names[k], lw=1.8 if k == "model" else 1.1,
                    color=C[k], alpha=1.0 if k == "model" else 0.7)
    idx = d["idx"]["close"].reindex(d["model"].index).ffill()
    ax.plot(idx.index, idx.values / idx.dropna().iloc[0], color=C["idx"], ls="--", lw=1.2,
            label="中证1000指数（000852，只算价格）")
    tr = d["idx"]["close_tr"].reindex(d["model"].index).ffill()
    ax.plot(tr.index, tr.values / tr.dropna().iloc[0], color=C["rep"], ls=":", lw=1.2,
            label="中证1000全收益（H00852，含分红）")
    ax.axhline(1.0, color="#999", lw=0.8)
    ax.set_title("净值对比：同样做多 1000 万 + 用股指期货对冲（已扣交易成本）")
    ax.set_ylabel("净值（起点 = 1）")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "01_净值对比.png"); plt.close(fig)


# ---------------------------------------------------------------- 2 回撤
def fig_dd(d):
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for k, name in [("model", "TimesFM 策略"), ("rev", "20日反转"), ("rand", "随机")]:
        if k not in d:
            continue
        v = nav(d[k]["r_tot"])
        dd = v / v.cummax() - 1
        ax.fill_between(dd.index, dd.values * 100, 0, color=C[k], alpha=0.25 if k != "model" else 0.45)
        ax.plot(dd.index, dd.values * 100, color=C[k], lw=1.2 if k == "model" else 0.9, label=name)
    ax.set_title("回撤（从最高点往下掉多少）")
    ax.set_ylabel("%")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "02_回撤.png"); plt.close(fig)


# ---------------------------------------------------------------- 3 IC 时间序列
def fig_ic(d):
    q = {}
    for k, name in [("model", "TimesFM"), ("rev", "20日反转"), ("rand", "随机")]:
        p = OUT / f"bt_ic_{k}.parquet"
        if p.exists():
            q[k] = pd.read_parquet(p)["ic"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 8
    for i, (k, s) in enumerate(q.items()):
        ax.bar(s.index + pd.Timedelta(days=(i - 1) * w), s.values, width=w,
               color=C[k], alpha=0.85 if k == "model" else 0.5,
               label=f"{name}（均值 {s.mean():+.3f}）")
    ax.axhline(0, color="#333", lw=1)
    ax.set_title("每期“排名准不准”：Rank IC（大于 0 = 打分越高、下月涨得越多）")
    ax.set_ylabel("IC")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "03_IC时间序列.png"); plt.close(fig)


# ---------------------------------------------------------------- 4 分年 IC
def fig_ic_year(d):
    rows = []
    for k, name in [("model", "TimesFM"), ("rev", "20日反转"), ("rand", "随机")]:
        p = OUT / f"bt_ic_{k}.parquet"
        if not p.exists():
            continue
        s = pd.read_parquet(p)["ic"]
        for y, v in s.groupby(pd.Index(s.index).year).mean().items():
            rows.append({"源": name, "年": int(y), "IC": float(v)})
    t = pd.DataFrame(rows).pivot(index="年", columns="源", values="IC")
    ax = t.plot(kind="bar", figsize=(8.4, 3.6), color=[C["rev"], C["rand"], C["model"]],
                width=0.78, alpha=0.9)
    ax.axhline(0, color="#333", lw=1)
    ax.set_title("分年 Rank IC：模型每年都是正的吗？（对比：反转 vs 随机）")
    ax.set_ylabel("IC 均值"); ax.set_xlabel("")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8, padding=1)
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(FIG / "04_分年IC.png"); plt.close()


# ---------------------------------------------------------------- 5 归因
def fig_attr():
    import json
    m = json.loads((OUT / "bt_metrics_model.json").read_text(encoding="utf-8"))
    r = json.loads((OUT / "bt_metrics_rev.json").read_text(encoding="utf-8"))
    labels = ["选股本事\n(α)", "分红+复刻口径差", "股指期货对冲", "交易成本"]
    keys = ["alpha_vs_replica", "dividend_in_long", "hedge_pnl", "cost"]
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    x = np.arange(len(labels)); w = 0.36
    v1 = [m["attribution"][k] * 100 for k in keys]
    v2 = [r["attribution"][k] * 100 for k in keys]
    b1 = ax.bar(x - w / 2, v1, w, label="TimesFM 策略", color=C["model"])
    b2 = ax.bar(x + w / 2, v2, w, label="20日反转 策略", color=C["rev"], alpha=0.85)
    ax.axhline(0, color="#333", lw=1)
    ax.bar_label(b1, fmt="%+.1f%%", fontsize=8, padding=1)
    ax.bar_label(b2, fmt="%+.1f%%", fontsize=8, padding=1)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("4.25 年累计贡献（%）")
    ax.set_title("收益从哪来：选股本事只占一小块")
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(FIG / "05_收益归因.png"); plt.close()


# ---------------------------------------------------------------- 6 打分 vs 过去涨跌
def fig_score_past(d):
    px = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    rebal = d["rebal"]
    dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
    xs, ys = [], []
    for dt in dates[::4]:
        f = OUT / "scores" / f"{dt.date()}.parquet"
        if not f.exists():
            continue
        sc = pd.read_parquet(f).set_index("code")["z"]
        prev = px.loc[px.index[px.index <= dt][-21]]
        past = (px.loc[dt] / prev - 1).reindex(sc.index)
        ok = past.notna()
        xs.append(past[ok].clip(-0.4, 0.4).values)
        ys.append(sc[ok].values)
    x = np.concatenate(xs); y = np.concatenate(ys)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.scatter(x * 100, y, s=3, alpha=0.18, color=C["model"], edgecolors="none")
    k = np.polyfit(x * 100, y, 1)
    xx = np.linspace(-40, 40, 50)
    ax.plot(xx, np.polyval(k, xx), color="#d1242f", lw=2,
            label=f"拟合线（斜率 {k[0]:+.3f}）\n秩相关 = {pd.Series(x).corr(pd.Series(y), method='spearman'):+.2f}")
    ax.set_xlabel("这只股票过去 20 天涨跌（%）")
    ax.set_ylabel("TimesFM 给它的打分（标准化）")
    ax.set_title("模型的“打分”其实在赌反弹：过去跌得越多，打分越高")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "06_打分与过去涨跌.png"); plt.close(fig)


# ---------------------------------------------------------------- 7 分组收益
def fig_decile(d):
    px = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    rebal = d["rebal"]
    dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
    ngrp = 10
    acc = []
    for dt in dates:
        f = OUT / "scores" / f"{dt.date()}.parquet"
        if not f.exists():
            continue
        nxt = px.index[px.index > dt]
        if len(nxt) < 20:
            continue
        nxt = nxt[20]
        sc = pd.read_parquet(f).set_index("code")["score"]
        fwd = (px.loc[nxt] / px.loc[dt] - 1).reindex(sc.index)
        ok = fwd.notna() & sc.notna()
        if ok.sum() < 200:
            continue
        s, fw = sc[ok], fwd[ok]
        grp = pd.qcut(s.rank(method="first"), ngrp, labels=False)
        acc.append(fw.groupby(grp).mean())
    g = pd.concat(acc, axis=1).mean(axis=1)
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    cols = ["#d1242f"] * 3 + ["#8b949e"] * 4 + ["#2ea043"] * 3
    # 组 0 = 打分最低
    ax.bar(range(1, ngrp + 1), g.values * 100, color=cols)
    ax.axhline(float(g.mean()), color="#333", ls="--", lw=1,
               label=f"全样本均值 {g.mean()*100:+.2f}%")
    ax.set_xticks(range(1, ngrp + 1))
    ax.set_xlabel("按 TimesFM 打分成 10 组（第 1 组=打分最低，第 10 组=最高）")
    ax.set_ylabel("未来 20 个交易日平均涨跌（%）")
    ax.set_title("分组测试：如果打分有效，柱子应该从左到右单调上升")
    ax.legend(fontsize=9)
    for i, v in enumerate(g.values * 100, 1):
        ax.text(i, v, f"{v:+.2f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "07_分组收益.png"); plt.close(fig)


# ---------------------------------------------------------------- 8 月度收益热力图
def fig_month_heat(d):
    r = d["model"]["r_tot"]
    m = (1 + r).resample("ME").prod() - 1
    t = pd.DataFrame({"y": m.index.year, "m": m.index.month, "v": m.values * 100})
    piv = t.pivot(index="y", columns="m", values="v")
    fig, ax = plt.subplots(figsize=(9.6, 3.2))
    vmax = np.nanmax(np.abs(piv.values))
    im = ax.imshow(piv.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(12)); ax.set_xticklabels([f"{i}月" for i in range(1, 13)], fontsize=8)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index, fontsize=8)
    ax.set_title("策略月度收益率（%）——绿=赚、红=亏")
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                        color="black")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    fig.tight_layout(); fig.savefig(FIG / "08_月度收益热力图.png"); plt.close(fig)


# ---------------------------------------------------------------- 9 换手与成本
def fig_cost(d):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [2, 1]})
    m = d["model"]
    # 每期成本（r_cost 的首个非零值）
    per = m.groupby(m.index.to_period("M"))["r_cost"].sum()
    a1.bar(per.index.to_timestamp(), per.values * 100, width=20, color=C["model"], alpha=0.8)
    a1.set_title("每期交易成本（占组合比例 %，月调仓一次）")
    a1.set_ylabel("%")
    cum = m["r_cost"].cumsum() * 100
    a2.plot(cum.index, cum.values, color=C["neg"], lw=1.6)
    a2.fill_between(cum.index, cum.values, 0, color=C["neg"], alpha=0.15)
    a2.set_title("成本累计吃掉多少收益（%）")
    fig.tight_layout(); fig.savefig(FIG / "09_换手与成本.png"); plt.close(fig)


# ---------------------------------------------------------------- 10 选股比例敏感性
def fig_top():
    rows = [("20%", 3.97, 1.82), ("35%", 3.41, 1.75), ("50%", 2.26, 1.98)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(rows)); w = 0.36
    b1 = ax.bar(x - w / 2, [r[1] for r in rows], w, label="策略年化(多空)", color=C["model"])
    b2 = ax.bar(x + w / 2, [r[2] for r in rows], w, label="只买不空年化", color="#8b949e")
    ax.bar_label(b1, fmt="%.2f%%", fontsize=8); ax.bar_label(b2, fmt="%.2f%%", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"买入打分最高的 {r[0]}" for r in rows])
    ax.set_ylabel("年化收益 %"); ax.set_title("买多少只（选股比例）对结果的影响")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "10_选股比例.png"); plt.close(fig)


# ---------------------------------------------------------------- 11 累计选股超额
def fig_alpha(d):
    rep = d["rep"]
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    for k, name in [("model", "TimesFM 选股"), ("rev", "20日反转"), ("rand", "随机")]:
        if k not in d:
            continue
        m = d[k]
        r = m["r_long"].fillna(0)
        rr = rep.reindex(r.index).fillna(0)
        ex = (1 + r).cumprod() / (1 + rr).cumprod() - 1
        ax.plot(ex.index, ex.values * 100, color=C[k], lw=1.9 if k == "model" else 1.1,
                label=f"{name}（末期 {ex.iloc[-1]*100:+.1f}%）")
    ax.axhline(0, color="#333", lw=1)
    ax.set_ylabel("相对被动组合的累计超额（%）")
    ax.set_title("“选股本事”的累计效果：同样 1000 只、同样权重，只换“挑谁”")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "11_累计选股超额.png"); plt.close(fig)


# ---------------------------------------------------------------- 12 β 与对冲手数
def fig_beta(d):
    aux = pd.read_parquet(OUT / "bt_aux_model.parquet")
    fig, ax = plt.subplots(figsize=(9.8, 3.4))
    ax.plot(aux.index, aux["beta"], color=C["model"], lw=1.6, marker="o", ms=2.5,
            label="组合 β（每期重估，平均 %.2f）" % aux["beta"].mean())
    ax.axhline(1.0, color="#888", ls="--", lw=1, label="β=1（完全跟随大盘）")
    ax.set_ylim(0.6, 1.15)
    ax2 = ax.twinx()
    ax2.step(aux.index, aux["contracts"], color=C["neg"], lw=1.4, where="mid",
             label="IM 空头手数（平均 %.1f 手）" % aux["contracts"].mean())
    ax2.set_ylim(0, 12)
    ax2.set_ylabel("手数")
    ax.set_ylabel("β")
    ax.set_title("对冲执行：β 每期在 0.85~1.0 之间，取整后只能卖 6~8 手（1 手 = 120 万）")
    ax.legend(fontsize=8.5, loc="lower left"); ax2.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "12_对冲与beta.png"); plt.close(fig)


# ---------------------------------------------------------------- 13 超额 vs 官方指数
def fig_alpha_idx(d):
    tr = d["idx"]["close_tr"].pct_change()
    fig, ax = plt.subplots(figsize=(9.8, 4.2))
    for k, name in [("model", "TimesFM 选股"), ("rev", "20日反转"),
                    ("rand", "随机选股（=宇宙/权重口径差）"), ("mom", "20日动量")]:
        if k not in d:
            continue
        r = d[k]["r_long"].fillna(0)
        b = tr.reindex(r.index).fillna(0)
        ex = (1 + r).cumprod() / (1 + b).cumprod() - 1
        ax.plot(ex.index, ex.values * 100, color=C[k], lw=2.0 if k == "model" else 1.1,
                label=f"{name}：末期 {ex.iloc[-1]*100:+.1f}%")
    ax.axhline(0, color="#333", lw=1)
    ax.axvline(pd.Timestamp("2026-06-01"), color="#d1242f", ls="--", lw=1.2)
    ax.text(pd.Timestamp("2026-06-05"), ax.get_ylim()[1] * 0.85,
            "2026-06 起小盘股崩盘+反弹", color="#d1242f", fontsize=9)
    ax.set_ylabel("相对中证1000全收益指数的累计超额（%）")
    ax.set_title("超额收益几乎全部来自 2026 年 6 月之后的剧烈波动：之前三年几乎没有超额")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "13_超额vs指数.png"); plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    d = load()
    say("生成图表：")
    for fn, arg in [(fig_nav, d), (fig_dd, d), (fig_ic, d), (fig_ic_year, d), (fig_attr, None),
                    (fig_score_past, d), (fig_decile, d), (fig_month_heat, d),
                    (fig_cost, d), (fig_top, None), (fig_alpha, d), (fig_beta, d), (fig_alpha_idx, d)]:
        try:
            fn() if arg is None else fn(arg)
            say("  ok", fn.__name__)
        except Exception as e:                                   # noqa: BLE001
            say("  fail", fn.__name__, type(e).__name__, e)
    say("完成 ->", FIG)
