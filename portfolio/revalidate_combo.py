"""复验：把趋势腿换成「收盘价 + 全交易日历 + 相位集成」后，多腿组合净值怎么变。

输入
    portfolio/out/legs4.parquet        旧四腿（sv/fut/arb/cs，到 2026-10-30）
    portfolio/out/fut_phases_close.parquet   新趋势腿（21 相位 + ens，收盘价，到 11-27）
    portfolio/out/fut_phases_settle.parquet  结算价对照

输出
    报告归档_20261129_复验/组合/
        净值_组合.csv / 净值_各腿.csv / 指标_新旧.csv
        fig1_组合净值.png / fig2_各腿净值.png / fig3_趋势腿相位.png
        组合复验.md

用法：python -m portfolio.revalidate_combo
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "portfolio" / "out"
REP = ROOT / "报告归档_20261129_复验" / "组合"
REP.mkdir(parents=True, exist_ok=True)

W_REC = np.array([0.45, 0.315, 0.135, 0.10])   # 推荐四腿
W_3 = np.array([0.50, 0.35, 0.15, 0.0])        # 三腿基准
END = "2026-10-30"


def stat(r: pd.Series) -> dict:
    r = r.dropna()
    nav = (1 + r).cumprod()
    yrs = len(r) / 244
    ann = float(nav.iloc[-1] ** (1 / yrs) - 1)
    dd = float((nav / nav.cummax() - 1).min())
    return {"annual": ann, "vol": float(r.std() * np.sqrt(244)),
            "mdd": dd, "calmar": ann / abs(dd) if dd < 0 else np.nan,
            "sharpe": float(r.mean() / r.std() * np.sqrt(244)), "days": len(r)}


def nav(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0)).cumprod()


def main() -> None:
    legs = pd.read_parquet(OUT / "legs4.parquet")[["sv", "fut", "arb", "cs"]].loc[:"2026-10-30"]
    ph_c = pd.read_parquet(OUT / "fut_phases_close.parquet")
    ph_s = pd.read_parquet(OUT / "fut_phases_settle.parquet")

    # 共同窗口
    idx = legs.index
    fut_old = legs["fut"]
    fut_ens = ph_c["ens"].reindex(idx)
    fut_p0 = ph_c["p00"].reindex(idx)
    fut_ps = ph_s["p00"].reindex(idx)

    frames = {
        "旧（qiquan 结算价 phase0）": legs.assign(fut=fut_old),
        "新·收盘价 phase0": legs.assign(fut=fut_p0),
        "新·收盘价 相位集成": legs.assign(fut=fut_ens),
        "对照·结算价 phase0": legs.assign(fut=fut_ps),
    }

    rows = []
    for name, L in frames.items():
        for wname, w in (("四腿 45/31.5/13.5/10", W_REC), ("三腿 50/35/15", W_3)):
            r = pd.Series(L.values @ w, index=L.index)
            s = stat(r)
            rows.append({"组合": name, "权重": wname,
                         **{k: (round(v * 100, 2) if k in ("annual", "vol", "mdd") else round(v, 3))
                            for k, v in s.items()}})
    m = pd.DataFrame(rows)
    m.to_csv(REP / "指标_新旧.csv", index=False, encoding="utf-8-sig")

    # 净值
    nav_df = pd.DataFrame({k: nav(pd.Series(v.values @ W_REC, index=v.index))
                           for k, v in frames.items()})
    nav_df.index.name = "date"
    nav_df.to_csv(REP / "净值_组合.csv", encoding="utf-8-sig")

    # 各腿（归一）
    legs_df = pd.DataFrame({
        "卖方 sv": nav(legs["sv"]), "套利 arb": nav(legs["arb"]), "选股 cs": nav(legs["cs"]),
        "趋势 旧": nav(fut_old), "趋势 新·相位集成": nav(fut_ens),
    })
    legs_df.to_csv(REP / "净值_各腿.csv", encoding="utf-8-sig")

    # 11 月延长段：卖方（db 重算，缩放）+ 趋势（相位集成），套利/选股按 0
    # 卖方延长：优先用 paper_db（db 信号 + paper 成交约束）；没有再退回缩放版
    pb = ROOT / "execution" / "out" / "paper_db" / "equity_daily.csv"
    if pb.exists():
        pbd = pd.read_csv(pb, parse_dates=["date"]).set_index("date")["pnl"]
        sv_ext = pbd / 1e7
        sv_src = "paper_db（db 信号 + paper 成交约束）"
    else:
        sv_db = pd.read_parquet(OUT / "sv_db.parquet")
        sv_ext = sv_db["sv_exec_scaled"] / 1e7
        sv_src = "sv_db 缩放"
    ext_idx = ph_c.index[ph_c.index > pd.Timestamp(END)]
    W_NEW = np.array([0.50, 0.05, 0.35, 0.10])
    ext_rows = []
    ext = {}
    for tag, w in (("旧配比 45/31.5/13.5/10", W_REC), ("新配比 50/5/35/10", W_NEW)):
        r = (w[0] * sv_ext.reindex(ext_idx).fillna(0.0)
             + w[1] * ph_c["ens"].reindex(ext_idx).fillna(0.0))
        base_nav = nav_df["新·收盘价 相位集成"].iloc[-1]
        ser = pd.concat([pd.Series([base_nav], index=[pd.Timestamp(END)]), nav(r) * base_nav])
        ext[tag] = ser
        ext_rows.append({"方案": tag, "区间": "10-30~11-27",
                         "sv 权重": w[0], "fut 权重": w[1],
                         "sv 贡献%": round(float((w[0] * sv_ext.reindex(ext_idx).fillna(0)).sum()) * 100, 2),
                         "fut 贡献%": round(float((w[1] * ph_c["ens"].reindex(ext_idx).fillna(0)).sum()) * 100, 2),
                         "延长段收益%": round(float((ser.iloc[-1] / ser.iloc[0] - 1) * 100), 2)})
    ext_df = pd.DataFrame(ext)
    ext_df.to_csv(REP / "净值_11月延长.csv", encoding="utf-8-sig")
    pd.DataFrame(ext_rows).to_csv(REP / "11月延长_分解.csv", index=False, encoding="utf-8-sig")


    # ---- 图 1：组合净值 ----
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for k in nav_df.columns:
        ax.plot(nav_df.index, nav_df[k], label=k, lw=1.6 if "新" in k else 1.2,
                ls="--" if "结算" in k else "-")
    ax.set_title("四腿组合净值（45/31.5/13.5/10，2022-08-31 ~ 2026-10-30）")
    ax.set_ylabel("净值（起点 1）")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig1_组合净值.png", dpi=150); plt.close(fig)

    # ---- 图 2：各腿 ----
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for k in legs_df.columns:
        ax.plot(legs_df.index, legs_df[k], label=k, lw=1.5)
    ax.set_title("各腿净值（归一，2022-08-31 ~ 2026-10-30）")
    ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig2_各腿净值.png", dpi=150); plt.close(fig)

    # ---- 图 3：趋势腿 21 相位 ----
    anns = []
    for p in range(21):
        s = stat(ph_c[f"p{p:02d}"].loc["2022-08-31":END])
        anns.append(s["annual"] * 100)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(range(21), anns, color="#4C78A8")
    ax.axhline(np.mean(anns), color="#E45756", ls="--", label=f"均值 {np.mean(anns):.1f}%")
    ax.axhline(stat(fut_old)["annual"] * 100, color="#54A24B", ls=":", label="旧（qiquan phase0）")
    ax.set_xticks(range(21)); ax.set_xlabel("调仓相位（每 21 日一档）")
    ax.set_ylabel("年化 %"); ax.set_title("趋势腿：同一策略 21 个调仓相位的年化（收盘价，完整交易日历）")
    ax.legend(); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig3_趋势腿相位.png", dpi=150); plt.close(fig)

    # ---- 图 4：近 3 个月 + 11 月延长 ----
    fig, ax = plt.subplots(figsize=(11, 4.6))
    zoom0 = "2026-08-01"
    for k in ("旧（qiquan 结算价 phase0）", "新·收盘价 phase0", "新·收盘价 相位集成"):
        x = nav_df.loc[zoom0:, k]
        ax.plot(x.index, x, label=k, lw=1.6)
    for i, k in enumerate(ext_df.columns):
        y = ext_df[k]
        ax.plot(y.index, y, color="#E45756", ls=("-", ":", "--")[i % 3], lw=1.5,
                label=f"11 月延长（{k}）")
    ax.axvline(pd.Timestamp(END), color="gray", ls="--", lw=1)
    ax.text(pd.Timestamp(END), ax.get_ylim()[0], " 10-30 数据边界", color="gray", fontsize=8, va="bottom")
    ax.set_title("近 3 个月放大：组合净值 + 11 月延长（其余腿未更新，按 0 计）")
    ax.set_ylabel("净值"); ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig4_近3月与延长.png", dpi=150); plt.close(fig)

    # ---- 摘要 ----
    L = []
    A = L.append
    A("# 多腿组合复验：趋势腿换成收盘价 + 相位集成\n")
    A("> 卖方/套利/选股仍停在 2026-10-30（qiquan/arb/cs 数据未更新），所以组合对比窗口为 2022-08-31 ~ 2026-10-30。\n")
    A("## 指标（四腿 45/31.5/13.5/10）\n")
    A("| 组合 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe |\n|---|---:|---:|---:|---:|---:|")
    for r in m[m["权重"].str.startswith("四腿")].itertuples():
        A(f"| {r.组合} | {r.annual}% | {r.vol}% | {r.mdd}% | {r.calmar} | {r.sharpe} |")
    A("\n## 趋势腿（单腿）\n")
    A("| 口径 | 年化 | 回撤 | Calmar |\n|---|---:|---:|---:|")
    for nm, ser in (("旧（qiquan 结算 phase0）", fut_old), ("新·收盘 phase0", fut_p0),
                    ("新·收盘 相位集成", fut_ens), ("对照·结算 phase0", fut_ps)):
        s = stat(ser)
        A(f"| {nm} | {s['annual']*100:.2f}% | {s['mdd']*100:.2f}% | {s['calmar']:.2f} |")
    A("\n## 关键发现\n")
    a = stat(fut_p0)["annual"] * 100; b = min(anns); c = max(anns); d = float(np.mean(anns))
    A(f"1. 趋势腿对**调仓相位**极敏感：21 个相位年化 {b:.1f}% ~ {c:.1f}%，均值 {d:.1f}%。"
      "已发布的 7.4%（qiquan 网格、phase0）落在偏好的相位上。")
    A("2. qiquan 因子表的交易日比 db 少 20+ 天（含 11 月新增），调仓相位因此不同；"
      "换到完整日历后，phase0 只有 "
      f"{a:.1f}%。")
    A("3. 相位集成（21 档等权）把年化降到 "
      f"{d:.1f}%、Calmar {stat(fut_ens)['calmar']:.2f}，是更诚实的趋势腿基准。")
    A("\n> 结论：多腿组合里趋势腿的贡献被高估；组合 Calmar 会从旧值明显下降。"
      "下一步应把趋势腿改成相位集成，并重新优化组合权重。\n")
    (REP / "组合复验.md").write_text("\n".join(L), encoding="utf-8")

    print(m.to_string(index=False))
    print("\n趋势腿：", {k: round(stat(v)["annual"] * 100, 2) for k, v in
                       (("old", fut_old), ("p0", fut_p0), ("ens", fut_ens), ("settle_p0", fut_ps))})
    print("phase ann min/mean/max", round(min(anns), 2), round(d, 2), round(max(anns), 2))
    print(f"-> {REP}")


if __name__ == "__main__":
    main()
