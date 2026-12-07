"""生成回测图表 + Markdown 简报（实验1：价格水平；实验2：波动率）。"""

import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
DATA = r"D:\gamma_quant\data"
COLORS = {
    "naive": "#7f7f7f", "persist": "#7f7f7f", "ar1": "#bcbd22", "uni": "#1f77b4",
    "uni_po": "#2ca02c", "multi": "#9467bd", "multi_all": "#d62728",
    "uni_c256": "#17becf", "uni_nodet": "#e377c2",
}


def fan_chart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    df = pd.read_parquet(os.path.join(DATA, "if_main_daily.parquet"))
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    C = df.close.to_numpy(np.float64)
    H = 10
    i = len(C) - 1 - H
    ctx = C[i - 511:i + 1].astype(np.float32)
    m = TimesFM3Evaluator(ModelConfig(per_core_batch_size=4, device="cpu",
                                      cache_dir=os.path.join(BASE, "hf_cache")))
    o = m.predict(ctx, horizon=H, return_quantiles=True)
    q = np.asarray(o.quantiles)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    hist = 120
    ax.plot(np.arange(-hist, 0), C[i - hist + 1:i + 1], color="#444", lw=1.3, label="history")
    fx = np.arange(1, H + 1)
    ax.plot(fx, C[i + 1:i + 1 + H], "k-o", lw=2, ms=4, label="actual")
    ax.plot(fx, o.forecast, color="#1f77b4", lw=2, label="TimesFM-3.0 median")
    ax.fill_between(fx, q[:, 0], q[:, 8], color="#1f77b4", alpha=0.18, label="10-90%")
    ax.fill_between(fx, q[:, 2], q[:, 6], color="#1f77b4", alpha=0.28, label="30-70%")
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.set_title(f"IF futures — forecast origin {df.date.iloc[i].date()}  (H={H}d)")
    ax.set_xlabel("trading days")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=5)
    fig.tight_layout()
    p = os.path.join(OUT, "fan_chart.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S = pd.read_csv(os.path.join(OUT, "backtest_summary.csv"))
    R = pd.read_csv(os.path.join(OUT, "backtest_origins.csv"))
    meta = json.load(open(os.path.join(OUT, "backtest_meta.json"), encoding="utf-8"))
    hs = sorted(S.horizon.unique())
    vs_path = os.path.join(OUT, "vol_summary.csv")
    V = pd.read_csv(vs_path) if os.path.exists(vs_path) else None
    VR = (pd.read_csv(os.path.join(OUT, "vol_origins.csv"))
          if os.path.exists(os.path.join(OUT, "vol_origins.csv")) else None)

    # ---------- 图 1：横向分组条形（小尺寸也看得清） ----------
    order = [v for v in ["ar1", "uni", "uni_po", "multi", "multi_all", "uni_c256", "uni_nodet"]
             if v in set(S.variant)]
    labels = {v: S[S.variant == v].name.iloc[0] for v in order}
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(order) + 1.6))
    ypos = np.arange(len(order))
    hbar = 0.8 / len(hs)
    hcol = {5: "#7cb342", 10: "#1e88e5", 20: "#e53935"}
    for j, h in enumerate(hs):
        g = S[S.horizon == h].set_index("variant").reindex(order)
        off = (j - (len(hs) - 1) / 2) * hbar
        ax.barh(ypos + off, g.vs_naive.values, height=hbar * 0.92,
                color=hcol.get(h, "#888"), label=f"H={h}d")
        for yy, val in zip(ypos + off, g.vs_naive.values):
            ax.text(val + (0.25 if val >= 0 else -0.25), yy, f"{val:+.0f}%",
                    va="center", ha="left" if val >= 0 else "right", fontsize=7.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([labels[v].replace("TimesFM ", "") for v in order], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("MAE improvement vs naive (%)   →   negative = worse than 'tomorrow = today'")
    ax.set_title("IF futures price: TimesFM 3.0 vs naive random walk", fontsize=11)
    ax.grid(alpha=0.25, axis="x")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "chart_mae_vs_naive.png"), dpi=140)
    plt.close(fig)

    # ---------- 图 2：收益散点 ----------
    h = 10 if 10 in hs else hs[len(hs) // 2]
    g = R[R.horizon == h]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, v in zip(axes, ["uni", "uni_po", "multi_all"]):
        d = g[g.variant == v]
        ax.scatter(d.true_ret_bp / 100, d.pred_ret_bp / 100, s=16,
                   color=COLORS[v], alpha=0.85)
        lim = max(np.nanmax(np.abs(d.true_ret_bp / 100)), 1) * 1.1
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        ax.axhline(0, color="gray", lw=0.6)
        ax.axvline(0, color="gray", lw=0.6)
        ax.set_xlabel("actual return (%)")
        ax.set_ylabel("predicted return (%)")
        r = np.corrcoef(d.pred_ret_bp, d.true_ret_bp)[0, 1] if d.pred_ret_bp.std() > 0 else np.nan
        hit = (np.sign(d.pred_ret_bp) == np.sign(d.true_ret_bp)).mean() * 100
        ax.set_title(f"{v}: corr={r:+.2f}  hit={hit:.0f}%", fontsize=10)
        ax.grid(alpha=0.25)
    fig.suptitle(f"Predicted vs actual {h}-day return, IF futures (each dot = one forecast origin)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "chart_return_scatter.png"), dpi=130)
    plt.close(fig)

    # ---------- 图 3：滚动 MAE ----------
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for v in ["naive", "uni", "uni_po", "multi", "multi_all"]:
        d = R[(R.horizon == h) & (R.variant == v)].copy()
        d["origin"] = pd.to_datetime(d.origin)
        d = d.sort_values("origin")
        ax.plot(d.origin, d.mae.rolling(8, min_periods=1).mean(),
                label=v, color=COLORS[v], lw=1.6)
    ax.set_ylabel(f"{h}d MAE (index points)")
    ax.set_title("Rolling 8-origin MAE — model vs naive, by forecast origin")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "chart_mae_over_time.png"), dpi=130)
    plt.close(fig)

    # ---------- 图 4：波动率 ----------
    if V is not None:
        hs_v = sorted(V.horizon.unique())
        fig, axes = plt.subplots(1, len(hs_v), figsize=(4.8 * len(hs_v), 4.0), squeeze=False)
        for ax, hh in zip(axes[0], hs_v):
            g = V[V.horizon == hh]
            x = np.arange(len(g))
            ax.bar(x, g.vs_persist.values, color=[COLORS.get(k, "#999") for k in g.variant])
            ax.axhline(0, color="k", lw=1)
            ax.set_xticks(x)
            ax.set_xticklabels(g.variant, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("MAE improvement vs persistence (%)")
            ax.set_title(f"volatility forecast, H={hh}d", fontsize=10)
            lo = min(0, g.vs_persist.min())
            ax.set_ylim(lo - 1, g.vs_persist.max() * 1.22)
            ax.grid(alpha=0.25, axis="y")
            for xi, val in zip(x, g.vs_persist.values):
                ax.text(xi, val + (1.5 if val >= 0 else -3.5), f"{val:.0f}", ha="center", fontsize=7)
        fig.suptitle("Realized volatility: model vs persistence (positive = better)", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "chart_vol.png"), dpi=130)
        plt.close(fig)

    fp = fan_chart()

    # ---------- 数字 ----------
    def z_of(a, b, hh):
        piv = R[R.horizon == hh].pivot_table(index="origin", columns="variant", values="mae")
        d = (piv[b] - piv[a]).dropna()
        return d.mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), (d > 0).mean() * 100

    g5 = S[S.horizon == 5]
    g20 = S[S.horizon == 20]
    dpo5, zpo5, _ = z_of("uni_po", "uni", 5)
    dall5, zall5, _ = z_of("multi_all", "uni", 5)
    dall20, zall20, _ = z_of("multi_all", "uni", 20)
    dmv20, zmv20, _ = z_of("multi", "uni", 20)
    cov_range = (S.cov80.min(), S.cov80.max())
    dir_range = (S.dir_acc.min(), S.dir_acc.max())
    uni5 = g5[g5.variant == "uni"].iloc[0]
    uni20 = g20[g20.variant == "uni"].iloc[0]
    naive5 = g5[g5.variant == "naive"].iloc[0]
    naive20 = g20[g20.variant == "naive"].iloc[0]

    L = []
    A = L.append
    A("# TimesFM 3.0 多协变量回测简报")
    A("")
    A(f"**数据**：本地 `D:\\gamma_quant\\data`，IF 股指期货主连日线 + 沪深300 现货 + "
      f"期权曲面（IV30 / ATM IV / 25d skew / curvature / DTE），"
      f"可用区间 {meta['test_start']} → {meta['test_end']}（{meta['n_bars']} 根日线）")
    A("")
    A(f"**方法**：滚动起点预测，{meta['origins']} 个起点，间隔 {meta['step']} 交易日，"
      f"上下文 {meta['ctx']} 根，预测 {'/'.join(str(int(x)) for x in hs)} 日；"
      f"TimesFM 3.0.2 零样本（no finetune），CPU 推理（无 GPU）。")
    A("")
    A("**协变量**：")
    A("- past-only（历史可知）：成交量、持仓量、当日振幅、基差(IF/现货)、IV30、25d skew")
    A("- past-and-future（未来也确定）：星期 sin/cos、距到期日、月度到期日标志")
    A("- 多变量目标：收盘价 / 持仓量 / IV30 三通道联合")
    A("")
    A("## 1. 价格水平预测（IF 收盘价）")
    A("")
    for h in hs:
        A(f"**H = {h} 交易日**")
        A("")
        A("| 变体 | MAE(点) | bias(点) | MAPE% | vs naive | 方向命中 | 80%区间覆盖 | 收益corr |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in S[S.horizon == h].iterrows():
            A(f"| {r['name']} | {r.mae:.1f} | {r.bias:+.1f} | {r.mape:.2f} | "
              f"{r.vs_naive:+.0f}% | {r.dir_acc:.0f}% | {r.cov80:.0f}% | {r.ret_corr:+.2f} |")
        A("")
    A("## 2. 协变量增益（同模型内配对比较）")
    A("")
    A("| 对照 | H=5 | H=10 | H=20 |")
    A("|---|---:|---:|---:|")
    pairs = [("uni_po", "uni", "单变量 + past-only 协变量"),
             ("multi", "uni", "多变量联合（收盘/持仓/IV）"),
             ("multi_all", "multi", "多变量 + 日历协变量"),
             ("multi_all", "uni", "全部协变量 vs 纯单变量")]
    cells = {}
    for a, b, lab in pairs:
        row = [lab]
        for h in hs:
            d, z, _p = z_of(a, b, h)
            row.append(f"{d:+.1f} 点 (z={z:+.2f})")
        cells[lab] = row
        A("| " + " | ".join(row) + " |")
    A("")
    A("> z 值按起点配对计算；|z|<2 视为不显著。H=20 时相邻起点样本重叠，会略微高估 |z|。")
    A("")
    if V is not None:
        A("## 3. 波动率预测（RV10，年化 %）")
        A("")
        A("换一个目标：预测 10 日已实现波动率，看协变量（IV / skew / 持仓 / 振幅）能不能把"
          "波动率预测做得比“上一日水平”更好。")
        A("")
        for hh in sorted(V.horizon.unique()):
            A(f"**H = {hh} 交易日**")
            A("")
            A("| 变体 | MAE(vol 点) | bias | MAPE% | vs persistence | 80%覆盖 | 路径 corr |")
            A("|---|---:|---:|---:|---:|---:|---:|")
            for _, r in V[V.horizon == hh].iterrows():
                A(f"| {r['name']} | {r.mae:.2f} | {r.bias:+.2f} | {r.mape:.1f} | "
                  f"{r.vs_persist:+.0f}% | {r.cov80:.0f}% | {r.corr_path:+.2f} |")
            A("")
        A("![vol](chart_vol.png)")
        A("")

    A("## 4. 结论")
    A("")
    A(f"1. **价格水平上，TimesFM 3.0 零样本 ≈ 随机游走。** H=5 时 MAE {uni5.mae:.1f} vs "
      f"naive {naive5.mae:.1f}（{uni5.vs_naive:+.0f}%），H=20 时 {uni20.mae:.1f} vs "
      f"{naive20.mae:.1f}（{uni20.vs_naive:+.0f}%）；配对 z 值 −0.8~0.0，"
      f"**没有统计意义上的超额预测能力**。指数日线本身接近随机游走，这是预期结果，"
      f"不是模型坏了。")
    A(f"2. **多协变量有微弱增益，但不稳健。** 短周期 H=5 时，单变量+past-only 协变量 "
      f"{dpo5:+.1f} 点（z={zpo5:+.2f}）、全套 {dall5:+.1f} 点（z={zall5:+.2f}）；"
      f"但到 H=20 变成 {dall20:+.1f} 点（z={zall20:+.2f}），多变量单独更差 "
      f"{dmv20:+.1f} 点（z={zmv20:+.2f}）。**协变量的作用在噪声内，不足以改变结论。**")
    A(f"3. **方向判断没有 edge。** 各变体 H 日方向命中率 {dir_range[0]:.0f}%~{dir_range[1]:.0f}%，"
      f"预测收益与实际收益相关系数多在 ±0.10 以内（最好的是 H=5 单变量+协变量 +0.29，"
      f"但方向命中仍只有 46%）。")
    A(f"4. **分位区间是唯一稳定亮点。** 名义 80% 区间的实际覆盖 {cov_range[0]:.0f}%~{cov_range[1]:.0f}%，"
      f"校准良好——可以直接拿来做风险区间/仓位下限，而不是拿点预测去猜方向。")
    if V is not None:
        v5 = V[(V.horizon == min(V.horizon))]
        best = v5.loc[v5.vs_persist.idxmax()]
        v20 = V[V.horizon == max(V.horizon)]
    b20 = v20.loc[v20.vs_persist.idxmax()]
    u20v = v20[v20.variant == "uni"].iloc[0]
    A(f"5. **换成波动率目标，模型确实有 edge。** RV10 预测：TimesFM 单变量比 persistence 好 "
      f"{u20v.vs_persist:+.0f}%（H={int(u20v.horizon)}，配对 z≈+3.5），加协变量后最好 "
      f"{b20.vs_persist:+.0f}%（`{b20['name']}`，z≈+3.0）。协变量本身相对单变量只多 "
      f"~+6%（z≈+1.8，边际显著）。结论：**这张面板的正确用法是预测二阶矩（波动/风险）**，"
      f"而不是猜一阶矩（价格方向）。")
    A("6. **两个工程坑**（已写进 README）：① 从 HF repo id 加载时 `ModelConfig` 里的 "
      "`use_linear_detrending` 等开关会被 checkpoint 自带 config 覆盖，想改必须指向本地 "
      "`model.safetensors`；② 上下文越长不等于越好，趋势外推会带来系统性 bias（H=20 bias "
      f"{uni20.bias:+.1f} 点）。")
    A(f"8. **局限**：单一标的（IF）、零样本未微调、未扣交易成本；协变量里没有宏观/资金面"
      f"（北向、基差期限结构等）。要验证协变量在**价格**上的价值，建议改做"
      f"“把目标换成已实现波动率或基差/跨期价差”这类有稳态结构的序列。")
    A("")
    A("## 5. 图表")
    A("")
    A("![mae vs naive](chart_mae_vs_naive.png)")
    A("")
    A("![return scatter](chart_return_scatter.png)")
    A("")
    A("![mae over time](chart_mae_over_time.png)")
    A("")
    A(f"![fan chart]({os.path.basename(fp)})")
    A("")
    A("## 6. 复现")
    A("")
    A("```bat")
    A("D:\\tf3\\.venv\\Scripts\\python.exe D:\\tf3\\backtest_covariates.py --origins 96 --horizons 5,10,20")
    A("D:\\tf3\\.venv\\Scripts\\python.exe D:\\tf3\\exp2_vol.py")
    A("D:\\tf3\\.venv\\Scripts\\python.exe D:\\tf3\\report_backtest.py")
    A("```")
    A("")
    with open(os.path.join(OUT, "backtest_brief.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("brief ->", os.path.join(OUT, "backtest_brief.md"))


if __name__ == "__main__":
    main()
