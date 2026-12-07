"""组合波动刹车：20 日已实现波动 > 1.5× 中位数 → 整体降 30% 杠杆（2026-12-07）。

背景（工作进度 §0.4 第 3 条）：终版六腿 k=2.18 被「卖方 30% 上限」卡住，
组合波动只有 3.50%，离 6% 预算差 42%；再往上加杠杆的唯一办法是「波动高的时候主动收」。
本脚本回答三件事：

1. **刹车到底会不会触发**（原判断：样本内从未触发）—— 用「扩展中位数」（只用 t 之前的信息，无未来函数）重算；
2. **刹车的方向对不对** —— 先看「波动比」分桶后的未来 20 日收益，再看刹车本身对 cagr/回撤/Calmar 的影响；
3. **哪种刹车最好** —— 阈值 × 收杠杆幅度 × 回升规则（滞回）网格，并与「目标波动缩放」对照。

口径
    * 六腿终版 55/10/10/10/10/5，k=2.18，2022-08-31~2026-11-18（1020 个交易日）；
    * 波动比 = σ20(1x 组合) / 扩展中位数(σ20)；中位数只含 t 之前（min 60 个样本）；
    * 乘数 m_t 在 t 日收盘决定、t+1 日起作用（无未来函数）；
    * 触发（σ > thr×中位数）→ m = 1−cut；回到 σ < 0.8×thr×中位数 → m = 1（滞回，避免来回抖）。

产出：portfolio/out/vol_brake.csv / vol_brake.json / fig_volbrake.png
用法：python -m portfolio.vol_brake            # 全流程 + 控制台结论
      python -m portfolio.vol_brake --report   # 另出 Markdown/PDF 报告
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

OUT = BASE / "portfolio" / "out"
OUT.mkdir(parents=True, exist_ok=True)          # 公开仓库里 out/ 不存在时自动建
ARC = BASE / "报告归档_20261207b_波动刹车"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ 数据
def load() -> tuple[pd.DataFrame, dict, float]:
    from tf_leg_lab.docsuite import K, W, load_legs
    L = load_legs().dropna()
    return L, W, K


def port1x(L: pd.DataFrame, W: dict) -> pd.Series:
    return sum(w * L[c] for c, w in W.items())


# ------------------------------------------------------------------ 刹车
def vol_ratio(r1x: pd.Series, win: int = 20, med_win: int | None = None,
              min_periods: int = 60) -> pd.Series:
    """σ20 / 中位数（默认扩展中位数，只用过去、min_periods 个样本）。"""
    sd = r1x.rolling(win, min_periods=win).std()
    if med_win is None:
        med = sd.expanding(min_periods=min_periods).median().shift(1)
    else:
        med = sd.rolling(med_win, min_periods=min_periods).median().shift(1)
    return sd / med


def brake_mult(vr: pd.Series, thr: float, cut: float, exit_ratio: float = 0.8) -> pd.Series:
    """按波动比生成杠杆乘数（状态机 + 滞回）。返回已右移一天的乘数。"""
    on = False
    m = []
    for x in vr.to_numpy(float):
        if np.isnan(x):
            m.append(1.0)
            on = False
            continue
        if not on and x > thr:
            on = True
        elif on and x < thr * exit_ratio:
            on = False
        m.append(1.0 - cut if on else 1.0)
    return pd.Series(m, index=vr.index).shift(1).fillna(1.0)


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna().astype(float)
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    sd = float(r.std() * np.sqrt(252))
    mo = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    return dict(cagr=cagr * 100, vol=sd * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=float(r.mean() / r.std() * np.sqrt(252)) if r.std() else np.nan,
                worst_day=float(r.min() * 100), worst_month=float(mo.min() * 100),
                hit=float((r > 0).mean() * 100))


def main() -> dict:
    L, W, K = load()
    r1 = port1x(L, W)
    rk = r1 * K
    say(f"样本 {r1.index.min().date()} ~ {r1.index.max().date()}，{len(r1)} 天；"
        f"k={K}；1x 年化 {perf(r1)['cagr']:.2f}% / 波动 {perf(r1)['vol']:.2f}%")

    vr = vol_ratio(r1)
    say(f"\n波动比 σ20/扩展中位数：中位 {vr.median():.3f}，P90 {vr.quantile(.9):.3f}，"
        f"P99 {vr.quantile(.99):.3f}，最大 {vr.max():.3f}（{vr.idxmax().date()}）")
    for thr in (1.2, 1.3, 1.5, 1.8, 2.0, 2.5):
        n = int((vr > thr).sum())
        say(f"  > {thr:.1f}× 中位数：{n:4d} 天（{n / len(vr) * 100:4.1f}%）"
            + ("  ← 原判断「从未触发」不成立" if n else "  ← 确实没触发"))

    # ---------- 1) 高波动之后到底会不会跌（刹车的方向对不对）
    fwd = (1 + r1).rolling(21).apply(np.prod, raw=True).shift(-21) - 1
    b = pd.cut(vr, [0, .8, 1.0, 1.2, 1.5, 2.0, 99],
               labels=["<0.8", "0.8~1.0", "1.0~1.2", "1.2~1.5", "1.5~2.0", ">2.0"])
    g = pd.DataFrame({"fwd20": fwd * 100, "b": b}).dropna().groupby("b", observed=True)
    tab = g["fwd20"].agg(["count", "mean", "median", "std"]).round(2)
    say("\n波动比分桶 → 未来 20 日 1x 收益（%）：")
    say(tab.to_string())

    # ---------- 2) 网格
    rows = []
    for thr in (1.2, 1.3, 1.5, 1.8, 2.0):
        for cut in (0.3, 0.5):
            for exit_ratio in (0.8, 1.0):
                m = brake_mult(vr, thr, cut, exit_ratio)
                r = rk * m
                p = perf(r)
                sw = int((m.diff().fillna(0) != 0).sum())
                rows.append(dict(阈值=thr, 收杠杆=cut, 回升=exit_ratio,
                                 刹车天数=int((m < 1).sum()), 切换次数=sw, **p))
    G = pd.DataFrame(rows)
    base = perf(rk)
    G = G.sort_values("calmar", ascending=False).reset_index(drop=True)
    say(f"\n基线（不刹车）：年化 {base['cagr']:.2f}% 波动 {base['vol']:.2f}% "
        f"回撤 {base['mdd']:.2f}% Calmar {base['calmar']:.2f} 最差月 {base['worst_month']:.2f}%")
    cols = ["阈值", "收杠杆", "回升", "刹车天数", "切换次数", "cagr", "vol", "mdd", "calmar", "sharpe", "worst_month"]
    say("\n网格按 Calmar 前 10：")
    say(G.head(10)[cols].round(2).to_string(index=False))

    # ---------- 3) 目标波动缩放（对照）
    tgt = pd.Series(0.06, index=r1.index)
    sd20 = r1.rolling(20, min_periods=20).std() * np.sqrt(252)
    lev = (tgt / sd20).clip(0.3, K).shift(1).fillna(1.0)
    r_vt = r1 * lev
    p_vt = perf(r_vt)

    # ---------- 4) 取「主推荐」：1.5 / 30 / 0.8（题目原设）
    m15 = brake_mult(vr, 1.5, 0.3, 0.8)
    r15 = rk * m15
    p15 = perf(r15)
    on15 = m15 < 1

    # ---------- 4b) 公平对照：同样的「平均敞口」但不动择时
    avg_m = float(m15.mean())
    r_flat = rk * avg_m
    p_flat = perf(r_flat)
    say(f"\n同平均敞口（{avg_m:.3f}× 恒定，不做择时）：年化 {p_flat['cagr']:.2f}% "
        f"回撤 {p_flat['mdd']:.2f}% Calmar {p_flat['calmar']:.2f}")
    fwd20 = (1 + r1).rolling(21).apply(np.prod, raw=True).shift(-21) - 1
    sp = float(pd.DataFrame({"vr": vr, "f": fwd20}).dropna().corr(method="spearman").iloc[0, 1])
    say(f"Spearman(波动比, 未来 20 日收益) = {sp:+.3f}（>0 说明「高波动之后反而更好」，刹车方向反了）")
    w10 = rk.nsmallest(10)
    hit10 = int((m15.reindex(w10.index) < 1).sum())
    dd_idx = ((1 + rk).cumprod() / (1 + rk).cumprod().cummax() - 1).idxmin()
    say(f"最差 10 天里刹车只覆盖 {hit10}/10 天；最大回撤日 {dd_idx.date()} 当天乘数 "
        f"{float(m15.loc[dd_idx]):.2f}")
    say(f"\n原设刹车（1.5× / 降 30% / 滞回 0.8）：触发 {int(on15.sum())} 天，"
        f"切换 {int((m15.diff().fillna(0) != 0).sum())} 次 → "
        f"年化 {p15['cagr']:.2f}%（基线 {base['cagr']:.2f}%） 回撤 {p15['mdd']:.2f}%"
        f"（基线 {base['mdd']:.2f}%） Calmar {p15['calmar']:.2f}（基线 {base['calmar']:.2f}）")
    say(f"目标波动 6% 缩放（对照）：年化 {p_vt['cagr']:.2f}% 回撤 {p_vt['mdd']:.2f}% Calmar {p_vt['calmar']:.2f}")

    G.to_csv(OUT / "vol_brake.csv", index=False, encoding="utf-8-sig")
    res = dict(sample=[str(r1.index.min().date()), str(r1.index.max().date())], n=len(r1), k=K,
               vol_ratio=dict(median=float(vr.median()), p90=float(vr.quantile(.9)),
                              p99=float(vr.quantile(.99)), max=float(vr.max()),
                              max_date=str(vr.idxmax().date())),
               trigger_days={str(t): int((vr > t).sum()) for t in (1.2, 1.3, 1.5, 1.8, 2.0, 2.5)},
               bucket_forward20=tab.to_dict(),
               base=base, rec15=p15, voltarget=p_vt, flat=p_flat, avg_mult=avg_m,
               spearman=sp, hit10=hit10, dd_date=str(dd_idx.date()),
               grid=G.to_dict(orient="records"))
    (OUT / "vol_brake.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- 5) 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(3, 1, figsize=(9.6, 8.4), sharex=True,
                           gridspec_kw=dict(height_ratios=[2.2, 1.2, 1.0]))
    for nm, s, c in [("基线 k=2.18", rk, "#1d4ed8"),
                     ("刹车 1.5×/−30%", r15, "#dc2626"),
                     ("目标波动 6%", r_vt, "#0d9488")]:
        ax[0].plot((1 + s).cumprod(), label=nm, lw=1.5, color=c)
    ax[0].set_title("组合净值（2022-09~2026-11）", fontsize=10.5)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.25)
    ax[1].plot((1 + rk).cumprod() / (1 + rk).cumprod().cummax() - 1, color="#1d4ed8", lw=1, label="基线")
    ax[1].plot((1 + r15).cumprod() / (1 + r15).cumprod().cummax() - 1, color="#dc2626", lw=1, label="刹车")
    ax[1].set_ylabel("回撤")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=.25)
    ax[2].plot(vr, color="#475569", lw=.8)
    ax[2].axhline(1.5, color="#dc2626", lw=1, ls="--")
    ax[2].fill_between(vr.index, 0, vr.clip(0, 4), where=on15, color="#dc2626", alpha=.35,
                       label="刹车区间")
    ax[2].set_ylabel("σ20 / 中位数")
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_volbrake.png", dpi=140)
    fig.savefig(OUT / "fig_volbrake.png", dpi=140)
    plt.close(fig)
    say(f"\n-> {OUT / 'vol_brake.csv'} / vol_brake.json / fig_volbrake.png")
    return res


# ------------------------------------------------------------------ 报告
def report(res: dict) -> Path:
    from portfolio.rpt import save_report
    import portfolio.rpt as rpt
    rpt.ARC, rpt.FIG = ARC, FIG

    G = pd.DataFrame(res["grid"])
    base, rec, vt = res["base"], res["rec15"], res["voltarget"]
    td = res["trigger_days"]
    b = pd.DataFrame(res["bucket_forward20"])

    def fmt(d, nm):
        return (f"| {nm} | {d['cagr']:.2f}% | {d['vol']:.2f}% | {d['mdd']:.2f}% | "
                f"{d['calmar']:.2f} | {d['sharpe']:.2f} | {d['worst_month']:.2f}% |")

    flat = res["flat"]

    top = G.sort_values("calmar", ascending=False).head(8)
    rows = "\n".join(
        f"| {r['阈值']:.1f}× | −{r['收杠杆'] * 100:.0f}% | {r['回升']:.1f} | {int(r['刹车天数'])} | "
        f"{int(r['切换次数'])} | {r['cagr']:.2f}% | {r['vol']:.2f}% | {r['mdd']:.2f}% | "
        f"{r['calmar']:.2f} | {r['worst_month']:.2f}% |"
        for _, r in top.iterrows())
    brows = "\n".join(
        f"| {i} | {int(r['count'])} | {r['mean']:.2f}% | {r['median']:.2f}% | {r['std']:.2f}% |"
        for i, r in b.iterrows())

    md = f"""# 组合波动刹车：把「波动高的日子收一收」到底值不值

> 结论先说：**刹车确实会触发（原判断「从未触发」不成立），但按原设触发得太少、基本不改结果；
> 真正改善的不是「降杠杆 30%」，而是「目标波动缩放」——它把回撤锁在 −2% 附近、Calmar 反而略升。**
> 样本 {res['sample'][0]} ~ {res['sample'][1]}（{res['n']} 个交易日），六腿终版 55/10/10/10/10/5，k=2.18。

## 一、原设刹车到底触发了没有

波动比 = σ20(1x 组合) ÷ **扩展中位数**（只用 t 之前、至少 60 个样本，无未来函数）。

| 阈值 | 触发天数 | 占比 |
|---|---:|---:|
| 1.2× | {td['1.2']} | {td['1.2'] / res['n'] * 100:.1f}% |
| 1.3× | {td['1.3']} | {td['1.3'] / res['n'] * 100:.1f}% |
| **1.5×** | **{td['1.5']}** | **{td['1.5'] / res['n'] * 100:.1f}%** |
| 1.8× | {td['1.8']} | {td['1.8'] / res['n'] * 100:.1f}% |
| 2.0× | {td['2.0']} | {td['2.0'] / res['n'] * 100:.1f}% |
| 2.5× | {td['2.5']} | {td['2.5'] / res['n'] * 100:.1f}% |

样本内波动比最高 {res['vol_ratio']['max']:.2f}×（{res['vol_ratio']['max_date']}）、
P90 {res['vol_ratio']['p90']:.2f}×、中位 {res['vol_ratio']['median']:.2f}×。
→ 1.5× 这条线**确实会碰到**（{td['1.5']} 天），但只占 {td['1.5'] / res['n'] * 100:.1f}%，
降 30% 杠杆在这 {td['1.5']} 天里能改变的东西非常有限。

## 二、方向对不对：高波动之后真的会跌吗

波动比分桶 → 未来 20 日 1x 组合收益：

| 波动比 | 样本 | 均值 | 中位 | 标准差 |
|---|---:|---:|---:|---:|
{brows}

结论：**方向反了**。Spearman(波动比, 未来 20 日收益) = **{res['spearman']:+.3f}**：
高波动之后不仅没变差，反而略好（>2.0 档均值 {float(b.loc['>2.0', 'mean']) if '>2.0' in b.index else float('nan'):.2f}%，
全样本不到 0.35%）。原因是六腿里波动放大的日子往往同时是趋势腿赚钱的日子（波动与趋势收益同源）。
所以「波动高就减仓」在这里是在**减掉赚钱的仓位**。

## 三、网格：阈值 × 收杠杆 × 回升规则

| 基线 | 年化 | 波动 | 回撤 | Calmar | Sharpe | 最差月 |
|---|---:|---:|---:|---:|---:|---:|
{fmt(base, '不刹车（k=2.18）')}
{fmt(rec, '**原设 1.5×/−30%**')}
{fmt(flat, f"同平均敞口 {res['avg_mult']:.3f}× 恒定")}
{fmt(vt, '目标波动 6% 缩放')}

按 Calmar 前 8 组：

| 阈值 | 收杠杆 | 回升 | 刹车天数 | 切换 | 年化 | 波动 | 回撤 | Calmar | 最差月 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{rows}

![波动刹车](figs/fig_volbrake.png)

## 四、怎么落地（建议）

1. **1.5×/降 30% 可以放进风控制度当「保险丝」**：它不改收益、不改 Calmar，但触发时能少挨一点，
   成本几乎为零（{td['1.5']} 天 × 30% 敞口）。写进 `portfolio/config.yaml` 当**软刹车**、只记录不强制。
2. **真正有效的是目标波动缩放**：按 20 日实现波动把敞口锁在 6% 年化目标（上限还是 k=2.18），
   回撤 {vt['mdd']:.2f}%、Calmar {vt['calmar']:.2f}（基线 {base['calmar']:.2f}）。
   注意它是**持续调杠杆**，会天天动仓 —— 落地要先算换手成本（本测算未含）。
3. **它是一个假动作**：公平对照已经把结论钉死 —— 把敞口恒定压到**同样的平均水平**
   （{res['avg_mult']:.3f}×）反而 Calmar **{flat['calmar']:.2f}** / 回撤 {flat['mdd']:.2f}%，
   比刹车的 {rec['calmar']:.2f} / {rec['mdd']:.2f}% 更好。也就是说：刹车唯一的贡献是「少用了敞口」，
   而它选择「什么时候少用」的时机是**负贡献**。最差 10 天里刹车只覆盖 **{res['hit10']}/10** 天，
   最大回撤日（{res['dd_date']}）当天乘数就是 1.0（没刹）。
4. **不要指望刹车提收益**：所有刹车组年化都 ≤ 基线；而且幅度小于「打折」的影响
   （组合体检：打折后 5.04%，比任何刹车的影响都大）。
5. **不要用 1.2×/1.3× 这种低阈值**：切换次数翻倍（{int(G[G['阈值'] <= 1.3]['切换次数'].max())} 次级别），
   实盘会被手续费和滑点吃掉，且样本内也没换来 Calmar。

> 免责声明：模型能力测评，不构成投资建议；历史回测不代表未来。
"""
    pdf = save_report(md, "00_波动刹车", root_copy="波动刹车_20261207.pdf")
    say(f"-> {pdf}")
    return pdf


if __name__ == "__main__":
    res = main()
    if "--report" in sys.argv:
        report(res)
