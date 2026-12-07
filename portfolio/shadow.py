"""影子组合（shadow book）：日度记账 + 归因 + 风险预算告警 + 与现行配置对账。

设计目标（对应 报告归档_20261120_改进落地 第 5 节）
    把"45/10/20/15/10"这套推荐配置做成一本可以每天跑的账：
    * 目标权重 vs 实际权重漂移（多久需要再平衡）
    * 每腿收益贡献 / 滚动 60 日风险贡献（任何一腿 > 40% 就报警）
    * 组合回撤 / 单腿连续亏损告警
    * 与现行 45/31.5/13.5/10 的净值差从哪来（逐腿拆开）

口径
    * 腿收益：portfolio/out/legs4.parquet(sv/arb/cs) + legs5.parquet(bond)
    * 趋势腿：portfolio/out/fut_close.parquet 的 ret（**收盘价口径**，先跑 python -m portfolio.fut_close）
    * 再平衡：每 N 个交易日把权重拉回目标（默认 63 天 ≈ 季度），不产生成本假设（腿收益已含成本）
    * 初始资金：1100 万

用法
    python -m portfolio.shadow                 :: 跑到最新可用日期
    python -m portfolio.shadow --asof 2026-06-30
    python -m portfolio.shadow --capital 5000000 --config portfolio/shadow.json
输出
    portfolio/out/shadow/daily.csv     逐日：各腿损益/权重/贡献/风险贡献/回撤
    portfolio/out/shadow/summary.json  指标 + 告警
    portfolio/out/shadow/report.md     人看的报告
    portfolio/out/shadow/fig_shadow.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "portfolio" / "out"
SH = OUT / "shadow"
SH.mkdir(parents=True, exist_ok=True)

DEFAULT_CFG = {
    "name": "P1 落地版 45/10/20/15/10",
    "capital": 11_000_000,
    "weights": {"sv": 0.45, "fut": 0.10, "arb": 0.20, "cs": 0.15, "bond": 0.10},
    "labels": {"sv": "卖方期权", "fut": "期货趋势(收盘价)", "arb": "严格套利",
               "cs": "中证1000选股+IM", "bond": "国债期货"},
    "rebalance_days": 63,
    "bands": {"weight_pp": 5.0, "risk_share": 0.40, "dd_pct": 2.0, "loss_streak_days": 10},
    "official": {"sv": 0.45, "fut_pub": 0.315, "arb": 0.135, "cs": 0.10},
}




# ----------------------------------------------------------------- 刹车（2026-12-01 §11.186）
def apply_brake(r: pd.Series, kind: str = "dd", thr: float = -0.08, scale: float = 0.5,
                hold: int = 21, win: int = 252) -> tuple[pd.Series, pd.Series]:
    """给单条腿装「回撤刹车」。只用 t-1 及以前的信息，返回 (调整后收益, 仓位系数)。"""
    r = r.astype(float)
    if kind in (None, "none"):
        return r, pd.Series(1.0, index=r.index)
    eq = (1 + r).cumprod()
    if kind == "dd":
        trig = ((eq / eq.rolling(win, min_periods=120).max() - 1) < thr)
    elif kind == "vol":
        v = r.rolling(63, min_periods=40).std() * np.sqrt(252)
        trig = v > thr
    else:
        raise KeyError(f"未知刹车类型 {kind}")
    g = pd.Series(1.0, index=r.index)
    left = 0
    for i, t in enumerate(trig.fillna(False).shift(1, fill_value=False).to_numpy()):
        if t:
            left = int(hold)
        if left > 0:
            g.iloc[i] = float(scale)
            left -= 1
    return r * g, g


def apply_cfg(L: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """按配置给腿加刹车、再按 leverage 放大。返回 (调整后的腿表, 刹车触发统计)。"""
    L = L.copy()
    info = {}
    for leg, p_ in (cfg.get("brakes") or {}).items():
        if leg not in L.columns:
            raise KeyError(f"刹车配置里的腿 {leg} 不在腿表里")
        L[leg], g = apply_brake(L[leg], kind=p_.get("kind", "dd"),
                                thr=float(p_.get("thr", -0.08)),
                                scale=float(p_.get("scale", 0.5)),
                                hold=int(p_.get("hold_days", 21)),
                                win=int(p_.get("win", 252)))
        info[leg] = {"triggered_days": int((g < 1).sum()),
                     "triggered_pct": round(float((g < 1).mean()) * 100, 1),
                     "avg_scale": round(float(g.mean()), 3)}
    lev = float(cfg.get("leverage", 1.0))
    if lev != 1.0:
        L = L * lev
        info["leverage"] = lev
    return L, info


# ----------------------------------------------------------------- 数据
def load_legs(cfg: dict) -> pd.DataFrame:
    """统一走 portfolio.leg_returns（强制对齐到 legs4 的交易日，禁止填 0）。
    若 cfg 里给了 legs_file，就直接用那张表（例如含新趋势腿的 legs_trend.parquet）。"""
    if cfg.get("legs_file"):
        L = pd.read_parquet(cfg["legs_file"])
        L.index = pd.to_datetime(L.index)
        for k in cfg["weights"]:
            if k not in L.columns:
                raise KeyError(f"{cfg['legs_file']} 里没有腿 {k}")
        return L
    sys.path.insert(0, str(Path(r"D:	f3")))
    from portfolio.leg_returns import load  # noqa: PLC0415
    L, _ = load(verbose=False, extra=list(cfg.get("extra_legs") or []))
    for k in cfg["weights"]:
        if k not in L.columns:
            raise KeyError(f"缺少腿 {k}；先跑 python -m portfolio.fut_close")
    return L


# ----------------------------------------------------------------- 记账
def _invvol_cap(Rm: np.ndarray, cap: float = 0.30, i_fut: int = 1) -> np.ndarray:
    s = Rm.std(axis=0, ddof=1)
    w = (1 / s) / (1 / s).sum()
    if w[i_fut] > cap:
        extra = w[i_fut] - cap; w[i_fut] = cap
        rest = np.delete(np.arange(len(w)), i_fut)
        w[rest] += extra * w[rest] / w[rest].sum()
    return w


def simulate(L: pd.DataFrame, cfg: dict, asof: str | None = None) -> pd.DataFrame:
    w_t = pd.Series(cfg["weights"]).astype(float)
    w_t = w_t / w_t.sum()
    legs = list(w_t.index)
    R = L[legs].loc[:asof] if asof else L[legs]
    if len(R) < 30:
        raise ValueError("可用数据太少")
    n = len(R)
    rebal = int(cfg.get("rebalance_days", 63))

    cap = float(cfg["capital"])
    val = w_t.to_numpy() * cap                 # 各腿市值
    method = cfg.get("method", "fixed")        # fixed | invvol_cap
    warmup = int(cfg.get("warmup_days", 120))
    lookback = int(cfg.get("lookback_days", 252))
    rows = []
    prev_val = val.copy()
    peak = cap
    for i, (dt, r) in enumerate(R.iterrows()):
        rv = r.to_numpy()
        pnl = val * rv
        val = val + pnl
        total = val.sum()
        w_act = val / total
        peak = max(peak, total)
        rows.append(dict(date=dt, total=total, pnl=pnl.sum(),
                         dd=(total / peak - 1) * 100,
                         **{f"pnl_{k}": pnl[j] for j, k in enumerate(legs)},
                         **{f"w_{k}": w_act[j] for j, k in enumerate(legs)}))
        if (i + 1) % rebal == 0:               # 季度再平衡
            if method == "invvol_cap" and i >= warmup:
                seg = R.iloc[max(0, i - lookback):i + 1].to_numpy()
                w_new = pd.Series(_invvol_cap(seg, cap=float(cfg.get("fut_cap", 0.30)),
                                              i_fut=legs.index("fut")), index=legs)
            else:
                w_new = w_t
            val = w_new.to_numpy() * total
            rows[-1]["rebalanced"] = 1
    D = pd.DataFrame(rows).set_index("date")

    # 滚动 60 日风险贡献（Euler）
    rc = {}
    for i in range(59, n):
        seg = D[[f"pnl_{k}" for k in legs]].iloc[i - 59:i + 1]
        p = seg.sum(axis=1)
        if p.var() <= 0:
            continue
        rc[D.index[i]] = {(k): seg[f"pnl_{k}"].cov(p) / p.var() for k in legs}
    if rc:
        RC = pd.DataFrame(rc).T
        for k in legs:
            D[f"rc_{k}"] = RC[k]
    return D


def metrics(D: pd.DataFrame, legs: list, cfg: dict) -> dict:
    pnl = D["pnl"]
    cap = cfg["capital"]
    r = pnl / cap
    eq = D["total"] / cap
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    mdd = (eq / eq.cummax() - 1).min()
    m = {"days": len(r), "start": str(D.index[0].date()), "end": str(D.index[-1].date()),
         "total_return_pct": round(float(eq.iloc[-1] - 1) * 100, 2),
         "cagr_pct": round(float(cagr) * 100, 2), "vol_pct": round(float(vol) * 100, 2),
         "sharpe": round(float(cagr / vol), 2) if vol > 0 else None,
         "mdd_pct": round(float(mdd) * 100, 2),
         "calmar": round(float(cagr / abs(mdd)), 2) if mdd < 0 else None,
         "worst_day_pct": round(float(r.min()) * 100, 2),
         "win_rate_pct": round(float((r > 0).mean()) * 100, 1),
         "end_value": round(float(D["total"].iloc[-1]), 0)}
    m["pnl_contrib"] = {k: round(float(D[f"pnl_{k}"].sum()), 0) for k in legs}
    m["pnl_contrib_pct"] = {k: round(float(D[f"pnl_{k}"].sum() / D["pnl"].sum()) * 100, 1) for k in legs}
    m["weight_now"] = {k: round(float(D[f"w_{k}"].iloc[-1]) * 100, 2) for k in legs}
    if f"rc_{legs[0]}" in D.columns:
        m["risk_share_now"] = {k: round(float(D[f"rc_{k}"].iloc[-1]) * 100, 1) for k in legs}
        m["risk_share_avg"] = {k: round(float(D[f"rc_{k}"].mean()) * 100, 1) for k in legs}
        m["risk_share_max"] = {k: round(float(D[f"rc_{k}"].max()) * 100, 1) for k in legs}
    m["alerts"] = alerts(D, legs, cfg)
    m["brake_leverage"] = cfg.get("_binfo", {})
    return m


def alerts(D: pd.DataFrame, legs: list, cfg: dict) -> list:
    b = cfg["bands"]
    out = []
    if f"rc_{legs[0]}" in D.columns:
        last = D[[f"rc_{k}" for k in legs]].iloc[-1]
        for k in legs:
            if last[f"rc_{k}"] > b["risk_share"]:
                out.append(f"⚠ 风险集中：{cfg['labels'][k]} 当前风险贡献 {last[f'rc_{k}']*100:.0f}% > {b['risk_share']*100:.0f}%")
    w_t = pd.Series(cfg["weights"]).astype(float); w_t /= w_t.sum()
    for k in legs:
        drift = (D[f"w_{k}"].iloc[-1] - w_t[k]) * 100
        if abs(drift) > b["weight_pp"]:
            out.append(f"↔ 权重漂移：{cfg['labels'][k]} 实际 {D[f'w_{k}'].iloc[-1]*100:.1f}% vs 目标 {w_t[k]*100:.1f}%（{drift:+.1f}pp）→ 建议再平衡")
    if D["dd"].iloc[-1] < -b["dd_pct"]:
        out.append(f"⚠ 当前回撤 {D['dd'].iloc[-1]:.2f}% 超过告警线 {b['dd_pct']:.1f}%")
    for k in legs:
        s = D[f"pnl_{k}"]
        streak = 0
        for v in s.iloc[::-1]:
            if v < 0: streak += 1
            else: break
        if streak >= b["loss_streak_days"]:
            out.append(f"⚠ {cfg['labels'][k]} 已连续 {streak} 个交易日亏损 → 检查信号/执行")
    if not out:
        out.append("✅ 无告警：各腿风险贡献、权重漂移、回撤均在阈值内")
    return out


# ----------------------------------------------------------------- 对账
def reconcile(D: pd.DataFrame, L: pd.DataFrame, cfg: dict) -> dict:
    off = cfg["official"]
    idx = D.index
    R = L.loc[idx]
    p_off = sum(R[k] * w for k, w in off.items())
    p_new = D["pnl"] / cfg["capital"]
    eq_new = (1 + p_new).cumprod(); eq_off = (1 + p_off).cumprod()
    def mm(r):
        eq = (1 + r).cumprod(); yrs = len(r) / 252
        cagr = eq.iloc[-1] ** (1 / yrs) - 1; vol = r.std() * np.sqrt(252)
        dd = (eq / eq.cummax() - 1).min()
        return {"cagr": round(float(cagr) * 100, 2), "vol": round(float(vol) * 100, 2),
                "mdd": round(float(dd) * 100, 2), "calmar": round(float(cagr / abs(dd)), 2)}
    # 差异拆解：把两边的权重差 × 各腿收益
    w_new = pd.Series(cfg["weights"]).astype(float); w_new /= w_new.sum()
    w_off = pd.Series(off)
    map_ = {"fut": "fut_pub"}         # 旧配置用的结算价趋势腿
    diff = {}
    for k in set(list(w_new.index) + list(w_off.index)):
        wn = w_new.get(k, 0.0); wo = w_off.get(k, 0.0)
        col = k if k in R.columns else map_.get(k, k)
        if col in R.columns:
            diff[cfg["labels"].get(k, k)] = round(float((wn - wo) * R[col].sum()) * 100, 2)
    return {"new": mm(p_new), "official": mm(p_off),
            "gap_source_pct_of_capital": diff,
            "note": "gap_source = (新权重-旧权重)×该腿区间累计收益，单位=占本金%，各腿之和≈总收益差"}


# ----------------------------------------------------------------- 报告
def write_report(D: pd.DataFrame, m: dict, rec: dict, cfg: dict, path: Path) -> None:
    L = cfg["labels"]
    lines = [f"# 影子组合日报 —— {cfg['name']}", "",
             f"- 区间：**{m['start']} → {m['end']}**（{m['days']} 个交易日）",
             f"- 本金：{cfg['capital']/1e4:.0f} 万 → 期末 **{m['end_value']/1e4:.1f} 万**"
             f"（累计 {m['total_return_pct']:+.2f}%）", ""]
    lines += ["## 1. 组合指标", "",
              "| 年化 | 波动 | Sharpe | 最大回撤 | Calmar | 单日最差 | 日胜率 |",
              "|---|---|---|---|---|---|---|",
              f"| {m['cagr_pct']}% | {m['vol_pct']}% | {m['sharpe']} | {m['mdd_pct']}% | "
              f"{m['calmar']} | {m['worst_day_pct']}% | {m['win_rate_pct']}% |", ""]
    lines += ["## 2. 逐腿贡献", "",
              "| 腿 | 目标权重 | 当前权重 | 累计损益(元) | 收益贡献 | 风险贡献(均值/最高) |",
              "|---|---|---|---|---|---|"]
    for k in cfg["weights"]:
        lines.append(f"| {L[k]} | {cfg['weights'][k]*100:.0f}% | {m['weight_now'][k]:.1f}% | "
                     f"{m['pnl_contrib'][k]:+,.0f} | {m['pnl_contrib_pct'][k]:+.1f}% | "
                     f"{m.get('risk_share_avg', {}).get(k, float('nan')):.1f}% / "
                     f"{m.get('risk_share_max', {}).get(k, float('nan')):.1f}% |")
    lines += ["", "## 3. 与现行配置对账", "",
              "| | 年化 | 波动 | 最大回撤 | Calmar |", "|---|---|---|---|---|",
              f"| 影子（{cfg['name']}） | {rec['new']['cagr']}% | {rec['new']['vol']}% | {rec['new']['mdd']}% | {rec['new']['calmar']} |",
              f"| 现行 45/31.5/13.5/10 | {rec['official']['cagr']}% | {rec['official']['vol']}% | {rec['official']['mdd']}% | {rec['official']['calmar']} |",
              "", "差异来源（占本金 %，正值=影子赚得多的部分）：", "",
              "| 腿 | 权重差贡献 |", "|---|---|"]
    for k, v in rec["gap_source_pct_of_capital"].items():
        lines.append(f"| {k} | {v:+.2f}% |")
    lines += ["", f"> {rec['note']}", "", "## 4. 告警", ""]
    lines += [f"- {a}" for a in m["alerts"]]
    lines += ["", "---",
              "口径：腿收益为 tf3 现有回测产物；趋势腿用**收盘价口径**（`portfolio/out/fut_close.parquet`）；",
              "每 63 个交易日再平衡回目标权重；风险贡献为 60 日滚动 Euler 分解。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def chart(D: pd.DataFrame, rec: dict, cfg: dict, L: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    legs = list(cfg["weights"])
    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(2, 2, hspace=.34, wspace=.22)
    a = fig.add_subplot(gs[0, :])
    eq = D["total"] / cfg["capital"]
    off = sum(L.loc[D.index, k] * w for k, w in cfg["official"].items())
    a.plot(eq, label=f"影子 {cfg['name']}  (Calmar {rec['new']['calmar']})", lw=2, color="#d62728")
    a.plot((1 + off).cumprod(), label=f"现行 45/31.5/13.5/10  (Calmar {rec['official']['calmar']})",
           lw=1.5, color="#8c8c8c")
    a.set_title("影子组合 vs 现行配置（净值）"); a.legend(); a.grid(alpha=.3)

    a2 = fig.add_subplot(gs[1, 0])
    a2.fill_between(D.index, D["dd"], 0, color="#2ecc9a", alpha=.5)
    a2.set_title(f"影子组合回撤（当前 {D['dd'].iloc[-1]:.2f}%）"); a2.grid(alpha=.3)

    a3 = fig.add_subplot(gs[1, 1])
    rck = [f"rc_{k}" for k in legs if f"rc_{k}" in D.columns]
    if rck:
        a3.stackplot(D.index, [D[c] * 100 for c in rck], labels=[cfg["labels"][k] for k in legs],
                     alpha=.85)
        a3.axhline(cfg["bands"]["risk_share"] * 100, color="k", ls="--", lw=1)
        a3.set_title("滚动 60 日风险贡献（%）虚线=40% 告警线")
        a3.set_ylim(0, 100); a3.legend(fontsize=7, ncol=3, loc="lower left")
    plt.savefig(path, dpi=130, bbox_inches="tight"); plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="影子组合日度记账")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "portfolio" / "shadow.json"))
    ap.add_argument("--asof", default=None)
    ap.add_argument("--capital", type=float, default=None)
    ap.add_argument("--out", default=str(SH))
    ap.add_argument("--legs", default=None,
                    help="直接用一份腿收益表（parquet/csv，index=date），跳过 leg_returns")
    a = ap.parse_args()

    cfg_path = Path(a.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else DEFAULT_CFG
    if a.capital:
        cfg["capital"] = a.capital
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps(DEFAULT_CFG, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[init] 已生成默认配置 {cfg_path}")

    if a.legs:
        f = Path(a.legs)
        L = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f, index_col=0, parse_dates=True)
        L.index = pd.to_datetime(L.index)
        missing = [k for k in cfg["weights"] if k not in L.columns]
        if missing:
            raise KeyError(f"--legs 缺腿 {missing}")
    else:
        L = load_legs(cfg)
    L, binfo = apply_cfg(L, cfg)
    cfg["_binfo"] = binfo
    print(f"[刹车/杠杆] {binfo}")
    D = simulate(L, cfg, a.asof)
    legs = list(cfg["weights"])
    m = metrics(D, legs, cfg)
    rec = reconcile(D, L, cfg)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "daily.csv", encoding="utf-8-sig", float_format="%.6g")
    (out / "summary.json").write_text(json.dumps({"metrics": m, "reconcile": rec, "config": cfg},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(D, m, rec, cfg, out / "report.md")
    try:
        chart(D, rec, cfg, L, out / "fig_shadow.png")
    except Exception as e:                      # 没装中文字体也不影响主流程
        print(f"[warn] 画图失败：{e}")

    print(f"\n=== 影子组合 {cfg['name']} ===")
    print(f"区间 {m['start']} → {m['end']}（{m['days']} 天）  期末 {m['end_value']/1e4:.1f} 万"
          f"（{m['total_return_pct']:+.2f}%）")
    print(f"年化 {m['cagr_pct']}%  波动 {m['vol_pct']}%  Sharpe {m['sharpe']}  "
          f"回撤 {m['mdd_pct']}%  Calmar {m['calmar']}")
    print("收益贡献:", {cfg['labels'][k]: f"{v:+.1f}%" for k, v in m["pnl_contrib_pct"].items()})
    if "risk_share_avg" in m:
        print("风险贡献(均值):", {cfg['labels'][k]: f"{v:.1f}%" for k, v in m["risk_share_avg"].items()})
    print("\n对账：影子 Calmar", rec["new"]["calmar"], "vs 现行", rec["official"]["calmar"])
    print("告警：")
    for x in m["alerts"]:
        print("  ", x)
    print(f"\n-> {out/'report.md'}  {out/'daily.csv'}  {out/'fig_shadow.png'}")


if __name__ == "__main__":
    main()
