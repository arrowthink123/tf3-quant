"""期权卖方：大单边损失控制 —— 逐步减仓 vs 逐步移仓

口径
----
- 用 qiquan `multi18_results` 的 15,333 笔卖方交易（18 品种，9 个卖方 sleeve）。
- 每笔交易解析期权腿，按品种乘数算权利金 premium = Σ|qty|×mult×entry_px。
- 用品种 state 的日频 F（远期）路径，按 trade 的 fwd_entry 缩放；
  用 Black-76 + 入场 IV 估算持仓期内每日 MTM，得到最大不利偏移（MAE）。
- 规则在 MAE 触及阈值时执行：
    hard stop k×premium：亏损达到 -k×premium 即平仓（按阈值成交，无滑点）
    逐步减仓：-0.5× 平 1/3、-1.0× 平 1/3、-1.5× 平 1/3（2/3/4 步可调）
    逐步移仓：-1.0× 平旧仓、立即以同规模开下一周期；用同品种同 sleeve 的下一笔交易 P&L 代理
- 输出：总 P&L、被规则触发的笔数、避免的尾部损失、whipsaw 成本、最差交易、CVaR。

用法
----
    .venv\Scripts\python.exe -m portfolio.sv_tail_control
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from shortterm.data import specs

ROOT = Path(__file__).resolve().parents[1]
QQ = Path(r"D:\qiquan\全部进度_20261031")
OUT = ROOT / "portfolio" / "out"
REP = ROOT / "报告归档_20261125d_卖方大单边损失控制"
REP.mkdir(parents=True, exist_ok=True)
PAT = re.compile(r"^([A-Za-z]+)(\d{3,4})-?([CP])-?(\d+(?:\.\d+)?)$")


def parse_contract(c: str):
    m = PAT.match(c)
    if not m:
        return None
    prod, ym, cp, k = m.groups()
    ym = int(ym)
    ym = 2000 + ym if ym < 1000 else ym
    return prod.upper(), ym, cp, float(k)


def mult_of(p: str, sp) -> float:
    if p in ("MO", "IO", "HO"):
        return 100.0
    return float(sp.at[p, "mult"]) if p in sp.index else np.nan


def b76(F, K, T, sig, cp):
    if T <= 1e-8 or sig <= 1e-8:
        return max(F - K, 0) if cp == "C" else max(K - F, 0)
    d1 = (np.log(F / K) + 0.5 * sig * sig * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    return F * norm.cdf(d1) - K * norm.cdf(d2) if cp == "C" else K * norm.cdf(-d2) - F * norm.cdf(-d1)


def iv(price, F, K, T, cp):
    if T <= 0 or price <= 0:
        return np.nan
    try:
        return brentq(lambda s: b76(F, K, T, s, cp) - price, 1e-4, 5.0, maxiter=100)
    except Exception:
        return np.nan


def load() -> tuple[pd.DataFrame, dict]:
    d = pickle.load(open(QQ / "04_数据" / "data" / "multi18_results.pkl", "rb"))
    t = d["trades"].copy()
    sp, _, _ = specs()
    states = {}
    for p, x in d["per_prod"].items():
        st = x["state"].copy()
        st["date"] = pd.to_datetime(st["date"])
        states[p] = st.sort_values("date").set_index("date")[["F", "atm_iv", "rv20"]]
    rows = []
    for idx, r in t.iterrows():
        prem = 0.0
        calc = 0.0
        legs = []
        ok = True
        for c, q in r["legs"]:
            pa = parse_contract(c)
            if pa is None or c not in r["entry_px"] or c not in r["exit_px"]:
                ok = False
                continue
            p, ym, cp, k = pa
            m = mult_of(p, sp)
            if not np.isfinite(m):
                ok = False
                continue
            prem += abs(q) * m * r["entry_px"][c]
            calc += q * m * (r["exit_px"][c] - r["entry_px"][c])
            legs.append((p, cp, k, q, m, r["entry_px"][c]))
        if not ok or prem <= 0:
            continue
        rows.append(dict(idx=idx, product=r["product"], sleeve=r["sleeve"],
                         entry=pd.Timestamp(r["entry"]), exit=pd.Timestamp(r["exit"]),
                         pnl=float(r["pnl"]), premium=float(prem), calc=float(calc),
                         margin=float(r["margin"]), fwd_entry=float(r["fwd_entry"]),
                         fwd_exit=float(r["fwd_exit"]), legs=legs))
    x = pd.DataFrame(rows)
    x["loss_mult"] = -x["pnl"] / x["premium"]
    x["fmove"] = x["fwd_exit"] / x["fwd_entry"] - 1
    return x, states


def mae_path(row, states) -> tuple[float, float, pd.Series]:
    """返回 (MAE, 模型期末 P&L, 逐日 MTM 路径)。"""
    st = states.get(row["product"])
    if st is None:
        return 0.0, row["pnl"], pd.Series(dtype=float)
    path = st.loc[row["entry"]:row["exit"], ["F"]].copy()
    if len(path) < 2:
        return 0.0, row["pnl"], pd.Series(dtype=float)
    F0 = path["F"].iloc[0]
    if not np.isfinite(F0) or F0 <= 0:
        return 0.0, row["pnl"], pd.Series(dtype=float)
    scale = row["fwd_entry"] / F0
    path["Fs"] = path["F"] * scale
    total = pd.Series(0.0, index=path.index)
    T0 = max((row["exit"] - row["entry"]).days, 1) / 365
    for p, cp, k, q, m, ep in row["legs"]:
        sig = iv(ep, row["fwd_entry"], k, T0, cp)
        if not np.isfinite(sig):
            sig = float(st["atm_iv"].loc[row["entry"]]) if row["entry"] in st.index else 0.5
        pnl = []
        for dt, r in path.iterrows():
            T = max((row["exit"] - dt).days, 0) / 365
            px = b76(r["Fs"], k, T, sig, cp)
            pnl.append(q * m * (px - ep))
        total += pd.Series(pnl, index=path.index)
    return float(total.min()), float(total.iloc[-1]), total


def apply_rules(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    x["mae"] = np.nan
    x["model_final"] = np.nan
    for i, r in x.iterrows():
        mae, mf, _ = mae_path(r, STATES)
        x.at[i, "mae"] = mae
        x.at[i, "model_final"] = mf
    x["mae_mult"] = -x["mae"] / x["premium"]
    # 硬止损：MAE 触及 -k×premium，则按阈值成交
    for k in (0.5, 1.0, 1.5, 2.0, 3.0):
        trig = x["mae_mult"] >= k
        x[f"stop{k}"] = np.where(trig, -k * x["premium"], x["pnl"])
    # 逐步减仓：3 步（0.5/1.0/1.5 各 1/3）
    def ladder(row, steps=(0.5, 1.0, 1.5)):
        rem = 1.0
        pnl = 0.0
        for th in steps:
            if row["mae_mult"] >= th:
                cut = min(rem, 1.0 / len(steps))
                pnl += cut * (-th * row["premium"])
                rem -= cut
        pnl += rem * row["pnl"]
        return pnl
    x["ladder3"] = x.apply(ladder, axis=1)
    x["ladder2"] = x.apply(lambda r: ladder(r, (0.5, 1.0)), axis=1)
    x["ladder4"] = x.apply(lambda r: ladder(r, (0.5, 1.0, 1.5, 2.0)), axis=1)
    # 逐步移仓：触发 -1x 时，用下一笔同品种同 sleeve 的 P&L 代理新仓
    x = x.sort_values(["product", "sleeve", "entry"]).reset_index(drop=True)
    x["next_pnl"] = np.nan
    x["next_prem"] = np.nan
    for (p, s), g in x.groupby(["product", "sleeve"]):
        idx = g.index.tolist()
        for j, i in enumerate(idx[:-1]):
            nxt = x.loc[idx[j + 1]]
            x.at[i, "next_pnl"] = nxt["pnl"]
            x.at[i, "next_prem"] = nxt["premium"]
    trig = x["mae_mult"] >= 1.0
    roll_full = np.where(trig, -1.0 * x["premium"] + x["next_pnl"].fillna(0.0), x["pnl"])
    roll_half = np.where(trig, -1.0 * x["premium"] + 0.5 * x["next_pnl"].fillna(0.0), x["pnl"])
    x["roll_full"] = roll_full
    x["roll_half"] = roll_half
    return x


def stats(x: pd.DataFrame, col: str) -> dict:
    p = x[col]
    return {"总P&L万": round(p.sum() / 1e4, 1), "最差单笔万": round(p.min() / 1e4, 1),
            "胜率": round((p > 0).mean(), 3), "CVaR5%万": round(p[p <= p.quantile(0.05)].mean() / 1e4, 1),
            "总P&L(不含最差5笔)万": round(p.nsmallest(len(p) - 5).sum() / 1e4, 1)}


def main() -> None:
    global STATES
    pd.set_option("display.width", 240)
    x, STATES = load()
    print(f"交易 {len(x)} 笔；卖方总 P&L {x.pnl.sum()/1e4:,.0f} 万；"
          f"模型/实际 median ratio {np.nanmedian(x.calc/x.pnl.replace(0,np.nan)):.3f}")
    x = apply_rules(x)
    x.drop(columns=["legs"]).to_parquet(OUT / "sv_tail_control.parquet")

    cols = ["pnl", "stop0.5", "stop1.0", "stop1.5", "stop2.0", "stop3.0",
            "ladder2", "ladder3", "ladder4", "roll_full", "roll_half"]
    rows = []
    for c in cols:
        s = stats(x, c)
        s["规则"] = c
        rows.append(s)
    R = pd.DataFrame(rows)[["规则", "总P&L万", "最差单笔万", "胜率", "CVaR5%万", "总P&L(不含最差5笔)万"]]
    R.to_csv(REP / "规则汇总.csv", index=False, encoding="utf-8-sig")
    print("\n", R.to_string(index=False))

    # 触发/救回/whipsaw
    for k in (0.5, 1.0, 1.5, 2.0):
        trig = x["mae_mult"] >= k
        saved = np.where(trig, np.maximum(0, x["pnl"] + k * x["premium"]), 0).sum()
        whip = np.where(trig & (x["pnl"] > -k * x["premium"]), x["pnl"] + k * x["premium"], 0).sum()
        print(f"k={k}: 触发 {trig.sum()} 笔，救回 {saved/1e4:,.0f} 万，whipsaw 成本 {-whip/1e4:,.0f} 万，净 {saved+whip:,.0f} 万")

    # 分年
    x["year"] = x["entry"].dt.year
    yr = x.groupby("year")[cols].sum() / 1e4
    yr.to_csv(REP / "分年P&L.csv", encoding="utf-8-sig")
    print()
    print("分年 P&L（万）")
    print(yr.round(1).to_string())

    # 最差 20 笔
    w = x.nsmallest(20, "pnl")[["product", "sleeve", "entry", "exit", "pnl", "premium",
                                "loss_mult", "fmove", "mae", "mae_mult", "stop1.0", "ladder3"]]
    w.to_csv(REP / "最差20笔.csv", index=False, encoding="utf-8-sig")
    print()
    print("最差 20 笔")
    print(w.round(1).to_string(index=False))

    print()
    print(f"输出目录：{REP}")


if __name__ == "__main__":
    main()
