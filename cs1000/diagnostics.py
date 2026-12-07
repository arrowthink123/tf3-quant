"""诊断：① 平均持有期/换手结构 ② TimesFM 预测增益（分期限 IC、与反转的关系、分组价差）。

用法：python -m cs1000.diagnostics
产出：cs1000/out/diag_hold.json  diag_gain.json  + out/figs_off/09~11 图
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
SC = OUT / "scores"


def say(*a):
    print(*a, flush=True)


def load():
    px = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    rebal = pd.read_parquet(OUT / "rebal.parquet")
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    return px, rebal, idx


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return np.nan
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))


def periods(kind="model", top=0.35, px=None, rebal=None):
    """逐期打分与选中集合（与时点宇宙一致）。"""
    sd = SC if kind == "model" else OUT / f"scores_{kind}"
    dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
    dates = [d for d in dates if (sd / f"{d.date()}.parquet").exists()]
    out = []
    for d in dates:
        uni = rebal.loc[rebal["date"] == d].set_index("code")["weight"]
        sc = pd.read_parquet(sd / f"{d.date()}.parquet").set_index("code")
        sc = sc[sc.index.isin(uni.index)]
        k = max(50, int(round(len(sc) * top)))
        sel = sc.nlargest(k, "score").index
        out.append({"date": d, "score": sc, "sel": list(sel),
                    "uni": uni})
    return out


# ---------------------------------------------------------------- ① 持有期
def hold_stats(px, rebal, top=0.35):
    ps = periods("model", top, px, rebal)
    days = list(px.index)
    pos = {d: i for i, d in enumerate(days)}

    # 名字级留存与持有期
    ret_rates, overlap = [], []
    spans = {}          # code -> [entry_date, ...]
    open_pos = {}       # code -> entry index
    closed = []         # (code, entry_idx, exit_idx)
    prev = None
    for p in ps:
        d = p["date"]
        cur = set(p["sel"])
        if prev is not None:
            inter = cur & prev
            ret_rates.append(len(inter) / max(1, len(prev)))
            overlap.append(len(inter))
        # 记录进出
        for c in cur - (prev or set()):
            open_pos.setdefault(c, pos[d])
        for c in (prev or set()) - cur:
            if c in open_pos:
                closed.append((c, open_pos.pop(c), pos[d]))
        prev = cur
    # 末尾未平仓的不计（右截断）
    holding = [(e - s) for _, s, e in closed]
    hold_series = pd.Series([(e - s) * 0 + (e - s) for _, s, e in closed])

    last = ps[-1]["date"]
    out = {
        "n_periods": len(ps),
        "rebalance_every_trading_days_avg": float(
            np.mean([(ps[i + 1]["date"] - ps[i]["date"]).days for i in range(len(ps) - 1)])),
        "name_retention_avg": float(np.mean(ret_rates)),
        "name_replaced_per_month": float(1 - np.mean(ret_rates)),
        "avg_holding_days_median": float(np.median(holding)),
        "avg_holding_days_mean": float(np.mean(holding)),
        "avg_holding_months_mean": float(np.mean(holding) / 21),
        "closed_positions": len(holding),
        "start": str(ps[0]["date"].date()), "end": str(last.date()),
    }
    return out


# ---------------------------------------------------------------- ② 预测增益
def gain_stats(px, rebal, kind="model", h_list=(1, 5, 10, 20, 40, 60)):
    ps = periods(kind, 0.35, px, rebal)
    days = list(px.index)
    res = {}
    for h in h_list:
        ics, ics_raw = [], []
        for p in ps:
            i = days.index(p["date"])
            j = min(i + h, len(days) - 1)
            if j - i < 1:
                continue
            fwd = (px.iloc[j] / px.iloc[i] - 1).reindex(p["score"].index)
            ics.append(spearman(p["score"]["score"].values, fwd.values))
            if "pred_lr" in p["score"]:
                ics_raw.append(spearman(p["score"]["pred_lr"].values, fwd.values))
        a = np.array([x for x in ics if np.isfinite(x)])
        res[f"h{h}"] = {"ic": float(a.mean()), "icir": float(a.mean() / a.std()) if a.std() > 0 else np.nan,
                        "hit": float((a > 0).mean()), "n": int(len(a))}
        if ics_raw:
            b = np.array([x for x in ics_raw if np.isfinite(x)])
            res[f"h{h}"]["ic_raw_pred"] = float(b.mean())

    # 反转关系（20 日）
    xs, ys, zs = [], [], []
    for p in ps:
        i = days.index(p["date"])
        j = min(i + 20, len(days) - 1)
        past20 = (px.iloc[i] / px.iloc[max(0, i - 20)] - 1).reindex(p["score"].index)
        fwd = (px.iloc[j] / px.iloc[i] - 1).reindex(p["score"].index)
        if "score" in p["score"]:
            sc = p["score"]["score"]
            ok = past20.notna() & fwd.notna()
            xs.append(spearman(sc.values[ok.values], past20.values[ok.values]))
            q = pd.qcut(sc.rank(method="first"), 10, labels=False)
            top = fwd[(q == 9).values].mean()
            bot = fwd[(q == 0).values].mean()
            zs.append(top - bot)
            ys.append(top)
    res["score_vs_past20_rankcorr"] = float(np.mean(xs))
    res["decile_top_minus_bottom_monthly"] = float(np.mean(zs))
    res["decile_spread_annualized"] = float(np.mean(zs) * 12)
    # 分年 IC（20 日）
    yr = {}
    for p in ps:
        i = days.index(p["date"])
        j = min(i + 20, len(days) - 1)
        fwd = (px.iloc[j] / px.iloc[i] - 1).reindex(p["score"].index)
        yr.setdefault(str(p["date"].year), []).append(
            spearman(p["score"]["score"].values, fwd.values))
    res["ic20_by_year"] = {k: float(np.nanmean(v)) for k, v in yr.items()}
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    px, rebal, idx = load()
    hold = hold_stats(px, rebal)
    say("① 调仓/持有结构")
    say(json.dumps(hold, indent=1, ensure_ascii=False))
    (OUT / "diag_hold.json").write_text(json.dumps(hold, indent=1, ensure_ascii=False),
                                        encoding="utf-8")

    say("\n② 预测增益（分期限 IC）")
    g = {"model": gain_stats(px, rebal, "model"),
         "rev": gain_stats(px, rebal, "rev"),
         "mom": gain_stats(px, rebal, "mom")}
    for k, v in g.items():
        say(f"[{k}] " + "  ".join(
            f"h{h}: IC {v[f'h{h}']['ic']:+.4f} (ICIR {v[f'h{h}']['icir']:+.2f})"
            for h in (1, 5, 10, 20, 40, 60)))
        say(f"      score~past20 秩相关 {v['score_vs_past20_rankcorr']:+.2f} | "
            f"十分组顶底月均 {v['decile_top_minus_bottom_monthly']*100:+.2f}% | "
            f"分年 IC20 " + " ".join(f"{y}:{x:+.3f}" for y, x in v["ic20_by_year"].items()))
    (OUT / "diag_gain.json").write_text(json.dumps(g, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
