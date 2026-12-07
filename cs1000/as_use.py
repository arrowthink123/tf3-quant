"""中证1000：微调模型到底能怎么用才比零样本好？—— 6 种候选用法逐一体检。

候选（都在 2024-07~2026-11 的 116 个周频截面、全样本外上测）：
  U1 换 horizon：用 10 日 / 20 日预测（p10/p20）排序，看微调在更长周期是否更好
  U2 组合：base 与 ft 的秩平均（0.5/0.5、0.7/0.3、0.3/0.7）
  U3 否决权：base 选的 300 只里，剔除「ft 相对最差 20%/40%」的股票
  U4 交集：base 前 30% ∩ ft 前 30% / 前 50%
  U5 反向：用 ft 选最后 30%（既然 IC 是负的，反过来能不能用）
  U6 市场择时：把「全池平均预测斜率」当指数方向信号（微调学的是共同漂移，正好用在这里）
  U7 分层：微调的 IC 在低波 / 高权重 / 大市值子集里是否为正

输出：cs1000/out/as_use_{summary,detail}.csv
用法：.venv\\Scripts\\python.exe -X utf8 cs1000\\as_use.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "cs1000" / "out"
TOPQ = 0.30


def say(*a):
    print(*a, flush=True)


def load():
    y = pd.read_parquet(OUT / "as_panel.parquet", columns=["date", "code", "y", "rv20"])
    y["date"] = pd.to_datetime(y["date"])
    y = y.sort_values(["code", "date"])
    for h in (5, 10, 20):
        y[f"f{h}"] = y.groupby("code")["y"].shift(-h) - y["y"]
    b = pd.read_parquet(OUT / "as_preds_base.parquet")
    f = pd.read_parquet(OUT / "as_preds_ftas.parquet")
    for d in (b, f):
        d["date"] = pd.to_datetime(d["date"])
    reb = pd.read_parquet(OUT / "rebal.parquet")
    reb["date"] = pd.to_datetime(reb["date"])
    snaps = sorted(reb["date"].unique())
    return y, b, f, reb, snaps


def snap_for(d, snaps):
    c = [s for s in snaps if s <= d]
    return c[-1] if c else snaps[0]


def wmean(x, w):
    w = np.asarray(w, float)
    return float(np.sum(w * np.asarray(x, float)) / w.sum())


def basket(P, col, ret, topq=TOPQ, invert=False):
    """按 col 排序取前 topq（invert=True 取后 topq），权重按指数权归一，返回 α。"""
    wt = P["weight"].to_numpy()
    r = P[ret].to_numpy()
    bench = wmean(r, wt)
    order = np.argsort(-P[col].to_numpy())
    k = max(int(round(topq * len(P))), 1)
    sel = order[-k:] if invert else order[:k]
    return float(wmean(r[sel], wt[sel]) - bench)


def run():
    y, b, f, reb, snaps = load()
    rows, det = [], []
    for d in sorted(set(b["date"]) & set(f["date"])):
        s = snap_for(d, snaps)
        w = reb[reb["date"] == s][["code", "weight"]]
        P = b[b["date"] == d].merge(f[f["date"] == d][["code", "slope5", "p10", "p20", "last"]],
                                    on="code", suffixes=("_base", "_ft"))
        yy = y[y["date"] == d]
        P = P.merge(yy[["code", "f5", "f10", "f20", "rv20"]], on="code", how="inner").merge(w, on="code", how="inner")
        if len(P) < 800:
            continue
        P["weight"] = P["weight"] / P["weight"].sum()
        P["slope10_base"] = P["p10_base"] - P["last_base"]
        P["slope10_ft"] = P["p10_ft"] - P["last_ft"]
        P["slope20_base"] = P["p20_base"] - P["last_base"]
        P["slope20_ft"] = P["p20_ft"] - P["last_ft"]
        # 相对（去当日均值）版本，供否决/交集使用
        for c in ("slope5_base", "slope5_ft"):
            P["r_" + c] = P[c] - P[c].mean()
        rk = lambda c: P[c].rank(pct=True)
        rec = dict(date=d, n=len(P))
        for h, ret in ((5, "f5"), (10, "f10"), (20, "f20")):
            for m in ("base", "ft"):
                col = f"slope{h}_{m}" if h > 5 else f"slope5_{m}"
                rec[f"ic_{m}_h{h}"] = stats.spearmanr(P[col], P[ret]).statistic
                rec[f"a_{m}_h{h}"] = basket(P, col, ret)
        U = {}
        U["rank50"] = 0.5 * rk("slope5_base") + 0.5 * rk("slope5_ft")
        U["rank70"] = 0.7 * rk("slope5_base") + 0.3 * rk("slope5_ft")
        U["rank30"] = 0.3 * rk("slope5_base") + 0.7 * rk("slope5_ft")
        for k, v in U.items():
            P[k] = v
            rec[f"a_{k}"] = basket(P, k, "f5")
            rec[f"ic_{k}"] = stats.spearmanr(v, P["f5"]).statistic
        # U3 否决：base 前 30% 里剔除 ft 相对最差的 20%/40%
        k = max(int(round(TOPQ * len(P))), 1)
        sel = np.argsort(-P["slope5_base"].to_numpy())[:k]
        ftrel = P["r_slope5_ft"].to_numpy()
        wt = P["weight"].to_numpy()
        bench = wmean(P["f5"].to_numpy(), wt)
        for q in (0.2, 0.4):
            thr = np.quantile(ftrel[sel], q)
            keep = sel[ftrel[sel] > thr]
            rec[f"a_veto{int(q*100)}"] = float(wmean(P["f5"].to_numpy()[keep], wt[keep]) - bench)
            rec[f"n_veto{int(q*100)}"] = len(keep)
        # U4 交集
        for q in (TOPQ, 0.5):
            kk = max(int(round(q * len(P))), 1)
            sb = set(np.argsort(-P["slope5_base"].to_numpy())[:k])
            sf = set(np.argsort(-P["slope5_ft"].to_numpy())[:kk])
            keep = np.array(sorted(sb & sf))
            rec[f"a_inter{int(q*100)}"] = float(wmean(P["f5"].to_numpy()[keep], wt[keep]) - bench) if len(keep) > 30 else np.nan
            rec[f"n_inter{int(q*100)}"] = len(keep)
        # U5 反向
        rec["a_ft_inv"] = basket(P, "slope5_ft", "f5", invert=True)
        rec["ic_ft_inv"] = -rec["ic_ft_h5"]
        # U6 市场择时（横截面平均斜率）
        rec["mean_slope_base"] = float(P["slope5_base"].mean())
        rec["mean_slope_ft"] = float(P["slope5_ft"].mean())
        # U7 分层 IC
        for name, msk in (("低波", P["rv20"] <= P["rv20"].quantile(1 / 3)),
                          ("高波", P["rv20"] >= P["rv20"].quantile(2 / 3)),
                          ("大权重", P["weight"] >= P["weight"].quantile(2 / 3)),
                          ("小权重", P["weight"] <= P["weight"].quantile(1 / 3))):
            g = P[msk]
            rec[f"ic_base_{name}"] = stats.spearmanr(g["slope5_base"], g["f5"]).statistic
            rec[f"ic_ft_{name}"] = stats.spearmanr(g["slope5_ft"], g["f5"]).statistic
        rows.append(rec)
    return pd.DataFrame(rows)


def agg(D):
    out = []

    def add(name, series, sign=1):
        s = np.asarray(series, float)
        s = s[np.isfinite(s)]
        out.append(dict(用法=name, n=len(s), 均值=s.mean() * sign,
                        t=s.mean() / s.std(ddof=1) * np.sqrt(len(s)),
                        正比例=(s > 0).mean() * 100, 累计=(np.prod(1 + s) - 1) * 100))

    for h in (5, 10, 20):
        for m in ("base", "ft"):
            add(f"IC {m} h={h}", D[f"ic_{m}_h{h}"])
            add(f"α {m} h={h}", D[f"a_{m}_h{h}"], sign=1e4)
    for k, cn in (("rank50", "秩平均 50/50"), ("rank70", "秩平均 base70/ft30"), ("rank30", "秩平均 base30/ft70")):
        add(f"IC {cn}", D[f"ic_{k}"])
        add(f"α {cn}", D[f"a_{k}"], sign=1e4)
    for q in (20, 40):
        add(f"α base+ft否决{100-q}%", D[f"a_veto{q}"], sign=1e4)
    for q in (30, 50):
        add(f"α 交集(base30∩ft{q})", D[f"a_inter{q}"], sign=1e4)
    add("α ft 反向(选后30%)", D["a_ft_inv"], sign=1e4)
    for k in ("低波", "高波", "大权重", "小权重"):
        add(f"IC base [{k}]", D[f"ic_base_{k}"])
        add(f"IC ft   [{k}]", D[f"ic_ft_{k}"])
    T = pd.DataFrame(out)
    return T


def timing(D, y, reb, b, f):
    """U6：全池平均预测斜率 → 指数 5 日收益（用 000852 全收益指数）。"""
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    idx.index = pd.to_datetime(idx.index)
    px = idx["close_tr"].dropna()
    fwd = (px.shift(-5) / px - 1).reindex(pd.to_datetime(D["date"])).dropna()
    D2 = D.set_index(pd.to_datetime(D["date"]))
    res = {}
    for m in ("base", "ft"):
        x = D2[f"mean_slope_{m}"].reindex(fwd.index)
        ok = x.notna() & fwd.notna()
        r = np.corrcoef(x[ok], fwd[ok])[0, 1]
        n = int(ok.sum())
        t = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
        # 简单择时：预测斜率 > 0 → 满仓，否则半仓
        expo = np.where(x[ok] > 0, 1.0, 0.5)
        pnl = expo * fwd[ok]
        res[m] = dict(corr=r, t=t, n=n, mean_expo=float(expo.mean()),
                      ann_timed=float(pnl.mean() * 50 * 100), vol=float(pnl.std() * np.sqrt(50) * 100))
    return res


def main():
    D = run()
    T = agg(D)
    say(f"\n===== 116 个截面（{D.date.min().date()} ~ {D.date.max().date()}）")
    say(T.round(4).to_string(index=False))
    tm = timing(D, None, None, None, None)
    say("\n[U6] 全池平均预测斜率 vs 000852 未来 5 日收益")
    for m, v in tm.items():
        say(f"  {m}: corr={v['corr']:+.3f} (t={v['t']:.2f}, n={v['n']})  "
            f"择时(>0 满仓 else 半仓) 年化 {v['ann_timed']:+.1f}% 波动 {v['vol']:.1f}%")
    D.to_csv(OUT / "as_use_detail.csv", index=False, encoding="utf-8-sig")
    T.to_csv(OUT / "as_use_summary.csv", index=False, encoding="utf-8-sig")
    say("\n→ out/as_use_{summary,detail}.csv")


if __name__ == "__main__":
    main()
