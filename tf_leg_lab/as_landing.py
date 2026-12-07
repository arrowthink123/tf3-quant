"""D 方案：把「修超参后的打分」接进中证1000 三条落地方案（2026-12-05）。

为什么不用 cs1000/as_bt 的 delta0 口径
    `as_bt.py`（delta0 报告用的）空的是 IM 但**没有缓冲带**、且 2024-07 之后 IM 贴水转升水，
    对冲腿年化 −25.8%，那条口径下「所有打分都是亏的」，分辨不出打分好坏。
    真正在用的是 `improve --one buf80` 那条腿（缓冲带 80% + 复刻权重 + IM β 对冲），
    四腿里的 cs 就是它。所以这里用**同一条腿的构造**，只换打分。

做法
    1. 把每个模型的分数写成 `cs1000/out/scores_landing_<model>/<rebal_date>.parquet`（列 = score）
       —— 只在「决策日 ≤ 调仓日 10 天以内」的日期写，保证没有未来信息；
    2. `cs1000.improve.run(buffer=0.8, score_dir=...)` 跑出 r_long / r_hedge / r_cost；
    3. 三条方案：A 纯指增 = r_long − cost；B 严格中性 = r_total；
       C 趋势半中性 = r_long + h_t·r_hedge − cost（h_t：指数在 MA250 上 0.5、下 1.0，月度换挡）；
    4. 放进四腿（sv/arb/cs/trend），看 Calmar 增量。

对照打分：低波动 −σ20 / 修超参 ftasl2 / 全宇宙默认 ftasl / 零样本 base / 12-02 微调 ftas

用法：python -X utf8 tf_leg_lab/as_landing.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "cs1000" / "out"
O = BASE / "tf_leg_lab" / "out" / "landing"
O.mkdir(parents=True, exist_ok=True)
ANN = 244
MODELS = ["lowvol", "ftasl2", "ftasl", "base", "ftas"]
CN = {"lowvol": "低波动 −σ20", "ftasl2": "修超参 ftasl2", "ftasl": "全宇宙默认超参",
      "base": "零样本 base", "ftas": "12-02 微调 ftas",
      "lowvol_b31": "低波动 + rev5(3:1)", "ftasl2_b31": "修超参 + rev5(3:1)",
      "ftasl_b31": "全宇宙默认 + rev5(3:1)", "base_b31": "零样本 + rev5(3:1)",
      "ftas_b31": "12-02 微调 + rev5(3:1)"}
MAX_GAP = pd.Timedelta(days=10)


def say(*a):
    print(*a, flush=True)


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna().astype(float)
    if len(r) < 30:
        return {}
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / ANN
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    vol = float(r.std() * np.sqrt(ANN))
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                calmar=cagr * 100 / abs(mdd * 100) if mdd < 0 else np.nan,
                sharpe=cagr / vol if vol > 0 else np.nan, days=len(r))


def _z(x: pd.Series) -> pd.Series:
    r = x.rank()
    return (r - r.mean()) / (r.std(ddof=0) or 1.0)


def build_scores(blend: bool = True) -> dict:
    """把各模型的分数写成 improve 能吃的格式；返回 {model: 目录}。"""
    reb = pd.read_parquet(OUT / "rebal.parquet")
    reb["date"] = pd.to_datetime(reb["date"])
    rebal_dates = sorted(reb["date"].unique())
    rv = pd.read_parquet(OUT / "as_panel_long.parquet", columns=["date", "code", "rv20"])
    rv["date"] = pd.to_datetime(rv["date"])
    rv["code"] = rv["code"].astype(str)
    rv_by_date = {d: g.set_index("code")["rv20"] for d, g in rv.groupby("date")}

    dirs = {}
    for m in MODELS:
        f = OUT / f"as_preds_{m}.parquet"
        if not f.exists():
            say(f"[skip] 没有 {f.name}")
            continue
        P = pd.read_parquet(f)
        P["date"] = pd.to_datetime(P["date"])
        P["code"] = P["code"].astype(str)
        # 所有模型统一：score = p5 − last。
        # lowvol 的 as_preds 里 p5 已写成 −rv20、last=0 → 这里正好得到 −rv20（低波动得高分）
        P["score"] = P["p5"] - P["last"]
        marks = pd.DatetimeIndex(sorted(P["date"].unique()))
        dd = OUT / f"scores_landing_{m}"
        dd.mkdir(exist_ok=True)
        n = 0
        for d in rebal_dates:
            cand = marks[(marks <= d) & (marks >= d - MAX_GAP)]
            if not len(cand):
                continue
            g = P[P["date"] == cand.max()][["code", "score"]]
            if len(g) < 100:
                continue
            g.to_parquet(dd / f"{d.date()}.parquet", index=False)
            n += 1
        dirs[m] = str(dd)
        say(f"[scores] {m}: {n} 个调仓日 -> {dd.name}")

    if blend:
        # 官方 cs 腿的配方：3×模型 + 1×rev5（过去 5 日反转），缓冲带 80%
        px = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
        for m in list(dirs):
            src = OUT / f"scores_landing_{m}"
            dst = OUT / f"scores_landing_{m}_b31"
            dst.mkdir(exist_ok=True)
            n = 0
            for f in sorted(src.glob("*.parquet")):
                d = pd.Timestamp(f.stem)
                if d not in px.index:
                    cand = px.index[px.index <= d]
                    if not len(cand):
                        continue
                    d = cand[-1]
                i0 = px.index.get_loc(d)
                if i0 < 6:
                    continue
                rev5 = -(px.iloc[i0] / px.iloc[i0 - 5] - 1)
                g = pd.read_parquet(f).set_index("code")
                j = pd.DataFrame({"model": g["score"], "rev5": rev5.reindex(g.index)}).dropna()
                if len(j) < 100:
                    continue
                j["score"] = 3 * _z(j["model"]) + 1 * _z(j["rev5"])
                j.reset_index()[["code", "score"]].to_parquet(dst / f"{pd.Timestamp(f.stem).date()}.parquet",
                                                              index=False)
                n += 1
            dirs[m + "_b31"] = str(dst)
            say(f"[scores] {m}+rev5(3:1): {n} 个调仓日")
    _ = rv_by_date
    return dirs


def trend_h(idx: pd.Series, dates) -> pd.Series:
    ma = idx.rolling(250, min_periods=200).mean()
    above = (idx > ma).astype(float)
    monthly = above.groupby(above.index.to_period("M")).last().shift(1)
    per = pd.PeriodIndex(pd.DatetimeIndex(dates), freq="M")
    h = pd.Series([monthly.get(p, 1.0) for p in per], index=pd.DatetimeIndex(dates))
    return pd.Series(np.where(h.fillna(1.0) > 0.5, 0.5, 1.0), index=pd.DatetimeIndex(dates))


def main() -> None:
    import cs1000.improve as IM

    dirs = build_scores()
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    rows, daily = [], {}
    d0 = IM.load()
    for m, sd in dirs.items():
        res = IM.run(buffer=0.8, score_dir=sd, tag=f"landing_{m}", d=d0)
        bt = pd.read_parquet(OUT / f"bt_daily_imp_landing_{m}.parquet")
        bt.index = pd.to_datetime(bt.index)
        h = trend_h(idx["close"], bt.index)
        A = bt["r_long"] - bt["r_cost"]
        B = bt["r_long"] + bt["r_hedge"] - bt["r_cost"]
        C = bt["r_long"] + h * bt["r_hedge"] - bt["r_cost"]
        for k, r in (("A 纯指增", A), ("B 严格中性", B), ("C 趋势半中性", C)):
            p = perf(r)
            rows.append(dict(model=m, 方案=k, **{kk: round(v, 3) for kk, v in p.items()}))
            daily[(m, k)] = r
        say(f"[run] {m}: 区间 {bt.index.min().date()}~{bt.index.max().date()}  "
            f"A {perf(A)['cagr']:.2f}% / B {perf(B)['cagr']:.2f}% / C {perf(C)['cagr']:.2f}%")

    T = pd.DataFrame(rows)
    T.to_csv(O / "landing_schemes.csv", index=False, encoding="utf-8-sig")
    say("\n=== 三条方案 Calmar ===")
    say(T.pivot(index="model", columns="方案", values="calmar").reindex(
        [m for m in MODELS if m in T["model"].unique()]).round(2).to_string())
    say("\n=== 三条方案 年化 % ===")
    say(T.pivot(index="model", columns="方案", values="cagr").reindex(
        [m for m in MODELS if m in T["model"].unique()]).round(2).to_string())

    # ---------- 四腿
    L5 = pd.read_parquet(BASE / "portfolio" / "out" / "legs5_all.parquet")
    L5.index = pd.to_datetime(L5.index)
    W = {"推荐 60/15/10/15": {"sv": .60, "arb": .15, "cs": .10, "trend": .15},
         "现行 45/20/10/25": {"sv": .45, "arb": .20, "cs": .10, "trend": .25}}
    combos = []
    for nm, w in W.items():
        for (m, k), r in daily.items():
            R = pd.DataFrame({"sv": L5["sv"], "arb": L5["arb"], "trend": L5["trend"],
                              "cs": r.reindex(L5.index)}).dropna()
            if len(R) < 100:
                continue
            p = perf(sum(R[c] * w[c] for c in w))
            combos.append(dict(配比=nm, cs方案=k, cs打分=CN.get(m, m),
                               **{kk: round(v, 3) for kk, v in p.items()}))
    C = pd.DataFrame(combos).sort_values(["配比", "calmar"], ascending=[True, False])
    C.to_csv(O / "landing_combo.csv", index=False, encoding="utf-8-sig")
    for nm in W:
        say(f"\n=== 四腿 [{nm}]（cs 腿换打分；{C['days'].iloc[0]} 天）===")
        say(C[C["配比"] == nm][["cs方案", "cs打分", "cagr", "vol", "mdd", "calmar"]].to_string(index=False))

    inc = []
    for nm in W:
        for k in ["A 纯指增", "B 严格中性", "C 趋势半中性"]:
            s = C[(C["配比"] == nm) & (C["cs方案"] == k)].set_index("cs打分")
            if "修超参 ftasl2" not in s.index:
                continue
            for other in s.index:
                if other == "修超参 ftasl2":
                    continue
                inc.append(dict(配比=nm, cs方案=k, 对比=f"修超参 − {other}",
                                d_cagr=round(float(s.loc["修超参 ftasl2"].cagr - s.loc[other].cagr), 3),
                                d_calmar=round(float(s.loc["修超参 ftasl2"].calmar - s.loc[other].calmar), 3)))
    I = pd.DataFrame(inc)
    I.to_csv(O / "landing_increment.csv", index=False, encoding="utf-8-sig")
    say("\n=== 组合增量（修超参打分 − 其它打分）===")
    say(I.to_string(index=False))
    (O / "landing_meta.json").write_text(json.dumps(
        dict(models=list(dirs), window=[str(T.loc[T.model == "ftasl2", "days"].iloc[0])],
             engine="cs1000.improve buffer=0.8（与四腿 cs 腿同构造）", top=0.35,
             cost="单边 12bp", hedge="IM β 对冲"), ensure_ascii=False, indent=1), "utf-8")
    say(f"\n-> {O}")


if __name__ == "__main__":
    main()
