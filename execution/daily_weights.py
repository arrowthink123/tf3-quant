"""db 版推荐权重 W：把「配权」也从研究侧搬进 db（P0''，全自动最后一环）。

问题
----
信号已经能从 db 现算了（`execution/daily_signals.py`），但**配多少**仍然读
`integrated/out/final_system.pkl` 里的 `W`：最新一期 **2026-11-12 且大部分为 0**，
2026-11-16 的 11 个 db 信号只覆盖 2 个 → 实际是「等权 + 研究权重残影」在定手数。

做法
----
复用研究侧那套选品/配权逻辑（`integrated/backtest.build_weights`，不重写）：
    score = w_v·z(vrp) + w_s·z(品种 63 日 Sharpe)      ← vrp = IV − 预测 RV
    品种内：按 1/σ 配权 + 波动方向倾斜 + 活跃度，取前 n_s 个 sleeve
    品种间：1/σ × (1 + 0.3·score)，单品种上限 30%，最后归一
只是把三样输入换成 db 口径：
    R  = sleeve 日损益 / caps            ← `execution/out/sleeves_base.pkl`（exec 口径）
    state = 近月 IV / RV20               ← `db/tables/opt_front.parquet` + `main_adj.parquet`
    fc = TimesFM 预测的未来 20 日 RV      ← 本模块自己跑（上下文 256 根日频 RV20）

验收（写进 工作进度.md）
------------------------
* 覆盖率：2026-11-16 的 11 个 db 信号里，有 W>0 的应 ≥8 个（研究 W 只有 2 个）
* 效果：2023-2026 组合 Calmar 与「研究 W」同区间对比，不显著更差（目标 1.4~1.8，可执行口径）

用法
----
    :: 看今天各 sleeve 的权重
    .venv\\Scripts\\python.exe -m execution.daily_weights --date 2026-11-16

    :: 只算指标，看覆盖率
    .venv\\Scripts\\python.exe -m execution.daily_weights --date 2026-11-16 --explain

    :: 回放对比（db W vs 研究 W vs 等权），约 2~3 分钟（TimesFM 批推理）
    .venv\\Scripts\\python.exe -m execution.daily_weights --validate --start 2023-01-01
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

sys.path.insert(0, str(C.ROOT))
import tf3lib  # noqa: E402

from . import sleeve_engine as E  # noqa: E402
from .sleeves import SHORT_SIDS  # noqa: E402

OUT = C.OUT
LIVE = OUT / "live"
LIVE.mkdir(parents=True, exist_ok=True)
FC_CACHE = LIVE / "fc_db.parquet"

EQUITY = 10_000_000.0
ANN = 252
CTX = 256          # TimesFM 上下文（日频 RV20）
H = 20             # 预测未来 20 个交易日
TAIL = 220         # 回看多少个交易日算 sleeve 统计（> look_sleeve=126）
K = 10             # 选几个品种
N_S = 4            # 每品种最多几个 sleeve
W_KW = dict(K=K, n_s=N_S, use_fc=True, w_v=0.5, w_s=1.0, w_sv=0.0, w_ss=0.5, w_act=0.2)
# 与 final_system.py 完全一致（那边就是这组参数）

_PRODS = E.PRODS


# ------------------------------------------------------------------ 输入
def load_universe(caliber: str = "exec") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """sleeve 日损益（18 品种 × 28 sleeve）、caps → (R, P, caps)。

    `caliber=exec` 用可执行口径（t+1 收盘 + 进出滑点），与研究侧的 research 口径
    差约 1.7 倍，配权宁可保守。pkl 不存在时会自动重跑（约 5 分钟）。
    """
    f = OUT / "sleeves_base.pkl"
    if not f.exists():
        print("[W] 没有 sleeves_base.pkl，先跑全样本回测（约 5 分钟）...")
        E.run_universe("base", 0.15, ("research", "exec"), save=True,
                       state_source="research")
    res = pickle.load(open(f, "rb"))
    v = res.get(caliber) or res.get("exec") or res.get("research")
    daily = v["daily"].astype(float)
    caps = v["caps"].astype(float).reindex(daily.columns)
    caps = caps.fillna(daily.abs().median().replace(0, np.nan)).fillna(EQUITY / 300)
    R = daily.div(caps, axis=1).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return R, daily, caps


def load_state_panel(start: str = "2021-01-01") -> pd.DataFrame:
    """date, prod, iv, rv20（与研究 state 同义：年化小数，非百分数）。"""
    rows = []
    for p in _PRODS:
        try:
            st = E.load_state_db(p, start)
        except SystemExit:
            continue
        if st.empty:
            continue
        rows.append(pd.DataFrame(dict(date=st["date"], prod=p,
                                      iv=st["atm_iv"], rv20=st["rv20"])))
    if not rows:
        raise SystemExit("state 面板为空（db 里没有曲面摘要）")
    out = pd.concat(rows, ignore_index=True).sort_values(["date", "prod"])
    out["date"] = pd.to_datetime(out["date"])
    out["prod"] = out["prod"].astype(str)
    out["iv"] = pd.to_numeric(out["iv"], errors="coerce")
    out["rv20"] = pd.to_numeric(out["rv20"], errors="coerce")
    return out.dropna(subset=["iv", "rv20"]).reset_index(drop=True)


def _rv_series(state: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    for p, g in state.groupby("prod"):
        s = g.set_index("date")["rv20"].dropna()
        if len(s) >= 150:
            out[str(p)] = s
    return out


def forecast(date: pd.Timestamp, state: pd.DataFrame, use_model: bool = True) -> pd.DataFrame:
    """每个品种的 rv_hat（未来 H 日均值）+ rv_last；带磁盘缓存。

    use_model=False 时退化成「朴素续延」（rv_hat=最近值），只用于快速调试。
    """
    if FC_CACHE.exists():
        cache = pd.read_parquet(FC_CACHE)
        cache["date"] = pd.to_datetime(cache["date"])
    else:
        cache = pd.DataFrame(columns=["date", "prod", "rv_hat", "rv_last"])
    have = cache[(cache["date"] == date)]
    rv = _rv_series(state)
    todo = [p for p in rv if p not in set(have["prod"])]
    if todo and use_model:
        model = tf3lib.get_model()
        jobs, meta = [], []
        for p in todo:
            s = rv[p].loc[:date].clip(1e-4, 3.0)
            if len(s) < 150:
                continue
            ctx = s.iloc[-CTX:].to_numpy(np.float32)
            jobs.append(ctx)
            meta.append((p, float(s.iloc[-1])))
        rows = []
        for i in range(0, len(jobs), 16):
            preds, _, _ = tf3lib.predict(model, jobs[i:i + 16], horizon=H)
            for (p, last), pr in zip(meta[i:i + 16], preds):
                rows.append(dict(date=date, prod=p,
                                 rv_hat=float(np.mean(np.asarray(pr, float)[:H])),
                                 rv_last=last))
        if rows:
            cache = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True)
            cache = cache.drop_duplicates(["date", "prod"], keep="last")
            cache.to_parquet(FC_CACHE, index=False)
    if not use_model:
        rows = [dict(date=date, prod=p, rv_hat=float(rv[p].loc[:date].iloc[-1]),
                     rv_last=float(rv[p].loc[:date].iloc[-1])) for p in rv]
        return _tidy_fc(pd.DataFrame(rows))
    return _tidy_fc(cache[cache["date"] == date][["date", "prod", "rv_hat", "rv_last"]])


def _tidy_fc(df: pd.DataFrame) -> pd.DataFrame:
    """强制 float/str/datetime：空表 concat 出来的 object dtype 会让 build_weights 崩。"""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["prod"] = out["prod"].astype(str)
    for c in ("rv_hat", "rv_last"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.dropna(subset=["rv_hat"])


# ------------------------------------------------------------------ 权重
def build(date: str | pd.Timestamp | None = None, caliber: str = "exec",
          use_model: bool = True, tail: int = TAIL, refresh: bool = False) -> pd.Series:
    """某个交易日的 W（sleeve 权重，和为 1；空仓 = 空 Series）。结果按日缓存。"""
    d = pd.Timestamp(date) if date is not None else None
    if d is not None and not refresh:
        f = LIVE / f"weights_db_{d:%Y%m%d}.csv"
        if f.exists():
            t = pd.read_csv(f)
            if len(t):
                return t.set_index("sleeve")["w"].astype(float).sort_values(ascending=False)
    R, P, caps = load_universe(caliber)
    if d is None:
        d = R.index.max()
    R = R.loc[:d].tail(tail)
    P = P.loc[:d].tail(tail)
    d = R.index.max()

    state = load_state_panel(str((d - pd.Timedelta(days=400)).date()))
    state = state[state["date"] <= d]
    fc = forecast(d, state, use_model=use_model)
    if fc.empty:
        print(f"[W] {d.date()} 没有波动率预测，退回朴素续延")
        fc = forecast(d, state, use_model=False)

    import integrated.backtest as B          # 复用研究侧配权逻辑
    W = B.build_weights(R, P, state, fc, step=1, **W_KW)
    if W.empty:
        return pd.Series(dtype=float)
    w = W.loc[W.index.max()]
    w = w[w > 0].sort_values(ascending=False)
    return w


def build_frame(dates: list[pd.Timestamp], caliber: str = "exec") -> pd.DataFrame:
    """批量算 W（回放对比用）：一次算好全部日期，避免重复加载。"""
    R, P, caps = load_universe(caliber)
    state = load_state_panel("2021-01-01")
    import integrated.backtest as B
    rows = {}
    for d in dates:
        hist = R.loc[:d].tail(TAIL)
        if len(hist) < 60:
            continue
        ph = P.loc[:d].tail(TAIL)
        fc = forecast(d, state.loc[state["date"] <= d])
        if fc.empty:
            continue
        W = B.build_weights(hist, ph, state[state["date"] <= d], fc, step=1, **W_KW)
        if W.empty:
            continue
        rows[d] = W.loc[W.index.max()]
    return pd.DataFrame(rows).T.fillna(0.0)


def allocate(signals: pd.DataFrame, date=None, normalize: bool = True,
             refresh: bool = False) -> pd.Series:
    """给「当日实际出现的信号」分配权重（把 W 落到可交易的那几张单上）。

    规则（自上而下，先命中先用）：
      1. 该 sleeve 在 W 里且 >0        → 直接用 W 的值
      2. 该品种在 W 里被选中（有别的 sleeve） → 用该品种被选中 sleeve 的**均值**
         （理由：W 的 sleeve 级选择建立在研究侧的 28 个 sleeve 上，与今天的门控
           不完全同构；品种级"要不要卖这个品种的波动"才是稳健的那部分信息）
      3. 品种没被选中                 → 权重 0（当天不做）

    normalize=True 时把结果归一到 1（与研究侧在卖方 sleeve 内部归一的处理一致），
    这样总保证金预算 600 万是被这些信号分摊，而不是每个信号各拿 600 万。
    """
    R, P, caps = load_universe("exec")
    d = pd.Timestamp(date) if date is not None else None
    w = build(d, refresh=refresh)
    if w.empty:
        return pd.Series(dtype=float)
    prod_w = w.groupby(w.index.str.split("|").str[0]).mean()
    out = {}
    for r in signals.itertuples(index=False):
        key = f"{str(r.product).upper()}|{r.sleeve}"
        prod = str(r.product).upper()
        if key in w.index and w[key] > 0:
            out[key] = float(w[key])
        elif prod in prod_w.index:
            out[key] = float(prod_w[prod])
        else:
            out[key] = 0.0
    s = pd.Series(out, dtype=float)
    if normalize and s.sum() > 0:
        s = s / s.sum()
    return s


def research_weights() -> pd.DataFrame:
    f = pickle.load(open(C.ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    return f["W"].astype(float).sort_index()


# ------------------------------------------------------------------ 组合口径
def portfolio_pnl(R: pd.DataFrame, W: pd.DataFrame, budget: float = EQUITY) -> pd.Series:
    """W 在 t 日收盘决定、t+1 生效（与研究 run() 一致）。"""
    dates = R.index
    Wd = W.reindex(dates, method="ffill").fillna(0.0)
    Wp = Wd.shift(1).fillna(0.0)
    common = [c for c in R.columns if c in Wp.columns]
    return (budget * (Wp[common] * R[common]).sum(axis=1)).rename("pnl")


def _perf(x: pd.Series) -> dict:
    x = x.dropna()
    if x.empty:
        return {}
    eq = EQUITY + x.cumsum()
    r = x / eq.shift(1).fillna(EQUITY)
    n = len(x)
    ann = (eq.iloc[-1] / EQUITY) ** (ANN / n) - 1
    dd = float((eq / eq.cummax() - 1).min())
    sd = float(r.std())
    return dict(days=n, ann=float(ann), vol=float(sd * np.sqrt(ANN)),
                sharpe=float(r.mean() / sd * np.sqrt(ANN)) if sd else np.nan,
                dd=dd, calmar=float(ann / abs(dd)) if dd < 0 else np.nan)


# ------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="db 版推荐权重 W")
    ap.add_argument("--date", default=None)
    ap.add_argument("--caliber", default="exec", choices=["exec", "research"])
    ap.add_argument("--naive-fc", action="store_true", help="不用 TimesFM，用朴素续延（调试）")
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--validate", action="store_true", help="回放对比 db W / 研究 W / 等权")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--step", type=int, default=21, help="回放每隔几个交易日算一次 W")
    args = ap.parse_args()

    if args.validate:
        R, P, caps = load_universe(args.caliber)
        idx = [d for d in R.index if d >= pd.Timestamp(args.start)][:: args.step]
        print(f"[W] 回放 {len(idx)} 个权重日（{args.start} 起，每 {args.step} 个交易日）...")
        Wdb = build_frame(idx, args.caliber)
        Wr = research_weights()
        print(f"[W] db W: {Wdb.shape}, 研究 W: {Wr.shape}")

        # 覆盖率与一致性
        common_dates = [d for d in Wdb.index if d in Wr.index]
        rows = []
        for d in common_dates:
            a, b = Wdb.loc[d], Wr.loc[d]
            nz_a, nz_b = set(a[a > 0].index), set(b[b > 0].index)
            rows.append(dict(date=d, n_db=len(nz_a), n_ref=len(nz_b),
                             overlap=len(nz_a & nz_b),
                             jaccard=len(nz_a & nz_b) / max(1, len(nz_a | nz_b))))
        cov = pd.DataFrame(rows)
        cov.to_csv(OUT / "weights_validate_coverage.csv", index=False, encoding="utf-8-sig")
        print(f"  db W 平均选 {cov['n_db'].mean():.1f} 个 / 研究 {cov['n_ref'].mean():.1f} 个，"
              f"重叠 Jaccard 中位 {cov['jaccard'].median():.2f}")

        # 组合对比
        res = []
        for name, W in [("db W", Wdb), ("研究 W（final_system）", Wr),
                        ("等权(全体 sleeve)", _equal_weight(R, Wdb.index))]:
            p = portfolio_pnl(R, W)
            q = _perf(p.loc[args.start:])
            res.append(dict(方案=name, **q))
        df = pd.DataFrame(res)
        df.to_csv(OUT / "weights_validate_perf.csv", index=False, encoding="utf-8-sig")
        show = df.copy()
        for c in ("ann", "vol", "dd"):
            show[c] = show[c].map(lambda x: f"{x * 100:.2f}%")
        show["sharpe"] = show["sharpe"].round(2)
        show["calmar"] = show["calmar"].round(2)
        print(show.to_string(index=False))
        print(f"-> {OUT / 'weights_validate_perf.csv'}")
        return

    w = build(args.date, args.caliber, use_model=not args.naive_fc)
    if w.empty:
        print("[W] 没有权重（数据不足或被门控全否）")
        return
    d = pd.Timestamp(args.date) if args.date else None
    tag = (d or pd.Timestamp.today()).strftime("%Y%m%d")
    out = LIVE / f"weights_db_{tag}.csv"
    w.rename("w").reset_index().rename(columns={"index": "sleeve"}) \
        .to_csv(out, index=False, encoding="utf-8-sig")
    tbl = pd.DataFrame({"sleeve": w.index, "w": w.values})
    tbl["prod"] = tbl["sleeve"].str.split("|").str[0]
    tbl["sid"] = tbl["sleeve"].str.split("|").str[1]
    tbl["short_vol"] = tbl["sid"].isin(SHORT_SIDS)
    print(f"[W] {tag} 共 {len(tbl)} 个 sleeve 有权重（合计 {w.sum():.3f}）")
    print(tbl.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if args.explain:
        print(f"\n卖方 sleeve 权重和 = {tbl.loc[tbl['short_vol'], 'w'].sum():.3f}"
              f"（研究口径组合里卖方占 50% 资金权重）")
        print(f"品种数 = {tbl['prod'].nunique()}")
    print(f"-> {out}")


def _equal_weight(R: pd.DataFrame, dates) -> pd.DataFrame:
    """等权基准：每个 sleeve 固定 1/N（用来判断 db W 是不是真的比瞎配好）。"""
    cols = [c for c in R.columns if R[c].std() > 0]
    W = pd.DataFrame(0.0, index=pd.DatetimeIndex(dates), columns=cols)
    W[:] = 1.0 / max(len(cols), 1)
    return W


if __name__ == "__main__":
    main()
