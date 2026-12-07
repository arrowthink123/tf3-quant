"""TimesFM 3.0 phase-2 shared helpers (experiments A / B / C).

一切共用件：模型装载、批量推理、AR(1)、指标汇总、配对 z 检验、商品链构建。
"""
import json
import os
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(BASE, "hf_cache"))
OUT = os.path.join(BASE, "outputs")
HFCACHE = os.path.join(BASE, "hf_cache")
CHUNK = 8
LOCAL_SAFETENSORS = os.path.join(
    HFCACHE, "models--google--timesfm-3.0-pytorch", "snapshots",
    "43046b85ec22d584a13f8098c2ed39c889e129c2", "model.safetensors",
)
GQ = r"D:\gamma_quant\data"
ODH = r"D:\duanxian\out\odh"


def say(m=""):
    print(m, flush=True)


_models = {}


def get_model(local=False, **over):
    """按配置缓存模型实例（CPU 上装载一次约 20~30 秒）。"""
    key = (local, json.dumps(over, sort_keys=True, default=str))
    if key not in _models:
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        cfg = ModelConfig(
            checkpoint_path=LOCAL_SAFETENSORS if local else "google/timesfm-3.0-pytorch",
            per_core_batch_size=CHUNK, device="cpu", cache_dir=HFCACHE, **over,
        )
        _models[key] = TimesFM3Evaluator(cfg)
    return _models[key]


def predict(model, ctxs, po=None, pf=None, horizon=5):
    """批量推理 -> (preds, lo10, hi90)；多变量上下文只取第一维（目标）。"""
    outs, n = [], len(ctxs)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        outs.extend(model.predict_batch(
            ctxs[s:e], horizon=horizon,
            past_only_covariates=None if po is None else po[s:e],
            past_future_covariates=None if pf is None else pf[s:e],
            return_quantiles=True,
        ))
    preds, los, his = [], [], []
    for o in outs:
        f = np.asarray(o.forecast, dtype=np.float64)
        preds.append(f[0] if f.ndim > 1 else f)
        q = o.quantiles
        if q is None:
            los.append(None)
            his.append(None)
        else:
            q = np.asarray(q, dtype=np.float64)
            if q.ndim == 3:      # (k, H, nq)
                q = q[0]
            los.append(q[:, 0])
            his.append(q[:, -1])
    return preds, los, his


def ar1_forecast(ctx, horizon):
    x = np.asarray(ctx, np.float64)
    X = np.c_[np.ones(len(x) - 1), x[:-1]]
    coef, *_ = np.linalg.lstsq(X, x[1:], rcond=None)
    v = x[-1]
    out = []
    for _ in range(horizon):
        v = coef[0] + coef[1] * v
        out.append(v)
    return np.array(out)


def build_ctx(Z, origins, ctx_len):
    """Z: (T,) 单变量 或 (T,k) 多变量 -> 上下文列表。"""
    Z = np.asarray(Z)
    out = []
    for i in origins:
        s = i - ctx_len + 1
        if s < 0:
            raise ValueError(f"origin {i} has no full context of {ctx_len} bars")
        if Z.ndim == 1:
            out.append(Z[s:i + 1].astype(np.float32))
        else:
            out.append(Z[s:i + 1].T.astype(np.float32))
    return out


def build_cov(A, origins, ctx_len, extra=0):
    """A: (T,k) 协变量 -> 每个 origin 的 (k, ctx_len+extra) 切片。"""
    A = np.asarray(A, np.float32)
    out = []
    for i in origins:
        s = i - ctx_len + 1
        if s < 0:
            raise ValueError(f"origin {i} has no full context of {ctx_len} bars")
        out.append(A[s:i + 1 + extra].T.copy())
    return out


def origins_from(n, ctx, horizon, count, step):
    i0 = n - horizon - step * (count - 1)
    idx = list(range(i0, n - horizon, step))
    return [i for i in idx if i - ctx + 1 >= 0]


def score(rows, horizons, variant_names, base_key, keys, label="", unit="pts"):
    """rows -> DataFrame；打印汇总表 + 与 base 的配对 z。"""
    R = pd.DataFrame(rows)
    say("")
    for h in horizons:
        g = R[R.horizon == h]
        b = g[g.variant == base_key].mae.mean()
        say("-" * 92)
        say(f"{label}HORIZON {h}   (n={g.origin.nunique()} origins, base={base_key})")
        say(f"{'variant':<30}{'MAE':>10}{'bias':>9}{'MAPE%':>8}{'vsBase':>9}{'dir%':>7}{'cov80':>8}{'pathCorr':>10}")
        for vk, vn in variant_names:
            q = g[g.variant == vk]
            if not len(q):
                continue
            dh = q.dir_hit[q.dir_hit >= 0] if "dir_hit" in q else pd.Series(dtype=float)
            say(f"{vn:<30}{q.mae.mean():>10.4f}{q.bias.mean():>+9.4f}{q.mape.mean():>8.2f}"
                f"{(1 - q.mae.mean() / b) * 100:>8.0f}%"
                f"{(dh.mean() * 100 if len(dh) else float('nan')):>6.0f}%"
                f"{q.cov80.mean() * 100:>7.0f}%{q.path_corr.mean():>+10.3f}")
    say("")
    for h in horizons:
        piv = R[R.horizon == h].pivot_table(index="origin", columns="variant", values="mae")
        for vk, vn in variant_names:
            if vk == base_key or vk not in piv or base_key not in piv:
                continue
            d = (piv[base_key] - piv[vk]).dropna()
            if len(d) < 3:
                continue
            se = d.std(ddof=1) / np.sqrt(len(d))
            say(f"  h={h:<3} {vk:<12} vs {base_key:<10} {d.mean():+9.4f} {unit:>6}  "
                f"se {se:7.4f}  z {d.mean() / se:+6.2f}  ({(d > 0).mean() * 100:.0f}% better)")
    return R


def paired_z(df, base_key, vk, h, col="mae", by="origin"):
    piv = df[df.horizon == h].pivot_table(index=by, columns="variant", values=col)
    if base_key not in piv or vk not in piv:
        return None
    d = (piv[base_key] - piv[vk]).dropna()
    if len(d) < 3:
        return None
    se = d.std(ddof=1) / np.sqrt(len(d))
    return dict(mean=float(d.mean()), se=float(se), z=float(d.mean() / se),
                hit=float((d > 0).mean()), n=int(len(d)))


# ------------------------------------------------------------------ 商品链
def load_commodity_chain(force=False):
    """从 D:\\duanxian\\out\\odh\\panel.parquet 构建每品种：前月/次月合约、比率调整价、
    以及期权侧聚合（ATM IV / 25d skew / OI / 成交量）。结果缓存成 parquet。"""
    cache = os.path.join(OUT, "commodity_chain.parquet")
    if os.path.exists(cache) and not force:
        return pd.read_parquet(cache)

    say("  [chain] reading panel.parquet (109 MB) ...")
    t0 = time.time()
    use = ["date", "prod", "expiry", "expiry_date", "dte", "Tau", "F",
           "cp", "delta", "iv", "oi", "vol"]
    d = pd.read_parquet(os.path.join(ODH, "panel.parquet"), columns=use)
    d["date"] = pd.to_datetime(d["date"])
    d["expiry_date"] = pd.to_datetime(d["expiry_date"])

    # --- 期货腿：每 (date, prod, expiry) 一行
    fu = (d.groupby(["date", "prod", "expiry", "expiry_date"], observed=True)
            .agg(F=("F", "median"), dte=("dte", "min")).reset_index())
    fu = fu[fu.F > 0].sort_values(["prod", "date", "expiry_date"])

    # --- 期权腿：近月合约聚合
    ad = d["delta"].abs()
    d["_atm"] = (ad - 0.5).abs() <= 0.12
    d["_p25"] = (d.cp == "P") & (d.delta <= -0.15) & (d.delta >= -0.40)
    d["_c25"] = (d.cp == "C") & (d.delta >= 0.15) & (d.delta <= 0.40)
    d["_ai"] = np.where(d._atm, d.iv, np.nan)
    d["_pi"] = np.where(d._p25, d.iv, np.nan)
    d["_ci"] = np.where(d._c25, d.iv, np.nan)
    near_dte = d.groupby(["date", "prod"], observed=True)["dte"].transform("min")
    dn = d[d.dte == near_dte]
    op = (dn.groupby(["date", "prod"], observed=True)
            .agg(iv_atm=("_ai", "mean"), iv_put25=("_pi", "mean"), iv_call25=("_ci", "mean"),
                 oi_sum=("oi", "sum"), vol_sum=("vol", "sum"), dte_opt=("dte", "min"))
            .reset_index())
    op["skew25"] = (op.iv_put25 - op.iv_call25) * 100
    say(f"  [chain] panel rows {len(d)} in {time.time() - t0:.0f}s")

    prods, rows = [], []
    for prod, g in fu.groupby("prod", observed=True):
        g = g.reset_index(drop=True)
        dates = g.date.drop_duplicates().to_numpy()
        recs = {}
        for dt, gd in g.groupby("date", observed=True):
            gd = gd[gd.dte >= 5].sort_values("expiry_date")
            if len(gd) < 2:
                continue
            recs[dt] = dict(exp1=gd.expiry.iloc[0], F1=gd.F.iloc[0], dte1=gd.dte.iloc[0],
                            exp2=gd.expiry.iloc[1], F2=gd.F.iloc[1], dte2=gd.dte.iloc[1])
        if len(recs) < 300:
            continue
        P = pd.DataFrame([dict(date=k, **v) for k, v in recs.items()]).sort_values("date")
        P = P.reset_index(drop=True)
        # 比率调整：换月日用「昨日次月价」做分母，剔除跨期跳空
        ret = np.zeros(len(P))
        for t in range(1, len(P)):
            if P.exp1.iloc[t] == P.exp1.iloc[t - 1]:
                den = P.F1.iloc[t - 1]
            elif P.exp1.iloc[t] == P.exp2.iloc[t - 1]:
                den = P.F2.iloc[t - 1]
            else:
                den = P.F1.iloc[t - 1]
            ret[t] = P.F1.iloc[t] / den - 1.0
        P["ret"] = ret
        P["adj_close"] = np.cumprod(1 + ret) * 1000.0
        P["ts_slope"] = (P.F1 / P.F2 - 1) * 100          # 跨期价差 %
        P["ts_ann"] = P.ts_slope * 365.0 / (P.dte2 - P.dte1).clip(lower=1)
        P["prod"] = prod
        prods.append(P)
        say(f"  [chain] {prod:<3} {len(P):5d} bars  {P.date.iloc[0].date()} -> {P.date.iloc[-1].date()}")
    C = pd.concat(prods, ignore_index=True).merge(op, on=["date", "prod"], how="left")
    C = C.sort_values(["prod", "date"]).reset_index(drop=True)
    os.makedirs(OUT, exist_ok=True)
    C.to_parquet(cache, index=False)
    say(f"  [chain] cached -> {cache}  ({len(C)} rows)")
    return C


def add_comm_features(C):
    """每品种的因果特征（只用截至 t 的信息）。"""
    out = []
    for prod, g in C.groupby("prod", observed=True):
        g = g.sort_values("date").copy()
        r = g.ret
        g["rv20"] = r.rolling(20).std() * np.sqrt(252) * 100
        g["abs_ret"] = r.abs() * 100
        g["mom20"] = (g.adj_close / g.adj_close.shift(20) - 1) * 100
        g["log_oi"] = np.log1p(g.oi_sum.fillna(0))
        g["log_vol"] = np.log1p(g.vol_sum.fillna(0))
        g["iv_pct"] = g.iv_atm * 100
        g["dte_d"] = g.dte1 / 30.0
        out.append(g)
    return pd.concat(out, ignore_index=True)


def load_iv_panel(force=False):
    """读 iv_panel 并清洗（原始数据里有负 IV、单日跳 100+ 波动率点的脏点）。

    规则：只保留 n_strikes >= 6 且 5 < IV(vol pt) < 80 的点；同一到期日内
    |日变化| > 20 波动率点的点置 NaN；再对每个到期日做线性插值（最多 3 日）。
    返回的 iv_atm 仍是小数（和原始一致），另加 iv_atm_pct。
    """
    cache = os.path.join(OUT, "iv_panel_clean.parquet")
    if os.path.exists(cache) and not force:
        return pd.read_parquet(cache)
    ivp = pd.read_parquet(os.path.join(GQ, "iv_panel.parquet"))
    ivp["date"] = pd.to_datetime(ivp["date"])
    ivp["expiry"] = pd.to_datetime(ivp["expiry"])
    n0 = len(ivp)
    pct = ivp["iv_atm"] * 100
    bad = (pct < 5) | (pct > 80) | (ivp["n_strikes"] < 6) | ivp["iv_atm"].isna()
    ivp.loc[bad, "iv_atm"] = np.nan
    ivp = ivp.sort_values(["expiry", "date"]).reset_index(drop=True)
    d = ivp.groupby("expiry", observed=True)["iv_atm"].diff().abs() * 100
    ivp.loc[d > 20, "iv_atm"] = np.nan
    g = ivp.groupby("expiry", observed=True)["iv_atm"]
    ivp["iv_atm"] = g.transform(lambda s: s.interpolate(limit=3, limit_direction="both"))
    ivp = ivp.sort_values(["date", "dte"]).reset_index(drop=True)
    ivp["iv_atm_pct"] = ivp["iv_atm"] * 100
    say(f"  [iv] cleaned: {n0} -> dropped {int(bad.sum())} absurd + "
        f"{int((d > 20).sum())} jumps, NaN left {int(ivp.iv_atm.isna().sum())}")
    ivp.to_parquet(cache, index=False)
    return ivp
