"""幸存者偏差复核：把「回测里偷偷活下来的股票」找出来量化（2026-12-05）。

问题
    股票池如果用「今天还在的股票」倒推历史，回测会白捡一部分收益（退市的、被并购的、长期停牌的都消失了）。
    我们现在的 cs 腿用的是 `rebal.parquet`（中证1000 **时点成分**，2022-08 起），理论上没有偏差；
    但 2020 年以前没有成分股，任何往前扩的回测都会踩坑。

做了什么
    1. 用 Tushare 的股票列表（L/D/P）数出**已退市**的股票，看它们进了哪些池子；
    2. 构造两个 2010-2019 的股票池，跑同一个因子（低波动 1/σ20、20 日反转），比收益差距：
         · 时点代理池（PIT）：每个月底按**当时市值**排名取中证1000 规模带（第 300~1300 名），无未来信息
         · 事后池（HL）：用 **2026 年的市值**倒推，只保留「活到今天且够大」的股票 —— 这就是常见的数据偏差
    3. 给出偏差量级（pp/年），并说明现有 cs 腿是否受影响。

产出
    cs1000/out/survivorship.json
用法：python -X utf8 -m cs1000.survivorship
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "cs1000" / "out"
ANN = 244


def say(*a):
    print(*a, flush=True)


def load_basic() -> pd.DataFrame:
    f = BASE / "db/raw/ts_stock_basic.parquet"
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_parquet(f)
    d["code"] = d["ts_code"].astype(str).str[:6]
    return d


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 24:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    return dict(cagr=round(cagr * 100, 2), vol=round(float(r.std() * np.sqrt(12)) * 100, 2),
                mdd=round(mdd * 100, 2),
                calmar=round(cagr * 100 / abs(mdd * 100), 2) if mdd < 0 else np.nan, months=len(r))


def main() -> None:
    basic = load_basic()
    close = pd.read_parquet(OUT / "close_hfq_long.parquet")
    mcap = pd.read_parquet(OUT / "mcap_long.parquet")
    close = close.reindex(columns=[c for c in close.columns])
    say(f"[data] 价格 {close.shape} / 市值 {mcap.shape}")

    rebal = pd.read_parquet(OUT / "rebal.parquet")
    rebal_codes = set(rebal["code"].astype(str).str[:6].unique())
    delisted = set()
    if len(basic):
        delisted = set(basic.loc[basic.get("list_status") == "D", "code"])
        say(f"[basic] 股票列表 {len(basic)}（L/P/D），已退市 {len(delisted)} 只")

    # 1) 池子里有多少「后来退市」的
    miss_col = [c for c in rebal_codes if c not in close.columns]
    info = dict(
        n_delisted=len(delisted),
        close_has_delisted=len([c for c in delisted if c in close.columns]),
        rebal_codes=len(rebal_codes),
        rebal_delisted=len(rebal_codes & delisted),
        rebal_missing_in_close=len(miss_col),
        close_codes=close.shape[1],
    )
    say(f"[池子] rebal 时点成分 {info['rebal_codes']} 个，其中已退市 {info['rebal_delisted']} 个；"
        f"价格表里能查到退市股 {info['close_has_delisted']} 个")

    # 2) 两个池子跑同一个因子
    lr = np.log(close.where(close > 0))
    ret = lr.diff()
    rv20 = ret.rolling(20, min_periods=15).std()
    rev20 = -(close / close.shift(20) - 1)          # 低者买（反转）
    fwd1m = lr.shift(-20) - lr                       # 约一个月前瞻
    marks = pd.Series(close.index).groupby(pd.Series(close.index).dt.to_period("M")).max().tolist()

    # 事后池：用 2026 年末市值排前 1300，再取 300~1300 带（“活到现在且够大”）
    last_mcap = mcap.ffill().iloc[-1].dropna().sort_values(ascending=False)
    hl_all = set(last_mcap.index[300:1300])

    out = {}
    for label, lo_yr, hi_yr in (("2010-2019", 2010, 2019), ("2020-2026", 2020, 2026)):
        rows = {}
        for fac, fmat in (("低波动 1/σ20", -rv20), ("20日反转", rev20)):
            for pool in ("PIT 时点代理", "HL 事后池"):
                m_ret = []
                for d in marks:
                    if not (lo_yr <= d.year <= hi_yr):
                        continue
                    mc = mcap.loc[d].dropna()
                    alive = mc.index.intersection(close.columns)
                    if len(alive) < 400:
                        continue
                    rank = mc.reindex(alive).rank(ascending=False)
                    if pool == "PIT 时点代理":
                        uni = rank[(rank > 300) & (rank <= 1300)].index
                    else:
                        uni = [c for c in alive if c in hl_all]
                    s = fmat.loc[d].reindex(uni).dropna()
                    f = fwd1m.loc[d].reindex(uni).dropna()
                    both = s.index.intersection(f.index)
                    if len(both) < 200:
                        continue
                    k = max(50, int(round(len(both) * 0.3)))
                    sel = s.reindex(both).nlargest(k).index
                    m_ret.append((d, float(f.reindex(sel).mean() - f.reindex(both).mean()),
                                  float(f.reindex(both).mean())))
                if not m_ret:
                    continue
                R = pd.DataFrame(m_ret, columns=["date", "alpha", "universe"]).set_index("date")
                rows[f"{fac} · {pool}"] = dict(
                    alpha_bp=round(float(R["alpha"].mean()) * 1e4, 1),
                    alpha_t=round(float(R["alpha"].mean() / R["alpha"].std(ddof=1) * np.sqrt(len(R))), 2),
                    universe_m=round(float(R["universe"].mean()) * 100, 2),
                    months=len(R))
                say(f"  [{label}] {fac} · {pool}: 月超额 {rows[f'{fac} · {pool}']['alpha_bp']}bp "
                    f"t={rows[f'{fac} · {pool}']['alpha_t']} 池子月收益 "
                    f"{rows[f'{fac} · {pool}']['universe_m']}%")
        # 偏差 = 事后池 − 时点池（同一因子）
        for fac in ("低波动 1/σ20", "20日反转"):
            a, b = rows.get(f"{fac} · PIT 时点代理"), rows.get(f"{fac} · HL 事后池")
            if a and b:
                rows[f"{fac} · 偏差"] = dict(d_alpha_bp=round(b["alpha_bp"] - a["alpha_bp"], 1),
                                            annualized_pp=round((b["alpha_bp"] - a["alpha_bp"]) * 12 / 100, 2))
                say(f"  [{label}] {fac}: 事后池比时点池 每月高 {rows[f'{fac} · 偏差']['d_alpha_bp']}bp "
                    f"= 年化 {rows[f'{fac} · 偏差']['annualized_pp']}pp")
        out[label] = rows

    (OUT / "survivorship.json").write_text(
        json.dumps(dict(pool=info, windows=out), ensure_ascii=False, indent=1), "utf-8")
    say(f"-> {OUT/'survivorship.json'}")


if __name__ == "__main__":
    main()
