"""Ross Hook（罗斯钩子，Joe Ross）在商品期货分钟线上的实现 + 动量/速率因子挖掘

Ross Hook 规则（本项目采取的口径）
----------------------------------
多头（空头对称）：
1. **1-2-3 结构**：摆动低点 1 → 摆动高点 2 → 更高的低点 3（3 的低点高于 1）。
2. **突破点 2**：出现一个高于点 2 的摆动高点 → 这个高点就是 **钩子点（RH point）**。
3. **钩子低点**：RH 之后的回撤低点（要求高于点 1）→ 回撤不能破点 1。
4. **开仓**：价格再次上破钩子点 + 1 跳 → 买入（buy stop）。
5. **止损**：钩子低点 − 1 跳（空头为钩子高点 + 1 跳）。
6. **止盈**：R 倍数目标（entry ± rr×risk），或移动止损、或超时平仓。

因子（挖掘对象）
----------------
   mom_k   : 过去 k 根收益
   vel_k   : 收益 / (单根波动 × √k)  ——「速率」
   accel_k : 近 k 根收益 − 前 k 根收益
用法一：作为**过滤器**（钩子方向与因子同向才做）；
用法二：作为**开仓触发**（速率突破阈值入场，止损止盈仍按 Ross 的摆动/结构位）。

用法
----
    :: 基线：15m，R 倍数 2，最长持 48 根
    .venv\\Scripts\\python.exe -m shortterm.rosshook --period 15 --rr 2 --max-bars 48

    :: 扫描 R 倍数 / 持仓上限 / 成本
    .venv\\Scripts\\python.exe -m shortterm.rosshook --scan

    :: 因子过滤 + 因子触发
    .venv\\Scripts\\python.exe -m shortterm.rosshook --factors
"""
from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .data import load, specs, cost_bp

ROUND_TRIP_TICKS = 2.5


# ---------------------------------------------------------------- 结构识别
def zigzag(high: np.ndarray, low: np.ndarray, n: int = 2) -> list[tuple[str, int, float]]:
    """摆动点序列，强制高低交替。n = 左右各确认几根。"""
    res: list[tuple[str, int, float]] = []
    for i in range(n, len(high) - n):
        wh = high[i - n:i + n + 1]
        wl = low[i - n:i + n + 1]
        is_h = high[i] >= wh.max()
        is_l = low[i] <= wl.min()
        if is_h and is_l:
            continue  # 同时极值（窄幅单根），跳过
        if is_h:
            cand = ("H", i, float(high[i]))
        elif is_l:
            cand = ("L", i, float(low[i]))
        else:
            continue
        if res and res[-1][0] == cand[0]:
            if (cand[0] == "H" and cand[2] >= res[-1][2]) or \
               (cand[0] == "L" and cand[2] <= res[-1][2]):
                res[-1] = cand
        else:
            res.append(cand)
    return res


@dataclass
class Setup:
    symbol: str
    side: int                 # +1 多, -1 空
    p1: float
    p2: float
    rh: float                 # 钩子点（入场触发价）
    hook_low: float           # 钩子回撤极值 = 止损基准
    rh_idx: int               # 钩子点所在 bar
    hook_idx: int             # 钩子回撤极值所在 bar
    stop: float = 0.0
    entry_idx: int = -1
    entry: float = 0.0
    tp: float = 0.0


def find_setups(symbol: str, o: np.ndarray, h: np.ndarray, l: np.ndarray,
                tick: float, n: int = 2, max_wait: int = 30,
                rr: float = 2.0, min_bars_between_pivots: int = 2) -> list[Setup]:
    """在单个合约上找 Ross Hook 形态，并把入场点确定下来。

    ★ 无前视约束：摆动点 i 要等第 i+n 根收线才能确认。所以
      「钩子点」rh 在 rh_idx+n 才知道，「钩子低点」hook 在 hook_idx+n 才知道，
      入场只能从 hook_idx+n+1 根开始找。
    """
    piv = zigzag(h, l, n)
    out: list[Setup] = []
    N = len(h)
    for i in range(len(piv) - 2):
        k1, k2, k3 = piv[i], piv[i + 1], piv[i + 2]
        if (k1[0], k2[0], k3[0]) not in (("L", "H", "L"), ("H", "L", "H")):
            continue
        if k3[1] - k2[1] < min_bars_between_pivots or k2[1] - k1[1] < min_bars_between_pivots:
            continue
        if k1[0] == "L":  # 多头
            p1, p2, p3 = k1[2], k2[2], k3[2]
            if not (p3 > p1 and p2 > p3):
                continue
            # 找触发点 2 的摆动高点 = 钩子点
            j = i + 3
            rh = None
            while j < len(piv):
                if piv[j][0] == "H" and piv[j][2] > p2:
                    rh = piv[j]
                    break
                j += 1
            if rh is None or j + 1 >= len(piv):
                continue
            hi_p = piv[j + 1]
            if hi_p[0] != "L" or hi_p[2] <= p1:
                continue
            side, hook_low = 1, hi_p[2]
            stop = hook_low - tick
            if stop >= rh[2]:
                continue
        else:  # 空头
            p1, p2, p3 = k1[2], k2[2], k3[2]
            if not (p3 < p1 and p2 < p3):
                continue
            j = i + 3
            rh = None
            while j < len(piv):
                if piv[j][0] == "L" and piv[j][2] < p2:
                    rh = piv[j]
                    break
                j += 1
            if rh is None or j + 1 >= len(piv):
                continue
            lo_p = piv[j + 1]
            if lo_p[0] != "H" or lo_p[2] >= p1:
                continue
            side, hook_low = -1, lo_p[2]
            stop = hook_low + tick
            if stop <= rh[2]:
                continue

        # 两端的摆动点都要确认完，才能开始等突破（无前视）
        hook_low_idx = piv[j + 1][1]
        start = max(hook_low_idx, rh[1]) + n + 1
        entry_idx = -1
        for t in range(start, min(start + max_wait, N)):
            if side == 1:
                if l[t] <= stop:      # 还没触发就先破止损 → 形态作废
                    break
                trig = rh[2] + tick
                if o[t] > trig:       # 跳空越过触发价 → 按开盘价成交（更差）
                    entry_idx = t
                    break
                if h[t] > rh[2]:
                    entry_idx = t
                    break
            else:
                if h[t] >= stop:
                    break
                trig = rh[2] - tick
                if o[t] < trig:
                    entry_idx = t
                    break
                if l[t] < rh[2]:
                    entry_idx = t
                    break
        if entry_idx < 0:
            continue
        if side == 1:
            entry = max(rh[2] + tick, o[entry_idx]) if o[entry_idx] > rh[2] + tick else rh[2] + tick
        else:
            entry = min(rh[2] - tick, o[entry_idx]) if o[entry_idx] < rh[2] - tick else rh[2] - tick
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        tp = entry + side * rr * risk
        out.append(Setup(symbol=symbol, side=side, p1=p1, p2=p2, rh=float(rh[2]),
                         hook_low=float(hook_low), rh_idx=int(rh[1]),
                         hook_idx=int(hook_low_idx), stop=float(stop),
                         entry_idx=int(entry_idx), entry=float(entry), tp=float(tp)))
    return out


# ---------------------------------------------------------------- 因子
def features(close: np.ndarray, volume: np.ndarray, i: int, ks=(3, 6, 12)) -> dict:
    """用**入场前一根已收线**的数据算因子（无前视）。"""
    f: dict[str, float] = {}
    j = i - 1
    if j < 20:
        return f
    r1 = close[j] / close[j - 1] - 1 if close[j - 1] else np.nan
    sig1 = np.nanstd(np.diff(close[j - 20:j + 1]) / close[j - 20:j]) or np.nan
    for k in ks:
        if j - k < 0:
            continue
        mom = close[j] / close[j - k] - 1
        f[f"mom_{k}"] = mom
        vol_k = sig1 * np.sqrt(k)
        f[f"vel_{k}"] = mom / vol_k if vol_k and np.isfinite(vol_k) else np.nan
        if j - 2 * k >= 0:
            f[f"accel_{k}"] = mom - (close[j - k] / close[j - 2 * k] - 1)
    base = np.nanmean(volume[max(0, j - 20):j + 1])
    f["vratio"] = volume[j] / base if base else np.nan
    f["ret1"] = r1
    if j >= 60:  # 趋势过滤用：价格相对 60 根均线的偏离
        f["ma_gap"] = close[j] / np.nanmean(close[j - 59:j + 1]) - 1
    return f


# ---------------------------------------------------------------- 成交模拟
@dataclass
class Trade:
    symbol: str
    side: int
    entry_time: pd.Timestamp
    entry: float
    stop: float
    tp: float
    exit_time: pd.Timestamp = None
    exit: float = np.nan
    reason: str = ""
    bars: int = 0
    r: float = np.nan
    gross_bp: float = np.nan
    net_bp: float = np.nan
    cost: float = np.nan
    feats: dict = field(default_factory=dict)


def simulate(bars: pd.DataFrame, st: Setup, tick: float, rr: float,
             max_bars: int = 48, trail_r: float | None = None,
             flat_session: bool = False, cost_ticks: float = ROUND_TRIP_TICKS) -> Trade | None:
    """从入场 bar 开始逐根推进，止损优先（保守口径）。"""
    o = bars["open"].to_numpy()
    h = bars["high"].to_numpy()
    l = bars["low"].to_numpy()
    c = bars["close"].to_numpy()
    dt = bars["datetime"].to_numpy()
    N = len(c)
    i0 = st.entry_idx
    if i0 >= N - 1:
        return None
    side, entry, stop, tp = st.side, st.entry, st.stop, st.tp
    exit_i, exit_px, reason = None, np.nan, "timeout"
    risk0 = abs(entry - stop)
    hi_run, lo_run = entry, entry
    for t in range(i0, min(i0 + max_bars + 1, N)):
        # 先判止损（同一根内保守：先亏后赚）
        if side == 1:
            if l[t] <= stop:
                exit_i, exit_px, reason = t, stop, "stop"
                break
            if h[t] >= tp:
                exit_i, exit_px, reason = t, tp, "target"
                break
        else:
            if h[t] >= stop:
                exit_i, exit_px, reason = t, stop, "stop"
                break
            if l[t] <= tp:
                exit_i, exit_px, reason = t, tp, "target"
                break
        hi_run = max(hi_run, h[t])
        lo_run = min(lo_run, l[t])
        if trail_r:  # 移动止损：盈利超过 trail_r 倍风险后，把止损推到 entry + 1R 等
            if side == 1 and (hi_run - entry) >= trail_r * risk0:
                stop = max(stop, hi_run - risk0)
            if side == -1 and (entry - lo_run) >= trail_r * risk0:
                stop = min(stop, lo_run + risk0)
        if flat_session and t + 1 < N:
            gap = (pd.Timestamp(dt[t + 1]) - pd.Timestamp(dt[t])).total_seconds()
            if gap > 1800:  # 超过 30 分钟 = 收市
                exit_i, exit_px, reason = t, c[t], "session"
                break
    if exit_i is None:
        exit_i = min(i0 + max_bars, N - 1)
        exit_px, reason = c[exit_i], "timeout"
    cb = float(cost_bp(np.array([entry]), tick, cost_ticks)[0])
    gross = side * (exit_px / entry - 1) * 1e4
    r_gross = side * (exit_px - entry) / risk0
    return Trade(symbol=st.symbol, side=side,
                 entry_time=pd.Timestamp(dt[i0]), entry=entry, stop=st.stop, tp=st.tp,
                 exit_time=pd.Timestamp(dt[exit_i]), exit=float(exit_px), reason=reason,
                 bars=exit_i - i0 + 1, r=r_gross, gross_bp=gross,
                 net_bp=gross - cb, cost=cb)


def backtest(bars: pd.DataFrame, tick: float, rr: float, max_bars: int = 48,
             n_pivot: int = 2, max_wait: int = 30, trail_r: float | None = None,
             flat_session: bool = False, cost_ticks: float = ROUND_TRIP_TICKS,
             allow_overlap: bool = False) -> pd.DataFrame:
    """单合约回测。默认不允许同一时间持仓重叠。"""
    setups = find_setups(bars["symbol"].iloc[0], bars["open"].to_numpy(),
                         bars["high"].to_numpy(), bars["low"].to_numpy(),
                         tick, n=n_pivot, max_wait=max_wait, rr=rr)
    trades: list[Trade] = []
    last_exit = -1
    for st in setups:
        if not allow_overlap and st.entry_idx <= last_exit:
            continue
        tr = simulate(bars, st, tick, rr, max_bars=max_bars, trail_r=trail_r,
                      flat_session=flat_session, cost_ticks=cost_ticks)
        if tr is None:
            continue
        tr.feats = features(bars["close"].to_numpy(), bars["volume"].to_numpy().astype(float),
                            st.entry_idx)
        trades.append(tr)
        last_exit = int(np.searchsorted(bars["datetime"].to_numpy(), tr.exit_time.to_datetime64()))
    if not trades:
        return pd.DataFrame()
    d = pd.DataFrame([{**asdict(t), **{f"f_{k}": v for k, v in t.feats.items()}}
                      for t in trades])
    d["prod"] = d["symbol"].str.replace(r"\d+$", "", regex=True)
    return d


def run_all(period: int, **kw) -> pd.DataFrame:
    d = load(period)
    _, tick_s, _ = specs()
    out = []
    for sym, g in d.groupby("symbol"):
        tick = tick_s.get(sym.rstrip("0123456789"))
        if tick is None or not np.isfinite(tick):
            continue
        g = g.sort_values("datetime").reset_index(drop=True)
        t = backtest(g, float(tick), **kw)
        if len(t):
            out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---------------------------------------------------------------- 因子触发（Ross 式止损）

def factor_entry_trades(bars: pd.DataFrame, tick: float, k: int, thr: float,
                        rr: float = 2.0, max_bars: int = 24, swing_n: int = 5,
                        trail_r: float | None = None,
                        cost_ticks: float = ROUND_TRIP_TICKS) -> pd.DataFrame:
    """速率突破入场，止损止盈仍按 Ross 的结构位：

    - 信号：`vel_k` 上穿 +thr（做多）/ 下穿 −thr（做空），只在跨越那一下开仓；
    - 入场：下一根开盘价（不能用当根收盘，避免前视）；
    - 止损：近 `swing_n` 根的摆动低点 − 1 跳（多头）/ 摆动高点 + 1 跳（空头）；
    - 止盈：entry ± rr×risk；可选移动止损（赚到 trail_r×R 后把止损移到 hi−1R）。
    """
    o = bars["open"].to_numpy(float)
    h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float)
    c = bars["close"].to_numpy(float)
    v = bars["volume"].to_numpy(float)
    dt = bars["datetime"].to_numpy()
    N = len(c)
    r1 = np.diff(c, prepend=c[0]) / np.where(c == 0, np.nan, c)
    out = []
    last_exit = -1
    for j in range(max(30, k + 2), N - 1):
        if j <= last_exit:
            continue
        sd = np.nanstd(r1[j - k + 1:j + 1])
        if not np.isfinite(sd) or sd <= 0:
            continue
        vel = (c[j] / c[j - k] - 1) / (sd * np.sqrt(k))
        sd_prev = np.nanstd(r1[j - k:j])
        if not np.isfinite(sd_prev) or sd_prev <= 0:
            continue
        vel_prev = (c[j - 1] / c[j - 1 - k] - 1) / (sd_prev * np.sqrt(k)) if j - 1 - k >= 0 else 0.0
        side = 0
        if vel > thr and vel_prev <= thr:
            side = 1
        elif vel < -thr and vel_prev >= -thr:
            side = -1
        if side == 0:
            continue
        lo = np.min(l[max(0, j - swing_n + 1):j + 1])
        hi = np.max(h[max(0, j - swing_n + 1):j + 1])
        entry = o[j + 1]
        stop = (lo - tick) if side == 1 else (hi + tick)
        if side == 1 and stop >= entry:
            continue
        if side == -1 and stop <= entry:
            continue
        risk = abs(entry - stop)
        if risk <= 0 or risk / entry > 0.03:   # 风险 >3% 不要（避免异常形态）
            continue
        tp = entry + side * rr * risk
        exit_i, exit_px, reason = None, np.nan, "timeout"
        cur_stop = stop
        hi_run, lo_run = entry, entry
        for t in range(j + 1, min(j + 1 + max_bars, N)):
            if side == 1:
                if l[t] <= cur_stop:
                    exit_i, exit_px, reason = t, cur_stop, "stop"
                    break
                if h[t] >= tp:
                    exit_i, exit_px, reason = t, tp, "target"
                    break
            else:
                if h[t] >= cur_stop:
                    exit_i, exit_px, reason = t, cur_stop, "stop"
                    break
                if l[t] <= tp:
                    exit_i, exit_px, reason = t, tp, "target"
                    break
            hi_run = max(hi_run, h[t])
            lo_run = min(lo_run, l[t])
            if trail_r:
                if side == 1 and (hi_run - entry) >= trail_r * risk:
                    cur_stop = max(cur_stop, hi_run - risk)
                if side == -1 and (entry - lo_run) >= trail_r * risk:
                    cur_stop = min(cur_stop, lo_run + risk)
        if exit_i is None:
            exit_i = min(j + max_bars, N - 1)
            exit_px, reason = c[exit_i], "timeout"
        cb = float(cost_bp(np.array([entry]), tick, cost_ticks)[0])
        gross = side * (exit_px / entry - 1) * 1e4
        feats = features(c, v, j + 1, ks=(k,))
        out.append(dict(symbol=bars["symbol"].iloc[0], side=side,
                        entry_time=pd.Timestamp(dt[j + 1]), entry=entry, stop=stop, tp=tp,
                        exit_time=pd.Timestamp(dt[exit_i]), exit=float(exit_px), reason=reason,
                        bars=exit_i - j, r=side * (exit_px - entry) / risk, gross_bp=gross,
                        net_bp=gross - cb, cost=cb,
                        **{f"f_{a}": b for a, b in feats.items()}))
        last_exit = exit_i
    return pd.DataFrame(out)


def factor_entry_all(period: int, k: int, thr: float, **kw) -> pd.DataFrame:
    d = load(period)
    _, tick_s, _ = specs()
    out = []
    for sym, g in d.groupby("symbol"):
        tick = tick_s.get(sym.rstrip("0123456789"))
        if tick is None or not np.isfinite(tick):
            continue
        g = g.sort_values("datetime").reset_index(drop=True)
        t = factor_entry_trades(g, float(tick), k=k, thr=thr, **kw)
        if len(t):
            out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---------------------------------------------------------------- 统计
def stats(tr: pd.DataFrame, cut: pd.Timestamp | None = None) -> dict:
    if len(tr) == 0:
        return {}
    x = tr.dropna(subset=["net_bp"])
    n = len(x)
    per_sym = x.groupby("symbol")["net_bp"].mean()
    out = {
        "笔数": n,
        "合约数": x.symbol.nunique(),
        "胜率": round(float((x.r > 0).mean()), 3),
        "R均值": round(float(x.r.mean()), 3),
        "R中位": round(float(x.r.median()), 3),
        "净bp/笔": round(float(x.net_bp.mean()), 2),
        "净bp中位": round(float(x.net_bp.median()), 2),
        "正合约%": round(float(100 * (per_sym > 0).mean()), 1),
        "t(合约间)": round(float(per_sym.mean() / per_sym.std(ddof=1) * np.sqrt(len(per_sym))), 2)
        if len(per_sym) > 2 and per_sym.std(ddof=1) > 0 else np.nan,
        "t(笔间)": round(float(x.net_bp.mean() / x.net_bp.std(ddof=1) * np.sqrt(n)), 2)
        if x.net_bp.std(ddof=1) > 0 else np.nan,
        "平均持仓bar": round(float(x.bars.mean()), 1),
        "止盈占比": round(float((x.reason == "target").mean()), 3),
        "止损占比": round(float((x.reason == "stop").mean(), ), 3),
        "时间/时段平": round(float((x.reason.isin(["timeout", "session"])).mean()), 3),
    }
    if cut is not None:
        for seg, m in (("IS", x.entry_time <= cut), ("OOS", x.entry_time > cut)):
            s = x[m]
            if len(s) < 10:
                continue
            ps = s.groupby("symbol")["net_bp"].mean()
            out[f"{seg}笔"] = len(s)
            out[f"{seg}净bp"] = round(float(s.net_bp.mean()), 2)
            out[f"{seg}R"] = round(float(s.r.mean()), 3)
            out[f"{seg}正合约%"] = round(float(100 * (ps > 0).mean()), 1)
    return out


def split_cut(tr: pd.DataFrame, frac: float = 0.65) -> pd.Timestamp:
    days = sorted(tr.entry_time.dt.date.unique())
    return pd.Timestamp(days[int(len(days) * frac)])


# ---------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=int, default=15)
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--max-bars", type=int, default=48)
    ap.add_argument("--n-pivot", type=int, default=2)
    ap.add_argument("--max-wait", type=int, default=30)
    ap.add_argument("--trail", type=float, default=None)
    ap.add_argument("--flat-session", action="store_true")
    ap.add_argument("--cost", type=float, default=ROUND_TRIP_TICKS)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--factors", action="store_true")
    ap.add_argument("--factor-entry", action="store_true",
                    help="速率突破入场 + Ross 式结构止损/止盈")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    pd.set_option("display.width", 220)

    if args.scan:
        rows = []
        for per, rr, mb in itertools.product((5, 15), (1, 1.5, 2, 3), (12, 24, 48)):
            tr = run_all(per, rr=rr, max_bars=mb, n_pivot=args.n_pivot,
                         max_wait=args.max_wait, cost_ticks=args.cost)
            if not len(tr):
                continue
            cut = split_cut(tr)
            s = stats(tr, cut)
            s.update({"period": per, "rr": rr, "max_bars": mb})
            rows.append(s)
        r = pd.DataFrame(rows)
        cols = ["period", "rr", "max_bars", "笔数", "胜率", "R均值", "净bp/笔",
                "正合约%", "t(合约间)", "IS净bp", "OOS净bp", "IS正合约%", "OOS正合约%"]
        print(r[cols].to_string(index=False))
        if args.out:
            r.to_csv(args.out, index=False, encoding="utf-8-sig")
        return

    if args.factor_entry:
        print("\n=== 速率突破入场 + Ross 结构止损（IS/OOS）===")
        rows = []
        for k, thr in itertools.product((3, 6, 12), (0.0, 1.0, 1.5, 2.0)):
            for rr, mb, tr in itertools.product((1.0, 2.0, 3.0), (12, 24), (None, 1.0)):
                t = factor_entry_all(args.period, k=k, thr=thr, rr=rr, max_bars=mb,
                                     swing_n=5, trail_r=tr, cost_ticks=args.cost)
                if len(t) < 50:
                    continue
                cut = split_cut(t)
                s = stats(t, cut)
                s.update({"k": k, "thr": thr, "rr": rr, "max_bars": mb,
                          "trail": str(tr)})
                rows.append(s)
        f = pd.DataFrame(rows)
        cols = ["k", "thr", "rr", "max_bars", "trail", "笔数", "胜率", "R均值",
                "净bp/笔", "正合约%", "t(合约间)", "IS净bp", "OOS净bp",
                "IS正合约%", "OOS正合约%", "平均持仓bar"]
        print(f[cols].sort_values("净bp/笔", ascending=False).to_string(index=False))
        if args.out:
            f.to_csv(args.out, index=False, encoding="utf-8-sig")
        return

    tr = run_all(args.period, rr=args.rr, max_bars=args.max_bars, n_pivot=args.n_pivot,
                 max_wait=args.max_wait, trail_r=args.trail,
                 flat_session=args.flat_session, cost_ticks=args.cost)
    if not len(tr):
        raise SystemExit("没有成交：形态条件太严或数据不足")
    cut = split_cut(tr)
    print(f"{args.period}m  Ross Hook  rr={args.rr}  max_bars={args.max_bars}  "
          f"cost={args.cost}tick  切点={cut.date()}")
    print(pd.Series(stats(tr, cut)).to_string())

    if args.factors:
        print("\n=== 因子过滤：方向一致才做（IS/OOS 均净 bp）===")
        rows = []
        for name in ("mom_3", "mom_6", "mom_12", "vel_3", "vel_6", "vel_12",
                     "accel_3", "accel_6", "accel_12"):
            if f"f_{name}" not in tr.columns:
                continue
            agree = np.sign(tr[f"f_{name}"]) == tr["side"]
            for thr in (0.0, 1.0, 2.0):
                if name.startswith(("vel", "accel")):
                    m = agree & (tr[f"f_{name}"].abs() >= thr)
                else:
                    m = agree if thr == 0 else agree & (tr[f"f_{name}"].abs() >= thr * 5e-4)
                s = stats(tr[m], cut)
                if not s:
                    continue
                s.update({"因子": name, "阈值": thr})
                rows.append(s)
        f = pd.DataFrame(rows)
        cols = ["因子", "阈值", "笔数", "胜率", "R均值", "净bp/笔", "正合约%",
                "t(合约间)", "IS净bp", "OOS净bp", "IS笔", "OOS笔"]
        print(f[cols].sort_values("OOS净bp", ascending=False).to_string(index=False))

    if args.out:
        tr.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"明细已存 {args.out}")


if __name__ == "__main__":
    main()
