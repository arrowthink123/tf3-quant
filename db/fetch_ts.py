"""Tushare 补数：全 A 股（含退市）日线 + 关键指数（token 权限内能拿的都拿）。

权限实测（2026-12-05，用户 token）
    ✅ daily        不限频（实测 6 次/秒）→ 全市场、含退市股
    ✅ stock_basic  可用
    ⛔ daily_basic / adj_factor / index_daily / dividend / trade_cal ... 全部 **1 次/分钟**
    ⛔ index_weight（历史成分权重）、fina_indicator/income/balancesheet（财务）、moneyflow、margin_detail、top_list —— 无权限

子命令
    basic   全状态股票列表（L/D/P）→ db/raw/ts_stock_basic.parquet
    daily   逐只抓全历史日线 → db/raw/ts_daily/{ts_code}.parquet（断点续抓）
    wide    拼宽表 → db/raw/ts_close.parquet / ts_amount.parquet / ts_vol.parquet / ts_pct.parquet
    idx     关键指数（1 次/分钟，慢）→ db/raw/ts_index_daily.parquet
    qa      与新浪长表比对 → db/raw/ts_qa.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

B = Path(__file__).resolve().parents[1]
RAW = B / "db" / "raw"
TD = RAW / "ts_daily"
TD.mkdir(parents=True, exist_ok=True)
TOKEN = "YOUR_TUSHARE_TOKEN"


def say(*a):
    print(*a, flush=True)


def pro():
    import tushare as ts
    ts.set_token(TOKEN)
    return ts.pro_api()


def basic():
    p = pro()
    out = []
    for st in ("L", "D", "P"):
        try:
            d = p.stock_basic(exchange="", list_status=st,
                              fields="ts_code,symbol,name,area,industry,market,list_date,delist_date,is_hs")
        except Exception as e:                                        # noqa: BLE001
            say(f"  {st} 失败 {e}")
            d = pd.DataFrame()
        if len(d):
            d["list_status"] = st
            out.append(d)
            say(f"  {st}: {len(d)}")
        time.sleep(61) if st != "P" else None          # 1 次/分钟的限制，保险起见
    D = pd.concat(out) if out else pd.DataFrame()
    D.to_parquet(RAW / "ts_stock_basic.parquet")
    say(f"股票列表 {len(D)} 只（L/D/P）")


def daily_by_date(sleep=0.02, start="2000-01-01", end="2026-12-31"):
    """按交易日抓全市场（含当时在交易、后来退市的股票）→ 解决幸存者偏差。

    `daily(trade_date=...)` 一天一次、约 5,000 行，不限频（实测 6 次/秒）；
    `stock_basic` 是 1 次/小时、`daily_basic`/`adj_factor` 是 1 次/分钟，所以走这条路。
    """
    A = pd.read_parquet(B / "cs1000" / "out" / "close_hfq_long.parquet", columns=[])
    dates = pd.DatetimeIndex(A.index)
    dates = [d for d in dates if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    say(f"按日抓取：{len(dates)} 个交易日")
    p = pro()
    outdir = RAW / "ts_daily_bydate"
    outdir.mkdir(parents=True, exist_ok=True)
    t0, ok, fail, rows = time.time(), 0, [], 0
    for i, d in enumerate(dates, 1):
        ds = d.strftime("%Y%m%d")
        f = outdir / f"{ds}.parquet"
        if f.exists():
            ok += 1
            continue
        dd = None
        for k in range(3):
            try:
                dd = p.daily(trade_date=ds)
                break
            except Exception as e:                                    # noqa: BLE001
                if "频率" in str(e):
                    time.sleep(61)
                else:
                    time.sleep(1 + k)
        if dd is not None and len(dd):
            dd.to_parquet(f)
            ok += 1
            rows += len(dd)
        else:
            fail.append(ds)
        time.sleep(sleep)
        if i % 300 == 0:
            el = time.time() - t0
            say(f"  {i}/{len(dates)} ok={ok} fail={len(fail)} {el/60:.1f}min 剩余 {el/i*(len(dates)-i)/60:.1f}min")
    say(f"按日抓取完成：ok={ok} fail={len(fail)} 用时 {(time.time()-t0)/60:.1f} 分钟，行 {rows:,}")


def bydate_par(workers=5):
    """多线程按日抓全市场（每个日期一个文件，幂等；线程各建一个 pro client）。"""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    A = pd.read_parquet(B / "cs1000" / "out" / "close_hfq_long.parquet", columns=[])
    dates = [d.strftime("%Y%m%d") for d in pd.DatetimeIndex(A.index)]
    outdir = RAW / "ts_daily_bydate"
    outdir.mkdir(parents=True, exist_ok=True)
    todo = [d for d in dates if not (outdir / f"{d}.parquet").exists()]
    say(f"按日抓取（{workers} 线程）：共 {len(dates)}，待抓 {len(todo)}")

    local = threading.local()

    def client():
        if not hasattr(local, "p"):
            local.p = pro()
        return local.p

    def one(ds):
        p = client()
        for k in range(3):
            try:
                dd = p.daily(trade_date=ds)
                if dd is not None and len(dd):
                    dd.to_parquet(outdir / f"{ds}.parquet")
                    return ds, len(dd)
                return ds, 0
            except Exception as e:                                    # noqa: BLE001
                if "频率" in str(e):
                    time.sleep(30)
                else:
                    time.sleep(0.5 + k)
        return ds, -1

    t0, ok, fail = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, d) for d in todo]
        for i, f in enumerate(as_completed(futs), 1):
            ds, n = f.result()
            if n > 0:
                ok += 1
            else:
                fail += 1
            if i % 300 == 0:
                el = time.time() - t0
                say(f"  {i}/{len(todo)} ok={ok} fail={fail} {el/60:.1f}min 剩余 {el/i*(len(todo)-i)/60:.1f}min")
    say(f"完成：ok={ok} fail={fail} 用时 {(time.time()-t0)/60:.1f} 分钟")


def wide_by_date():
    outdir = RAW / "ts_daily_bydate"
    files = sorted(outdir.glob("*.parquet"))
    say(f"按日宽表：{len(files)} 个交易日")
    frames = []
    for f in files:
        d = pd.read_parquet(f)
        d["date"] = pd.to_datetime(d["trade_date"])
        frames.append(d[["date", "ts_code", "close", "vol", "amount", "pct_chg"]])
    D = pd.concat(frames).sort_values(["date", "ts_code"])
    for nm, col in (("close", "close"), ("amount", "amount"), ("vol", "vol"), ("pct", "pct_chg")):
        W = D.pivot_table(index="date", columns="ts_code", values=col, aggfunc="last").sort_index()
        W.to_parquet(RAW / f"ts_{nm}.parquet")
        say(f"  ts_{nm} {W.shape} {W.index.min().date()}~{W.index.max().date()}")


def daily(codes=None, sleep=0.03, max_n=None):
    D = pd.read_parquet(RAW / "ts_stock_basic.parquet")
    todo = [c for c in D["ts_code"] if not (TD / f"{c.replace('.', '_')}.parquet").exists()]
    if codes:
        todo = [c for c in todo if c in set(codes)]
    if max_n:
        todo = todo[:max_n]
    say(f"日线：共 {len(D)} 只，待抓 {len(todo)}（已有 {len(D)-len(todo)}）")
    p = pro()
    t0, ok, fail = time.time(), 0, []
    for i, code in enumerate(todo, 1):
        for k in range(3):
            try:
                d = p.daily(ts_code=code)
                break
            except Exception as e:                                    # noqa: BLE001
                msg = str(e)
                if "频率" in msg or "每分钟" in msg:
                    time.sleep(61)
                else:
                    time.sleep(1 + k)
                d = None
        if d is not None and len(d):
            d.to_parquet(TD / f"{code.replace('.', '_')}.parquet")
            ok += 1
        else:
            fail.append(code)
        if sleep:
            time.sleep(sleep)
        if i % 300 == 0:
            el = time.time() - t0
            say(f"  {i}/{len(todo)} ok={ok} fail={len(fail)} {el:.0f}s 剩余 {el/i*(len(todo)-i)/60:.1f} 分钟")
    say(f"日线完成：ok={ok} fail={len(fail)} 用时 {(time.time()-t0)/60:.1f} 分钟")
    if fail:
        (RAW / "ts_daily_fail.txt").write_text("\n".join(fail), encoding="utf-8")


def wide():
    files = sorted(TD.glob("*.parquet"))
    say(f"宽表：{len(files)} 只")
    cl, am, vo, pc = {}, {}, {}, {}
    for f in files:
        d = pd.read_parquet(f)
        if len(d) < 30:
            continue
        d["date"] = pd.to_datetime(d["trade_date"])
        d = d.drop_duplicates("date").set_index("date").sort_index()
        c = f.stem.replace("_", ".")
        cl[c] = d["close"]
        am[c] = d["amount"]
        vo[c] = d["vol"]
        pc[c] = d["pct_chg"]
    for nm, obj in (("close", cl), ("amount", am), ("vol", vo), ("pct", pc)):
        W = pd.DataFrame(obj).sort_index()
        W.to_parquet(RAW / f"ts_{nm}.parquet")
        say(f"  ts_{nm} {W.shape}  {W.index.min().date()}~{W.index.max().date()}")


IDX = ["000001.SH", "000016.SH", "000300.SH", "000905.SH", "000852.SH", "000688.SH",
       "000010.SH", "000009.SH", "000013.SH", "000015.SH", "000903.SH", "000906.SH",
       "000985.SH", "932000.CSI", "399001.SZ", "399006.SZ", "399303.SZ", "399905.SZ",
       "399852.SZ", "399300.SZ", "399016.SZ", "399006.SZ"]


def idx():
    p = pro()
    out = []
    f = RAW / "ts_index_daily.parquet"
    if f.exists():
        out = [pd.read_parquet(f)]
        done = set(out[0]["ts_code"].unique())
    else:
        done = set()
    for code in [c for c in IDX if c not in done]:
        d = None
        for k in range(3):
            try:
                d = p.index_daily(ts_code=code)
                break
            except Exception as e:                                    # noqa: BLE001
                if "频率" in str(e):
                    time.sleep(62)
                else:
                    time.sleep(2)
        if d is not None and len(d):
            out.append(d)
            say(f"  {code} {len(d)} 行 {d.trade_date.min()}~{d.trade_date.max()}")
        else:
            say(f"  {code} 失败")
        time.sleep(62)
    if out:
        D = pd.concat(out).drop_duplicates(["ts_code", "trade_date"])
        D.to_parquet(f)
        say(f"指数：{D['ts_code'].nunique()} 个 / {len(D):,} 行")


def qa():
    O = {}
    S = pd.read_parquet(B / "cs1000" / "out" / "close_hfq_long.parquet")
    B2 = pd.read_parquet(RAW / "ts_stock_basic.parquet")
    O["basic"] = dict(all=int(len(B2)), L=int((B2.list_status == "L").sum()),
                      D=int((B2.list_status == "D").sum()), P=int((B2.list_status == "P").sum()),
                      industries=int(B2["industry"].nunique()))
    files = list(TD.glob("*.parquet"))
    O["daily_files"] = len(files)
    if (RAW / "ts_close.parquet").exists():
        C = pd.read_parquet(RAW / "ts_close.parquet")
        O["wide"] = dict(shape=list(C.shape), d0=str(C.index.min().date()), d1=str(C.index.max().date()),
                         valid=int(C.notna().sum().sum()))
        # 与新浪比对（新浪是不复权 raw 列，tushare 是不复权 close）
        codes = [c for c in C.columns if c[:6] in S.columns and c.endswith(".SZ") or c.endswith(".SH")]
        inter = C.index.intersection(S.index)
        cols = [c for c in C.columns if c[:6] in S.columns][:500]
        if cols and len(inter):
            a = C.loc[inter, cols]
            s2 = S.loc[inter, [c[:6] for c in cols]]
            s2.columns = cols
            r = (a / s2 - 1).abs()
            O["vs_sina"] = dict(cols=len(cols), days=int(len(inter)),
                                med=float(r.stack().median()), p99=float(r.stack().quantile(0.99)))
    (RAW / "ts_qa.json").write_text(json.dumps(O, ensure_ascii=False, indent=1), "utf-8")
    say(json.dumps(O, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "qa"
    {"basic": basic, "daily": daily, "bydate": daily_by_date, "wide": wide,
     "widebydate": wide_by_date, "idx": idx, "qa": qa,
     "par": bydate_par}.get(what, qa)()
