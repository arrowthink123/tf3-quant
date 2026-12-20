"""Fetch tick-by-tick futures trades from Eastmoney (no API key needed).

Why this exists
    Eastmoney's `details/get` endpoint returns the **whole current-session tape** for a futures
    contract: `HH:MM:SS,price,lots[,side,offset]`. It is free and needs no login, but it is
    **rate-limited per IP** (a few dozen requests in a burst and the server starts resetting the
    connection for tens of minutes). Running it from a CI runner instead of your laptop is the
    cheapest way around that.

Usage
    python scripts/fetch_ticks_em.py --probe                     # 1 contract, print counts
    python scripts/fetch_ticks_em.py --top 200 --sleep 2.5 --out ticks/
    python scripts/fetch_ticks_em.py --symbols 113.ag2702,8.151112 --out ticks/

Output
    <out>/<trade_date>/<code>.parquet   datetime, price, vol, dir, flag, secid, code, market, name
    <out>/<trade_date>/_manifest.json   per-contract row counts and time ranges

Notes
    * SHFE / DCE / CZCE / INE push each print twice (bid and ask side) -> adjacent duplicates removed.
    * CFFEX does not duplicate.
    * Field count varies (3-5): time, price, lots, [side], [offset].
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

MARKETS = {113: "SHFE", 114: "DCE", 115: "CZCE", 8: "CFFEX", 142: "INE", 225: "GFEX"}
SYNTH = ("主连", "次主连", "连续", "主力", "指数")
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0",
     "Referer": "https://quote.eastmoney.com/"}
DETAIL = ("https://push2.eastmoney.com/api/qt/stock/details/get?secid={secid}"
          "&fields1=f1,f2,f3,f4&fields2=f51,f52,f53,f54,f55&pos={pos}")
LIST = ("https://push2.eastmoney.com/api/qt/clist/get?pn=1&pz=100&po=1&np=1&fltt=2&invt=2"
        "&fid=f5&fs=m:{m}&fields=f2,f5,f6,f12,f13,f14")


def session():
    import requests
    s = requests.Session()
    s.headers.update(H)
    return s


def get(s, url, tries=3, pause=2.0):
    for k in range(tries):
        try:
            r = s.get(url, timeout=25)
            if r.status_code == 200 and r.text.strip():
                return r.json()
        except Exception:                                   # noqa: BLE001
            pass
        time.sleep(pause * (k + 1))
    return None


def parse(details):
    keep, out = [], 0
    for i, s in enumerate(details):
        if i and s == details[i - 1] and i % 2 == 1:
            continue
        p = s.split(",")
        if len(p) < 3:
            continue
        try:
            keep.append((p[0], float(p[1]), float(p[2]),
                         p[3] if len(p) > 3 and p[3] else None,
                         p[4] if len(p) > 4 and p[4] else None))
        except ValueError:
            continue
    return pd.DataFrame(keep, columns=["t", "price", "vol", "dir", "flag"])


def instruments(s, markets, top, sleep):
    rows = []
    for m in markets:
        d = get(s, LIST.format(m=m))
        for r in ((d or {}).get("data") or {}).get("diff", []) or []:
            try:
                vol = float(r.get("f5"))
            except (TypeError, ValueError):
                continue
            rows.append(dict(market=m, code=str(r["f12"]), name=str(r.get("f14")),
                             vol=vol, amount=float(r.get("f6") or 0)))
        time.sleep(sleep)
    D = pd.DataFrame(rows)
    if not len(D):
        return D
    D = D[~D["name"].str.contains("|".join(SYNTH), na=False)]
    D = D.sort_values("amount", ascending=False).head(top)
    # 2026-12-20: 额外覆盖活跃但未进成交额Top150的品种（B/CY/AD/OP/RS/LG/SO/FB/RR）
    extras = [
        (113, "AD2702"), (113, "AD2703"), (113, "OP2702"), (113, "OP2703"),
        (114, "B2701"), (114, "B2703"), (114, "B2705"),
        (114, "LG2701"), (114, "LG2703"), (114, "FB2703"), (114, "FB2705"),
        (114, "RR2701"), (114, "RR2703"),
        (115, "CY2703"), (115, "CY2705"), (115, "RS2703"), (115, "RS2706"),
        (115, "SO2705"), (115, "SO2707"),
    ]
    have = set(zip(D["market"].astype(int), D["code"].astype(str))) if len(D) else set()
    add = [dict(market=m, code=c, name=c, vol=0.0, amount=0.0)
           for m, c in extras if (m, c) not in have]
    if add:
        D = pd.concat([D, pd.DataFrame(add)], ignore_index=True)
    return D


def trade_date(df):
    t0 = pd.to_datetime(df["t"], format="%H:%M:%S", errors="coerce").iloc[0]
    base = pd.Timestamp.now().normalize()
    return str(((base + pd.Timedelta(days=1)) if t0.hour >= 20 else base).date()), t0.hour >= 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--symbols", default="")
    ap.add_argument("--markets", default="113,114,115,8,142,225")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--sleep", type=float, default=2.5)
    ap.add_argument("--out", default="ticks")
    a = ap.parse_args()

    s = session()
    if a.probe:
        df, msg = None, ""
        d = get(s, DETAIL.format(secid="113.ag2702", pos=-50))
        det = ((d or {}).get("data") or {}).get("details") or []
        print(f"probe 113.ag2702 -> rc={(d or {}).get('rc')} ticks={len(det)}")
        if det:
            print("first:", det[0], "| last:", det[-1])
        return

    if a.symbols:
        D = pd.DataFrame([dict(market=int(x.split(".")[0]), code=x.split(".")[1],
                               name=x, amount=0.0) for x in a.symbols.split(",") if x.strip()])
    else:
        D = instruments(s, [int(m) for m in a.markets.split(",")], a.top, a.sleep)
        if not len(D):
            print("[warn] 清单接口没返回，退回内置活跃合约表", flush=True)
            fb = [("113.au2702", "沪金"), ("113.ag2702", "沪银"), ("113.cu2702", "沪铜"),
                  ("113.al2702", "沪铝"), ("113.zn2702", "沪锌"), ("113.ni2702", "沪镍"),
                  ("113.sn2701", "沪锡"), ("113.rb2705", "螺纹"), ("113.hc2705", "热卷"),
                  ("113.ru2705", "橡胶"), ("113.bu2703", "沥青"), ("113.sp2705", "纸浆"),
                  ("113.ao2702", "氧化铝"), ("114.eg2701", "乙二醇"), ("114.pg2701", "LPG"),
                  ("114.i2705", "铁矿"), ("114.m2705", "豆粕"), ("114.p2705", "棕榈"),
                  ("114.y2705", "豆油"), ("114.v2705", "PVC"), ("115.MA701", "甲醇"),
                  ("115.TA703", "PTA"), ("115.SR703", "白糖"), ("115.CF703", "棉花"),
                  ("115.RM703", "菜粕"), ("115.OI703", "菜油"), ("115.SA703", "纯碱"),
                  ("115.FG703", "玻璃"), ("142.sc2701", "原油"), ("142.nr2701", "20号胶"),
                  ("142.lu2701", "低硫燃油"), ("142.bc2702", "国际铜"), ("225.lc2701", "碳酸锂"),
                  ("225.si2702", "工业硅"), ("8.151112", "IM2612"), ("8.141103", "TL2703")]
            D = pd.DataFrame([dict(market=int(x.split(".")[0]), code=x.split(".")[1], name=n, amount=0.0)
                              for x, n in fb[: a.top]])
    print(f"[plan] {len(D)} contracts, {a.sleep}s apart -> ~{len(D) * (a.sleep + 0.6) / 60:.1f} min", flush=True)

    buckets, failed = {}, {}
    for i, r in enumerate(D.itertuples(), 1):
        secid = f"{int(r.market)}.{r.code}"
        d = get(s, DETAIL.format(secid=secid, pos=-200000))
        det = ((d or {}).get("data") or {}).get("details") or []
        df = parse(det)
        if not len(df):
            failed[secid] = "empty" if d is not None else "request failed"
        else:
            day, is_night = trade_date(df)
            dt = pd.to_datetime(df["t"], format="%H:%M:%S", errors="coerce")
            secs = dt.dt.hour * 3600 + dt.dt.minute * 60 + dt.dt.second
            if is_night:
                # 夜盘跨零点：21:00-23:59 落在前一日，00:00-02:30 落在交易日本身
                off = (dt.dt.hour < 18).astype(int)
                base = pd.Timestamp(day) - pd.Timedelta(days=1)
                dates = base + pd.to_timedelta(off, unit="D")
            else:
                dates = pd.Series([pd.Timestamp(day)] * len(dt), index=dt.index)
            df["datetime"] = dates + pd.to_timedelta(secs, unit="s")
            df["secid"], df["code"], df["market"] = secid, r.code, int(r.market)
            df["name"] = getattr(r, "name", r.code)
            buckets.setdefault(day, []).append(df)
        if i % 25 == 0:
            got = sum(len(x) for v in buckets.values() for x in v)
            print(f"  {i}/{len(D)}  ticks={got:,}  failed={len(failed)}", flush=True)
            if len(failed) >= 15 and got == 0:
                print("  too many failures -> give up (rate limited?)", flush=True)
                break
        time.sleep(a.sleep)

    out = Path(a.out)
    man = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "instruments": {}, "failed": failed}
    for day, frames in buckets.items():
        d = out / day
        d.mkdir(parents=True, exist_ok=True)
        for df in frames:
            df.drop(columns=["t"]).to_parquet(d / f"{df['code'].iloc[0]}.parquet", index=False)
            man["instruments"][df["secid"].iloc[0]] = dict(
                rows=int(len(df)), name=df["name"].iloc[0],
                t0=str(df["datetime"].iloc[0]), t1=str(df["datetime"].iloc[-1]))
        (d / "_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[saved] {d}  contracts={len(frames)}  rows={sum(len(x) for x in frames):,}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
