"""CTP 行情采集器：直连期货公司/SimNow 行情前置，收 tick 并落盘。

不需要交易权限，也不需要无限易客户端开着。
密码从环境变量或交互输入读取，**不写进代码、不落盘、不回显**。

依赖
----
    .venv\\Scripts\\python.exe -m pip install openctp-ctp

用法
----
    :: SimNow（本机无限易实测可登录的行情前置）
    set CTP_PASSWORD=你的密码
    .venv\\Scripts\\python.exe -m db.ctp_md --front tcp://182.254.243.31:30011 ^
        --broker 0001 --investor SIMNOW_DEMO_ID --instruments IF2612,IH2612,MO2612-C-6300 --minutes 5

    :: 某期货公司（需要 AppID/AuthCode，否则报"用户和客户端授权认证失败"）
    .venv\\Scripts\\python.exe -m db.ctp_md --front tcp://YOUR_OLD_CTP_FRONT:42205 ^
        --broker 0001 --investor YOUR_INVESTOR_ID --appid xxx --authcode yyy --minutes 5

    :: 只看有没有数据，不落盘
    .venv\\Scripts\\python.exe -m db.ctp_md --probe --minutes 1

产物
----
    db/raw/tick/<YYYYMMDD>/<instrument>.parquet   （datetime/价格/1-5档/量/持仓）
    db/raw/tick/<YYYYMMDD>/_summary.json          （每个合约 tick 数、频率、RV）

实测（2026-11-17）
------------------
SimNow 行情前置 tcp://182.254.243.31:30011，账号 SIMNOW_DEMO_ID，登录成功（无限易日志 12:54:33）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "db" / "raw" / "tick"

DEDUPE_KEY = ["InstrumentID", "UpdateTime", "LastPrice", "Volume", "BidPrice1", "AskPrice1"]

TICK_FIELDS = [
    "InstrumentID", "ExchangeID", "LastPrice", "Volume", "Turnover", "OpenInterest",
    "BidPrice1", "BidVolume1", "AskPrice1", "AskVolume1",
    "BidPrice2", "BidVolume2", "AskPrice2", "AskVolume2",
    "BidPrice3", "BidVolume3", "AskPrice3", "AskVolume3",
    "UpperLimitPrice", "LowerLimitPrice", "PreSettlementPrice", "PreClosePrice",
    "OpenPrice", "HighestPrice", "LowestPrice", "UpdateTime", "TradingDay",
]


class MdCollector:
    def __init__(self, front: str, broker: str, investor: str, password: str,
                 instruments: list[str], appid: str = "", authcode: str = "",
                 flow_dir: str | None = None, verbose: bool = True):
        from openctp_ctp import mdapi
        self.mdapi = mdapi
        self.front = front
        self.broker = broker
        self.investor = investor
        self.password = password
        self.appid = appid
        self.authcode = authcode
        self.instruments = instruments
        self.verbose = verbose
        self.rows: list[dict] = []
        self.lock = threading.Lock()
        self.logged_in = threading.Event()
        self.subscribed = threading.Event()
        self.error = ""

        flow = flow_dir or str(OUT / "_flow")
        Path(flow).mkdir(parents=True, exist_ok=True)
        self.api = mdapi.CThostFtdcMdApi.CreateFtdcMdApi(flow)
        self.spi = self._make_spi()
        self.api.RegisterSpi(self.spi)

    # ------------------------------------------------------------ 回调
    def _make_spi(self):
        outer = self
        mdapi = self.mdapi

        class Spi(mdapi.CThostFtdcMdSpi):
            def OnFrontConnected(self):
                if outer.verbose:
                    print(f"[ctp] 前置已连接 {outer.front}", flush=True)
                if outer.appid and outer.authcode:
                    req = mdapi.CThostFtdcReqAuthenticateField()
                    req.BrokerID = outer.broker
                    req.UserID = outer.investor
                    req.AppID = outer.appid
                    req.AuthCode = outer.authcode
                    outer.api.ReqAuthenticate(req, 1)
                    return
                outer._login()

            def OnRspAuthenticate(self, pRspAuthenticateField, pRspInfo, nRequestID, bIsLast):
                if pRspInfo and pRspInfo.ErrorID != 0:
                    outer.error = f"认证失败 {pRspInfo.ErrorID}: {pRspInfo.ErrorMsg}"
                    print(f"[ctp] {outer.error}", flush=True)
                    return
                if outer.verbose:
                    print("[ctp] 认证通过", flush=True)
                outer._login()

            def OnFrontDisconnected(self, nReason):
                print(f"[ctp] 前置断开 reason={nReason}", flush=True)

            def OnRspUserLogin(self, pRspUserLogin, pRspInfo, nRequestID, bIsLast):
                if pRspInfo and pRspInfo.ErrorID != 0:
                    outer.error = f"登录失败 {pRspInfo.ErrorID}: {pRspInfo.ErrorMsg}"
                    print(f"[ctp] {outer.error}", flush=True)
                    return
                if outer.verbose:
                    print(f"[ctp] 行情登录成功 trading_day={pRspUserLogin.TradingDay}", flush=True)
                outer.logged_in.set()
                if outer.instruments:
                    ids = [i.encode() for i in outer.instruments]
                    outer.api.SubscribeMarketData(ids, len(ids))
                    if outer.verbose:
                        print(f"[ctp] 订阅 {len(ids)} 个合约", flush=True)

            def OnRspSubMarketData(self, pSpecificInstrument, pRspInfo, nRequestID, bIsLast):
                if pRspInfo and pRspInfo.ErrorID != 0:
                    print(f"[ctp] 订阅失败 {pSpecificInstrument.InstrumentID}: "
                          f"{pRspInfo.ErrorID} {pRspInfo.ErrorMsg}", flush=True)
                    return
                if outer.verbose:
                    print(f"[ctp] 订阅成功 {pSpecificInstrument.InstrumentID}", flush=True)
                outer.subscribed.set()

            def OnRtnDepthMarketData(self, t):
                rec = {k: getattr(t, k, None) for k in TICK_FIELDS}
                rec["LocalTime"] = datetime.now()
                with outer.lock:
                    outer.rows.append(rec)
                    first = len(outer.rows) == 1
                if first:
                    print(f"[ctp] 首个 tick 到了: {t.InstrumentID} 最新价={t.LastPrice} "
                          f"买一={t.BidPrice1}/{t.BidVolume1} 卖一={t.AskPrice1}/{t.AskVolume1} "
                          f"时间={t.UpdateTime}", flush=True)

        return Spi()

    def _login(self):
        req = self.mdapi.CThostFtdcReqUserLoginField()
        req.BrokerID = self.broker
        req.UserID = self.investor
        req.Password = self.password
        self.api.ReqUserLogin(req, 1)

    # ------------------------------------------------------------ 运行
    def run(self, minutes: float = 5.0, stop_if_idle: float = 20.0,
            loop: bool = False, flush_sec: int = 300, bars: str = "") -> list[dict]:
        self.api.RegisterFront(self.front)
        self.api.Init()
        t0 = time.time()
        last_n = 0
        last_print = time.time()
        last_flush = time.time()
        idle_since = time.time()
        day_dir = OUT / date.today().strftime("%Y%m%d")

        keep_bars: dict[str, pd.DataFrame] = {}
        while True:
            time.sleep(1.0)
            with self.lock:
                n = len(self.rows)
            now = time.time()

            if n != last_n:
                last_n = n
                idle_since = now
            elif not loop and now - idle_since > stop_if_idle and n > 0:
                break

            if now - last_print >= 10 and n:
                last_print = now
                last = self.rows[-1]
                print(f"[ctp] 已收 {n} 条 tick  最新 {last['InstrumentID']} "
                      f"@{last['LastPrice']} ({last['UpdateTime']})", flush=True)

            if flush_sec and n and now - last_flush >= flush_sec:
                last_flush = now
                self._flush(day_dir, keep_bars, bars)

            if not loop and now - t0 >= minutes * 60:
                break
            if self.error:
                break

        if self.rows:
            self._flush(day_dir, keep_bars, bars)
        self.api.Release()
        return self.rows

    # ------------------------------------------------------------ 落盘
    def _flush(self, day_dir: Path, keep_bars: dict, bars: str = "") -> None:
        with self.lock:
            rows = list(self.rows)
        if not rows:
            return
        df = pd.DataFrame(rows)
        for c in ("LastPrice", "BidPrice1", "AskPrice1", "Volume", "OpenInterest"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        day_dir.mkdir(parents=True, exist_ok=True)

        for inst, g in df.groupby("InstrumentID"):
            f = day_dir / f"{inst}.parquet"
            g = g.sort_values("LocalTime")
            if f.exists():
                try:
                    old = pd.read_parquet(f)
                    g = (pd.concat([old, g], ignore_index=True)
                           .drop_duplicates(subset=DEDUPE_KEY, keep="last")
                           .sort_values("LocalTime"))
                except Exception:
                    pass
            _atomic_parquet(g, f)

        if bars:
            for freq in [int(x) for x in str(bars).split(",") if x.strip()]:
                out = {}
                for inst, g in df.groupby("InstrumentID"):
                    g = g.sort_values("LocalTime").set_index("LocalTime")
                    agg = g["LastPrice"].resample(f"{freq}min").agg(["first", "max", "min", "last"])
                    agg = agg.dropna(how="all")
                    if agg.empty:
                        continue
                    agg.columns = ["open", "high", "low", "close"]
                    vol = g["Volume"].resample(f"{freq}min").last().diff().clip(lower=0)
                    agg["volume"] = vol.fillna(0).astype("int64")
                    agg["instrument"] = inst
                    out[inst] = agg.reset_index()
                if out:
                    key = f"bars{freq}m"
                    cur = pd.concat(out.values(), ignore_index=True)
                    prev = keep_bars.get(key)
                    keep_bars[key] = cur if prev is None else (
                        pd.concat([prev, cur], ignore_index=True)
                          .drop_duplicates(subset=["LocalTime", "instrument"], keep="last"))
                    _atomic_parquet(keep_bars[key], day_dir / f"{key}.parquet")
        print(f"[ctp] 已落盘 {day_dir}（累计 {len(rows)} 条）", flush=True)


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    """先写临时文件再替换：采集进程与 merge 进程并发时不会读到半个 parquet。"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def summarise(df: pd.DataFrame, instruments: list[str]) -> dict:
    out = {}
    for inst, g in df.groupby("InstrumentID"):
        g = g.sort_values("LocalTime")
        n = len(g)
        span = (g["LocalTime"].iloc[-1] - g["LocalTime"].iloc[0]).total_seconds() if n > 1 else 0
        px = pd.to_numeric(g["LastPrice"], errors="coerce").replace(0, pd.NA).dropna()
        rv = None
        if len(px) > 10:
            r = (px / px.shift(1)).dropna().map(lambda x: abs(x - 1))
            rv = float(r.mean())
        out[str(inst)] = {
            "ticks": n,
            "span_sec": round(span, 1),
            "ticks_per_sec": round(n / span, 2) if span > 0 else None,
            "last_price": float(px.iloc[-1]) if len(px) else None,
            "mean_abs_ret": round(rv, 8) if rv else None,
        }
    missing = [i for i in instruments if i not in out]
    if missing:
        out["_missing"] = missing
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="CTP 行情采集")
    ap.add_argument("--front", default="tcp://182.254.243.31:30011",
                    help="行情前置（SimNow 实测: tcp://182.254.243.31:30011）")
    ap.add_argument("--broker", default="0001")
    ap.add_argument("--investor", default="SIMNOW_DEMO_ID")
    ap.add_argument("--password", default=None, help="不传则读环境变量 CTP_PASSWORD 或交互输入")
    ap.add_argument("--appid", default="")
    ap.add_argument("--authcode", default="")
    ap.add_argument("--instruments", default="",
                    help="逗号分隔，如 IF2612,IH2612,MO2612-C-6300；留空=不限(不订阅)")
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--probe", action="store_true", help="只探测能否登录/收到 tick，不落盘")
    ap.add_argument("--loop", action="store_true", help="常驻采集（Ctrl+C 结束），配合 --flush-sec")
    ap.add_argument("--flush-sec", type=int, default=300, help="每隔多少秒落盘一次")
    ap.add_argument("--bars", default="", help="同时聚合分钟线，如 1,5（写 bars1m/bars5m.parquet）")
    args = ap.parse_args()

    insts = [x.strip() for x in args.instruments.split(",") if x.strip()]
    pwd = args.password or os.environ.get("CTP_PASSWORD")
    if not pwd:
        import getpass
        pwd = getpass.getpass(f"CTP 密码（{args.investor}）: ")
    if any(ord(ch) > 127 for ch in pwd):
        print("[ctp] !!! 密码里有非 ASCII 字符（是不是把占位符原样贴进来了？）"
              "SimNow 行情不校验密码，能连；但换成某期货公司就会失败")

    print(f"[ctp] front={args.front} broker={args.broker} investor={args.investor} "
          f"instruments={insts or '(不订阅)'}")
    c = MdCollector(args.front, args.broker, args.investor, pwd, insts,
                    appid=args.appid, authcode=args.authcode)
    try:
        rows = c.run(minutes=args.minutes, loop=args.loop,
                     flush_sec=args.flush_sec, bars=args.bars)
    except KeyboardInterrupt:
        print("[ctp] 收到 Ctrl+C，退出")
        rows = c.rows

    if not rows:
        print("[ctp] 没收到任何 tick")
        if c.error:
            print(f"[ctp] 原因: {c.error}")
        else:
            print("[ctp] 检查：前置地址/端口是否可达、是否非交易时段、合约代码是否正确")
        sys.exit(1)

    df = pd.DataFrame(rows)
    for col in ("LastPrice", "BidPrice1", "AskPrice1", "Volume", "OpenInterest"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    summary = summarise(df, insts)
    print("[ctp] 收到 tick：")
    for k, v in summary.items():
        if k == "_missing":
            print(f"     !! 未收到: {v}")
            continue
        print(f"     {k:<16} ticks={v['ticks']:<6} {v['ticks_per_sec']} 条/秒  "
              f"最新价={v['last_price']}  平均|收益|={v['mean_abs_ret']}")

    if args.probe:
        return

    day = date.today().strftime("%Y%m%d")
    out = OUT / day
    out.mkdir(parents=True, exist_ok=True)
    for inst, g in df.groupby("InstrumentID"):
        g.sort_values("LocalTime").to_parquet(out / f"{inst}.parquet", index=False)
    (out / "_summary.json").write_text(
        json.dumps({"ts": datetime.now().isoformat(timespec="seconds"),
                    "front": args.front, "instruments": insts,
                    "summary": summary}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[ctp] 落盘 -> {out}")


if __name__ == "__main__":
    main()
