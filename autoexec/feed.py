"""行情源：QuoteBook（统一快照）+ CtpFeed（实时）+ ParquetFeed（重放）+ FakeFeed。

设计约束
--------
* 线程安全：CTP 回调在 C++ 线程里跑，主循环在另一线程读快照
* 不落盘、不做业务：这里只回答「某个合约现在买一/卖一/最新价是多少」
* 与 `db/ctp_md.py` 同一个 openctp_ctp mdapi，但**只保留下单要用的字段**
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# ================================================================ 快照
@dataclass
class Quote:
    instrument: str
    last: float = 0.0
    bid: float = 0.0
    ask: float = 0.0
    bid_vol: int = 0
    ask_vol: int = 0
    volume: int = 0
    open_interest: float = 0.0
    upper: float = 0.0
    lower: float = 0.0
    update_time: str = ""
    ts: datetime = field(default_factory=datetime.now)

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2
        return self.last

    @property
    def tradable(self) -> bool:
        return self.bid > 0 and self.ask > 0 and self.ask >= self.bid > 0


def _bad(px: float) -> bool:
    """CTP 用 DBL_MAX 表示「无报价」"""
    return not (px and px > 0 and px < 1e12)


class QuoteBook:
    """全市场最新快照（只存最新一笔，不存历史）"""

    def __init__(self) -> None:
        self._q: dict[str, Quote] = {}
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self.n_updates = 0

    def update(self, q: Quote) -> None:
        with self._cv:
            self._q[q.instrument] = q
            self.n_updates += 1
            self._cv.notify_all()

    def get(self, instrument: str) -> Quote | None:
        with self._lock:
            return self._q.get(instrument)

    def has(self, instrument: str) -> bool:
        with self._lock:
            return instrument in self._q

    def snapshot(self) -> dict[str, Quote]:
        with self._lock:
            return dict(self._q)

    def wait(self, instruments: list[str] | None = None, timeout: float = 10.0) -> bool:
        """等到所有合约都有第一笔报价（或超时）。"""
        want = set(instruments or [])
        t0 = time.time()
        with self._cv:
            while True:
                if want and want <= set(self._q):
                    return True
                if not want and self._q:
                    return True
                left = timeout - (time.time() - t0)
                if left <= 0:
                    return False
                self._cv.wait(min(left, 0.5))


# ================================================================ CTP 实时
class CtpFeed:
    """openctp_ctp 行情订阅（与 db/ctp_md.py 同一套前置/账号，行情不校验密码）"""

    def __init__(self, instruments: list[str], front: str = "tcp://182.254.243.31:30011",
                 broker: str = "0001", investor: str = "SIMNOW_DEMO_ID", password: str = "1",
                 appid: str = "", authcode: str = "",
                 flow_dir: str | None = None, verbose: bool = True) -> None:
        self.instruments = [x for x in instruments if x]
        self.front, self.broker, self.investor = front, broker, investor
        self.password, self.appid, self.authcode = password, appid, authcode
        self.verbose = verbose
        self.book = QuoteBook()
        self.error = ""
        self.logged_in = threading.Event()
        self.subscribed = threading.Event()
        self._api = None
        self._flow = flow_dir or str(Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_auto")
        Path(self._flow).mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------- 回调
    def _spi(self, mdapi):
        outer = self

        class Spi(mdapi.CThostFtdcMdSpi):
            def OnFrontConnected(self):
                if outer.verbose:
                    print(f"[feed] 行情前置已连接 {outer.front}", flush=True)
                if outer.appid and outer.authcode:
                    req = mdapi.CThostFtdcReqAuthenticateField()
                    req.BrokerID, req.UserID = outer.broker, outer.investor
                    req.AppID, req.AuthCode = outer.appid, outer.authcode
                    outer._api.ReqAuthenticate(req, 1)
                else:
                    outer._login(mdapi)

            def OnRspAuthenticate(self, pRspAuthenticateField, pRspInfo, nRequestID, bIsLast):
                if pRspInfo and pRspInfo.ErrorID:
                    outer.error = f"认证失败 {pRspInfo.ErrorID}: {pRspInfo.ErrorMsg}"
                    print(f"[feed] {outer.error}", flush=True)
                    return
                outer._login(mdapi)

            def OnFrontDisconnected(self, nReason):
                outer.logged_in.clear()
                outer.subscribed.clear()
                print(f"[feed] 前置断开 reason={nReason}，等待重连", flush=True)

            def OnRspUserLogin(self, pRspUserLogin, pRspInfo, nRequestID, bIsLast):
                if pRspInfo and pRspInfo.ErrorID:
                    outer.error = f"登录失败 {pRspInfo.ErrorID}: {pRspInfo.ErrorMsg}"
                    print(f"[feed] {outer.error}", flush=True)
                    return
                if outer.verbose:
                    print(f"[feed] 行情登录成功 trading_day={pRspUserLogin.TradingDay}", flush=True)
                outer.logged_in.set()
                ids = [i.encode() for i in outer.instruments]
                if ids:
                    outer._api.SubscribeMarketData(ids, len(ids))

            def OnRspSubMarketData(self, pSpecificInstrument, pRspInfo, nRequestID, bIsLast):
                if pRspInfo and pRspInfo.ErrorID:
                    print(f"[feed] 订阅失败 {pSpecificInstrument.InstrumentID}: "
                          f"{pRspInfo.ErrorID} {pRspInfo.ErrorMsg}", flush=True)
                    return
                outer.subscribed.set()

            def OnRtnDepthMarketData(self, t):
                bid = 0.0 if _bad(t.BidPrice1) else float(t.BidPrice1)
                ask = 0.0 if _bad(t.AskPrice1) else float(t.AskPrice1)
                last = 0.0 if _bad(t.LastPrice) else float(t.LastPrice)
                outer.book.update(Quote(
                    instrument=t.InstrumentID, last=last, bid=bid, ask=ask,
                    bid_vol=int(t.BidVolume1 or 0), ask_vol=int(t.AskVolume1 or 0),
                    volume=int(t.Volume or 0), open_interest=float(t.OpenInterest or 0),
                    upper=0.0 if _bad(t.UpperLimitPrice) else float(t.UpperLimitPrice),
                    lower=0.0 if _bad(t.LowerLimitPrice) else float(t.LowerLimitPrice),
                    update_time=str(t.UpdateTime), ts=datetime.now()))

        return Spi()

    def _login(self, mdapi):
        req = mdapi.CThostFtdcReqUserLoginField()
        req.BrokerID, req.UserID, req.Password = self.broker, self.investor, self.password
        self._api.ReqUserLogin(req, 1)

    # -------------------------------------------------- 生命周期
    def start(self, timeout: float = 20.0) -> bool:
        from openctp_ctp import mdapi
        self._api = mdapi.CThostFtdcMdApi.CreateFtdcMdApi(self._flow)
        # 必须自己持有 spi 引用：RegisterSpi 只存裸指针，Python 侧被 GC 会段错误
        self.spi = self._spi(mdapi)
        self._api.RegisterSpi(self.spi)
        self._api.RegisterFront(self.front)
        self._api.Init()
        ok = self.logged_in.wait(timeout=timeout)
        if not ok:
            print(f"[feed] 登录超时 {timeout}s {self.error}", flush=True)
        return ok

    def stop(self) -> None:
        try:
            if self._api is not None:
                self._api.Release()
        except Exception:
            pass
        self._api = None
        self.spi = None


# ================================================================ 历史重放
class ParquetFeed:
    """用 `db/raw/tick/<YYYYMMDD>/*.parquet` 重放（自测/复盘），按 LocalTime 时间线走。"""

    def __init__(self, day_dir: Path, instruments: list[str] | None = None,
                 speed: float = 1.0) -> None:
        import pandas as pd
        self.book = QuoteBook()
        self.speed = float(speed or 1.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        frames = []
        for f in sorted(Path(day_dir).glob("*.parquet")):
            if f.name.startswith("bars"):
                continue
            if instruments and f.stem not in instruments:
                continue
            d = pd.read_parquet(f)
            if "InstrumentID" not in d.columns:
                continue
            frames.append(d)
        if not frames:
            raise SystemExit(f"{day_dir} 里没有可重放的 tick")
        self.df = (pd.concat(frames, ignore_index=True)
                     .sort_values("LocalTime").reset_index(drop=True))
        self.t0 = self.df["LocalTime"].iloc[0]
        self.t1 = self.df["LocalTime"].iloc[-1]
        self.i = 0

    def start(self, timeout: float = 0.0) -> bool:
        self._thread = threading.Thread(target=self._run, daemon=True, name="parquet-feed")
        self._thread.start()
        return True

    def _run(self) -> None:
        t_start = time.time()
        base = self.t0
        for rec in self.df.itertuples(index=False):
            if self._stop.is_set():
                return
            target = t_start + (rec.LocalTime - base).total_seconds() / self.speed
            now = time.time()
            if target > now:
                if self._stop.wait(target - now):
                    return
            bid = 0.0 if _bad(rec.BidPrice1) else float(rec.BidPrice1)
            ask = 0.0 if _bad(rec.AskPrice1) else float(rec.AskPrice1)
            last = 0.0 if _bad(rec.LastPrice) else float(rec.LastPrice)
            self.book.update(Quote(
                instrument=rec.InstrumentID, last=last, bid=bid, ask=ask,
                bid_vol=int(rec.BidVolume1 or 0), ask_vol=int(rec.AskVolume1 or 0),
                volume=int(rec.Volume or 0), open_interest=float(rec.OpenInterest or 0),
                upper=0.0 if _bad(rec.UpperLimitPrice) else float(rec.UpperLimitPrice),
                lower=0.0 if _bad(rec.LowerLimitPrice) else float(rec.LowerLimitPrice),
                update_time=str(getattr(rec, "UpdateTime", "")), ts=datetime.now()))

    def stop(self) -> None:
        self._stop.set()


# ================================================================ 自测用
class FakeFeed:
    """手动灌 tick：`feed.push(inst, bid, ask, last, bid_vol, ask_vol)`"""

    def __init__(self, instruments: list[str] | None = None) -> None:
        self.book = QuoteBook()
        self.instruments = instruments or []

    def push(self, instrument: str, bid: float, ask: float, last: float | None = None,
             bid_vol: int = 10, ask_vol: int = 10) -> None:
        self.book.update(Quote(instrument=instrument, bid=bid, ask=ask,
                               last=last if last is not None else (bid + ask) / 2,
                               bid_vol=bid_vol, ask_vol=ask_vol))

    def start(self, timeout: float = 0.0) -> bool:
        return True

    def stop(self) -> None:
        pass
