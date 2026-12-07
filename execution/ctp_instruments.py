# -*- coding: utf-8 -*-
"""CTP 全量合约表 + 当前主力合约识别。

为什么要这个：仿真柜台的合约代码随月份滚动（`rb2601` 一到交割就没了），
硬编码的合约名会「订阅成功但收不到行情」。所以我们每次连上柜台先拉一遍全量合约，
再从行情里按持仓量（OpenInterest）挑每个品种的主力，落成映射表给信号链和报单用。

用法：
    :: 只拉合约表（约 3~8 秒，落 execution/out/live/instruments.json + .csv）
    .venv\\Scripts\\python.exe -m execution.ctp_instruments

    :: 顺便按持仓量挑主力（需要行情口，等 15 秒）
    .venv\\Scripts\\python.exe -m execution.ctp_instruments ^
        --md-front tcp://YOUR_CTP_FRONT:33435 --products rb,au,cu,i,m,TA,sc,IM,IF,IH,IC --wait 15

产出：
    execution/out/live/instruments.csv     全量合约（扁平表）
    execution/out/live/instruments.json    全量合约（结构化）
    execution/out/live/main_contracts.json 品种 → 主力合约（含持仓量/更新时刻）
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LIVE = Path(__file__).resolve().parents[1] / "execution" / "out" / "live"
FIELDS = ["InstrumentID", "ExchangeID", "ProductID", "InstrumentName", "DeliveryYear",
          "DeliveryMonth", "ExpireDate", "VolumeMultiple", "PriceTick", "InstLifePhase",
          "OptionsType", "UnderlyingInstrID", "StrikePrice", "IsTrading",
          "LongMarginRatio", "ShortMarginRatio", "ProductClass"]


def login_and_query(front: str, broker: str, investor: str, password: str,
                    timeout: float = 30.0, appid: str = "", authcode: str = "") -> list[dict]:
    from openctp_ctp import tdapi as t

    flow = Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_instr"
    flow.mkdir(parents=True, exist_ok=True)
    ev = {k: threading.Event() for k in ("login", "settle", "done")}
    rows: list[dict] = []
    info = {"login": "", "settle": "", "err": "", "front_id": 0, "session": 0}
    api = None

    class Spi(t.CThostFtdcTraderSpi):
        def OnFrontConnected(self):
            print(f"[instr] 前置已连接 {front}", flush=True)
            if appid and authcode:
                r = t.CThostFtdcReqAuthenticateField()
                r.BrokerID, r.UserID, r.AppID, r.AuthCode = broker, investor, appid, authcode
                api.ReqAuthenticate(r, 1)
            else:
                self._login()

        def OnRspAuthenticate(self, f, i, n, last):
            if i and i.ErrorID:
                info["err"] = f"auth {i.ErrorID}:{i.ErrorMsg}"
                ev["login"].set()
                return
            self._login()

        def _login(self):
            r = t.CThostFtdcReqUserLoginField()
            r.BrokerID, r.UserID, r.Password = broker, investor, password
            api.ReqUserLogin(r, 2)

        def OnRspUserLogin(self, f, i, n, last):
            eid = (i.ErrorID if i else 0) or 0
            if eid:
                info["err"] = f"login {eid}:{i.ErrorMsg}"
                ev["login"].set()
                return
            info["login"] = f.TradingDay
            info["front_id"], info["session"] = f.FrontID, f.SessionID
            print(f"[instr] 登录成功 trading_day={f.TradingDay} FrontID={f.FrontID}", flush=True)
            ev["login"].set()
            q = t.CThostFtdcSettlementInfoConfirmField()
            q.BrokerID, q.InvestorID = broker, investor
            api.ReqSettlementInfoConfirm(q, 3)

        def OnRspSettlementInfoConfirm(self, f, i, n, last):
            info["settle"] = "ok" if not (i and i.ErrorID) else f"{i.ErrorID}:{i.ErrorMsg}"
            print(f"[instr] 结算单 {info['settle']} → 查合约", flush=True)
            ev["settle"].set()
            q = t.CThostFtdcQryInstrumentField()      # 全部留空 = 全量
            api.ReqQryInstrument(q, 4)

        def OnRspQryInstrument(self, f, i, n, last):
            if i and i.ErrorID:
                info["err"] = f"query {i.ErrorID}:{i.ErrorMsg}"
                ev["done"].set()
                return
            if f:
                rows.append({k: getattr(f, k, None) for k in FIELDS})
                if len(rows) % 5000 == 0:
                    print(f"[instr] 已收 {len(rows)} 条…", flush=True)
            if last:
                ev["done"].set()

        def OnRspError(self, i, n, last):
            if i and i.ErrorID:
                info["err"] = f"error {i.ErrorID}:{i.ErrorMsg}"
                print(f"[instr] OnRspError {i.ErrorID}:{i.ErrorMsg}", flush=True)

    api = t.CThostFtdcTraderApi.CreateFtdcTraderApi(str(flow))
    spi = Spi()                     # 必须留引用，否则被 GC 掉就没有回调
    api.RegisterSpi(spi)
    api.SubscribePrivateTopic(t.THOST_TERT_QUICK)
    api.RegisterFront(front)
    api.Init()
    ev["login"].wait(timeout)
    ev["done"].wait(timeout)
    time.sleep(0.5)
    try:
        api.Release()
    except Exception:
        pass
    if info["err"] and not rows:
        raise SystemExit(f"[instr] 失败：{info['err']}")
    print(f"[instr] 共 {len(rows)} 个合约（login={info['login']} settle={info['settle']}）", flush=True)
    return rows


def oi_rank(md_front: str, broker: str, investor: str, password: str,
            contracts: list[str], wait: float = 15.0) -> dict:
    """连行情口，订阅一批合约，按最后一笔的持仓量排序。"""
    from openctp_ctp import mdapi as m

    flow = Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_instr_md"
    flow.mkdir(parents=True, exist_ok=True)
    ev_login, ev_tick = threading.Event(), threading.Event()
    oi, last = {}, {}
    api = None

    class Spi(m.CThostFtdcMdSpi):
        def OnFrontConnected(self):
            r = m.CThostFtdcReqUserLoginField()
            r.BrokerID, r.UserID, r.Password = broker, investor, password
            api.ReqUserLogin(r, 1)

        def OnRspUserLogin(self, f, i, n, last_):
            if i and i.ErrorID:
                print(f"[instr-md] 登录失败 {i.ErrorID}:{i.ErrorMsg}", flush=True)
                ev_login.set()
                return
            print(f"[instr-md] 行情登录成功 → 订阅 {len(contracts)} 个合约", flush=True)
            ev_login.set()
            api.SubscribeMarketData([c.encode() for c in contracts], len(contracts))

        def OnRtnDepthMarketData(self, f):
            try:
                oi[f.InstrumentID] = float(f.OpenInterest)
                last[f.InstrumentID] = float(f.LastPrice)
                ev_tick.set()
            except Exception:
                pass

    api = m.CThostFtdcMdApi.CreateFtdcMdApi(str(flow))
    spi = Spi()                     # 同上，留引用
    api.RegisterSpi(spi)
    api.RegisterFront(md_front)
    api.Init()
    ev_login.wait(15)
    t0 = time.time()
    while time.time() - t0 < wait:
        ev_tick.wait(1.0)
        ev_tick.clear()
    try:
        api.Release()
    except Exception:
        pass
    out = {c: {"oi": oi.get(c, 0.0), "last": last.get(c)} for c in contracts}
    got = sum(1 for v in out.values() if v["oi"] > 0)
    print(f"[instr-md] {got}/{len(contracts)} 个合约有持仓量", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctp_instruments")
    ap.add_argument("--front", default="tcp://YOUR_CTP_FRONT:33433")
    ap.add_argument("--md-front", default="")
    ap.add_argument("--broker", default="6666")
    ap.add_argument("--investor", default="YOUR_INVESTOR_ID")
    ap.add_argument("--password", default="YOUR_PASSWORD")
    ap.add_argument("--products", default="rb,hc,i,j,jm,au,ag,cu,al,zn,ni,sn,sc,TA,MA,FG,SA,m,y,p,c,v,pp,eb,eg,pg,ru,bu,IM,IF,IH,IC")
    ap.add_argument("--wait", type=float, default=15.0)
    ap.add_argument("--timeout", type=float, default=45.0)
    a = ap.parse_args(argv)

    LIVE.mkdir(parents=True, exist_ok=True)
    rows = login_and_query(a.front, a.broker, a.investor, a.password, a.timeout)

    # ---------- 落盘
    if rows:
        keys = list(rows[0].keys())
        with open(LIVE / "instruments.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    (LIVE / "instruments.json").write_text(
        json.dumps({"ts": stamp, "front": a.front, "broker": a.broker,
                    "count": len(rows), "instruments": rows}, ensure_ascii=False),
        encoding="utf-8")

    # ---------- 概览
    by_ex = Counter(r["ExchangeID"] for r in rows)
    by_pc = Counter(r["ProductClass"] for r in rows)
    print("[instr] 交易所分布：" + "  ".join(f"{k or '?'}={v}" for k, v in by_ex.most_common()))
    print("[instr] ProductClass：" + "  ".join(f"{k or '?'}={v}" for k, v in by_pc.most_common()))

    # ---------- 候选合约（未到期 + 可交易）
    wanted = [p.strip() for p in a.products.split(",") if p.strip()]
    cand: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        pid = (r.get("ProductID") or "").strip()
        if pid not in wanted:
            continue
        if r.get("OptionsType"):            # 排除期权，只留期货
            continue
        if not r.get("IsTrading", 1):
            continue
        exp = str(r.get("ExpireDate") or "")
        if exp and exp < time.strftime("%Y%m%d"):
            continue
        cand[pid].append(r["InstrumentID"])
    for k in cand:
        cand[k].sort()
    print(f"[instr] 候选期货合约：{sum(len(v) for v in cand.values())} 个，覆盖 {len(cand)} 个品种")

    # ---------- 主力识别（按持仓量）
    main_map = {}
    if a.md_front and cand:
        flat = [c for v in cand.values() for c in v]
        oi = oi_rank(a.md_front, a.broker, a.investor, a.password, flat, a.wait)
        for pid, lst in cand.items():
            best = max(lst, key=lambda c: oi.get(c, {}).get("oi", 0.0))
            main_map[pid] = {"instrument": best, "oi": oi.get(best, {}).get("oi", 0.0),
                             "last": oi.get(best, {}).get("last"),
                             "candidates": [{"instrument": c, "oi": oi.get(c, {}).get("oi", 0.0)}
                                            for c in sorted(lst, key=lambda c: -oi.get(c, {}).get("oi", 0.0))[:4]]}
        (LIVE / "main_contracts.json").write_text(
            json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "md-oi",
                        "md_front": a.md_front, "map": main_map}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print("\n[instr] 主力合约（按持仓量）")
        for pid in wanted:
            m = main_map.get(pid)
            if not m:
                continue
            print(f"  {pid:4s} → {m['instrument']:10s} oi={m['oi']:>10.0f}  "
                  f"次选 {', '.join(c['instrument'] for c in m['candidates'][1:3])}")
    else:
        print("[instr] 未指定 --md-front，跳过主力识别（只落全量合约表）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
