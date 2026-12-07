"""离线自测：不连 CTP、不等行情，用假盘口验证 OMS/撮合/闸门/熔断/续跑。

    python -m autoexec selftest
"""
from __future__ import annotations

import json
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from .broker import PaperBroker
from .engine import Config, Session
from .feed import FakeFeed
from .oms import OMS

PASS, FAIL = "ok", "NG"
_rows: list[tuple[str, str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    _rows.append((PASS if cond else FAIL, name, detail))
    print(f"  [{PASS if cond else FAIL}] {name}  {detail}")


def payload_aon(insts: list[str], volumes: list[int] | None = None) -> dict:
    vols = volumes or [1] * len(insts)
    legs = [dict(leg=i + 1, prod=inst[:2], exchange="CFFEX", yyyymm="202612",
                 cp="C" if "-C-" in inst else "P", strike=float(inst.rsplit("-", 1)[1]),
                 direction="sell", offset="open", volume=vols[i], ref_price=100.0,
                 tick=0.2, mult=100.0, dte=30, expiry="2026-12-18",
                 instrument_hint=inst) for i, inst in enumerate(insts)]
    return dict(schema="tf3.orders.v1", trade_date=datetime.now().strftime("%Y-%m-%d"),
                groups=[dict(group_id="g1", book="sv", product=insts[0][:2], action="open",
                             all_or_none=True, est_margin=200_000.0, dte=30,
                             expiry="2026-12-18", legs=legs)])


def tmpdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="tf3_autoexec_"))


# ---------------------------------------------------------------- 1 撮合
def t_paper_fill(tmp: Path) -> None:
    print("\n[1] 纸面撮合：卖打买一 / 买打卖一")
    book = FakeFeed().book
    b = PaperBroker(book, equity0=1_000_000, verbose=False)
    book.update(__import__("autoexec.feed", fromlist=["Quote"]).Quote(
        "IO2612-C-4050", bid=100.0, ask=100.2, bid_vol=5, ask_vol=5))
    b.place(dict(instrument="IO2612-C-4050", prod="IO", direction="sell",
                 offset="open", volume=3, limit=100.0))
    fills = b.advance()
    check("卖单成交在买一", len(fills) == 1 and fills[0]["price"] == 100.0, str(fills))
    check("持仓 -3 手", b.positions()["IO2612-C-4050"]["qty"] == -3,
          str(b.positions()))
    check("手续费按 REG(15元/手)", abs(b.fees - 45.0) < 1e-6, f"fees={b.fees}")
    # 部分成交受盘口量限制
    b2 = PaperBroker(book, equity0=1_000_000, verbose=False)
    b2.place(dict(instrument="IO2612-C-4050", prod="IO", direction="buy",
                  offset="open", volume=10, limit=100.2))
    f2 = b2.advance()
    check("买盘口只有 5 手 → 部分成交 5", sum(x["volume"] for x in f2) == 5, str(f2))
    check("对账自洽", b.reconcile()["ok"] and b2.reconcile()["ok"])


# ---------------------------------------------------------------- 2 追单
def t_chase(tmp: Path) -> None:
    print("\n[2] 追单：盘口无量 → 超时 → 加价重报 → 成交")
    from .feed import Quote
    book = FakeFeed().book
    book.update(Quote("IO2612-P-3850", bid=50.0, ask=50.2, bid_vol=0, ask_vol=0))
    b = PaperBroker(book, equity0=1_000_000, verbose=False)
    oms = OMS(b, book, chase_ticks=1, max_chase=3, timeout_sec=0.0,
              state_path=tmp / "s2.json", verbose=False)
    oms.load(payload_aon(["IO2612-P-3850"]))
    oms.step(now=0.0)
    L = oms.groups[0].legs[0]
    check("首次报单（卖价 = 买一 − 1 跳）", abs(L.limit - 49.8) < 1e-9, f"limit={L.limit}")
    oms.step(now=1.0)               # 超时 → attempts=2
    check("超时后加价一档", abs(L.limit - 49.6) < 1e-9 and L.attempts == 2,
          f"limit={L.limit} attempts={L.attempts}")
    book.update(Quote("IO2612-P-3850", bid=49.6, ask=49.8, bid_vol=10, ask_vol=10))
    oms.step(now=2.0)
    oms.step(now=3.0)
    check("放到 49.6 后成交", L.status == "filled" and L.filled == 1,
          f"status={L.status} filled={L.filled} avg={L.avg}")


# ---------------------------------------------------------------- 3 AON 回滚
def t_rollback(tmp: Path) -> None:
    print("\n[3] all-or-none：一条腿打不到 → 撤单 + 反向平掉已成交腿")
    from .feed import Quote
    book = FakeFeed().book
    book.update(Quote("IO2612-C-4050", bid=100.0, ask=100.2, bid_vol=10, ask_vol=10))
    book.update(Quote("IO2612-C-4250", bid=8.0, ask=8.2, bid_vol=0, ask_vol=0))
    b = PaperBroker(book, equity0=1_000_000, verbose=False)
    oms = OMS(b, book, chase_ticks=1, max_chase=1, timeout_sec=0.0,
              state_path=tmp / "s3.json", fills_path=tmp / "f3.jsonl", verbose=False)
    oms.load(payload_aon(["IO2612-C-4050", "IO2612-C-4250"]))
    oms.step(now=0.0)
    oms.step(now=1.0)               # 4050 成交；4250 追单用尽 → 回滚
    g = oms.groups[0]
    check("组状态 rolled_back", g.status == "rolled_back", g.status)
    check("回滚单 1 笔（反向买回）", len(g.rollback) == 1 and g.rollback[0]["direction"] == "buy",
          str(g.rollback))
    oms.step(now=2.0)
    oms.step(now=3.0)
    pos = b.positions()
    check("回滚后持仓归零", not pos or all(abs(p["qty"]) < 1 for p in pos.values()), str(pos))
    check("账本对账自洽", b.reconcile()["ok"], str(b.reconcile()))
    check("成交流水含 rollback 标记",
          any(f.get("note") == "rollback" for f in oms.fills), str(len(oms.fills)))


# ---------------------------------------------------------------- 4 闸门
def t_gate(tmp: Path) -> None:
    print("\n[4] TimesFM 闸门：block_open=true → 一手都不报")
    gate = tmp / "risk_state.json"
    gate.write_text(json.dumps(dict(
        ts=datetime.now().isoformat(timespec="seconds"),
        decision=dict(block_open=True, derisk=False, scale=0.5,
                      driver="IM", reason="波动率预测跳升")), ensure_ascii=False),
        encoding="utf-8")
    orders = tmp / "orders.json"
    orders.write_text(json.dumps(payload_aon(["IO2612-C-4050"])), encoding="utf-8")
    cfg = Config(orders=orders, trade_date=datetime.now().strftime("%Y-%m-%d"),
                 broker="paper", feed="fake", gate_file=gate, gate_refresh_sec=0,
                 timeout_sec=0.5, duration_sec=2.0, poll_sec=0.2, heartbeat_sec=1.0,
                 verbose=False, out_dir=tmp / "out",
                 fake_quotes={"IO2612-C-4050": (100.0, 100.2)})
    s = Session(cfg)
    rep = s.run()
    check("被闸门拦住（halted）", rep["halted"] and "TimesFM" in rep["halt_reason"],
          rep["halt_reason"])
    check("零成交", rep["fills"] == 0, f"fills={rep['fills']}")
    check("状态文件落盘", (tmp / "out" / f"status_{datetime.now():%Y%m%d}_paper.json").exists())


# ---------------------------------------------------------------- 5 熔断+强平
def t_daily_stop(tmp: Path) -> None:
    print("\n[5] 单日熔断：−5% → 停开 + 全平")
    orders = tmp / "orders.json"
    orders.write_text(json.dumps(payload_aon(["IO2612-C-4050"])), encoding="utf-8")
    cfg = Config(orders=orders, trade_date=datetime.now().strftime("%Y-%m-%d"),
                 broker="paper", feed="fake", gate_file=tmp / "nope.json", use_gate=False,
                 timeout_sec=0.5, duration_sec=3.0, poll_sec=0.2, heartbeat_sec=1.0,
                 verbose=False, out_dir=tmp / "out",
                 fake_quotes={"IO2612-C-4050": (100.0, 100.2)})
    s = Session(cfg)
    s.load_orders()
    s.make_feed()
    s.feed.start()
    s.make_broker()
    s.oms = OMS(s.broker, s.feed.book, timeout_sec=0.5, state_path=tmp / "s5.json",
                verbose=False)
    s.oms.load(s.payload)
    s.oms.step(now=0.0)
    s.oms.step(now=1.0)
    check("先建了仓", bool(s.broker.positions()), str(s.broker.positions()))
    s.broker.realized = -0.05 * cfg.equity      # 人为造 −5%
    dl = s.daily_check()
    check("熔断判定 flatten", dl["flatten"], f"day_pct={dl['day_pct']}")
    n = s.flatten_all("自测熔断")
    check("平仓手数 > 0 且持仓清零",
          n > 0 and not s.broker.positions(), f"n={n} pos={s.broker.positions()}")


# ---------------------------------------------------------------- 6 到期平仓
def t_auto_close(tmp: Path) -> None:
    print("\n[6] 到期平仓：expiry 距今 ≤ auto_close_dte → 自动平")
    from .feed import Quote
    p = payload_aon(["IO2612-C-4050"])
    p["groups"][0]["expiry"] = (datetime.now() + timedelta(days=3)).strftime("%Y-%m-%d")
    orders = tmp / "orders.json"
    orders.write_text(json.dumps(p), encoding="utf-8")
    cfg = Config(orders=orders, trade_date=datetime.now().strftime("%Y-%m-%d"),
                 broker="paper", feed="fake", gate_file=tmp / "nope.json", use_gate=False,
                 auto_close_dte=7, verbose=False, out_dir=tmp / "out",
                 fake_quotes={"IO2612-C-4050": (100.0, 100.2)})
    s = Session(cfg)
    s.load_orders()
    s.make_feed()
    s.feed.start()
    s.make_broker()
    s.feed.book.update(Quote("IO2612-C-4050", bid=100.0, ask=100.2,
                             bid_vol=10, ask_vol=10))
    from .oms import OMS as _OMS
    s.oms = _OMS(s.broker, s.feed.book, timeout_sec=0.0, state_path=tmp / "s6.json",
                 verbose=False)
    s.oms.load(s.payload)
    s.oms.step(now=0.0)
    s.oms.step(now=1.0)
    check("建仓成功", bool(s.broker.positions()), str(s.broker.positions()))
    s.auto_close_dte()
    check("到期自动平仓", not s.broker.positions(), str(s.broker.positions()))


# ---------------------------------------------------------------- 7 续跑
def t_resume(tmp: Path) -> None:
    print("\n[7] 断点续跑：state json 存/取一致")
    from .feed import Quote
    book = FakeFeed().book
    book.update(Quote("IO2612-C-4050", bid=100.0, ask=100.2, bid_vol=1, ask_vol=1))
    b = PaperBroker(book, equity0=1_000_000, verbose=False)
    sp = tmp / "s7.json"
    oms = OMS(b, book, chase_ticks=1, max_chase=3, timeout_sec=0.0,
              state_path=sp, verbose=False)
    oms.load(payload_aon(["IO2612-C-4050"], volumes=[5]))
    oms.step(now=0.0)
    oms.step(now=1.0)
    oms.save()
    check("状态文件存在", sp.exists())
    oms2 = OMS(PaperBroker(book, equity0=1_000_000, verbose=False), book,
               timeout_sec=0.0, state_path=sp, verbose=False)
    oms2.load(payload_aon(["IO2612-C-4050"], volumes=[5]))
    ok = oms2.restore()
    L = oms2.groups[0].legs[0]
    check("恢复成功（在途腿退回 pending 重报）",
          ok and L.filled == 1 and L.status == "pending",
          f"status={L.status} filled={L.filled}")


def main() -> int:
    print("=" * 70)
    print("autoexec 离线自测")
    print("=" * 70)
    tmp = tmpdir()
    try:
        t_paper_fill(tmp)
        t_chase(tmp)
        t_rollback(tmp)
        t_gate(tmp)
        t_daily_stop(tmp)
        t_auto_close(tmp)
        t_resume(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    bad = [r for r in _rows if r[0] == FAIL]
    print("\n" + "=" * 70)
    print(f"共 {len(_rows)} 项，通过 {len(_rows) - len(bad)}，失败 {len(bad)}")
    for r in bad:
        print(f"  NG: {r[1]}  {r[2]}")
    print("自测通过 ✅" if not bad else "自测失败 ❌")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
