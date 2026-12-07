"""命令行：plan / run / status / replay / selftest。

    python -m autoexec plan  --date 2026-11-17           # 出单（调 execution.run_all_daily）
    python -m autoexec run   --orders ... --broker paper --feed ctp
    python -m autoexec run   --feed parquet --date 2026-11-18 --speed 50   # 回放当天
    python -m autoexec status
    python -m autoexec selftest
    python -m autoexec ctp-check --ctp-config execution/out/live/ctp.json   # 仿真账户体检
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .engine import OUT, LIVE, Config, Session


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--orders", type=Path, default=None, help="报单 json（默认 live/orders_<date>.json）")
    p.add_argument("--date", default="", help="交易日 YYYY-MM-DD（默认今天）")
    p.add_argument("--broker", default="paper", choices=["paper", "bridge", "ctp"])
    p.add_argument("--feed", default="ctp", choices=["ctp", "parquet", "fake"])
    p.add_argument("--parquet-dir", type=Path, default=None)
    p.add_argument("--speed", type=float, default=1.0, help="parquet 回放倍速")
    p.add_argument("--equity", type=float, default=10_000_000.0)
    p.add_argument("--no-gate", action="store_true", help="不读 TimesFM 闸门")
    p.add_argument("--gate-file", type=Path, default=LIVE / "risk_state.json")
    p.add_argument("--gate-refresh-sec", type=int, default=600, help="0=只读现成文件")
    p.add_argument("--open-window", default="09:35,14:45")
    p.add_argument("--flat-at", default="14:55")
    p.add_argument("--auto-close-dte", type=int, default=7)
    p.add_argument("--chase-ticks", type=int, default=1)
    p.add_argument("--max-chase", type=int, default=3)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--daily-stop", type=float, default=0.02)
    p.add_argument("--daily-flatten", type=float, default=0.04)
    p.add_argument("--margin-cap", type=float, default=0.20)
    p.add_argument("--duration", type=float, default=0.0, help="跑多久自动收工（秒）")
    p.add_argument("--poll", type=float, default=1.0)
    p.add_argument("--heartbeat", type=float, default=5.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-preflight", action="store_true",
                   help="跳过开仓前最坏损失体检（仅回放/演练用）")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--fake-quote", action="append", default=[],
                   metavar="合约=买/卖", help="假行情（离线演练）：--fake-quote MO2612-C-6300=217.4/217.6")
    # ---- CTP 账号（仿真/实盘）：优先读 --ctp-config 的 json，命令行可覆盖 ----
    p.add_argument("--ctp-config", type=Path,
                   default=LIVE / "ctp.json",
                   help="CTP 账号配置 json（broker_id/investor/password/trade_front/md_front/appid/authcode）")
    p.add_argument("--trade-front", default=None)
    p.add_argument("--md-front", default=None)
    p.add_argument("--broker-id", default=None, help="CTP BrokerID，SimNow 为 9999")
    p.add_argument("--investor", default=None)
    p.add_argument("--password", default=None)
    p.add_argument("--appid", default=None)
    p.add_argument("--authcode", default=None)


def _parse_fake_quotes(items) -> dict:
    out = {}
    for it in items or []:
        try:
            inst, px = str(it).split("=")
            bid, ask = px.split("/")
            out[inst.strip()] = (float(bid), float(ask))
        except Exception:
            print(f"[fake-quote] 忽略无法解析的项：{it}（应形如 MO2612-C-6300=217.4/217.6）")
    return out


def load_ctp(path: Path) -> dict:
    """读 CTP 账号 json（不存在就返回空）。"""
    try:
        if path and Path(path).exists():
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            return {k: v for k, v in d.items() if v is not None}
    except Exception as e:                                        # noqa: BLE001
        print(f"[ctp-config] 读取失败 {path}: {e}")
    return {}


def build_cfg(a: argparse.Namespace) -> Config:
    w = tuple(str(a.open_window).split(","))
    ctp = load_ctp(getattr(a, "ctp_config", None))
    for cli_key, cfg_key in [("trade_front", "trade_front"), ("md_front", "ctp_front"),
                             ("broker_id", "ctp_broker"), ("investor", "ctp_investor"),
                             ("password", "ctp_password"), ("appid", "ctp_appid"),
                             ("authcode", "ctp_authcode")]:
        v = getattr(a, cli_key, None) or ctp.get(cli_key)
        if v:
            ctp[cfg_key] = v
    return Config(
        orders=a.orders, trade_date=a.date, broker=a.broker, feed=a.feed,
        parquet_dir=a.parquet_dir, replay_speed=a.speed, equity=a.equity,
        open_window=(w[0], w[1]), flat_at=a.flat_at, auto_close_dte=a.auto_close_dte,
        gate_file=a.gate_file, gate_refresh_sec=a.gate_refresh_sec, use_gate=not a.no_gate,
        chase_ticks=a.chase_ticks, max_chase=a.max_chase, timeout_sec=a.timeout,
        daily_stop_pct=a.daily_stop, daily_flatten_pct=a.daily_flatten,
        margin_cap=a.margin_cap, duration_sec=a.duration, poll_sec=a.poll,
        heartbeat_sec=a.heartbeat, resume=not a.no_resume, dry_run=a.dry_run,
        preflight=not a.no_preflight,
        verbose=not a.quiet,
        fake_quotes=_parse_fake_quotes(getattr(a, "fake_quote", None)),
        ctp_front=ctp.get("ctp_front") or Config.ctp_front,
        trade_front=ctp.get("trade_front") or Config.trade_front,
        ctp_broker=str(ctp.get("ctp_broker") or Config.ctp_broker),
        ctp_investor=str(ctp.get("ctp_investor") or Config.ctp_investor),
        ctp_password=str(ctp.get("ctp_password") or Config.ctp_password),
        ctp_appid=str(ctp.get("ctp_appid") or ""),
        ctp_authcode=str(ctp.get("ctp_authcode") or ""))


def cmd_run(a: argparse.Namespace) -> int:
    cfg = build_cfg(a)
    rep = Session(cfg).run()
    print("\n=== 会话小结 ===")
    for k, v in rep.items():
        print(f"  {k:<12} {v}")
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    """出单：信号日 → 票据 → 报单（复用 execution 流水线，不重复实现）"""
    date = a.date or "2026-11-17"
    print(f"[plan] signal_date={date} → execution.run_all_daily")
    r = subprocess.run([sys.executable, "-m", "execution.run_all_daily", date],
                       cwd=str(Path(__file__).resolve().parent.parent))
    if r.returncode != 0:
        print(f"[plan] 失败 rc={r.returncode}")
        return r.returncode
    cands = sorted(LIVE.glob("orders_*.json"), key=lambda p: p.stat().st_mtime)
    if not cands:
        print("[plan] 没有产出 orders_*.json")
        return 1
    p = cands[-1]
    payload = json.loads(p.read_text(encoding="utf-8"))
    print(f"[plan] 最新报单 {p.name}　交易日 {payload.get('trade_date')}　"
          f"{len(payload.get('groups') or [])} 组")
    for g in payload.get("groups") or []:
        print(f"       {g.get('group_id'):<16} {g.get('action')} margin={g.get('est_margin')}"
              f" 腿={len(g.get('legs') or [])}")
    print(f"[plan] 下一步：python -m autoexec run --orders {p} --broker paper --feed ctp")
    return 0


def cmd_status(a: argparse.Namespace) -> int:
    files = sorted(OUT.glob("status_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        print(f"[status] {OUT} 里没有 status_*.json")
        return 1
    st = json.loads(files[-1].read_text(encoding="utf-8"))
    print(json.dumps({k: st.get(k) for k in
                      ("ts", "date", "broker", "equity", "day_pct", "halted",
                       "halt_reason", "oms", "positions")},
                     ensure_ascii=False, indent=1, default=str))
    print(f"[status] 文件 {files[-1]}")
    return 0


def cmd_ctp_check(a: argparse.Namespace) -> int:
    """仿真账户体检：登录交易前置 → 查资金/持仓 → （可选）登录行情并订阅 → 退出。

    只读，不下单。
    """
    import time
    from .broker import CtpTraderBroker
    from .feed import QuoteBook

    cfg = build_cfg(a)
    print("=" * 66)
    print(f"CTP 体检  交易前置 {cfg.trade_front}  行情前置 {cfg.ctp_front}")
    print(f"          BrokerID={cfg.ctp_broker}  Investor={cfg.ctp_investor}  "
          f"AppID={'有' if cfg.ctp_appid else '无'}  AuthCode={'有' if cfg.ctp_authcode else '无'}")
    print("=" * 66)

    book = QuoteBook()
    b = CtpTraderBroker(book, front=cfg.trade_front, broker=cfg.ctp_broker,
                        investor=cfg.ctp_investor, password=cfg.ctp_password,
                        appid=cfg.ctp_appid, authcode=cfg.ctp_authcode)
    t0 = time.time()
    ok = b.start(timeout=25.0)
    print(f"[交易] 登录 {'成功' if ok else '失败'}  用时 {time.time()-t0:.1f}s"
          + ("" if ok else f"  原因：{b.error}"))
    if ok:
        snap = b.wait_account(timeout=10.0)
        print(f"[交易] 资金快照 {snap or '（空：柜台未返回）'}")
        pos = b.positions()
        print(f"[交易] 持仓 {len(pos)} 个合约")
        for inst, p in list(pos.items())[:15]:
            print(f"        {inst:>18} qty={p.get('qty')} 昨={p.get('yd')} 今={p.get('today')} "
                  f"均价={p.get('avg'):.3f}")
        b.close()

    # 行情
    from .feed import CtpFeed
    f = CtpFeed(a.instruments.split(",") if getattr(a, "instruments", "") else [],
                front=cfg.ctp_front, broker=cfg.ctp_broker,
                investor=cfg.ctp_investor, password=cfg.ctp_password,
                appid=cfg.ctp_appid, authcode=cfg.ctp_authcode)
    t0 = time.time()
    ok2 = f.start(timeout=25.0)
    print(f"[行情] 登录 {'成功' if ok2 else '失败'}  用时 {time.time()-t0:.1f}s"
          + ("" if ok2 else f"  原因：{f.error}"))
    if ok2:
        time.sleep(3)
        snap = f.book.snapshot()
        print(f"[行情] 已收 {len(snap)} 个合约的 tick")
        for inst, q in list(snap.items())[:8]:
            print(f"        {inst:>18} bid={q.bid:.2f} ask={q.ask:.2f} last={q.last:.2f} 量={q.bid_vol}/{q.ask_vol}")
        f.stop()

    print("=" * 66)
    print("体检结论：" + ("交易+行情都通，可以跑 paper 演练 / 1 手限价单验收"
                        if ok and ok2 else
                        ("交易通、行情不通（可先用本地 tick 回放）" if ok else
                         "未通过：检查 前置地址 / BrokerID / 账号密码 / AppID+AuthCode / 授权 IP")))
    return 0 if (ok and ok2) else 1


def cmd_selftest(a: argparse.Namespace) -> int:
    from .selftest import main as st
    return st()


def main() -> None:
    ap = argparse.ArgumentParser(prog="autoexec", description="自建报单交易系统")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="跑一次交易会话")
    _common(p)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("plan", help="出单（signal_date → orders）")
    p.add_argument("--date", default="")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("pipeline", help="全链路：采集→整合→预测→选品→出单→执行→记录→报告")
    from .pipeline import add_args as _pipe_args
    _pipe_args(p)
    p.set_defaults(fn=lambda a: __import__(
        "autoexec.pipeline", fromlist=["main"]).main(sys.argv[2:]))
    p = sub.add_parser("status", help="看最近一次会话状态")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("ctp-check", help="仿真账户体检（只读：登录+查资金/持仓+行情）")
    p.add_argument("--instruments", default="", help="要试订阅的合约，逗号分隔，如 im2612,io2612-c-4000")
    _common(p)
    p.set_defaults(fn=cmd_ctp_check)
    p = sub.add_parser("selftest", help="离线自测（无需行情/客户端）")
    p.set_defaults(fn=cmd_selftest)
    a = ap.parse_args()
    raise SystemExit(a.fn(a))


if __name__ == "__main__":
    main()
