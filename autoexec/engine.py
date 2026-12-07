"""引擎：一次交易会话 = 行情 + 风控闸门 + OMS + 账户/熔断 + 收盘。

会话做的事（顺序固定）
----------------------
1. 读报单（`orders_<trade_date>.json`），校验交易日、逐组跑 `risk_policy.check_group`
2. 起行情（CTP 实时 / parquet 重放），等报价到位
3. 起 broker（paper / bridge / ctp）与 OMS（可断点续跑）
4. 循环：
     · TimesFM 闸门（`risk_state.json`，可定时重启预测）
     · 账户/单日熔断（−2% 停开、−4% 全平）
     · 开仓窗口、到期平仓、收盘强平
     · OMS 推进（追单 / all-or-none 回滚）
5. 落盘：`out/status_<date>.json`、`out/fills_<date>.jsonl`、`out/session_<date>.md`

与 pythonGO 的区别：状态机和账本在本机，换通道不用改策略。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from pathlib import Path

from .broker import BridgeBroker, CtpTraderBroker, PaperBroker
from .feed import CtpFeed, ParquetFeed
from .oms import OMS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "autoexec" / "out"
LIVE = ROOT / "execution" / "out" / "live"


# ---------------------------------------------------------------- 配置
@dataclass
class Config:
    orders: Path | None = None
    trade_date: str = ""
    broker: str = "paper"                 # paper / bridge / ctp
    feed: str = "ctp"                     # ctp / parquet / fake
    parquet_dir: Path | None = None
    replay_speed: float = 1.0

    equity: float = 10_000_000.0
    open_window: tuple[str, str] = ("09:35", "14:45")
    flat_at: str = "14:55"
    auto_close_dte: int = 7
    close_before_dte: int = 7

    gate_file: Path = LIVE / "risk_state.json"
    gate_refresh_sec: int = 600           # 0 = 不自动重算（只读现成文件）
    gate_max_age_sec: int = 3600
    gate_symbols: tuple[str, ...] = ("IF", "IH", "IM")
    use_gate: bool = True

    chase_ticks: int = 1
    max_chase: int = 3
    timeout_sec: float = 60.0
    retry_delay_sec: float = 2.0
    naked_timeout_sec: float = 15.0

    daily_stop_pct: float = 0.02
    daily_flatten_pct: float = 0.04
    margin_cap: float = 0.20              # 单品种保证金 / 权益

    heartbeat_sec: float = 5.0
    poll_sec: float = 1.0
    fake_quotes: dict = field(default_factory=dict)   # 自测：{instrument: (bid, ask)}
    duration_sec: float = 0.0             # >0 时到点自动收工（回放/演练用）
    dry_run: bool = False
    preflight: bool = True
    resume: bool = True
    verbose: bool = True
    out_dir: Path = OUT
    # 通道参数
    ctp_front: str = "tcp://182.254.243.31:30011"
    ctp_broker: str = "0001"
    ctp_investor: str = "SIMNOW_DEMO_ID"
    ctp_password: str = "1"
    ctp_appid: str = ""
    ctp_authcode: str = ""
    trade_front: str = "tcp://182.254.243.31:30011"

    def window(self) -> tuple[dtime, dtime]:
        a, b = self.open_window
        return dtime(*map(int, a.split(":"))), dtime(*map(int, b.split(":")))


def _parse_hhmm(s: str) -> dtime:
    return dtime(*map(int, str(s).split(":")))


# ---------------------------------------------------------------- 会话
class Session:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.date = cfg.trade_date or datetime.now().strftime("%Y-%m-%d")
        tag = f"{self.date.replace('-', '')}_{cfg.broker}"
        self.state_path = self.out / f"state_{tag}.json"
        self.fills_path = self.out / f"fills_{tag}.jsonl"
        self.status_path = self.out / f"status_{tag}.json"
        self.log_path = self.out / f"log_{tag}.jsonl"

        self.payload: dict = {}
        self.feed = None
        self.broker = None
        self.oms: OMS | None = None
        self.gate: dict = {}
        self.gate_ts = 0.0
        self.gate_block_logged = False
        self.equity0 = float(cfg.equity)
        self.pre_balance = float(cfg.equity)
        self.started = time.time()
        self.flat_done = False
        self.stop_reason = ""
        self.logs: list[dict] = []
        self.margin_by_prod: dict[str, float] = {}
        self.quote0: dict[str, dict] = {}     # 会话开始时的盘口（算滑点基准）

    # ------------------------------------------------------------ 日志
    def log(self, kind: str, **kw) -> None:
        rec = dict(ts=datetime.now().isoformat(timespec="seconds"), kind=kind, **kw)
        self.logs.append(rec)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if self.cfg.verbose:
            body = " ".join(f"{k}={v}" for k, v in kw.items())
            print(f"[{datetime.now():%H:%M:%S}] {kind:<14} {body}", flush=True)

    # ------------------------------------------------------------ 装载
    def load_orders(self) -> dict:
        cfg = self.cfg
        path = Path(cfg.orders) if cfg.orders else self._default_orders()
        if not path.exists():
            raise SystemExit(f"没有报单文件: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        td = str(payload.get("trade_date") or "")
        if td and td != self.date:
            msg = f"报单交易日 {td} ≠ 会话日 {self.date}"
            if cfg.feed == "parquet" or not cfg.orders:
                self.log("warn", msg=msg + "（回放/演练放行）")
            else:
                raise SystemExit(msg + "；用 --date 对齐或换文件")
        self.payload, self.orders_path = payload, path
        self.log("orders", file=path.name, groups=len(payload.get("groups") or []),
                 signal_date=payload.get("signal_date"), trade_date=td)
        return payload

    def _default_orders(self) -> Path:
        d = LIVE / f"orders_{self.date}.json"
        if d.exists():
            return d
        cands = sorted(LIVE.glob("orders_*.json"), key=lambda p: p.stat().st_mtime)
        return cands[-1] if cands else d

    # ------------------------------------------------------------ 闸门
    def preflight(self) -> None:
        """开仓前逐组跑风险体检（最坏损失 / 非法腿），不合规的直接剔除。"""
        try:
            from execution import risk_policy as R
        except Exception as e:
            self.log("warn", msg=f"risk_policy 不可用({e})，跳过开仓前体检")
            return
        groups, dropped = [], 0
        for g in self.payload.get("groups") or []:
            if g.get("action") != "open":
                groups.append(g)
                continue
            chk = R.check_group(g, self.equity0)
            if not chk.get("allow"):
                dropped += 1
                self.log("risk_drop", gid=g.get("group_id"), reason=chk.get("reason"))
                continue
            groups.append(g)
            self.log("risk_ok", gid=g.get("group_id"),
                     worst=round(float(chk.get("worst_loss") or 0)),
                     scenario=chk.get("worst_loss_scenario"))
        if dropped:
            self.payload["groups"] = groups
            self.log("risk_summary", kept=len(groups), dropped=dropped)

    def read_gate(self, force: bool = False) -> dict:
        cfg = self.cfg
        if not cfg.use_gate:
            self.gate = dict(decision=dict(block_open=False, derisk=False, scale=1.0,
                                           reason="gate off"))
            return self.gate
        p = Path(cfg.gate_file)
        st, fresh = {}, False
        if p.exists():
            try:
                st = json.loads(p.read_text(encoding="utf-8"))
                age = (datetime.now() - datetime.fromisoformat(st.get("ts"))).total_seconds()
                fresh = age <= cfg.gate_max_age_sec
                self.gate_ts = age
            except Exception:
                st, fresh = {}, False
        need = (not st) or (not fresh) or force
        if need and cfg.gate_refresh_sec >= 0:
            st = self.refresh_gate() or st
        self.gate = st or dict(decision=dict(block_open=False, derisk=False, scale=1.0,
                                             reason="没有风控文件"))
        d = self.gate.get("decision") or {}
        if d.get("block_open") and not self.gate_block_logged:
            self.gate_block_logged = True
            self.log("gate_block", driver=d.get("driver"), reason=d.get("reason"),
                     scale=d.get("scale"))
        elif not d.get("block_open"):
            self.gate_block_logged = False
        return self.gate

    def refresh_gate(self) -> dict | None:
        """调 TimesFM（execution/risk_guard.py）重算一次波动率闸门。"""
        try:
            from execution import risk_guard as RG
        except Exception as e:
            self.log("warn", msg=f"risk_guard 不可用({e})")
            return None
        cfg = dict(block_ratio=1.50, derisk_ratio=1.25, block_pct=0.95, derisk_pct=0.85)
        t0 = time.time()
        try:
            st = RG.build_state(list(self.cfg.gate_symbols), cfg, intraday=True)
            RG.write_atomic(Path(self.cfg.gate_file), st)
        except SystemExit as e:
            self.log("warn", msg=f"闸门重算失败: {e}")
            return None
        except Exception as e:
            self.log("warn", msg=f"闸门重算异常: {type(e).__name__}: {e}")
            return None
        d = st.get("decision") or {}
        self.log("gate", block=d.get("block_open"), scale=d.get("scale"),
                 driver=d.get("driver"), secs=round(time.time() - t0, 1))
        return st

    # ------------------------------------------------------------ 通道
    def make_feed(self):
        cfg = self.cfg
        insts = sorted({L["instrument_hint"] for g in self.payload.get("groups") or []
                        for L in g.get("legs") or [] if L.get("instrument_hint")})
        if cfg.feed == "parquet":
            d = Path(cfg.parquet_dir) if cfg.parquet_dir else \
                ROOT / "db" / "raw" / "tick" / datetime.now().strftime("%Y%m%d")
            self.feed = ParquetFeed(d, speed=cfg.replay_speed)
            self.log("feed", source="parquet", dir=str(d), ticks=len(self.feed.df),
                     speed=cfg.replay_speed)
        elif cfg.feed == "ctp":
            self.feed = CtpFeed(insts, front=cfg.ctp_front, broker=cfg.ctp_broker,
                                investor=cfg.ctp_investor, password=cfg.ctp_password,
                                appid=cfg.ctp_appid, authcode=cfg.ctp_authcode)
            self.log("feed", source="ctp", instruments=len(insts))
        else:
            from .feed import FakeFeed
            self.feed = FakeFeed(insts)
            for inst, (bid, ask) in (cfg.fake_quotes or {}).items():
                self.feed.push(inst, bid, ask)
            self.log("feed", source="fake", instruments=len(insts),
                     quotes=len(cfg.fake_quotes or {}))
        return self.feed

    def make_broker(self):
        cfg = self.cfg
        book = self.feed.book
        if cfg.broker == "paper":
            self.broker = PaperBroker(book, equity0=cfg.equity, verbose=cfg.verbose)
            self.log("broker", source="paper", equity=cfg.equity)
        elif cfg.broker == "bridge":
            self.broker = BridgeBroker(book, LIVE, self.date, self.payload,
                                       verbose=cfg.verbose)
            self.log("broker", source="bridge", dir=str(LIVE))
        elif cfg.broker == "ctp":
            b = CtpTraderBroker(book, front=cfg.trade_front, broker=cfg.ctp_broker,
                                investor=cfg.ctp_investor, password=cfg.ctp_password,
                                appid=cfg.ctp_appid, authcode=cfg.ctp_authcode,
                                verbose=cfg.verbose)
            if not b.start():
                raise SystemExit(f"CTP 交易通道连不上：{b.error}\n"
                                 f"→ 没拿到 AppID/AuthCode/授权 IP 之前请用 --broker paper")
            self.broker = b
            self.log("broker", source="ctp", investor=cfg.ctp_investor)
        else:
            raise SystemExit(f"未知 broker: {cfg.broker}")
        return self.broker

    # ------------------------------------------------------------ 账务
    def account(self) -> dict:
        acc = dict(self.broker.account() or {})
        if not acc:
            acc = dict(equity=self.equity0, balance=self.equity0,
                       pre_balance=self.pre_balance)
        acc.setdefault("pre_balance", self.pre_balance)
        return acc

    def daily_check(self) -> dict:
        try:
            from execution import risk_policy as R
            return R.daily_loss_check(self.account(), dict(
                daily_stop_pct=self.cfg.daily_stop_pct,
                daily_flatten_pct=self.cfg.daily_flatten_pct))
        except Exception:
            acc = self.account()
            eq, pre = float(acc.get("balance") or 0), float(acc.get("pre_balance") or 0)
            pct = (eq - pre) / pre if pre else 0.0
            return dict(day_pct=pct, block_open=pct <= -self.cfg.daily_stop_pct,
                        flatten=pct <= -self.cfg.daily_flatten_pct,
                        reason=f"单日 {pct * 100:+.2f}%")

    def margin_check(self, g: dict) -> bool:
        prod = str(g.get("product") or "")
        add = float(g.get("est_margin") or 0)
        cap = self.cfg.margin_cap * self.equity0
        if self.margin_by_prod.get(prod, 0.0) + add > cap:
            self.log("risk_drop", gid=g.get("group_id"),
                     reason=f"{prod} 保证金 {self.margin_by_prod.get(prod, 0) + add:,.0f} "
                            f"> 上限 {cap:,.0f}")
            return False
        self.margin_by_prod[prod] = self.margin_by_prod.get(prod, 0.0) + add
        return True

    # ------------------------------------------------------------ 平仓
    def flatten_all(self, reason: str, extra_ticks: int = 3) -> int:
        """按当前持仓反向平仓（paper/ctp 用），返回平仓手数。"""
        pos = self.broker.positions() or {}
        n = 0
        for inst, p in pos.items():
            qty = int(p.get("qty") or 0)
            if not qty:
                continue
            direction = "sell" if qty > 0 else "buy"
            q = self.feed.book.get(inst)
            if q is None or not q.tradable:
                self.log("flatten_skip", inst=inst, msg="无盘口")
                continue
            tick = 0.2 if (q.mid or 99) < 2000 else 1.0
            off = extra_ticks * tick
            px = round((q.bid - off) if direction == "sell" else (q.ask + off), 4)
            oid = self.broker.place(dict(instrument=inst, prod=p.get("prod") or inst[:2],
                                        direction=direction, offset="close",
                                        volume=abs(qty), limit=px, exchange=""))
            n += abs(qty)
            self.log("flatten_order", inst=inst, direction=direction, vol=abs(qty),
                     px=px, oid=oid, reason=reason)
        # 等成交（最长 10 秒）
        t0 = time.time()
        while time.time() - t0 < 10:
            self.broker.advance()
            left = sum(1 for p in (self.broker.positions() or {}).values()
                       if int(p.get("qty") or 0))
            if not left:
                break
            time.sleep(0.3)
        self.log("flatten_done", vol=n, reason=reason,
                 left=len([1 for p in (self.broker.positions() or {}).values()
                           if int(p.get("qty") or 0)]))
        return n

    def auto_close_dte(self) -> None:
        """剩余到期 ≤ auto_close_dte 的持仓自动平掉（对应 pythonGO 的 auto_close_dte）。"""
        thr = int(self.cfg.auto_close_dte)
        if thr <= 0:
            return
        pos = self.broker.positions() or {}
        if not pos:
            return
        today = datetime.now().date()
        hit = []
        for inst in list(pos):
            g = next((g for g in self.payload.get("groups") or []
                      for L in g.get("legs") or []
                      if str(L.get("instrument_hint")) == inst), None)
            if not g:
                continue
            exp = g.get("expiry")
            if not exp:
                continue
            try:
                dte = (datetime.fromisoformat(str(exp)[:10]).date() - today).days
            except Exception:
                continue
            if dte <= thr:
                hit.append(inst)
        if hit:
            self.log("auto_close", instruments=hit, dte_thr=thr)
            self.flatten_all(f"到期≤{thr}天", extra_ticks=2)

    # ------------------------------------------------------------ 主循环
    def run(self) -> dict:
        cfg = self.cfg
        self.load_orders()
        if cfg.preflight:
            self.preflight()
        self.make_feed()
        ok = self.feed.start()
        insts = sorted({L["instrument_hint"] for g in self.payload.get("groups") or []
                        for L in g.get("legs") or [] if L.get("instrument_hint")})
        if not self.feed.book.wait(insts, timeout=30):
            got = list(self.feed.book.snapshot())
            self.log("warn", msg=f"报价没到齐（已到 {len(got)}/{len(insts)}）",
                     missing=[i for i in insts if i not in got][:6])
            if cfg.feed == "ctp" and not got:
                raise SystemExit("行情一条都没到：检查前置/交易时段")
        self.quote0 = {i: dict(bid=float(q.bid), ask=float(q.ask), mid=float(q.mid or q.last))
                       for i, q in self.feed.book.snapshot().items() if i in insts}
        self.make_broker()
        self.oms = OMS(self.broker, self.feed.book,
                       chase_ticks=cfg.chase_ticks, max_chase=cfg.max_chase,
                       timeout_sec=cfg.timeout_sec, retry_delay_sec=cfg.retry_delay_sec,
                       naked_timeout_sec=cfg.naked_timeout_sec,
                       state_path=self.state_path, fills_path=self.fills_path,
                       event_path=self.log_path, verbose=cfg.verbose)
        self.oms.load(self.payload)
        if cfg.resume:
            self.oms.restore()

        self.read_gate()
        acc = self.account()
        self.pre_balance = float(acc.get("pre_balance") or cfg.equity)
        self.log("session_start", date=self.date, orders=self.orders_path.name,
                 groups=len(self.oms.groups), equity=round(self.equity0),
                 gate_scale=(self.gate.get("decision") or {}).get("scale"))

        w_start, w_end = cfg.window()
        last_hb = last_gate = 0.0
        end_ts = self.started + cfg.duration_sec if cfg.duration_sec > 0 else None
        flat_at = _parse_hhmm(cfg.flat_at)

        while True:
            now = time.time()
            clock = datetime.now().time()
            # 注意：不要在这里再调 broker.advance()——成交是一次性事件，
            # OMS.step() 里已经 advance 过了，重复调用会把成交吃掉。
            self.oms.step(now)

            # 1) 闸门：TimesFM 波动率激增 → 停开新仓
            if cfg.gate_refresh_sec > 0 and now - last_gate >= cfg.gate_refresh_sec:
                last_gate = now
                self.read_gate(force=True)
            blocked = bool(((self.gate.get("decision") or {}).get("block_open")))
            if blocked and not self.oms.halted:
                self.oms.halt("TimesFM 波动率激增（block_open）")
            elif not blocked and self.oms.halted and self.oms.halt_reason.startswith("TimesFM"):
                self.oms.resume()
                self.log("gate_clear", msg="波动率回落，恢复开仓")

            # 2) 账户熔断
            dl = self.daily_check()
            if dl.get("flatten") and not self.flat_done:
                self.flat_done = True
                self.stop_reason = dl.get("reason", "单日亏损熔断")
                self.log("daily_flatten", pct=dl.get("day_pct"), reason=self.stop_reason)
                self.oms.halt(self.stop_reason)
                self.flatten_all(self.stop_reason)
            elif dl.get("block_open") and not self.oms.halted:
                self.oms.halt(dl.get("reason", "单日亏损停开"))

            # 3) 窗口/收盘
            in_window = w_start <= clock <= w_end
            if not in_window and not self.oms.halted:
                self.log("outside_window", now=clock.strftime("%H:%M:%S"))
                self.oms.halt("开仓窗口外")
            if clock >= flat_at and not self.flat_done and self.broker.positions():
                self.flat_done = True
                self.stop_reason = "收盘强平"
                self.log("eod_flatten", at=cfg.flat_at)
                self.flatten_all("收盘强平")
            if clock < flat_at:
                self.auto_close_dte()

            # 4) 心跳/状态
            if now - last_hb >= cfg.heartbeat_sec:
                last_hb = now
                self.write_status()

            if end_ts and now >= end_ts:
                self.log("session_end", reason="duration")
                break
            if self.oms.halted and self.oms.halt_reason == "开仓窗口外" and self.flat_done:
                break
            if all(g.status not in ("pending", "working") for g in self.oms.groups) and \
                    self.flat_done:
                break
            time.sleep(cfg.poll_sec)

        self.write_status()
        rep = self.report()
        self.log("session_summary", **rep)
        return rep

    # ------------------------------------------------------------ 落盘
    def write_status(self) -> None:
        acc = self.account()
        st = dict(schema="tf3.autoexec.status.v1",
                  ts=datetime.now().isoformat(timespec="seconds"),
                  date=self.date, pid=os.getpid(), broker=cfg_name(self.broker),
                  orders=str(self.orders_path), equity=acc.get("equity"),
                  pre_balance=acc.get("pre_balance"),
                  close_profit=acc.get("close_profit"),
                  position_profit=acc.get("position_profit"),
                  day_pct=self.daily_check().get("day_pct"),
                  halted=bool(self.oms and self.oms.halted),
                  halt_reason=(self.oms.halt_reason if self.oms else ""),
                  gate=(self.gate.get("decision") if self.gate else {}),
                  positions=self.broker.positions(),
                  quote0=self.quote0,
                  account=acc)
        if self.oms:
            st["oms"] = self.oms.summary()
            st["groups"] = self.oms.status()["groups"]
        tmp = self.status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1, default=str),
                       encoding="utf-8")
        tmp.replace(self.status_path)

    def report(self) -> dict:
        acc = self.account()
        dl = self.daily_check()
        rep = dict(date=self.date, groups=len(self.payload.get("groups") or []),
                   fills=len(self.oms.fills) if self.oms else 0,
                   filled_vol=sum(f["volume"] for f in (self.oms.fills if self.oms else [])),
                   equity=acc.get("equity"), day_pnl=acc.get("close_profit"),
                   day_pct=dl.get("day_pct"), halted=bool(self.oms and self.oms.halted),
                   halt_reason=(self.oms.halt_reason if self.oms else ""),
                   positions=len(self.broker.positions() or {}),
                   rollbacks=sum(len(g.rollback) for g in (self.oms.groups if self.oms else [])),
                   status=str(self.status_path))
        self._write_report_md(rep)
        return rep

    def _write_report_md(self, rep: dict) -> None:
        p = self.out / f"session_{self.date.replace('-', '')}_{self.cfg.broker}.md"
        lines = [f"# 自建报单会话 {self.date}", "",
                 f"- 报单文件：`{self.orders_path}`",
                 f"- 通道：{cfg_name(self.broker)}　行情：{self.cfg.feed}",
                 f"- 组数 {rep['groups']} / 成交 {rep['fills']} 笔 / {rep['filled_vol']} 手",
                 f"- 权益 {rep['equity']}，当日 {rep['day_pnl']}（{rep['day_pct']}）",
                 f"- 熔断：{rep['halted']} {rep['halt_reason']}", "", "## 各组"]
        for g in (self.oms.groups if self.oms else []):
            lines.append(f"- `{g.gid}` {g.status}"
                         + (f"（{g.note}）" if g.note else "")
                         + "　腿：" + "，".join(
                             f"{L.instrument} {L.direction}{L.filled}/{L.target}@{L.avg:g}"
                             for L in g.legs))
        if self.oms and self.oms.fills:
            lines += ["", "## 成交"]
            for f in self.oms.fills:
                lines.append(f"- {f['ts']} {f['instrument']} {f['direction']}"
                             f" {f['volume']}@{f['price']:g}")
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cfg_name(obj) -> str:
    return getattr(obj, "name", type(obj).__name__) if obj is not None else "-"
