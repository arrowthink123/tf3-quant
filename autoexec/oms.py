"""OMS：组/腿状态机（追单、all-or-none 回滚、持久化、断点续跑）。

为什么自己写一套
----------------
pythonGO 里那套逻辑只能跑在无限易里，参数/状态全在客户端；本包要让「自建系统」
自己掌握状态机，才能换 broker（paper / bridge / ctp）而不改策略。

规则（与 pythonGO/Tf3LegExecutor.py 保持一致，避免两套口径）
----------------------------------------------------------
* **串行**：一组做完再做下一组
* **限价追单**：买 = 卖一 + chase_ticks×第几次×tick；卖 = 买一 − 同理
* **超时**：撤单 → attempts+1 → 重报（最多 max_chase 次）
* **all-or-none**：任一腿失败 → 撤掉所有在途腿 → 已成交腿反向平掉（记 rollback）
* **持久化**：每次状态变化写 json，重启后按 `resume=True` 接着做
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .broker import Broker
from .feed import QuoteBook


def round_tick(px: float, tick: float) -> float:
    if not tick or tick <= 0:
        return round(px, 4)
    n = round(px / tick)
    dec = max(0, -int(round(math.log10(tick)))) if tick < 1 else 0
    return round(n * tick, dec)


@dataclass
class LegState:
    idx: int
    instrument: str
    prod: str
    direction: str
    offset: str
    target: int
    tick: float
    ref: float
    limit: float = 0.0
    filled: int = 0
    avg: float = 0.0
    order_id: str | None = None
    attempts: int = 0
    deadline: float = 0.0
    status: str = "pending"       # pending/working/filled/failed/skipped/rolled
    msg: str = ""

    @property
    def remaining(self) -> int:
        return max(0, self.target - self.filled)


@dataclass
class GroupState:
    gid: str
    raw: dict
    action: str
    aon: bool
    est_margin: float
    legs: list[LegState]
    status: str = "pending"       # pending/working/filled/rolled_back/rejected/skipped
    note: str = ""
    started: float = 0.0
    finished: float = 0.0
    rollback: list[dict] = field(default_factory=list)


class OMS:
    def __init__(self, broker: Broker, book: QuoteBook, *,
                 chase_ticks: int = 1, max_chase: int = 3, timeout_sec: float = 60.0,
                 retry_delay_sec: float = 2.0, naked_timeout_sec: float = 15.0,
                 state_path: Path | None = None, fills_path: Path | None = None,
                 event_path: Path | None = None, verbose: bool = True) -> None:
        self.broker = broker
        self.book = book
        self.chase_ticks = int(chase_ticks)
        self.max_chase = int(max_chase)
        self.timeout_sec = float(timeout_sec)
        self.retry_delay_sec = float(retry_delay_sec)
        self.naked_timeout_sec = float(naked_timeout_sec)
        self.state_path = Path(state_path) if state_path else None
        self.fills_path = Path(fills_path) if fills_path else None
        self.event_path = Path(event_path) if event_path else None
        self.verbose = verbose
        self.groups: list[GroupState] = []
        self.gi = -1
        self.halted = False
        self.halt_reason = ""
        self.events: list[dict] = []
        self.fills: list[dict] = []
        self._lock = threading.RLock()
        self._open_orders: dict[str, tuple[int, int]] = {}   # order_id -> (gi, li)

    # ------------------------------------------------------------ 装载
    def load(self, payload: dict) -> None:
        with self._lock:
            self.groups = []
            for g in payload.get("groups") or []:
                legs = []
                for j, l in enumerate(g.get("legs") or []):
                    legs.append(LegState(
                        idx=j, instrument=str(l.get("instrument_hint") or l.get("instrument") or ""),
                        prod=str(l.get("prod") or "").upper(), direction=str(l["direction"]),
                        offset=str(l.get("offset") or "open"), target=int(l.get("volume") or 0),
                        tick=float(l.get("tick") or 0), ref=float(l.get("ref_price") or 0)))
                self.groups.append(GroupState(
                    gid=str(g.get("group_id")), raw=g, action=str(g.get("action") or "open"),
                    aon=bool(g.get("all_or_none", True)),
                    est_margin=float(g.get("est_margin") or 0), legs=legs))
            if self.verbose:
                print(f"[oms] 装载 {len(self.groups)} 组 / "
                      f"{sum(len(g.legs) for g in self.groups)} 腿", flush=True)

    def restore(self) -> bool:
        """断点续跑：把 state json 里的组状态贴回来。"""
        if not (self.state_path and self.state_path.exists()):
            return False
        try:
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        by_id = {g.gid: g for g in self.groups}
        n = 0
        for gs in st.get("groups") or []:
            g = by_id.get(str(gs.get("gid")))
            if not g:
                continue
            g.status, g.note = gs.get("status", "pending"), gs.get("note", "")
            g.started, g.finished = float(gs.get("started") or 0), float(gs.get("finished") or 0)
            g.rollback = gs.get("rollback") or []
            for ls in gs.get("legs") or []:
                if ls.get("idx") is None or ls["idx"] >= len(g.legs):
                    continue
                L = g.legs[ls["idx"]]
                for k in ("status", "msg", "order_id", "limit"):
                    if k in ls:
                        setattr(L, k, ls[k])
                for k in ("filled", "attempts"):
                    if k in ls:
                        setattr(L, k, int(ls[k] or 0))
                if "avg" in ls:
                    L.avg = float(ls["avg"] or 0)
                if "deadline" in ls:
                    L.deadline = float(ls["deadline"] or 0)
            n += 1
        self.halted = bool(st.get("halted"))
        self.halt_reason = st.get("halt_reason", "")
        self.gi = int(st.get("gi", -1))
        # 续跑时把「上次在途」的腿退回 pending，重新报单前先撤旧单
        for g in self.groups:
            for L in g.legs:
                if L.status == "working":
                    L.status, L.order_id = "pending", None
        if self.verbose and n:
            print(f"[oms] 续跑：恢复 {n} 组状态（gi={self.gi}, halted={self.halted}）", flush=True)
        return n > 0

    # ------------------------------------------------------------ 状态
    def status(self) -> dict:
        return dict(
            schema="tf3.autoexec.v1", ts=datetime.now().isoformat(timespec="seconds"),
            gi=self.gi, halted=self.halted, halt_reason=self.halt_reason,
            groups=[dict(gid=g.gid, action=g.action, status=g.status, note=g.note,
                         started=g.started, finished=g.finished,
                         est_margin=g.est_margin, rollback=g.rollback,
                         legs=[dict(idx=L.idx, instrument=L.instrument,
                                    direction=L.direction, offset=L.offset,
                                    target=L.target, filled=L.filled, avg=L.avg,
                                    limit=L.limit, order_id=L.order_id,
                                    attempts=L.attempts, status=L.status, msg=L.msg,
                                    deadline=L.deadline) for L in g.legs])
                    for g in self.groups])

    def save(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.status(), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)

    def _log(self, kind: str, **kw) -> None:
        rec = dict(ts=datetime.now().isoformat(timespec="seconds"), kind=kind, **kw)
        self.events.append(rec)
        if self.event_path:                      # 和 engine 的事件流合并成一份时间线
            try:
                self.event_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.event_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + chr(10))
            except Exception:
                pass
        if self.verbose:
            print(f"[{kind}] " + " ".join(f"{k}={v}" for k, v in kw.items() if k != "note"),
                  flush=True)
        self.save()

    # ------------------------------------------------------------ 主循环
    def step(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            for f in self.broker.advance(now):
                self._on_fill(f, now)
            if self.halted:
                return
            gi = self._next_group()
            if gi is None:
                return
            g = self.groups[gi]
            if g.status == "pending":
                g.status, g.started = "working", now
                for L in g.legs:
                    L.status = "pending"
                self._log("group_start", gid=g.gid, action=g.action, aon=g.aon,
                          margin=round(g.est_margin))
            self._drive(g, now)
            self._maybe_finish(g, now)

    def _next_group(self) -> int | None:
        for i, g in enumerate(self.groups):
            if g.status in ("pending", "working"):
                if i != self.gi and g.status == "pending":
                    self.gi = i
                return i
        return None

    def _drive(self, g: GroupState, now: float) -> None:
        for L in g.legs:
            if L.status in ("filled", "failed", "skipped", "rolled") or L.target <= 0:
                continue
            if L.status == "working":
                if now - L.deadline < 0:
                    continue
                # 超时：撤单 → 追单或失败
                if L.order_id:
                    self.broker.cancel(L.order_id)
                if L.filled >= L.target:
                    L.status = "filled"
                    continue
                if L.attempts >= self.max_chase:
                    L.status, L.msg = "failed", "追单次数用尽"
                    self._log("leg_fail", gid=g.gid, inst=L.instrument, msg=L.msg)
                    continue
                L.status, L.order_id = "pending", None
                self._log("chase", gid=g.gid, inst=L.instrument, attempt=L.attempts + 1,
                          filled=L.filled, target=L.target)
            if L.status == "pending":
                self._send(g, L, now)

    def _limit(self, L: LegState) -> float | None:
        q = self.book.get(L.instrument)
        if q is None or not q.tradable:
            return None
        off = self.chase_ticks * max(L.attempts, 1) * (L.tick or 0)
        if L.direction == "buy":
            px = (q.ask or q.last) + off
            if q.upper:
                px = min(px, q.upper)
        else:
            px = (q.bid or q.last) - off
            if q.lower:
                px = max(px, q.lower)
        if not px or px <= 0:
            return None
        return round_tick(px, L.tick)

    def _send(self, g: GroupState, L: LegState, now: float) -> None:
        L.attempts += 1                    # 先计次数，超价跳数随次数递增
        px = self._limit(L)
        if px is None:
            L.attempts -= 1
            return                         # 等盘口
        L.limit = px
        leg = dict(instrument=L.instrument, prod=L.prod, direction=L.direction,
                   offset=L.offset, volume=L.remaining, limit=px,
                   exchange=str(g.raw.get("legs", [{}])[L.idx].get("exchange", "")))
        oid = self.broker.place(leg)
        if not oid:
            L.status, L.msg = "failed", "broker 拒单"
            return
        L.order_id, L.status = oid, "working"
        L.deadline = now + self.timeout_sec
        if oid not in ("", None):
            self._open_orders[oid] = (self.gi, L.idx)
        self._log("order", gid=g.gid, inst=L.instrument, direction=L.direction,
                  vol=L.remaining, px=px, oid=oid, attempt=L.attempts)

    def _on_fill(self, f: dict, now: float) -> None:
        with self._lock:
            loc = self._open_orders.get(str(f.get("order_id")))
            if loc is None:
                # 外部通道（bridge/ctp）→ 按合约匹配在途腿
                for g in self.groups:
                    for L in g.legs:
                        if L.instrument == f["instrument"] and L.status in ("working", "pending"):
                            loc = (self.groups.index(g), L.idx)
                            break
                    if loc:
                        break
            if loc is None:
                return
            g, L = self.groups[loc[0]], self.groups[loc[0]].legs[loc[1]]
            qty, px = int(f.get("volume") or 0), float(f.get("price") or 0)
            if qty <= 0:
                return
            if str(f.get("offset") or "open") == "close" or L.status == "rolled":
                # 回滚/平仓成交：只记流水，不计入开仓腿目标手数
                self.fills.append(dict(ts=f.get("ts") or datetime.now().isoformat(timespec="seconds"),
                                       gid=g.gid, instrument=L.instrument,
                                       direction=f.get("direction", L.direction),
                                       offset="close", price=px, volume=qty,
                                       order_id=f.get("order_id"), note="rollback"))
                if self.fills_path:
                    self.fills_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.fills_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(self.fills[-1], ensure_ascii=False) + "\n")
                self._log("rollback_fill", gid=g.gid, inst=L.instrument, vol=qty, px=px)
                return
            prev = L.filled
            L.filled = min(L.target, L.filled + qty)
            L.avg = ((L.avg * prev) + px * qty) / max(L.filled, 1)
            self.fills.append(dict(ts=f.get("ts") or datetime.now().isoformat(timespec="seconds"),
                                   gid=g.gid, instrument=L.instrument,
                                   direction=L.direction, offset=L.offset,
                                   price=px, volume=qty, order_id=f.get("order_id")))
            if self.fills_path:
                self.fills_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.fills_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(self.fills[-1], ensure_ascii=False) + "\n")
            if L.filled >= L.target:
                L.status = "filled"
                self._log("fill", gid=g.gid, inst=L.instrument, vol=qty, px=px,
                          total=L.filled)
            else:
                self._log("partial", gid=g.gid, inst=L.instrument, vol=qty, px=px,
                          total=L.filled, target=L.target)

    # ------------------------------------------------------------ 收尾
    def _maybe_finish(self, g: GroupState, now: float) -> None:
        if g.status not in ("pending", "working"):
            return
        failed = [L for L in g.legs if L.status == "failed"]
        done = all(L.status in ("filled", "failed", "skipped", "rolled") for L in g.legs)
        if failed and g.aon:
            self._rollback(g, failed[0], now)
            return
        if not done:
            return
        g.status = "filled" if all(L.status in ("filled", "skipped") for L in g.legs) else "rejected"
        g.finished = now
        self._log("group_done", gid=g.gid, status=g.status,
                  filled=sum(L.filled for L in g.legs),
                  target=sum(L.target for L in g.legs))

    def _rollback(self, g: GroupState, cause: LegState, now: float) -> None:
        """all-or-none 失败：撤在途 → 已成交腿反向平掉。"""
        self._log("rollback_start", gid=g.gid, cause=f"{cause.instrument}:{cause.msg}")
        for L in g.legs:
            if L.status == "working" and L.order_id:
                self.broker.cancel(L.order_id)
                L.status = "skipped"
        for L in g.legs:
            if L.filled <= 0 or L.offset != "open":
                continue
            rev = "buy" if L.direction == "sell" else "sell"
            q = self.book.get(L.instrument)
            if q is None or not q.tradable:
                L.msg = "回滚时无盘口（需人工处理）"
                continue
            off = (self.chase_ticks + 1) * max(L.attempts, 1) * (L.tick or 0)
            px = round_tick((q.ask + off) if rev == "buy" else (q.bid - off), L.tick)
            oid = self.broker.place(dict(instrument=L.instrument, prod=L.prod,
                                        direction=rev, offset="close",
                                        volume=L.filled, limit=px,
                                        exchange=str(g.raw.get("legs", [{}])[L.idx].get("exchange", ""))))
            if oid:
                self._open_orders[oid] = (self.gi, L.idx)
                g.rollback.append(dict(instrument=L.instrument, direction=rev,
                                       volume=L.filled, limit=px, order_id=oid,
                                       ts=datetime.now().isoformat(timespec="seconds")))
                self._log("rollback_order", gid=g.gid, inst=L.instrument,
                          direction=rev, vol=L.filled, px=px, oid=oid)
            L.status = "rolled"
        g.status = "rolled_back"
        g.finished = now
        g.note = f"all-or-none 回滚（{cause.instrument} {cause.msg}）"
        self._log("rollback_done", gid=g.gid, orders=len(g.rollback))

    # ------------------------------------------------------------ 外部控制
    def halt(self, reason: str) -> None:
        if self.halted:
            return
        self.halted, self.halt_reason = True, reason
        for g in self.groups:
            for L in g.legs:
                if L.status == "working" and L.order_id:
                    self.broker.cancel(L.order_id)
                    L.status = "skipped"
        self._log("halt", reason=reason)

    def resume(self) -> None:
        self.halted, self.halt_reason = False, ""
        self._log("resume")

    # ------------------------------------------------------------ 汇总
    def summary(self) -> dict:
        from collections import Counter
        c = Counter(g.status for g in self.groups)
        return dict(groups=len(self.groups), by_status=dict(c),
                    fills=len(self.fills), filled_qty=sum(f["volume"] for f in self.fills),
                    halted=self.halted, gi=self.gi)
