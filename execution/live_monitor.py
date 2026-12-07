"""tf3 仿真交易监控 / 对账（外部进程，跑在 tf3 的 venv 里）。

为什么不放在 pythonGO 里：`Scheduler` 后台线程在嵌入式 PythonGO 会触发 C++ 崩溃，
所以定时、告警、熔断全部放到外部进程——这也是本项目的既定做法。

职责
----
1. 读 pythonGO 写的 `exec_state.json`（心跳 + 逐腿状态 + 成交）
2. 读 `orders_<date>.json`（目标），算 完成度 / 滑点 / 保证金占用
3. 异常告警：心跳断、组卡死、腿不齐、滑点超限、回滚发生、客户端报错
4. `--auto-stop` 时写 `STOP` 文件 → pythonGO 策略下一 tick 自动停报单并撤单

用法
----
    :: 看一次
    .venv\\Scripts\\python.exe -m execution.live_monitor --orders execution/out/live/orders_2026-11-02.json

    :: 盘中常驻（每 5 秒刷新，超限自动熔断）
    .venv\\Scripts\\python.exe -m execution.live_monitor ^
        --orders execution/out/live/orders_2026-11-02.json --watch --interval 5 --auto-stop
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from . import config as C


def pd_date(x) -> "object":
    """trade_date -> date"""
    from datetime import date
    if not x:
        return date(1900, 1, 1)
    s = str(x)[:10]
    try:
        y, mo, d = s.split("-")
        return date(int(y), int(mo), int(d))
    except Exception:
        return date(1900, 1, 1)

DEFAULTS = {
    "heartbeat_max_age": 30,     # 秒；超过认为客户端/策略失联
    "group_stuck_sec": 300,      # 秒；一组持续 working 超过这个时间算卡死
    "max_slip_ticks": 8,         # 成交均价比参考价偏离多少跳算超限
    "max_margin_pct": 0.65,      # 保证金占用上限（占权益）
    "equity": 10_000_000.0,
}


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _fmt(x, nd=1, dash="-"):
    if x is None:
        return dash
    try:
        return f"{float(x):,.{nd}f}"
    except Exception:
        return str(x)


def check(orders: dict, state: dict | None, cfg: dict, started: float | None = None) -> tuple[list[str], dict]:
    """返回 (告警列表, 汇总指标)"""
    alerts: list[str] = []
    now = time.time()

    groups = {g["group_id"]: g for g in orders.get("groups", [])}
    st_groups = {}
    if state:
        st_groups = {g["group_id"]: g for g in state.get("groups", [])}

    if state is None:
        alerts.append(f"[FAIL] 未找到 exec_state.json —— pythonGO 策略没启动或桥接目录不对")
        return alerts, {}

    hb = state.get("heartbeat")
    age = None
    if hb:
        try:
            age = (datetime.now() - datetime.fromisoformat(hb)).total_seconds()
        except Exception:
            age = None
    if age is None or age > cfg["heartbeat_max_age"]:
        alerts.append(f"[FAIL] 心跳过期（{_fmt(age, 0)}s > {cfg['heartbeat_max_age']}s）"
                      f"：客户端关了吗？策略停了吗？")

    if state.get("halted"):
        alerts.append("[WARN] 策略处于熔断状态（STOP 文件生效）")

    for e in (state.get("errors") or [])[-5:]:
        alerts.append(f"[ERR ] {e.get('ts')} {e.get('msg')}")

    today = datetime.now().date()
    same_day = False
    try:
        same_day = pd_date(orders.get("trade_date")) == today
    except Exception:
        same_day = False

    filled_legs = 0
    total_legs = 0
    filled_notional = 0.0
    worst_slip = 0.0
    done_groups = 0

    for gid, g in groups.items():
        total_legs += len(g["legs"])
        sg = st_groups.get(gid)
        if not sg:
            alerts.append(f"[WARN] {gid} 不在执行状态里（策略未载入该组？）")
            continue
        st = sg["status"]
        if st in ("filled", "failed", "rolled_back", "skipped"):
            done_groups += 1
        if st == "rolled_back":
            alerts.append(f"[WARN] {gid} 已回滚：{sg.get('rollback')}")
        if st in ("pending", "working") and started and (now - started) > cfg["group_stuck_sec"]:
            alerts.append(f"[WARN] {gid} 卡在 {st} 超过 {cfg['group_stuck_sec']}s")

        for l, sl in zip(g["legs"], sg["legs"]):
            if sl.get("filled", 0) >= sl.get("target_volume", 1) and sl.get("status") == "filled":
                filled_legs += 1
            if sl.get("status") == "failed":
                alerts.append(f"[WARN] {gid} 腿{l['leg']} {sl.get('instrument')} 失败：{sl.get('msg')}")
            if (sl.get("filled") and sl.get("avg_price") and l.get("ref_price")
                    and same_day and not state.get("dry_run") and sl.get("msg") != "dry_run"):
                tick = float(l.get("tick") or 0)
                if tick > 0:
                    slip = abs(sl["avg_price"] - float(l["ref_price"])) / tick
                    worst_slip = max(worst_slip, slip)
                    if slip is not None and slip > cfg["max_slip_ticks"]:
                        alerts.append(
                            f"[WARN] {gid} 腿{l['leg']} 滑点 {slip:.0f} 跳 > {cfg['max_slip_ticks']}"
                            f"（成交 {sl['avg_price']} vs 参考 {l['ref_price']}）")
                filled_notional += abs(float(sl["avg_price"])) * float(l.get("mult") or 1) * sl["filled"]

    n_fills = len(state.get("fills") or [])
    margin = (orders.get("stats") or {}).get("est_margin") or 0
    margin_pct = margin / cfg["equity"] if cfg["equity"] else 0
    if margin_pct > cfg["max_margin_pct"]:
        alerts.append(f"[WARN] 估算保证金占用 {margin_pct:.1%} > 上限 {cfg['max_margin_pct']:.0%}")

    summary = {
        "heartbeat_age": age,
        "armed": state.get("armed"),
        "dry_run": state.get("dry_run"),
        "mode": state.get("mode"),
        "groups_done": f"{done_groups}/{len(groups)}",
        "legs_filled": f"{filled_legs}/{total_legs}",
        "fills": n_fills,
        "worst_slip_ticks": round(worst_slip, 1) if worst_slip else 0,
        "filled_notional": filled_notional,
        "est_margin": margin,
        "margin_pct": round(margin_pct, 4),
    }
    return alerts, summary


def render(orders: dict, state: dict | None, alerts: list[str], summary: dict) -> str:
    lines = []
    lines.append("=" * 78)
    lines.append(f"tf3 仿真监控  {datetime.now():%Y-%m-%d %H:%M:%S}   "
                 f"成交日 {orders.get('trade_date')}  信号日 {orders.get('signal_date')}")
    lines.append("-" * 78)
    s = summary
    lines.append(
        f"心跳 {_fmt(s.get('heartbeat_age'), 0)}s | armed={s.get('armed')} | "
        f"dry_run={s.get('dry_run')} | mode={s.get('mode')} | "
        f"组 {s.get('groups_done')} | 腿 {s.get('legs_filled')} | 成交 {s.get('fills')} 笔"
    )
    lines.append(
        f"最差滑点 {s.get('worst_slip_ticks')} 跳 | 成交名义 {_fmt(s.get('filled_notional'), 0)} | "
        f"估算保证金 {_fmt(s.get('est_margin'), 0)} ({s.get('margin_pct', 0):.1%})"
    )

    if state:
        by_gid = {g["group_id"]: g for g in state.get("groups", [])}
        lines.append("-" * 78)
        lines.append(f"{'组':<28}{'状态':<12}{'腿状态'}")
        for g in orders.get("groups", []):
            sg = by_gid.get(g["group_id"])
            if not sg:
                lines.append(f"{g['group_id']:<28}{'未载入':<12}-")
                continue
            legs = " ".join(
                f"{l.get('instrument')}:{l.get('filled')}/{l.get('target_volume')}@{l.get('avg_price') or '-'}"
                for l in sg["legs"]
            )
            lines.append(f"{g['group_id']:<28}{sg['status']:<12}{legs}")

    lines.append("-" * 78)
    if alerts:
        for a in alerts:
            lines.append(a)
    else:
        lines.append("OK：无告警")
    lines.append("=" * 78)
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="tf3 仿真监控 / 对账")
    ap.add_argument("--orders", type=Path, required=True, help="orders_<date>.json")
    ap.add_argument("--dir", type=Path, help="桥接目录（默认 = orders 所在目录）")
    ap.add_argument("--watch", action="store_true", help="常驻刷新")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--auto-stop", action="store_true", help="出现 FAIL 级告警时写 STOP 熔断")
    ap.add_argument("--grace-sec", type=float, default=90.0,
                    help="启动后多少秒内不自动熔断（等策略起来）")
    ap.add_argument("--heartbeat-max-age", type=int, default=DEFAULTS["heartbeat_max_age"])
    ap.add_argument("--group-stuck-sec", type=int, default=DEFAULTS["group_stuck_sec"])
    ap.add_argument("--max-slip-ticks", type=int, default=DEFAULTS["max_slip_ticks"])
    ap.add_argument("--equity", type=float, default=DEFAULTS["equity"])
    ap.add_argument("--log", type=Path, help="告警日志（默认 <dir>/monitor.log）")
    args = ap.parse_args()

    bridge = args.dir or args.orders.parent
    state_path = bridge / "exec_state.json"
    stop_path = bridge / "STOP"
    log_path = args.log or (bridge / "monitor.log")
    cfg = {
        "heartbeat_max_age": args.heartbeat_max_age,
        "group_stuck_sec": args.group_stuck_sec,
        "max_slip_ticks": args.max_slip_ticks,
        "equity": args.equity,
        "max_margin_pct": DEFAULTS["max_margin_pct"],
    }

    orders = _load(args.orders)
    if orders is None:
        raise SystemExit(f"读不到 orders 文件: {args.orders}")

    started = time.time()
    last_alert_signature = None
    seen_ok = False          # 本次监控期间是否见过一次「健康」状态
    grace = float(getattr(args, "grace_sec", 0) or 0)

    while True:
        state = _load(state_path)
        alerts, summary = check(orders, state, cfg, started)
        text = render(orders, state, alerts, summary)
        print("\033[2J\033[H" + text if args.watch else text, flush=True)

        sig = tuple(sorted(a.split("（")[0] for a in alerts))
        if sig and sig != last_alert_signature:
            last_alert_signature = sig
            with log_path.open("a", encoding="utf-8") as f:
                f.write(f"\n### {datetime.now():%Y-%m-%d %H:%M:%S}\n")
                for a in alerts:
                    f.write(a + "\n")
            # 见过健康状态之后才允许自动熔断：
            # 否则「监控比策略先起来」时 exec_state 不存在 → 误写 STOP（2026-11-23 踩过）
            if state is not None and not any(a.startswith("[FAIL]") for a in alerts):
                seen_ok = True
            risky = any(g.get("status") in ("pending", "working")
                        for g in (state or {}).get("groups", []))
            if (args.auto_stop and seen_ok and risky
                    and (time.time() - started) > grace
                    and any(a.startswith("[FAIL]") for a in alerts)):
                stop_path.write_text(f"auto-stop {datetime.now():%Y-%m-%d %H:%M:%S}\n", encoding="utf-8")
                print(f"[熔断] 已写入 {stop_path}")

        if not args.watch:
            return
        time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
    main()
