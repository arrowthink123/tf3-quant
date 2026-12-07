"""外部熔断守护（P2'）：策略进程崩了，也要有人按 −4% 全平。

为什么要独立一份
----------------
`pythonGO/Tf3LegExecutor.py` 里已经有 `_poll_account()`（−2% 停开、−4% 全平 + STOP），
但那是**策略进程内部**的逻辑：策略被停、实例被删、客户端崩了，就没人管了。
本模块在策略外面，只做三件事：

    1. 读 `exec_state.json`（pythonGO 每 5 秒写的心跳 + 账户快照）
    2. 用 `risk_policy.daily_loss_check()` 判口径（同一套阈值，不另立一套）
    3. 该熔断就写 `STOP` + `panic_request.json`（给第二个实例 mode=panic 或人工执行）

顺带盯「心跳停跳」：交易时段内超过 `--stale-min` 分钟没心跳 → 记录 + 告警文件，
避免"以为在跑其实已经死了"。

用法
----
    :: 跑一次看看
    .venv\\Scripts\\python.exe -m execution.daily_guard --once

    :: 常驻（建议和 auto_daily 一起挂）
    .venv\\Scripts\\python.exe -m execution.daily_guard --loop --interval 30

    :: 离线自测（用假的 exec_state.json 验证四种情形）
    .venv\\Scripts\\python.exe -m execution.daily_guard --selftest
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from datetime import datetime, time as dtime
from pathlib import Path

from . import config as C
from . import risk_policy as R

LIVE = C.OUT / "live"
STATE = LIVE / "exec_state.json"
STOP = LIVE / "STOP"
PANIC = LIVE / "panic_request.json"
ALERT = LIVE / "guard_alerts.jsonl"
_LAST: dict[str, float] = {}      # 同一动作 5 分钟内不重复写告警，避免刷盘


# ------------------------------------------------------------------ 判断
def load_state(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def in_session(now: dtime | None = None) -> bool:
    now = now or datetime.now().time()
    return ((dtime(9, 15) <= now <= dtime(11, 35))
            or (dtime(12, 55) <= now <= dtime(15, 15))
            or (dtime(20, 55) <= now <= dtime(23, 59))
            or (now <= dtime(2, 35)))


def evaluate(state: dict | None, limits: dict | None = None,
             stale_min: int = 10, now: datetime | None = None) -> dict:
    """把状态 → 结论。纯函数，方便单测。"""
    now = now or datetime.now()
    if state is None:
        return dict(ok=False, action="none", reason="没有 exec_state.json（策略没跑过？）",
                    day_pct=None, stale=None)
    acc = state.get("account") or {}
    hb_age = None
    try:
        hb_age = (now - datetime.fromisoformat(str(state.get("heartbeat")))).total_seconds()
    except Exception:
        pass
    dl = R.daily_loss_check(acc, limits) if acc else dict(
        day_pct=None, block_open=False, flatten=False, reason="账户快照为空")
    stale = bool(hb_age is not None and hb_age > stale_min * 60)
    if dl.get("flatten"):
        return dict(ok=False, action="flatten", reason=dl["reason"], day_pct=dl["day_pct"],
                    stale=stale, hb_age=hb_age, account=acc)
    if dl.get("block_open"):
        return dict(ok=True, action="block", reason=dl["reason"], day_pct=dl["day_pct"],
                    stale=stale, hb_age=hb_age, account=acc)
    if stale and in_session(now.time()):
        return dict(ok=False, action="stale",
                    reason=f"交易时段内 {hb_age / 60:.0f} 分钟没有心跳（策略可能已停）",
                    day_pct=dl.get("day_pct"), stale=True, hb_age=hb_age, account=acc)
    if not acc:
        return dict(ok=False, action="no_account",
                    reason="exec_state.json 里没有 account 段（客户端字段名可能不同）",
                    day_pct=None, stale=stale, hb_age=hb_age)
    return dict(ok=True, action="none", reason=dl.get("reason", "正常"),
                day_pct=dl.get("day_pct"), stale=stale, hb_age=hb_age, account=acc)


def _log_alert(rec: dict, dedup_sec: int = 300, path: Path | None = None) -> None:
    key = str(rec.get("level") or "")
    now = time.time()
    if dedup_sec and now - _LAST.get(key, 0) < dedup_sec:
        return
    path = path or ALERT
    if dedup_sec:
        _LAST[key] = now
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def act(res: dict, stop_path: Path = STOP, dry_run: bool = False,
        panic_path: Path = PANIC, alert_path: Path | None = None) -> list[str]:
    """执行动作：写 STOP / panic_request / 告警。返回做过的事（便于测试）。"""
    did: list[str] = []
    ts = datetime.now().isoformat(timespec="seconds")
    if res["action"] == "flatten":
        if not dry_run:
            stop_path.write_text(f"{ts} 外部守护熔断：{res['reason']}", encoding="utf-8")
            panic_path.write_text(json.dumps(
                dict(ts=ts, action="panic", reason=res["reason"],
                     day_pct=res.get("day_pct"), account=res.get("account"),
                     note="pythonGO 用 mode=panic 启动一个新实例执行全平；或人工平仓"),
                ensure_ascii=False, indent=1), encoding="utf-8")
            _log_alert(dict(ts=ts, level="flatten", **{k: v for k, v in res.items()
                                                       if k != "account"}), path=alert_path)
        did += [f"写 STOP（{stop_path.name}）", f"写 {panic_path.name}"]
    elif res["action"] == "block":
        if not dry_run:
            _log_alert(dict(ts=ts, level="block", **{k: v for k, v in res.items()
                                                     if k != "account"}), path=alert_path)
        did.append("记录 −2% 停开新仓（实际拦截由 pythonGO 内部完成）")
    elif res["action"] in ("stale", "no_account"):
        if not dry_run:
            _log_alert(dict(ts=ts, level=res["action"], **{k: v for k, v in res.items()
                                                           if k != "account"}), path=alert_path)
        did.append("写告警（心跳/账户缺失）")
    return did


def render(res: dict) -> str:
    pct = res.get("day_pct")
    pct_s = f"{pct * 100:+.2f}%" if isinstance(pct, (int, float)) else "-"
    return (f"[guard] {datetime.now():%H:%M:%S} 单日 {pct_s}  动作={res['action']:<10} "
            f"{res['reason']}")


# ------------------------------------------------------------------ CLI
def selftest() -> int:
    """离线验证四种情形（不需要客户端，不影响 live 目录）。"""
    tmp = Path(tempfile.mkdtemp(prefix="tf3_guard_"))
    cases = [
        ("正常", dict(balance=10_050_000, pre_balance=10_000_000, close_profit=50_000,
                      position_profit=0), "none"),
        ("−2.5% 停开", dict(balance=9_750_000, pre_balance=10_000_000,
                            close_profit=-250_000, position_profit=0), "block"),
        ("−4.2% 全平", dict(balance=9_580_000, pre_balance=10_000_000,
                            close_profit=-420_000, position_profit=0), "flatten"),
        ("账户缺失", None, "no_account"),
    ]
    ok = True
    for name, acc, want in cases:
        st = dict(heartbeat=datetime.now().isoformat(timespec="seconds"))
        if acc:
            st["account"] = acc
        res = evaluate(st)
        did = act(res, stop_path=tmp / "STOP", panic_path=tmp / "panic.json",
                  alert_path=tmp / "alerts.jsonl")
        good = res["action"] == want
        ok &= good
        print(f"  [{'ok' if good else 'NG'}] {name}: action={res['action']} "
              f"(期望 {want})  {did}  {res['reason']}")
    # 心跳停跳
    old = dict(heartbeat=(datetime.now().replace(hour=10, minute=0, second=0)
                          .isoformat(timespec="seconds")),
               account=dict(balance=1e7, pre_balance=1e7, close_profit=0))
    res = evaluate(old, now=datetime.now().replace(hour=11, minute=0, second=0))
    print(f"  [{'ok' if res['action'] == 'stale' else 'NG'}] 心跳停跳: {res['action']} "
          f"{res['reason']}")
    ok &= res["action"] == "stale"
    shutil.rmtree(tmp, ignore_errors=True)
    print("自测通过 ✅" if ok else "自测失败 ❌")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="外部熔断守护（读 exec_state.json）")
    ap.add_argument("--state", type=Path, default=STATE)
    ap.add_argument("--stop-file", type=Path, default=STOP)
    ap.add_argument("--alert-file", type=Path, default=ALERT,
                    help="告警流水（测试时请指到临时文件，别污染 live/）")
    ap.add_argument("--panic-file", type=Path, default=PANIC,
                    help="全平请求文件（测试时务必指走，否则 panic 实例会真全平）")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--stale-min", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all-hours", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        raise SystemExit(selftest())

    run_once = args.once or not args.loop
    while True:
        if args.all_hours or in_session() or run_once:
            state = load_state(args.state)
            res = evaluate(state, stale_min=args.stale_min)
            print(render(res), flush=True)
            did = act(res, stop_path=args.stop_file, dry_run=args.dry_run,
                      panic_path=args.panic_file, alert_path=args.alert_file)
            for x in did:
                print(f"        -> {x}", flush=True)
            if not in_session() and not args.all_hours:
                print("        （非交易时段，仅体检；熔断只在交易时段生效）", flush=True)
            if res["action"] == "flatten" and not args.dry_run:
                print("[guard] 已写 STOP + panic_request，策略侧会停止且不再开仓；"
                      "全平需要 mode=panic 的实例或人工执行", flush=True)
        if run_once:
            return
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    main()
