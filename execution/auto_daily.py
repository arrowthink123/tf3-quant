"""每日自动调度：把「出信号 → 报单文件 → 盘前自检 → （可选）风控守护」串起来。

三种用法
--------
1) 一次性任务（配合 Windows 计划任务最稳）：
       python -m execution.auto_daily --task signals      # 收盘后 15:10 跑
       python -m execution.auto_daily --task preflight    # 次日 09:05 跑
       python -m execution.auto_daily --task risk         # 常驻风控守护（TimesFM 波动率）
       python -m execution.auto_daily --task guard        # 常驻外部熔断（−2%/−4%）

2) 常驻循环（一个进程搞定，适合一直开着的机器）：
       python -m execution.auto_daily --loop

3) 手动指定日期重算：
       python -m execution.auto_daily --task signals --date 2026-11-17

时间表（loop 模式）
------------------
    15:10  出当日信号 -> orders_<下一交易日>.json
    09:05  盘前自检（报单文件/风控文件/账户）
    盘中   风控守护每 5 分钟更新 risk_state.json（策略侧只读）

注意
----
* 本脚本只负责「生产信号 + 自检」，**不负责报单**；报单由无限易 pythonGO 实例做。
* pythonGO 那侧用 `strict_date=True` 只接受当天 trade_date 的单，避免误跑旧文件。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from . import config as C

LIVE = C.OUT / "live"
LIVE.mkdir(parents=True, exist_ok=True)
PY = sys.executable


# ------------------------------------------------------------------ 日期
def _calendar() -> pd.DatetimeIndex:
    try:
        cal = pd.read_parquet(C.DB / "calendar.parquet")
        return pd.DatetimeIndex(pd.to_datetime(cal["date"]))
    except Exception:
        return pd.DatetimeIndex([])


def next_trade_date(d: date) -> date:
    cal = _calendar()
    if len(cal):
        after = cal[cal > pd.Timestamp(d)]
        if len(after):
            return after[0].date()
    x = d + timedelta(days=1)
    while x.weekday() >= 5:
        x += timedelta(days=1)
    return x


def is_trade_day(d: date) -> bool:
    cal = _calendar()
    if len(cal):
        return pd.Timestamp(d) in cal
    return d.weekday() < 5


# ------------------------------------------------------------------ 产出信号
def task_signals(signal_date: str | None = None) -> int:
    d = pd.Timestamp(signal_date).date() if signal_date else date.today()
    if not is_trade_day(d):
        print(f"[signals] {d} 非交易日，跳过")
        return 0
    trade = next_trade_date(d)
    print(f"[signals] 信号日 {d} -> 成交日 {trade}")

    r = subprocess.run([PY, "-m", "execution.run_all_daily", str(d)], cwd=str(C.ROOT))
    if r.returncode != 0:
        print("[signals] run_all_daily 失败")
        return 1

    tag = d.strftime("%Y%m%d")
    targets = LIVE / f"all_targets_{tag}.json"
    if not targets.exists():
        print(f"[signals] 找不到 {targets}")
        return 1

    r = subprocess.run(
        [PY, "-m", "execution.live_bridge", "--targets", str(targets),
         "--trade-date", str(trade)],
        cwd=str(C.ROOT),
    )
    if r.returncode != 0:
        print("[signals] live_bridge 失败")
        return 1
    out = LIVE / f"orders_{trade}.json"
    if out.exists():
        j = json.loads(out.read_text(encoding="utf-8"))
        n = (j.get("stats") or {}).get("groups", 0)
        print(f"[signals] 报单文件 -> {out}（{n} 组）")
        if n == 0:
            print("[signals] !! 0 组：今天没有新开仓信号，策略明天不会开新仓")
    return 0


# ------------------------------------------------------------------ 数据
PY_SYS = r"C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe"


def task_data(days: int = 3) -> int:
    """收盘后补日频数据（期权/期货/主连 + 重建 + 体检），走 db/daily_update.bat。"""
    bat = C.ROOT / "db" / "daily_update.bat"
    if not bat.exists():
        print(f"[data] 找不到 {bat}")
        return 1
    print(f"[data] {datetime.now():%H:%M} 补最近 {days} 天日频数据（约 3~8 分钟）")
    r = subprocess.run(["cmd", "/c", str(bat), str(days)], cwd=str(C.ROOT / "db"))
    print(f"[data] 完成 exit={r.returncode}")
    return r.returncode


def task_intraday() -> int:
    """盘中增量更新 15 分钟线（新浪），供 risk_guard 计算当日部分收益。"""
    if not Path(PY_SYS).exists():
        print(f"[intraday] 找不到系统 Python: {PY_SYS}")
        return 1
    db = str(C.ROOT / "db")
    r1 = subprocess.run([PY_SYS, "backfill_intraday.py", "--what", "main", "--periods", "15"],
                        cwd=db)
    r2 = subprocess.run([PY_SYS, "backfill_intraday.py", "--what", "build"], cwd=db)
    ok = r1.returncode == 0 and r2.returncode == 0
    print(f"[intraday] {datetime.now():%H:%M} 15m 增量更新 {'OK' if ok else '有失败'}")
    return 0 if ok else 1


# ------------------------------------------------------------------ 盘前自检
def task_preflight() -> int:
    today = date.today()
    print(f"[preflight] {datetime.now():%Y-%m-%d %H:%M:%S}  交易日期望={today}")
    ok = True

    orders = LIVE / f"orders_{today}.json"
    if not orders.exists():
        cands = sorted(LIVE.glob("orders_*.json"))
        print(f"[preflight] !! 没有 orders_{today}.json；目录最新: "
              f"{cands[-1].name if cands else '无'}")
        ok = False
    else:
        j = json.loads(orders.read_text(encoding="utf-8"))
        st = j.get("stats", {})
        print(f"[preflight] 报单 {orders.name}: {st.get('groups')} 组 / "
              f"{st.get('legs')} 腿 / 估算保证金 {st.get('est_margin', 0):,.0f}")
        for g in j.get("groups", []):
            legs = " + ".join(f"{l['direction']}{l['volume']} {l['instrument_hint']}"
                              for l in g["legs"])
            print(f"            {g['group_id']}  dte={g['dte']}  {legs}")

    risk = LIVE / "risk_state.json"
    if not risk.exists():
        print("[preflight] !! 没有 risk_state.json（风控守护没跑？策略会跳过门控）")
    else:
        r = json.loads(risk.read_text(encoding="utf-8"))
        age = None
        try:
            age = (datetime.now() - datetime.fromisoformat(r["ts"])).total_seconds()
        except Exception:
            pass
        d = r.get("decision", {})
        print(f"[preflight] 风控 {r.get('ts')}（{age:.0f}s 前）: "
              f"block={d.get('block_open')} scale={d.get('scale')} {d.get('reason')}")
        if age is not None and age > 3600:
            print("[preflight] !! 风控文件超过 1 小时未更新")

    print("[preflight] " + ("OK" if ok else "有问题，先别启动策略"))
    return 0 if ok else 1


# ------------------------------------------------------------------ 外部熔断守护
def task_guard(interval: int = 30) -> int:
    """策略进程外的 −2%/−4% 熔断（读 exec_state.json，写 STOP / panic_request）。"""
    return subprocess.run([PY, "-m", "execution.daily_guard", "--loop",
                           "--interval", str(interval)], cwd=str(C.ROOT)).returncode


# ------------------------------------------------------------------ 风控守护
def task_risk(interval: int = 300) -> int:
    return subprocess.run([PY, "-m", "execution.risk_guard", "--loop",
                           "--interval", str(interval)], cwd=str(C.ROOT)).returncode


# ------------------------------------------------------------------ 循环
def loop(interval: int = 60) -> None:
    done: set[str] = set()
    guard_proc = None
    print("[loop] 自动调度：盘中每15min补15m / 15:20补日频 / 15:10出信号 / "
          "09:05自检+起外部熔断守护 / 15:05收工")
    while True:
        now = datetime.now()
        key = now.strftime("%Y-%m-%d")
        hm = now.strftime("%H:%M")

        if hm >= "15:20" and f"data:{key}" not in done:
            done.add(f"data:{key}")
            print(f"[loop] {now:%H:%M} 触发 data（补日频）")
            try:
                task_data(3)
            except Exception as e:
                print(f"[loop] data 异常: {e}")

        if "09:30" <= hm <= "15:00" and now.minute % 15 == 0                 and f"intraday:{key}:{now:%H%M}" not in done:
            done.add(f"intraday:{key}:{now:%H%M}")
            print(f"[loop] {now:%H:%M} 触发 intraday（15m 增量）")
            try:
                task_intraday()
            except Exception as e:
                print(f"[loop] intraday 异常: {e}")

        if hm >= "15:10" and f"signals:{key}" not in done:
            done.add(f"signals:{key}")
            print(f"[loop] {now:%H:%M} 触发 signals")
            try:
                task_signals()
            except Exception as e:
                print(f"[loop] signals 异常: {e}")

        if "09:05" <= hm <= "09:20" and f"preflight:{key}" not in done:
            done.add(f"preflight:{key}")
            print(f"[loop] {now:%H:%M} 触发 preflight")
            try:
                task_preflight()
            except Exception as e:
                print(f"[loop] preflight 异常: {e}")
            # 外部熔断守护（策略进程崩了也要有人按 −4% 全平）
            if guard_proc is None:
                guard_proc = subprocess.Popen(
                    [PY, "-m", "execution.daily_guard", "--loop", "--interval", "30"],
                    cwd=str(C.ROOT))
                print("[loop] 外部熔断守护已启动（daily_guard）")

        if hm >= "15:05" and guard_proc is not None:
            guard_proc.terminate()
            guard_proc = None
            print("[loop] 收盘，外部熔断守护已停止")

        time.sleep(max(20, interval))


def main() -> None:
    ap = argparse.ArgumentParser(description="tf3 每日自动调度")
    ap.add_argument("--task", choices=["signals", "preflight", "risk", "guard", "data",
                                       "intraday"],
                    help="一次性任务")
    ap.add_argument("--loop", action="store_true", help="常驻按时间表执行")
    ap.add_argument("--date", help="signals 的信号日（默认今天）")
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()

    if args.task == "signals":
        sys.exit(task_signals(args.date))
    if args.task == "preflight":
        sys.exit(task_preflight())
    if args.task == "risk":
        sys.exit(task_risk())
    if args.task == "guard":
        sys.exit(task_guard())
    if args.task == "data":
        sys.exit(task_data(int(args.date) if args.date else 3))
    if args.task == "intraday":
        sys.exit(task_intraday())
    if args.loop:
        loop(args.interval)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
