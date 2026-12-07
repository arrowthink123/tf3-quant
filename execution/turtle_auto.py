"""海龟 CTA 全自动流水线（tf3 侧）

把「出单 → 盘前准备 → 收盘对账」三件事做成可以挂排程的一条命令：

    python -m execution.turtle_auto plan        # 15:12  出下一交易日报单 + 自测
    python -m execution.turtle_auto preopen     # 09:20  清熔断/锁 + 校验报单 + 起监控
    python -m execution.turtle_auto postclose   # 15:40  按成交回报核对持仓 + 出日报
    python -m execution.turtle_auto status      # 随时看
    python -m execution.turtle_auto watch       # 独立排程（不用 tf3ctl 时）

设计要点
--------
1. **持仓只有一份真相**：`execution/out/turtle/turtle_positions.json`
   只由 `postclose` 按真实成交改写；`turtle_live` 只读它。
   目标持仓另存 `turtle_state_<signal_date>.json`，只作审计。
2. **对账不看「应该成交」，只看「回报」**：优先用 `exec_state.json` 的逐腿 filled，
   缺失时退回 `fills_<trade_date>.jsonl` 累加。
3. 任何异常都不抛栈给排程：返回码 + 日志 + `execution/out/turtle/last_run.json`。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LIVE = ROOT / "execution" / "out" / "live"
TUR = ROOT / "execution" / "out" / "turtle"
TUR.mkdir(parents=True, exist_ok=True)
POSITIONS = TUR / "turtle_positions_simnow.json"     # 默认通道（兼容旧路径）
CONFIG = TUR / "auto_config.json"
CFG_DEFAULT = {"enabled": True, "equity": 1_000_000, "fixed_lots": 1,
               "max_products": 5, "max_lots": 20, "only": "",
               "start_monitor": True, "channel": "simnow"}
LAST_RUN = TUR / "last_run.json"
MON_LOG = TUR / "monitor.log"
MON_PID = TUR / "monitor.pid"
CREATE_NO_WINDOW = 0x08000000

PREOPEN_AT = "09:20"
PLAN_AT = "15:12"
POSTCLOSE_AT = "15:40"


# ------------------------------------------------------------------ 小工具
def say(msg: str = "") -> None:
    print(msg, flush=True)


def head(t: str) -> None:
    say("")
    say(f"== {t} ==")


def _env() -> dict:
    return dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")


def run(cmd: list[str], title: str) -> int:
    head(title)
    say("  $ " + " ".join(str(c) for c in cmd))
    return subprocess.call([str(c) for c in cmd], cwd=str(ROOT), env=_env())


def load_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def mark(stage: str, rc: int, msg: str = "") -> None:
    save_json(LAST_RUN, {"stage": stage, "rc": rc, "msg": msg,
                         "ts": datetime.now().isoformat(timespec="seconds")})


def _channel(a) -> str:
    ch = getattr(a, "channel", None) or load_cfg().get("channel") or "simnow"
    return "".join(c for c in str(ch) if c.isalnum() or c == "_") or "simnow"


def positions_path(ch: str) -> Path:
    return TUR / f"turtle_positions_{ch}.json"


def orders_files(ch: str) -> list[Path]:
    return sorted(LIVE.glob(f"orders_turtle_{ch}_*.json"))


def pick_orders(trade_date: str | None = None, ch: str = "simnow") -> Path | None:
    if trade_date:
        p = LIVE / f"orders_turtle_{ch}_{trade_date}.json"
        if p.exists():
            return p
    fs = orders_files(ch)
    return fs[-1] if fs else None


def load_cfg() -> dict:
    cfg = dict(CFG_DEFAULT)
    cfg.update(load_json(CONFIG, {}) or {})
    return cfg


def stage_config(a) -> int:
    cfg = load_cfg()
    for k in ("equity", "fixed_lots", "max_products", "max_lots", "only", "channel"):
        v = getattr(a, k, None)
        if v not in (None, ""):
            cfg[k] = v
    if a.enable:
        cfg["enabled"] = True
    if a.disable:
        cfg["enabled"] = False
    save_json(CONFIG, cfg)
    say(f"  [ok] 自动配置已写入 {CONFIG}")
    say("  " + json.dumps(cfg, ensure_ascii=False))
    return 0


def enabled() -> bool:
    return bool(load_cfg().get("enabled", True))


def today() -> str:
    return date.today().isoformat()


def next_weekday(d: date) -> date:
    n = d + timedelta(days=1)
    while n.weekday() >= 5:
        n += timedelta(days=1)
    return n


# ------------------------------------------------------------------ 1) plan
def stage_plan(a) -> int:
    cfg = load_cfg()
    if not cfg.get("enabled", True) and not getattr(a, "force", False):
        say("  [i] 海龟自动流水线已关闭（turtle_auto config --enable 打开）")
        return 0
    a.equity = a.equity or cfg["equity"]
    a.fixed_lots = a.fixed_lots or cfg["fixed_lots"]
    a.max_products = a.max_products or cfg["max_products"]
    a.max_lots = a.max_lots or cfg["max_lots"]
    a.only = a.only or cfg.get("only", "")
    td = a.trade_date or next_weekday(date.today()).isoformat()
    ch = _channel(a)
    cmd = [str(PY), "-m", "execution.turtle_live", "--trade-date", td,
           "--equity", str(a.equity), "--channel", ch]
    if a.fixed_lots:
        cmd += ["--fixed-lots", str(a.fixed_lots)]
    if a.max_products:
        cmd += ["--max-products", str(a.max_products)]
    if a.only:
        cmd += ["--only", a.only]
    if a.max_lots:
        cmd += ["--max-lots", str(a.max_lots)]
    out = LIVE / f"orders_turtle_{ch}_{td}.json"
    old = out.stat().st_mtime if out.exists() else 0
    rc = run(cmd, f"出单 trade_date={td}")
    if rc != 0:
        mark("plan", rc, "turtle_live 失败")
        return rc

    fresh = out.exists() and out.stat().st_mtime > old
    if not fresh:
        mark("plan", 0, "没有新报单（全部 hold）")
        say("  [ok] 没有新报单（全部 hold），不用改客户端")
        if out.exists():
            say(f"  [i] 目录里仍有一份旧的 {out.name}（未动），留意别拿它当今天的单")
        return 0

    rc2 = run([str(PY), "pythonGO/_selftest.py", "--orders", str(out)], "报单自测")
    if rc2 != 0:
        mark("plan", rc2, "自测失败")
        say("  [XX] 自测没过，别上客户端")
        return rc2
    d = load_json(out, {}) or {}
    st = d.get("stats") or {}
    say(f"  [ok] {out.name}: {st.get('groups')} 组 / {st.get('legs')} 腿 / "
        f"预估保证金 {(st.get('est_margin') or 0):,.0f}")
    mark("plan", 0, f"{st.get('groups')} 组")
    return 0


# ------------------------------------------------------------------ 2) preopen
def _monitor_pids() -> list[int]:
    """找出所有在跑 execution.live_monitor 的 python 进程（不止 pid 文件里那个）。"""
    pids: list[int] = []
    try:
        import psutil                      # venv 里已有
        for p in psutil.process_iter(["pid", "cmdline"]):
            try:
                cl = " ".join(p.info.get("cmdline") or [])
            except Exception:
                continue
            if "execution.live_monitor" in cl:
                pids.append(int(p.info["pid"]))
    except Exception:
        pass
    if not pids:                           # 兜底：wmic
        try:
            r = subprocess.run(["wmic", "process", "where", "name='python.exe'",
                                "get", "ProcessId,CommandLine", "/format:csv"],
                               capture_output=True, text=True, encoding="gbk", errors="replace")
            for line in (r.stdout or "").splitlines():
                if "execution.live_monitor" in line:
                    for tok in reversed([x for x in line.split(",") if x.strip()]):
                        if tok.strip().isdigit():
                            pids.append(int(tok.strip()))
                            break
        except Exception:
            pass
    try:
        pid = int(MON_PID.read_text().strip())
        if pid not in pids:
            pids.append(pid)
    except Exception:
        pass
    return pids


def _kill_monitor() -> None:
    for pid in _monitor_pids():
        subprocess.call(["taskkill", "/F", "/T", "/PID", str(pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        MON_PID.unlink()
    except Exception:
        pass


def _start_monitor(orders: Path) -> bool:
    _kill_monitor()
    logf = open(MON_LOG, "a", encoding="utf-8")
    logf.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} start {orders.name} =====\n")
    logf.flush()
    p = subprocess.Popen(
        [str(PY), "-m", "execution.live_monitor", "--orders", str(orders),
         "--watch", "--interval", "5", "--auto-stop"],
        cwd=str(ROOT), env=_env(), stdout=logf, stderr=subprocess.STDOUT,
        creationflags=CREATE_NO_WINDOW,
    )
    # 2026-11-22 修正：只写 pid 不写别的，方便 taskkill
    MON_PID.write_text(str(p.pid))
    say(f"  [ok] 监控已起 pid={p.pid} → {MON_LOG}")
    return True


def stage_preopen(a) -> int:
    if not enabled():
        say("  [i] 海龟自动流水线已关闭，跳过 preopen")
        return 0
    if getattr(a, "start_monitor", None) is None:
        a.start_monitor = bool(load_cfg().get("start_monitor", True))
    td = a.trade_date or today()
    ch = _channel(a)
    orders = pick_orders(td, ch)
    if orders is None:
        say("  [!!] 目录里没有 orders_turtle_*.json，先跑 plan")
        mark("preopen", 1, "无报单文件")
        return 1
    d = load_json(orders, {}) or {}
    od = str(d.get("trade_date") or "")[:10]
    if od and od != td and not a.force:
        say(f"  [!!] 最新报单是 {od} 的，不是今天 {td}；确认要跑再加 --force")
        mark("preopen", 1, f"报单日期 {od} != {td}")
        return 1

    # 清理上一轮的开关（STOP 是粘性的，必须删；锁 60s 后自动失效但也删）
    for f in ("STOP", "exec_lock.json"):
        p = LIVE / f
        if p.exists():
            p.unlink()
            say(f"  [ok] 已删除残留 {f}")
    # 上一轮的策略状态归档，避免“策略今天没跑”时被当成今天的成交
    es = LIVE / "exec_state.json"
    if es.exists():
        try:
            (LIVE / "exec_state_prev.json").write_bytes(es.read_bytes())
            es.unlink()
            say("  [ok] 上一轮 exec_state.json 已归档为 exec_state_prev.json")
        except Exception as e:
            say(f"  [!!] 归档 exec_state.json 失败：{e}")

    groups = d.get("groups") or []
    st = d.get("stats") or {}
    say(f"  [i] {orders.name}  {len(groups)} 组 / {st.get('legs')} 腿 / "
        f"预估保证金 {(st.get('est_margin') or 0):,.0f}")
    for g in groups:
        for l in g.get("legs", []):
            say(f"      {l['prod']:<3} {l['instrument_hint']:<10} "
                f"{l['direction']:<4} {l['offset']:<5} {l['volume']:>3} 手  "
                f"参考 {l['ref_price']}")

    if a.start_monitor:
        _start_monitor(orders)

    # 预检：成交回报目录可写、报单文件可读
    (LIVE / ".write_test").write_text("ok", encoding="utf-8")
    (LIVE / ".write_test").unlink()
    say("  [ok] 桥接目录可写，报单文件已就绪 → 去客户端启动实例")
    mark("preopen", 0, orders.name)
    return 0


# ------------------------------------------------------------------ 3) postclose
def _leg_fills(exec_state: dict | None, orders: dict) -> dict[str, tuple[int, int, float]]:
    """返回 {instrument_hint: (目标手数, 实际手数, 成交均价)}；优先 exec_state，退回 fills。"""
    want = {}
    for g in orders.get("groups", []):
        for l in g.get("legs", []):
            want[l["instrument_hint"]] = (int(l.get("volume") or 0), 0, 0.0)

    es = exec_state or {}
    tdate0 = str(orders.get("trade_date"))[:10]
    same_file = os.path.basename(str(es.get("orders_path") or "")) == str(orders.get("_name") or "")
    hb = str(es.get("heartbeat") or "")[:10]
    # 只采信「同一份报单 + 成交日当天的心跳」的 exec_state，否则宁可退回数成交
    if es.get("groups") and es.get("trade_date") == tdate0 and hb == tdate0 and same_file:
        for g in es["groups"]:
            for l in g.get("legs", []):
                key = str(l.get("instrument") or "")
                if not key:
                    continue
                for h in list(want):
                    if h.lower() == key.lower() or key.lower().startswith(h.lower()):
                        want[h] = (want[h][0], int(l.get("filled") or 0),
                                   float(l.get("avg_price") or 0))
        return want

    # 退回：直接数成交
    tdate = str(orders.get("trade_date"))[:10]
    fills_files = sorted(LIVE.glob(f"fills_*{tdate}*.jsonl")) if tdate else []
    lines = []
    for fp in fills_files:
        lines += fp.read_text(encoding="utf-8").splitlines()
    if lines:
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                f = json.loads(line)
            except Exception:
                continue
            inst = str(f.get("instrument") or "")
            for h in list(want):
                if h.lower() == inst.lower():
                    tgt, got, ap = want[h]
                    vol = int(f.get("volume") or 0)
                    want[h] = (tgt, got + vol,
                               (ap * got + float(f.get("price") or 0) * vol) / max(1, got + vol))
    return want


def stage_postclose(a) -> int:
    if not enabled():
        say("  [i] 海龟自动流水线已关闭，跳过 postclose")
        return 0
    td = a.trade_date or today()
    ch = _channel(a)
    orders_path = pick_orders(td, ch) or pick_orders(None, ch)
    if orders_path is None:
        say("  [!!] 没有报单文件，无法对账")
        mark("postclose", 1, "无报单文件")
        return 1
    orders = load_json(orders_path, {}) or {}
    orders["_name"] = orders_path.name
    tdate = str(orders.get("trade_date") or "")[:10]
    sig = str(orders.get("signal_date") or "")[:10]

    exec_state = load_json(LIVE / "exec_state.json")
    fills = _leg_fills(exec_state, orders)

    pos_path = positions_path(ch)
    pos = load_json(pos_path, {}) or {"positions": {}}
    # 幂等保护：同一份报单只应用一次，重复跑 postclose 不会把仓位再加一遍
    applied_sig = f"{orders_path.name}:{int(orders_path.stat().st_mtime)}"
    already = str((pos.get("last_applied") or {}).get("sig") or "") == applied_sig
    positions = dict(pos.get("positions") or {})
    before = json.loads(json.dumps(positions))

    # 信号明细里的 entry/stop/N（审计与下一日止损用）
    sig_csv = TUR / f"turtle_signals_{sig}.csv"
    sig_rows = {}
    if sig_csv.exists():
        import csv
        with open(sig_csv, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                sig_rows[r["prod"]] = r

    if already:
        say("  [i] 这份报单已经对过账，跳过仓位变更（只刷新成交价）")

    rows, warns = [], []
    for g in orders.get("groups", []):
        prod = g.get("product")
        legs = g.get("legs", [])
        if not prod:
            continue
        cur = positions.get(prod, {"pos": 0, "lots": 0})
        signed = int(cur.get("pos") or 0) * int(cur.get("lots") or 0)
        if already:
            signed_before_signed = signed
        contract = cur.get("contract")
        pre_signed = signed
        filled_total = 0
        target_total = 0
        fill_px = 0.0
        for l in legs:
            hint = l["instrument_hint"]
            tgt, got, px = fills.get(hint, (int(l.get("volume") or 0), 0, 0.0))
            if got > 0 and px > 0:
                fill_px = px
            target_total += tgt
            filled_total += got
            if got:
                signed += (1 if l["direction"] == "buy" else -1) * got
                if l["offset"] == "open":
                    contract = hint
        if already:                      # 已应用过：仓位不变，只更新成本价
            signed = signed_before_signed
            if signed and fill_px > 0:
                positions[prod]["entry"] = fill_px
        if filled_total == 0 and target_total > 0:
            warns.append(f"{prod} 一腿都没成交（目标 {target_total} 手）")
        elif filled_total < target_total:
            warns.append(f"{prod} 部分成交 {filled_total}/{target_total}")

        if signed == 0:
            positions.pop(prod, None)
        else:
            s = sig_rows.get(prod, {})
            positions[prod] = {
                "pos": 1 if signed > 0 else -1,
                "lots": abs(signed),
                "contract": contract,
                "entry": fill_px or (float(s["entry"]) if s.get("entry") else cur.get("entry")),
                "stop": float(s["stop"]) if s.get("stop") else cur.get("stop"),
                "N": float(s["N"]) if s.get("N") else cur.get("N"),
            }
        rows.append({
            "prod": prod, "contract": contract, "action": g.get("action") or "",
            "before": pre_signed, "target": target_total, "filled": filled_total,
            "after": signed,
        })

    save_json(pos_path, {"as_of": tdate, "updated_at": datetime.now().isoformat(timespec="seconds"),
                          "last_applied": {"sig": applied_sig, "orders": orders_path.name,
                                           "ts": datetime.now().isoformat(timespec="seconds")},
                          "positions": positions})
    # 审计：把目标也留一份（不覆盖 positions）
    if sig:
        save_json(TUR / f"turtle_planstate_{sig}_{ch}.json",
                  {"as_of": sig, "trade_date": tdate, "source": "plan",
                   "positions": load_json(TUR / f"turtle_state_{sig}_{ch}.json", {}).get("positions", {})})

    # 日报
    md = [f"# 海龟 CTA 日报 {tdate}", "",
          f"- 报单文件：`{orders_path.name}`（信号日 {sig}）",
          f"- 成交腿：{sum(1 for r in rows if r['filled'])} / {len(rows)}",
          f"- 持仓品种：{len(positions)}", ""]
    if warns:
        md += ["## 告警", ""] + [f"- ⚠ {w}" for w in warns] + [""]
    md += ["| 品种 | 合约 | 动作 | 昨日净仓 | 目标 | 成交 | 今日净仓 |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['prod']} | {r['contract'] or '-'} | {r['action']} | "
                  f"{r['before']} | {r['target']} | {r['filled']} | {r['after']} |")
    md += ["", "## 持仓", ""]
    if positions:
        for k, v in sorted(positions.items()):
            md.append(f"- **{k}** {v.get('contract')} {'多' if v['pos'] > 0 else '空'} "
                      f"{v['lots']} 手，成本 {v.get('entry')}，止损 {v.get('stop')}")
    else:
        md.append("- 空仓")
    report = TUR / f"turtle_daily_{tdate}.md"
    report.write_text("\n".join(md) + "\n", encoding="utf-8")

    head(f"对账 {tdate}")
    for w in warns:
        say(f"  [!!] {w}")
    say(f"  [ok] 持仓已更新 → {pos_path}")
    say(f"  [ok] 日报 → {report}")
    say(f"  [i] 变更：{sum(1 for p in set(before) | set(positions) if before.get(p) != positions.get(p))} 个品种")
    mark("postclose", 0, f"{len(positions)} 个持仓")
    return 0


# ------------------------------------------------------------------ 4) status
def stage_status(a) -> int:
    head("海龟 CTA 状态")
    ch = _channel(a)
    orders = pick_orders(None, ch)
    if orders:
        d = load_json(orders, {}) or {}
        st = d.get("stats") or {}
        say(f"  报单：{orders.name}  trade_date={d.get('trade_date')}  "
            f"{st.get('groups')} 组 / {st.get('legs')} 腿 / 保证金 {(st.get('est_margin') or 0):,.0f}")
    else:
        say("  报单：无")

    es = load_json(LIVE / "exec_state.json") or {}
    if es:
        hb = es.get("heartbeat")
        age = None
        try:
            age = (datetime.now() - datetime.fromisoformat(hb)).total_seconds()
        except Exception:
            pass
        tag = ""
        if hb and hb[:10] != today():
            tag = "  ← 不是今天的（旧文件，盘前会被归档）"
        elif age is not None and age > 60:
            tag = "  ← 心跳超 60s，客户端/策略可能没跑"
        say(f"  策略：halted={es.get('halted')} armed={es.get('armed')} "
            f"heartbeat={hb} ({'%.0fs 前' % age if age is not None else '未知'}){tag}")
        for g in (es.get("groups") or [])[:25]:
            done = sum(1 for l in g.get("legs", []) if l.get("status") == "filled")
            say(f"      {g.get('group_id','')[:34]:<34} {g.get('status'):<12} {done}/{len(g.get('legs', []))} 腿")
    else:
        say("  策略：没有 exec_state.json（实例没跑过）")

    pos = load_json(positions_path(ch), {}) or {}
    ps = pos.get("positions") or {}
    say(f"  持仓[{ch}]（{pos.get('as_of') or '-'}）：{len(ps)} 个品种")
    for k, v in sorted(ps.items()):
        say(f"      {k:<3} {v.get('contract') or '-':<10} {'多' if v['pos'] > 0 else '空'} "
            f"{v['lots']} 手  成本 {v.get('entry')}  止损 {v.get('stop')}")

    if MON_PID.exists():
        pid = MON_PID.read_text().strip()
        alive = False
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                                 capture_output=True, text=True, encoding="gbk",
                                 errors="replace").stdout
            alive = pid in out and "python" in out.lower()
        except Exception:
            alive = False
        if alive:
            say(f"  监控：pid {pid} 运行中（日志 {MON_LOG}）")
        else:
            say(f"  监控：pid {pid} 已不在（日志 {MON_LOG}）")
            try:
                MON_PID.unlink()
            except Exception:
                pass
    else:
        say("  监控：未启动")

    lr = load_json(LAST_RUN) or {}
    if lr:
        say(f"  最近一次自动任务：{lr.get('stage')} rc={lr.get('rc')} {lr.get('msg')} @ {lr.get('ts')}")
    return 0


# ------------------------------------------------------------------ 5) watch
def stage_watch(a) -> int:
    say(f"[watch] 海龟排程：{PREOPEN_AT} 盘前 / {PLAN_AT} 出单 / {POSTCLOSE_AT} 对账")
    done: dict[str, str] = {}
    while True:
        now = datetime.now()
        if now.weekday() >= 5:
            say("[watch] 周末退出")
            return 0
        t, d = now.strftime("%H:%M"), now.date().isoformat()
        if done.get("preopen") != d and t >= PREOPEN_AT and a.start_monitor:
            stage_preopen(argparse.Namespace(trade_date=d, force=True, start_monitor=True))
            done["preopen"] = d
        if done.get("plan") != d and t >= PLAN_AT:
            stage_plan(argparse.Namespace(trade_date=None, equity=a.equity,
                                          fixed_lots=a.fixed_lots, max_products=a.max_products,
                                          only=a.only, max_lots=a.max_lots))
            done["plan"] = d
        if done.get("postclose") != d and t >= POSTCLOSE_AT:
            stage_postclose(argparse.Namespace(trade_date=d))
            done["postclose"] = d
        if t >= "16:10":
            say("[watch] 今日任务完成，退出")
            return 0
        time.sleep(30)


# ------------------------------------------------------------------ CLI
def main() -> int:
    ap = argparse.ArgumentParser(prog="turtle_auto", description="海龟 CTA 全自动流水线")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("plan", help="出下一交易日报单 + 自测")
    p.add_argument("--trade-date", default=None)
    p.add_argument("--equity", type=float, default=None)
    p.add_argument("--fixed-lots", type=int, default=None)
    p.add_argument("--max-products", type=int, default=None)
    p.add_argument("--max-lots", type=int, default=None)
    p.add_argument("--only", default="")
    p.add_argument("--force", action="store_true", help="配置关了也强制执行")
    p.add_argument("--channel", default="", help="通道（simnow/ctp）")
    p.set_defaults(func=stage_plan)

    p = sub.add_parser("preopen", help="清熔断/锁 + 校验报单 + 起监控")
    p.add_argument("--trade-date", default=None)
    p.add_argument("--channel", default="")
    p.add_argument("--force", action="store_true", help="报单日期不是今天也执行")
    p.add_argument("--no-monitor", dest="start_monitor", action="store_false")
    p.set_defaults(func=stage_preopen, start_monitor=None)

    p = sub.add_parser("postclose", help="按成交回报核对持仓 + 出日报")
    p.add_argument("--trade-date", default=None)
    p.add_argument("--channel", default="")
    p.set_defaults(func=stage_postclose)

    p = sub.add_parser("status", help="看报单/策略/持仓/监控")
    p.add_argument("--channel", default="")
    p.set_defaults(func=stage_status)

    p = sub.add_parser("config", help="自动配置（权益/手数/开关）")
    p.add_argument("--equity", type=float, default=None)
    p.add_argument("--fixed-lots", type=int, default=None)
    p.add_argument("--max-products", type=int, default=None)
    p.add_argument("--max-lots", type=int, default=None)
    p.add_argument("--only", default="")
    p.add_argument("--channel", default="")
    p.add_argument("--enable", action="store_true")
    p.add_argument("--disable", action="store_true")
    p.set_defaults(func=stage_config)

    p = sub.add_parser("watch", help="独立排程（不用 tf3ctl 时）")
    p.add_argument("--equity", type=float, default=1_000_000)
    p.add_argument("--fixed-lots", type=int, default=1)
    p.add_argument("--max-products", type=int, default=0)
    p.add_argument("--max-lots", type=int, default=20)
    p.add_argument("--only", default="")
    p.add_argument("--no-monitor", dest="start_monitor", action="store_false")
    p.set_defaults(func=stage_watch, start_monitor=True)

    a = ap.parse_args()
    if not getattr(a, "func", None):
        ap.print_help()
        return 1
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
