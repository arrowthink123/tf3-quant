"""白名单动作 + 后台任务：面板上的按钮只走这里，前端传不了任意命令。

动作清单（前端下拉/按钮）
-------------------------
    collect.start   拉起 tick 采集（db\\start_md.bat bg）
    collect.stop    杀掉 db.ctp_md 进程
    gate.refresh    TimesFM 重算闸门（约 35 秒）
    pipeline.<seg>  跑全链路（seg=all/data/plan/execute/report…，见 STAGE_SETS）
    session.paper   只用今天报单跑一轮纸面会话
    report.full     生成全链路报告（md→html→pdf）
    guard.once      外部熔断体检（dry-run，不写 live/）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
OUT = ROOT / "dashboard" / "out"
JOBS = OUT / "jobs"
JOBS.mkdir(parents=True, exist_ok=True)

STAGE_SETS = {
    "all": "all",
    "data": "collect,integrate",
    "forecast": "forecast",
    "select": "select",
    "plan": "plan",
    "execute": "execute,record,report",
    "report": "record,report",
    "morning": "collect,forecast",
}

_JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Job:
    def __init__(self, name: str, cmd: list[str], cwd: Path | None = None) -> None:
        self.id = uuid.uuid4().hex[:8]
        self.name, self.cmd, self.cwd = name, cmd, cwd or ROOT
        self.status = "running"
        self.rc: int | None = None
        self.started = _now()
        self.ended: str | None = None
        self.lines: deque[str] = deque(maxlen=400)
        self._proc: subprocess.Popen | None = None
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self) -> str:
        _JOBS[self.id] = self
        self._t.start()
        return self.id

    def _run(self) -> None:
        env = dict(os.environ)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env["PYTHONUNBUFFERED"] = "1"
        shown = " ".join(str(c) for c in self.cmd)
        self.lines.append(f"$ {shown}")
        try:
            self._proc = subprocess.Popen(self.cmd, cwd=str(self.cwd), env=env,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, encoding="utf-8", errors="replace",
                                          bufsize=1)
            for ln in self._proc.stdout:          # type: ignore[union-attr]
                self.lines.append(ln.rstrip())
            self.rc = self._proc.wait()
            self.status = "done" if self.rc == 0 else "fail"
        except Exception as e:
            self.lines.append(f"[error] {type(e).__name__}: {e}")
            self.status, self.rc = "fail", -1
        finally:
            self.ended = _now()
            self._persist()

    def cancel(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self.lines.append("[cancel] 已发送终止信号")
            except Exception:
                pass

    def view(self, tail: int = 60) -> dict:
        return dict(id=self.id, name=self.name, status=self.status, rc=self.rc,
                    started=self.started, ended=self.ended,
                    secs=round((datetime.fromisoformat(self.ended) -
                                datetime.fromisoformat(self.started)).total_seconds(), 1)
                    if self.ended else None,
                    cmd=" ".join(str(c) for c in self.cmd),
                    log=list(self.lines)[-tail:])

    def _persist(self) -> None:
        try:
            (JOBS / f"{self.id}.json").write_text(
                json.dumps(self.view(400), ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:
            pass


def _date(v: str | None) -> str:
    return v or datetime.now().strftime("%Y-%m-%d")


def _py(*args: str) -> list[str]:
    return [PY, *args]


# ---------------------------------------------------------------- 动作
def act(name: str, p: dict) -> dict:
    date = _date(p.get("date"))
    broker = p.get("broker") or "paper"
    dur = str(p.get("duration") or 30)

    if name == "collect.start":
        cmd = ["powershell", "-NoProfile", "-Command",
               "Start-Process -FilePath 'C:\\Windows\\System32\\cmd.exe' "
               "-ArgumentList '/c','D:\\tf3\\db\\start_md.bat bg' "
               "-WorkingDirectory 'D:\\tf3' -WindowStyle Hidden"]
        return dict(job=Job("collect.start", cmd).start(), wait_hint="8~15 秒后数据页刷新")

    if name == "collect.stop":
        ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
              "Where-Object { $_.CommandLine -like '*db.ctp_md*' } | "
              "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }")
        return dict(job=Job("collect.stop", ["powershell", "-NoProfile", "-Command", ps]).start())

    if name == "ctp.live":
        return dict(job=Job("ctp.live", _py("-m", "execution.ctp_live", "--once")).start(),
                    wait_hint="约 3~6 秒：查持仓 + 行情口订阅最新价 + 算浮动盈亏")

    if name == "ctp.sync":
        return dict(job=Job("ctp.sync", _py("-m", "execution.ctp_account")).start(),
                    wait_hint="约 2~4 秒：只刷资金/持仓/委托")

    if name == "gate.refresh":
        return dict(job=Job("gate.refresh",
                            _py("-m", "execution.risk_guard", "--once", "--all-hours")).start(),
                    wait_hint="约 35 秒（TimesFM 模型加载）")

    if name.startswith("pipeline."):
        seg = name.split(".", 1)[1]
        stages = STAGE_SETS.get(seg, "all")
        cmd = _py("-m", "autoexec.pipeline", "--date", date, "--stages", stages,
                  "--broker", broker, "--feed", p.get("feed") or "ctp",
                  "--duration", dur, "--integrate", p.get("integrate") or "merge")
        if p.get("plan_source"):
            cmd += ["--plan-source", p["plan_source"]]
        if p.get("signal_date"):
            cmd += ["--signal-date", p["signal_date"]]
        return dict(job=Job(f"pipeline.{seg}", cmd).start())

    if name == "session.paper":
        cmd = _py("-m", "autoexec", "run", "--date", date, "--broker", broker,
                  "--feed", p.get("feed") or "ctp", "--duration", dur)
        if p.get("orders"):
            cmd += ["--orders", str(p["orders"])]
        return dict(job=Job("session.paper", cmd).start())

    if name == "report.full":
        cmd = _py("-m", "autoexec.report_full", "--date", date, "--broker", broker, "--pdf")
        return dict(job=Job("report.full", cmd).start(), wait_hint="约 3~5 秒")

    if name == "guard.once":
        cmd = _py("-m", "execution.daily_guard", "--once", "--dry-run")
        return dict(job=Job("guard.once", cmd).start())

    if name == "notify.test":
        return dict(job=Job("notify.test", _py("-m", "dashboard.notify", "--test")).start())
    if name == "notify.once":
        return dict(job=Job("notify.once", _py("-m", "dashboard.notify", "--once")).start())
    if name == "notify.loop":
        return dict(job=Job("notify.loop",
                            _py("-m", "dashboard.notify", "--loop", "--interval", "30")).start(),
                    wait_hint="常驻：每 30 秒体检，命中规则才发")

    raise KeyError(f"未知动作: {name}")


# ---------------------------------------------------------------- 任务查询
def jobs() -> list[dict]:
    out = [j.view(6) for j in _JOBS.values()]
    if not out:
        for f in sorted(JOBS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                d["log"] = d.get("log", [])[-6:]
                out.append(d)
            except Exception:
                pass
    return sorted(out, key=lambda d: d.get("started") or "", reverse=True)[:10]


def job(jid: str, tail: int = 80) -> dict | None:
    j = _JOBS.get(jid)
    if j:
        return j.view(tail)
    f = JOBS / f"{jid}.json"
    if f.exists():
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            d["log"] = d.get("log", [])[-tail:]
            return d
        except Exception:
            return None
    return None


def cancel(jid: str) -> bool:
    j = _JOBS.get(jid)
    if not j:
        return False
    j.cancel()
    return True


# ---------------------------------------------------------------- 二次确认
# 真钱/中断类动作在服务端强制二次确认：前端只拿 token，改不了判定。
RISKY_ALWAYS = {"collect.stop"}
RISKY_IF_REAL = {"pipeline.execute", "pipeline.all", "session.paper"}
_TOKENS: dict[str, dict] = {}
TOKEN_TTL = 120.0


def is_risky(name: str, p: dict) -> bool:
    if name in RISKY_ALWAYS:
        return True
    if name in RISKY_IF_REAL:
        return (p.get("broker") or "paper") != "paper"
    return False


def summary(name: str, p: dict) -> dict:
    """给确认弹窗用的「这次按下会发生什么」。"""
    from . import api
    broker = p.get("broker") or "paper"
    date = _date(p.get("date"))
    st = api.strategy_module()
    tr = api.trade_module()
    o = st.get("stats") or {}
    equity = float(tr.get("equity") or 0)
    worst = float(o.get("worst_loss") or 0)
    margin = float(o.get("est_margin") or 0)
    warn = []
    if broker in ("bridge", "ctp"):
        warn.append(f"{broker} 是真实通道：报到柜台/无限易后会产生真实持仓")
    if worst and equity:
        warn.append(f"最坏亏损 {worst:,.0f} = 权益的 {worst / equity * 100:.2f}%")
    if margin and equity and margin / equity > 0.2:
        warn.append(f"保证金 {margin:,.0f} 占权益 {margin / equity * 100:.1f}%")
    if name == "collect.stop":
        warn.append("会中断 tick 采集（当天 1 分钟线与盘中风控失去输入）")
    return dict(action=name, broker=broker, feed=p.get("feed") or "ctp", date=date,
                groups=o.get("groups"), legs=o.get("legs"),
                worst_loss=worst or None, est_margin=margin or None, equity=equity or None,
                orders_file=st.get("orders_file"), warnings=warn)


def _sig(name: str, p: dict) -> str:
    """参数指纹：忽略 name/confirm 这类"信封"字段，只对真正的动作参数签名。"""
    import hashlib
    body = {k: v for k, v in (p or {}).items() if k not in ("name", "confirm")}
    key = name + "|" + json.dumps(body, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def issue(name: str, p: dict) -> tuple[str, dict]:
    tok = uuid.uuid4().hex[:12]
    now = time.time()
    for k in [k for k, v in _TOKENS.items() if now - v["ts"] > TOKEN_TTL]:
        _TOKENS.pop(k, None)
    _TOKENS[tok] = dict(ts=now, sig=_sig(name, p))
    return tok, summary(name, p)


def verify(tok: str | None, name: str, p: dict) -> bool:
    if not tok:
        return False
    v = _TOKENS.pop(tok, None)          # 一次性
    if not v:
        return False
    return v["sig"] == _sig(name, p) and time.time() - v["ts"] <= TOKEN_TTL
