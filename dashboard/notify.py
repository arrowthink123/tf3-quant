"""告警推送：把面板上的异常推到手机/群里（企业微信 / 钉钉 / 飞书 / 通用 webhook / 邮件）。

为什么单独一个进程
------------------
面板关掉也要能告警。`python -m dashboard.notify --loop` 自带 30 秒轮询，
只读产物（跟面板同一套 `api.snapshot()`），状态变化才发、同一件事 30 分钟内不重复。

配置（`dashboard/notify.json`，没有也能跑：用环境变量 TF3_WEBHOOK 配通用 webhook）
---------------------------------------------------------------------------
{
  "channels": [
    {"type": "wecom",  "url": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=..."},
    {"type": "dingtalk", "url": "https://oapi.dingtalk.com/robot/send?access_token=...",
     "secret": ""},
    {"type": "feishu", "url": "https://open.feishu.cn/open-apis/bot/v2/hook/..."},
    {"type": "generic", "url": "http://127.0.0.1:8899/hook", "method": "POST"},
    {"type": "smtp", "host": "smtp.qq.com", "port": 465, "user": "...", "password": "...",
     "to": ["me@example.com"]}
  ],
  "dedup_min": 30,
  "rules": {"collect_down": true, "gate_block": true, "halted": true,
            "daily_stop": true, "heartbeat_stale": true, "stop_file": true}
}

用法
----
    python -m dashboard.notify --test          # 发一条测试
    python -m dashboard.notify --once          # 体检一次，有异常就发
    python -m dashboard.notify --loop          # 常驻（30 秒一次）
    python -m dashboard.notify --dry-run --once  # 只打印不发
"""
from __future__ import annotations

import argparse
import json
import os
import smtplib
import time
import urllib.error
import urllib.request
from datetime import datetime, time as dtime
from email.mime.text import MIMEText
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard" / "out"
OUT.mkdir(parents=True, exist_ok=True)
CFG = ROOT / "dashboard" / "notify.json"
STATE = OUT / "notify_state.json"
LOG = OUT / "notify_log.jsonl"

DEFAULT_RULES = dict(collect_down=True, gate_block=True, halted=True, daily_stop=True,
                     heartbeat_stale=True, stop_file=True, tick_stale=True)


# ---------------------------------------------------------------- 配置
def load_cfg() -> dict:
    cfg = {}
    if CFG.exists():
        try:
            cfg = json.loads(CFG.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[notify] 配置读不了: {e}")
    ch = list(cfg.get("channels") or [])
    env = os.environ.get("TF3_WEBHOOK")
    if env and not any(c.get("url") == env for c in ch):
        ch.append(dict(type="generic", url=env))
    cfg["channels"] = ch
    cfg["dedup_min"] = float(cfg.get("dedup_min") or 30)
    cfg["rules"] = {**DEFAULT_RULES, **(cfg.get("rules") or {})}
    return cfg


def _state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_state(st: dict) -> None:
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(STATE)


# ---------------------------------------------------------------- 发送
def _payload(ch: dict, text: str, title: str) -> tuple[str, bytes, dict]:
    t = ch.get("type", "generic")
    if t == "wecom":
        body = dict(msgtype="markdown", markdown=dict(content=f"**{title}**\n{text}"))
    elif t == "dingtalk":
        body = dict(msgtype="markdown", markdown=dict(title=title, text=f"**{title}**\n\n{text}"))
    elif t == "feishu":
        body = dict(msg_type="text", content=dict(text=f"{title}\n{text}"))
    elif t == "slack":
        body = dict(text=f"*{title}*\n{text}")
    else:
        body = dict(title=title, text=text, source="tf3",
                    ts=datetime.now().isoformat(timespec="seconds"))
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return "POST", data, {"Content-Type": "application/json"}


def send(text: str, title: str = "tf3 告警", cfg: dict | None = None,
         dry_run: bool = False) -> list[dict]:
    cfg = cfg or load_cfg()
    res = []
    for ch in cfg.get("channels") or []:
        t = ch.get("type", "generic")
        try:
            if t == "smtp":
                res.append(_send_smtp(ch, title, text, dry_run))
                continue
            method, data, hdr = _payload(ch, text, title)
            if ch.get("headers"):
                hdr.update(ch["headers"])
            if dry_run:
                res.append(dict(channel=t, ok=True, dry_run=True,
                                preview=data.decode("utf-8")[:200]))
                continue
            req = urllib.request.Request(ch["url"], data=data, headers=hdr, method=method)
            with urllib.request.urlopen(req, timeout=8) as r:
                body = r.read(400).decode("utf-8", "replace")
            ok = r.status < 300
            res.append(dict(channel=t, ok=ok, status=r.status, body=body[:200]))
        except (urllib.error.URLError, KeyError, ValueError, OSError) as e:
            res.append(dict(channel=t, ok=False, error=f"{type(e).__name__}: {e}"))
    for r in res:
        _log(title, text, r)
    return res


def _send_smtp(ch: dict, title: str, text: str, dry_run: bool) -> dict:
    if dry_run:
        return dict(channel="smtp", ok=True, dry_run=True, to=ch.get("to"))
    msg = MIMEText(text, "plain", "utf-8")
    msg["Subject"] = title
    msg["From"] = ch.get("user")
    msg["To"] = ", ".join(ch.get("to") or [])
    port = int(ch.get("port") or 465)
    cls = smtplib.SMTP_SSL if port == 465 else smtplib.SMTP
    with cls(ch["host"], port, timeout=10) as s:
        if ch.get("user"):
            s.login(ch["user"], ch["password"])
        s.sendmail(ch["user"], ch.get("to") or [], msg.as_string())
    return dict(channel="smtp", ok=True, to=ch.get("to"))


def _log(title: str, text: str, res: dict) -> None:
    rec = dict(ts=datetime.now().isoformat(timespec="seconds"), title=title,
               text=text[:800], result=res)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------- 规则
def _in_session(t: dtime | None = None) -> bool:
    t = t or datetime.now().time()
    return (dtime(9, 0) <= t <= dtime(11, 40)) or (dtime(12, 50) <= t <= dtime(15, 20)) \
        or (dtime(20, 50) <= t) or (t <= dtime(2, 40))


def rules(snap: dict, cfg: dict | None = None) -> list[dict]:
    """把快照翻译成「该不该报警」。返回 [{key, level, title, text}]"""
    cfg = cfg or load_cfg()
    on = cfg.get("rules") or {}
    out = []
    d, tr, g = snap.get("data") or {}, snap.get("trade") or {}, snap.get("gate") or {}
    sess = bool((snap.get("meta") or {}).get("trading"))
    now = datetime.now()

    if on.get("collect_down") and sess:
        col = d.get("collector") or {}
        if col.get("running") is False:
            out.append(dict(key="collect_down", level="P1", title="行情采集停了",
                            text=f"交易时段内没有 ctp_md 进程\n时间 {now:%H:%M:%S}"))
    if on.get("tick_stale") and sess:
        age = d.get("latest_age")
        if age is not None and age > 600:
            out.append(dict(key="tick_stale", level="P1", title="行情断流",
                            text=f"最新 tick 距今 {age // 60} 分钟（阈值 10 分钟）\n"
                                 f"最新 {d.get('latest')}"))
    if on.get("gate_block") and (g.get("block_open") or (tr.get("gate") or {}).get("block_open")):
        gg = g if g.get("block_open") else (tr.get("gate") or {})
        out.append(dict(key="gate_block", level="P2", title="TimesFM 暂停开仓",
                        text=f"驱动品种 {gg.get('driver')}：{gg.get('reason')}\n"
                             f"scale={gg.get('scale')}"))
    if on.get("halted") and tr.get("halted"):
        out.append(dict(key="halted", level="P1", title="策略已停止开仓",
                        text=f"原因：{tr.get('halt_reason') or '-'}\n"
                             f"权益 {tr.get('equity')} 当日 {tr.get('day_pct')}"))
    if on.get("daily_stop"):
        p = tr.get("day_pct")
        if isinstance(p, (int, float)):
            if p <= -0.04:
                out.append(dict(key="daily_flatten", level="P0", title="单日亏损触及 −4%（全平线）",
                                text=f"当日 {p * 100:.2f}%，权益 {tr.get('equity')}"))
            elif p <= -0.02:
                out.append(dict(key="daily_stop", level="P1", title="单日亏损触及 −2%（停开线）",
                                text=f"当日 {p * 100:.2f}%，权益 {tr.get('equity')}"))
    if on.get("stop_file") and (snap.get("guard") or {}).get("stop"):
        out.append(dict(key="stop_file", level="P0", title="STOP 文件出现",
                        text="live/STOP 存在：策略侧会停止开仓，panic 实例会全平"))
    if on.get("heartbeat_stale") and sess and tr.get("status_file"):
        hb = ((tr.get("events") or [{}])[-1] or {}).get("ts")
        try:
            age = (now - datetime.fromisoformat(hb)).total_seconds() if hb else None
        except Exception:
            age = None
        if age is not None and age > 900:
            out.append(dict(key="heartbeat_stale", level="P2", title="交易进程心跳停了",
                            text=f"最后一次事件 {age // 60} 分钟前（阈值 15 分钟）\n"
                                 f"会话 {tr.get('status_file')}"))
    return out


def run_once(cfg: dict | None = None, dry_run: bool = False, force: bool = False,
             snap: dict | None = None) -> dict:
    """体检一次。`snap` 可注入（自测用），默认读真实快照。"""
    cfg = cfg or load_cfg()
    st = _state()
    now = time.time()
    dedup = float(cfg.get("dedup_min") or 30) * 60
    if snap is None:
        from . import api
        snap = api.snapshot()
    hits = rules(snap, cfg)
    sent, skipped = [], []
    if force and not hits:
        hits = [dict(key="test", level="P3", title="tf3 告警通道测试",
                     text=f"面板在线，采集 {snap['data'].get('ticks')} tick；"
                          f"闸门 block={(snap.get('gate') or {}).get('block_open')}")]
    for h in hits:
        last = float(st.get(h["key"], 0) or 0)
        if not force and now - last < dedup:
            skipped.append(h["key"])
            continue
        text = f"{h['text']}\n\n来源 D:\\tf3 · {datetime.now():%Y-%m-%d %H:%M:%S}"
        res = send(text, f"[{h['level']}] {h['title']}", cfg, dry_run=dry_run)
        ok = any(r.get("ok") for r in res) or not res
        if ok and not dry_run:
            st[h["key"]] = now
        sent.append(dict(key=h["key"], level=h["level"], title=h["title"],
                         result=res, text=text))
    if not dry_run:
        _save_state(st)
    return dict(hits=len(hits), sent=sent, skipped=skipped, channels=len(cfg.get("channels") or []))


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dashboard.notify", description="告警推送")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--test", action="store_true", help="发一条测试消息")
    ap.add_argument("--dry-run", action="store_true", help="只打印不发")
    a = ap.parse_args(argv)
    cfg = load_cfg()
    if not cfg.get("channels"):
        print("[notify] 没有配置通道：写 dashboard/notify.json 或设 TF3_WEBHOOK")
        return 2

    if a.test:
        res = send("这是一条测试消息：面板/告警通道正常。",
                   "[P3] tf3 告警测试", cfg, dry_run=a.dry_run)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0 if any(r.get("ok") for r in res) else 1

    if a.loop:
        print(f"[notify] 常驻，每 {a.interval}s 体检一次；通道 {len(cfg['channels'])} 个", flush=True)
        while True:
            try:
                r = run_once(cfg, dry_run=a.dry_run)
                if r["sent"]:
                    for s in r["sent"]:
                        print(f"[{datetime.now():%H:%M:%S}] 发出 {s['level']} {s['title']}",
                              flush=True)
                elif r["skipped"]:
                    print(f"[{datetime.now():%H:%M:%S}] 命中 {len(r['skipped'])} 条但冷静期内，跳过",
                          flush=True)
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"[notify] 出错 {type(e).__name__}: {e}", flush=True)
            time.sleep(max(5, a.interval))
        return 0

    r = run_once(cfg, dry_run=a.dry_run, force=a.test)
    print(json.dumps(dict(hits=r["hits"], skipped=r["skipped"],
                          sent=[dict(key=s["key"], level=s["level"],
                                     ok=[x.get("ok") for x in s["result"]]) for s in r["sent"]]),
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
