"""可视化面板：`python -m dashboard` 起一个本机网页（只用标准库，无第三方依赖）。

    python -m dashboard                 # http://127.0.0.1:8710
    python -m dashboard --port 9000 --open

接口
----
    GET  /                    单页应用（dashboard/static/index.html）
    GET  /api/overview        五个模块的快照（3 秒缓存）
    GET  /api/timeseries      权益/成交/闸门的时间序列
    GET  /api/jobs            最近任务
    GET  /api/jobs/<id>       单个任务日志（前端轮询看进度）
    POST /api/action          触发白名单动作 {name, ...}
    POST /api/cancel/<id>     终止任务
    GET  /files?path=...      下载/预览报告（仅允许白名单目录）
    GET  /api/stream          SSE 推送快照（前端优先用，断了自动退回轮询）
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import actions, api

HERE = Path(__file__).parent
STATIC = HERE / "static"
ROOT = Path(__file__).resolve().parents[1]
ALLOW_ROOTS = [ROOT / "autoexec" / "out", ROOT / "execution" / "out",
               ROOT / "报告归档_20261118", ROOT / "dashboard" / "out"]
CACHE_SEC = 3.0
_snap = {"ts": 0.0, "val": None}
_lock = threading.RLock()


def overview(force: bool = False) -> dict:
    with _lock:
        now = time.time()
        if force or now - _snap["ts"] > CACHE_SEC or _snap["val"] is None:
            _snap["val"] = api.snapshot()
            _snap["ts"] = now
        return _snap["val"]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "tf3-dashboard/1.0"

    # ---------------------------------------------------------- 基础
    def log_message(self, fmt, *args):        # 静音：只在出错时打
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8",
              extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"))

    def _file(self, p: Path) -> None:
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        if p.suffix == ".md":
            ctype = "text/plain; charset=utf-8"
        self._send(200, p.read_bytes(), ctype)

    # ---------------------------------------------------------- GET
    def do_GET(self) -> None:
        u = urlparse(self.path)
        path, q = u.path, parse_qs(u.query)

        if path in ("/", "/index.html"):
            p = STATIC / "index.html"
            return self._send(200, p.read_bytes(), "text/html; charset=utf-8")
        if path in ("/v2", "/v2/"):
            p = STATIC / "v2" / "index.html"
            return self._send(200, p.read_bytes(), "text/html; charset=utf-8")
        if path in ("/v3", "/v3/"):
            p = STATIC / "v3" / "index.html"
            return self._send(200, p.read_bytes(), "text/html; charset=utf-8")
        if path in ("/trade", "/trade/"):
            p = STATIC / "trade" / "index.html"
            return self._send(200, p.read_bytes(), "text/html; charset=utf-8")
        if path in ("/v4", "/v4/"):
            p = STATIC / "v4" / "index.html"
            return self._send(200, p.read_bytes(), "text/html; charset=utf-8")
        if path.startswith("/api/v4/"):
            from v4.app import api as v4api
            try:
                if path == "/api/v4/overview":
                    return self._json(v4api.overview())
                if path == "/api/v4/factors":
                    return self._json(v4api.factors(
                        (q.get("q") or [""])[0], (q.get("zoo") or [""])[0],
                        (q.get("theme") or [""])[0], (q.get("sort") or ["abs_t"])[0],
                        int((q.get("limit") or ["200"])[0])))
                if path == "/api/v4/factor":
                    return self._json(v4api.factor_detail((q.get("id") or [""])[0]))
                if path == "/api/v4/legs":
                    return self._json(v4api.legs())
                if path == "/api/v4/combo":
                    return self._json(v4api.combos())
                if path == "/api/v4/glossary":
                    return self._json(v4api.glossary((q.get("q") or [""])[0],
                                                     int((q.get("limit") or ["30"])[0])))
                if path == "/api/v4/jobs":
                    from v4.app import jobs as v4jobs
                    return self._json(v4jobs.recent(20))
                if path == "/api/v4/job":
                    j = v4api.job((q.get("id") or [""])[0], int((q.get("tail") or ["200"])[0]))
                    return self._json(j or dict(error="job not found"), 200 if j else 404)
            except FileNotFoundError as e:
                return self._json(dict(error=f"数据还没生成：{e}"), 503)
            except Exception as e:
                import traceback; traceback.print_exc()
                return self._json(dict(error=f"{type(e).__name__}: {e}"), 500)
            return self._json(dict(error="unknown v4 route", path=path), 404)
        if path.startswith("/api/trade/"):
            from . import trade_api
            return self._json(trade_api.handle("GET", path, q, {}))

        if path.startswith("/api/v3/"):
            from . import v3data
            return self._json(v3data.handle(path, q))
        if path.startswith("/api/v2/"):
            from . import v2data
            return self._json(v2data.handle(path, q))
        if path.startswith("/static/"):
            p = STATIC / path[len("/static/"):]
            if p.is_file():
                return self._send(200, p.read_bytes(),
                                  mimetypes.guess_type(str(p))[0] or "application/octet-stream")
            return self._json(dict(error="not found"), 404)

        if path == "/api/overview":
            try:
                return self._json(overview())
            except Exception as e:
                import traceback
                traceback.print_exc()
                return self._json(dict(error=f"{type(e).__name__}: {e}"), 500)
        if path == "/api/notify":
            from . import notify as N
            cfg = N.load_cfg()
            st = N._state()
            log = []
            if N.LOG.exists():
                for ln in N.LOG.read_text(encoding="utf-8").splitlines()[-5:]:
                    try:
                        log.append(json.loads(ln))
                    except Exception:
                        pass
            return self._json(dict(channels=[c.get("type") for c in cfg.get("channels") or []],
                                   dedup_min=cfg.get("dedup_min"),
                                   rules=cfg.get("rules"), last=log))
        if path == "/api/timeseries":
            return self._json(api.timeseries(int((q.get("tail") or ["240"])[0])))
        if path == "/api/jobs":
            return self._json(actions.jobs())
        if path.startswith("/api/jobs/"):
            j = actions.job(path.rsplit("/", 1)[-1],
                            int((q.get("tail") or ["80"])[0]))
            return self._json(j or dict(error="job not found"), 200 if j else 404)
        if path == "/files":
            raw = unquote((q.get("path") or [""])[0])
            p = (ROOT / raw).resolve()
            if not any(str(p).startswith(str(r.resolve())) for r in ALLOW_ROOTS):
                return self._json(dict(error="不在白名单目录"), 403)
            if p.is_file():
                return self._file(p)
            return self._json(dict(error="文件不存在"), 404)
        if path == "/api/stream":
            return self._stream()

        return self._json(dict(error="unknown route", path=path), 404)

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            while True:
                try:
                    data = json.dumps(overview(force=True), ensure_ascii=False, default=str)
                except Exception as e:
                    data = json.dumps(dict(error=str(e)), ensure_ascii=False)
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(3)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    # ---------------------------------------------------------- POST
    def do_POST(self) -> None:
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        body = {}
        if n:
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except Exception:
                body = {}
        if u.path == "/api/action":
            name = body.get("name") or ""
            confirm = body.pop("confirm", None)
            try:
                # 真钱/中断类动作：服务端强制二次确认（token 绑定动作+参数，120 秒有效、一次性）
                if actions.is_risky(name, body) and not actions.verify(confirm, name, body):
                    tok, summ = actions.issue(name, body)
                    return self._json(dict(ok=False, need_confirm=True, token=tok,
                                           summary=summ), 428)
                res = actions.act(name, body)
                return self._json(dict(ok=True, **res))
            except KeyError as e:
                return self._json(dict(ok=False, error=str(e)), 400)
            except Exception as e:
                return self._json(dict(ok=False, error=f"{type(e).__name__}: {e}"), 500)
        if u.path.startswith("/api/trade/"):
            from . import trade_api
            return self._json(trade_api.handle("POST", u.path, parse_qs(u.query), body))
        if u.path == "/api/v4/backtest":
            from v4.app import api as v4api
            return self._json(dict(ok=True, id=v4api.backtest_job(body)))
        if u.path == "/api/v4/forecast":
            from v4.app import api as v4api
            return self._json(dict(ok=True, id=v4api.forecast_job(body)))
        if u.path == "/api/v4/agent":
            from v4.app import api as v4api
            return self._json(dict(ok=True, id=v4api.agent(
                str(body.get("prompt") or ""), bool(body.get("tools")),
                str(body.get("session_id") or "tf3-v4"))))
        if u.path == "/api/v4/explain":
            from v4.app import api as v4api
            from v4.app import jobs as v4jobs
            term = str(body.get("term") or "")
            return self._json(dict(ok=True, id=v4jobs.submit(
                "explain", lambda log: v4api.glossary_explain(term, log), meta={"term": term})))
        if u.path == "/api/confirm":
            # 只校验 token（不执行动作）：诊断/自测用。token 一次性、绑定动作+参数、120 秒有效
            name = body.pop("name", "")
            tok = body.pop("confirm", None)
            ok = actions.verify(tok, name, body)
            return self._json(dict(ok=ok,
                                   hint="" if ok else "token 无效/已用过/参数变了/超过 120 秒"))
        if u.path.startswith("/api/cancel/"):
            ok = actions.cancel(u.path.rsplit("/", 1)[-1])
            return self._json(dict(ok=ok))
        return self._json(dict(error="unknown route"), 404)


def _notify_loop(interval: int = 30) -> None:
    """面板自带告警循环（notify.json 里 "auto": true 才开；和 `notify --loop` 二选一）。"""
    from . import notify as N
    while True:
        try:
            r = N.run_once()
            for x in r.get("sent") or []:
                print(f"[dashboard/notify] 发出 {x['level']} {x['title']}", flush=True)
        except Exception as e:
            print(f"[dashboard/notify] {type(e).__name__}: {e}", flush=True)
        time.sleep(max(10, interval))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dashboard", description="tf3 可视化面板")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8710)
    ap.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    a = ap.parse_args(argv)

    # 告警：配置里显式写 "auto": true 才在面板进程里起循环
    try:
        from . import notify as N
        cfg = N.load_cfg()
        if cfg.get("auto") and cfg.get("channels"):
            threading.Thread(target=_notify_loop, args=(int(cfg.get("interval") or 30),),
                             daemon=True, name="notify").start()
            print(f"[dashboard] 告警循环已启动（{len(cfg['channels'])} 个通道）", flush=True)
    except Exception as e:
        print(f"[dashboard] 告警循环没起来: {e}")

    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    url = f"http://{a.host}:{a.port}/"
    print(f"[dashboard] {url}  （Ctrl+C 停止）", flush=True)
    if a.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[dashboard] 停止")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
