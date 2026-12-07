#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tf3 只读看板（给客户/手机看的 B/S 版本）

和主面板共用同一套前端与快照接口，但：
  * 只允许 GET：/api/action、/api/confirm、/api/cancel 全部 403
  * 快照做脱敏（去掉 pid / 本地路径 / status_file）
  * /files 只放行「报告归档_*」目录
  * 可选一次性 token（?t=... 换 cookie），适合临时分享
  * 内置手机端样式（<=760px 重排）

用法：
    python -m dashboard.readonly                      # 127.0.0.1:8720
    python -m dashboard.readonly --host 0.0.0.0 --qr  # 局域网 + 手机扫码
    python -m dashboard.readonly --token auto --qr    # 带随机 token
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import secrets
import socket
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import api

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).parent
STATIC = HERE / "static"
OUT = HERE / "out"
DROP_KEYS = {"pid", "pids", "path", "status_file"}
TOKEN_COOKIE = "tf3ro"

MOBILE_CSS = """
/* ---- 只读模式 ---- */
.actions{display:none!important}
.ro-badge{position:fixed;right:12px;bottom:12px;z-index:99;background:#1d2531;
  border:1px solid #3ddc97;color:#3ddc97;border-radius:20px;padding:6px 12px;font-size:12px}
@media(max-width:760px){
  html,body{overflow-x:hidden!important;max-width:100%}
  body{font-size:13px}
  .top{display:flex!important;flex-wrap:wrap;gap:6px 10px;padding:8px 10px;
    width:100%;max-width:100%}
  .brand{flex:0 0 auto}
  .brand .sub{display:none}
  .brand .logo{font-size:16px}
  .kpis{flex:1 1 auto;display:grid!important;grid-template-columns:repeat(4,auto);
    justify-content:end;gap:2px 8px}
  .kpi{text-align:right}
  .kpi b{font-size:12px}
  .kpi label{font-size:9px}
  .chips{order:3;flex:1 1 100%;display:flex;flex-wrap:nowrap;overflow-x:auto;
    gap:5px;padding-bottom:2px;scrollbar-width:none}
  .chips::-webkit-scrollbar{display:none}
  .clock{display:none}
  .tabs{position:static;overflow-x:auto;white-space:nowrap;padding:4px 8px 0;gap:0}
  .tab{padding:7px 12px;font-size:13px}
  main{width:100%;max-width:100%;padding:10px 8px 60px;overflow-x:hidden}
  .tabpane{width:100%;max-width:100%;min-width:0}
  .cards{grid-template-columns:1fr 1fr!important;gap:8px}
  .cards>*,.grid2>*{min-width:0}
  .stat{padding:8px 10px}
  .stat b{font-size:16px}
  .grid2{grid-template-columns:minmax(0,1fr)!important;gap:10px;min-width:0}
  .card{padding:10px;border-radius:8px;min-width:0;overflow-x:auto;max-width:100%}
  .chart{min-height:240px;max-width:100%;overflow:hidden}
  .chart svg{max-width:100%}
  .toast{left:8px;right:8px;bottom:8px}
}
"""

RO_JS = """
window.TF3_RO = true;
(function () {
  const block = ['/api/action', '/api/confirm', '/api/cancel'];
  const f = window.fetch;
  window.fetch = function (u, o) {
    const s = String(u || '');
    if (block.some(p => s.indexOf(p) >= 0)) {
      const t = document.getElementById('toast');
      if (t) { t.textContent = '只读视图：不能执行操作'; t.classList.add('show');
               setTimeout(() => t.classList.remove('show'), 2200); }
      return Promise.resolve(new Response(JSON.stringify({ok:false,error:'readonly'}),
        {status:403, headers:{'Content-Type':'application/json'}}));
    }
    return f.apply(this, arguments);
  };
  document.addEventListener('DOMContentLoaded', function () {
    const d = document.createElement('div');
    d.className = 'ro-badge';
    d.textContent = '只读视图';
    document.body.appendChild(d);
  });
})();
"""


def scrub(o):
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items() if k not in DROP_KEYS}
    if isinstance(o, list):
        return [scrub(x) for x in o]
    return o


def public_roots() -> list[Path]:
    return [p.resolve() for p in ROOT.glob("报告归档_*") if p.is_dir()]


VIRTUAL_HINTS = ("loopback", "vmware", "virtualbox", "veth", "docker", "radmin",
                 "tailscale", "zerotier", "wintun", "npcap", "tap-", "tun", "vpn",
                 "hyper-v", "bluetooth", "hamachi", "openvpn", "wireguard", "meta")


def lan_ips() -> list[str]:
    """返回可用的局域网 IPv4，第一条是默认路由所在网卡（手机优先用这条）。"""
    ips: list[str] = []
    # 1) 默认路由：UDP connect 不发包，只让系统选源地址
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.append(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    # 2) 其它物理网卡上的私有地址
    try:
        import psutil
        for name, addrs in psutil.net_if_addrs().items():
            if any(x in name.lower() for x in VIRTUAL_HINTS):
                continue
            for a in addrs:
                if a.family != socket.AF_INET:
                    continue
                ip = a.address
                if ip.startswith(("127.", "169.254.")):
                    continue
                if not (ip.startswith("192.168.") or ip.startswith("10.")
                        or ip.startswith("172.16.") or ip.startswith("172.17.")
                        or ip.startswith("172.18.") or ip.startswith("172.19.")
                        or ip.startswith("172.2") or ip.startswith("172.3")):
                    continue
                ips.append(ip)
    except Exception:
        pass
    return list(dict.fromkeys(ips))


class Handler(BaseHTTPRequestHandler):
    server_version = "tf3-ro/1.0"
    token = ""
    index_html = ""

    # ---------------------------------------------------------- 基础
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: list[tuple[str, str]] = ()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code: int = 200):
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8",
                   [("Cache-Control", "no-store")])

    def _authed(self) -> bool:
        if not self.token:
            return True
        ck = self.headers.get("Cookie") or ""
        for part in ck.split(";"):
            k, _, v = part.strip().partition("=")
            if k == TOKEN_COOKIE and v == self.token:
                return True
        return False

    # ---------------------------------------------------------- GET
    def do_GET(self):
        u = urlparse(self.path)
        path, q = u.path, parse_qs(u.query)

        # token：?t=xxx 换 cookie 后 302 到不带 t 的地址
        if self.token:
            t = (q.get("t") or [""])[0]
            if t and t == self.token:
                rest = [f"{k}={v[0]}" for k, v in q.items() if k != "t"]
                loc = path + ("?" + "&".join(rest) if rest else "")
                self.send_response(302)
                self.send_header("Location", loc)
                self.send_header("Set-Cookie",
                                 f"{TOKEN_COOKIE}={self.token}; Path=/; HttpOnly; "
                                 f"SameSite=Lax; Max-Age=2592000")
                self.end_headers()
                return
            if not self._authed():
                html = ("<meta charset=utf-8><title>tf3 只读</title>"
                        "<body style='font:14px sans-serif;background:#0e1116;color:#e6edf3;"
                        "padding:40px'>需要访问令牌：请在链接后加 <code>?t=TOKEN</code></body>")
                return self._send(401, html.encode("utf-8"), "text/html; charset=utf-8")

        if path in ("/v2", "/v2/"):
            p = STATIC / "v2" / "index.html"
            return self._send(200, p.read_bytes(), "text/html; charset=utf-8")
        if path in ("/v3", "/v3/"):
            p = STATIC / "v3" / "index.html"
            return self._send(200, p.read_bytes(), "text/html; charset=utf-8")
        if path.startswith("/api/v3/"):
            from . import v3data
            return self._json(v3data.handle(path, q))
        if path.startswith("/api/v2/"):
            from . import v2data
            return self._json(v2data.handle(path, q))

        if path in ("/", "/index.html"):
            return self._send(200, self.index_html.encode("utf-8"),
                              "text/html; charset=utf-8", [("Cache-Control", "no-store")])

        if path.startswith("/static/"):
            p = (STATIC / path[len("/static/"):]).resolve()
            if not str(p).startswith(str(STATIC.resolve())) or not p.is_file():
                return self._json({"error": "not found"}, 404)
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            return self._send(200, p.read_bytes(), ctype,
                              [("Cache-Control", "max-age=60")])

        if path == "/api/overview":
            return self._json(scrub(api.snapshot()))

        if path == "/api/timeseries":
            return self._json(scrub(api.timeseries(int((q.get("tail") or ["240"])[0]))))

        if path == "/api/notify":
            return self._json({"channels": [], "rules": {}, "last": []})

        if path == "/api/stream":
            return self._stream()

        if path == "/files":
            raw = unquote((q.get("path") or [""])[0])
            p = (ROOT / raw).resolve()
            roots = public_roots()
            if not any(str(p).startswith(str(r)) for r in roots):
                return self._json({"error": "只读视图只能下载报告"}, 403)
            if p.is_file():
                ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                return self._send(200, p.read_bytes(), ctype)
            return self._json({"error": "文件不存在"}, 404)

        if path.startswith("/api/"):
            return self._json({"error": "readonly", "path": path}, 403)

        return self._json({"error": "unknown route"}, 404)

    def do_POST(self):
        self._json({"error": "只读视图不能执行操作", "readonly": True}, 403)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Allow", "GET, OPTIONS")
        self.end_headers()

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            while True:
                try:
                    data = json.dumps(scrub(api.snapshot()), ensure_ascii=False, default=str)
                except Exception as e:
                    data = json.dumps({"error": str(e)}, ensure_ascii=False)
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(3)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


def build_index() -> str:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    inject = f"<style>{MOBILE_CSS}</style><script>{RO_JS}</script>\n"
    marker = '<script src="/static/app.js"></script>'
    if marker in html:
        html = html.replace(marker, inject + marker)
    else:
        html = html.replace("</body>", inject + "</body>")
    return html


def make_qr(url: str, out: Path) -> Path | None:
    try:
        import qrcode
        img = qrcode.make(url, box_size=8, border=2)
        OUT.mkdir(parents=True, exist_ok=True)
        img.save(out)
        return out
    except Exception as e:
        print(f"[ro] 二维码生成失败：{e}")
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dashboard.readonly", description="tf3 只读看板")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8720)
    ap.add_argument("--token", default="", help="访问令牌；auto=每次随机生成")
    ap.add_argument("--qr", action="store_true", help="生成手机扫码图片")
    ap.add_argument("--open-qr", action="store_true", help="生成后自动打开二维码图片")
    ap.add_argument("--path", default="/", help="二维码落地页，例如 /v2")
    a = ap.parse_args(argv)

    token = a.token
    if token == "auto":
        token = secrets.token_urlsafe(8)
    Handler.token = token
    Handler.index_html = build_index()

    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True

    base = f"http://127.0.0.1:{a.port}"
    print("=" * 62)
    print(f" tf3 只读看板   {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 62)
    print(f"  本机     {base}/")
    phone = ""
    if a.host in ("0.0.0.0", ""):
        for ip in lan_ips():
            u = f"http://{ip}:{a.port}/"
            print(f"  局域网   {u}" + ("   ← 手机用这个" if not phone else ""))
            phone = phone or u
    if token:
        print(f"  令牌     {token}（有效期 30 天，按 cookie 记）")
        print(f"  带令牌   {(phone or base)}?t={token}")
    else:
        print("  令牌     无（仅建议局域网使用）")
    print("  只读：/api/action 已禁用；/files 只放行报告目录")
    print("  Ctrl+C 停止")

    try:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "viewer.json").write_text(json.dumps(dict(
            url=phone or base, token=token, port=a.port, host=a.host,
            path=a.path,
            started=datetime.now().isoformat(timespec="seconds")),
            ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass

    if a.qr:
        target = (phone or base).rstrip("/") + a.path + (("?t=" + token) if token else "")
        p = make_qr(target, OUT / "viewer_qr.png")
        if p:
            print(f"  二维码   {p}")
            if a.open_qr:
                try:
                    os.startfile(str(p))
                except Exception:
                    pass
    print("-" * 62, flush=True)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[ro] 已停止")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
