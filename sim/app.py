"""TF3 四腿组合回放终端 · 桌面启动器（窗口版 / 浏览器版 / 打包 exe 都用这个入口）。

行为
    ① 选一个空闲端口启动本地服务（默认从 8790 开始，被占用就往后找）
    ② 优先用 pywebview 打开**原生窗口**（CS 手感，无地址栏）；失败则退回系统默认浏览器
    ③ 任何异常都写 sim/out/app_error.log，并弹窗提示（不会静默失败）
用法
    python -m sim.app                 窗口版
    python -m sim.app --browser        直接开浏览器
    python -m sim.app --headless       只起服务（给 exe 自检 / 远程用）
环境变量
    TF3_HEADLESS=1   等价 --headless
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SIM = Path(__file__).resolve().parent
LOG = BASE / "sim" / "out" / "app_error.log"


try:                                             # 控制台统一 UTF-8，避免中文乱码
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:                                # noqa: BLE001
    pass


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    print(msg, flush=True)


def free_port(start: int = 8790) -> int:
    for p in range(start, start + 40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def popup(msg: str, title: str = "TF3 终端") -> None:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, msg, title, 0x00000040 | 0x00000000)
    except Exception:                                            # noqa: BLE001
        pass


def preflight() -> None:
    """数据检查：账本不存在就直接给出可执行的修复命令。"""
    need = ["book_daily.parquet", "book_positions.parquet", "book_prices.parquet", "book_meta.json"]
    missing = [n for n in need if not (BASE / "sim" / "out" / n).exists()]
    if missing:
        raise RuntimeError(
            "缺少账本文件：\n  " + "\n  ".join(missing) +
            "\n\n请先在 D:\\tf3 下执行：\n"
            "  .venv\\Scripts\\python.exe -X utf8 -m sim.build_book\n"
            "（约 25 秒，生成 1019 个交易日的四腿账本）")


def serve(port: int, wizard: bool = False) -> None:
    sys.path.insert(0, str(BASE))
    if wizard:
        from sim.wizard import serve as _serve                       # noqa: PLC0415
    else:
        from sim.legs_server import serve as _serve                  # noqa: PLC0415
    _serve(port)


def run_window(url: str, wizard: bool = False) -> bool:
    try:
        import webview                                                # noqa: PLC0415
    except Exception as e:                                            # noqa: BLE001
        log(f"[window] pywebview 不可用：{e}，退回浏览器")
        return False
    try:
        webview.create_window("TF3 · 投资方案设计器" if wizard else "TF3 · 四腿组合回放终端", url,
                              width=1680, height=1000, min_size=(1280, 760),
                              text_select=True, confirm_close=False)
        webview.start()
        return True
    except Exception as e:                                            # noqa: BLE001
        log(f"[window] 窗口启动失败：{e}\n{traceback.format_exc()}")
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--wizard", action="store_true", help="启动「投资方案设计器」而不是回放终端")
    a = ap.parse_args()
    headless = a.headless or os.environ.get("TF3_HEADLESS") == "1"

    try:
        log("=== TF3 终端启动 ===")
        preflight()
        port = a.port or free_port(8800 if a.wizard else 8790)
        url = f"http://127.0.0.1:{port}/"
        threading.Thread(target=serve, args=(port, a.wizard), daemon=True).start()
        if not a.wizard:                                   # 顺带把方案设计器也挂起来
            wiz_port = free_port(8800)
            threading.Thread(target=serve, args=(wiz_port, True), daemon=True).start()
            log(f"[wizard] http://127.0.0.1:{wiz_port}/")
        # 等服务就绪
        for _ in range(60):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.2)
        log(f"[served] {url}")
        if headless:
            log("[headless] 只起服务，按 Ctrl+C 退出")
            while True:
                time.sleep(1)
        if not a.browser:
            if run_window(url, a.wizard):
                return
        webbrowser.open(url)
        log("[browser] 已用系统浏览器打开；关掉这个窗口即停止服务")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        log("bye")
    except Exception as e:                                            # noqa: BLE001
        msg = f"{e}"
        log("!! 启动失败：" + msg)
        log(traceback.format_exc())
        if not headless:
            popup("终端启动失败：\n\n" + msg[:1200] + f"\n\n详细日志：{LOG}")
        sys.exit(1)


if __name__ == "__main__":
    main()
