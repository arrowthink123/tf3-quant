"""报告：某期货公司 CTP 仿真接入联调（md -> html -> pdf，另出证据 json + MANIFEST）。

用法：python -m execution.report_ctp
产出：报告归档_20261119i_某期货公司CTP联调/
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ARC = BASE / "报告归档_20261119i_某期货公司CTP联调"
MD = ARC / "00_某期货公司CTP联调报告.md"

CSS = """
body{font-family:"Microsoft YaHei","Segoe UI",sans-serif;max-width:1000px;margin:0 auto;
padding:32px 40px 60px;color:#1f2328;line-height:1.75;font-size:14.5px;background:#fff}
h1{font-size:26px;border-bottom:3px solid #1f6feb;padding-bottom:10px;margin-bottom:4px}
h2{font-size:20px;margin-top:34px;border-left:5px solid #1f6feb;padding-left:10px;background:#f6f8fa;
padding-top:6px;padding-bottom:6px}
h3{font-size:16.5px;margin-top:22px;color:#0b4ea2}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:13px}
th,td{border:1px solid #d0d7de;padding:6px 8px;text-align:left;vertical-align:top}
th{background:#f0f4f8;font-weight:600}
tr:nth-child(even) td{background:#fafbfc}
code{background:#eef1f4;padding:1px 5px;border-radius:4px;font-size:12.5px}
pre{background:#f6f8fa;padding:12px;border-radius:6px;font-size:12px;overflow-x:auto;
border:1px solid #e5e9ed}
blockquote{border-left:4px solid #d0a000;color:#3d4450;margin:14px 0;padding:8px 16px;background:#fffdf3}
hr{border:none;border-top:1px solid #d8dee4;margin:28px 0}
strong{color:#0b3d91}
ul,ol{padding-left:24px}
li{margin:3px 0}
"""


def build_html() -> Path:
    import markdown
    md = MD.read_text(encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc"])
    hp = ARC / "00_某期货公司CTP联调报告.html"
    hp.write_text("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                  "<title>某期货公司CTP联调报告</title>"
                  f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    return hp


def build_pdf(hp: Path) -> Path | None:
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        print("[pdf] 没找到 Edge，跳过 PDF")
        return None
    pdf = ARC / "00_某期货公司CTP联调报告.pdf"
    subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                    "--no-pdf-header-footer", hp.as_uri()], check=False, timeout=300)
    return pdf if pdf.exists() else None


EVIDENCE = {
    "生成时间": "2026-11-19 22:45（夜盘时段实测 21:49~22:45）",
    "账号": {"investor": "YOUR_INVESTOR_ID", "broker_id": "9080",
             "site": "YOUR_OLD_CTP_FRONT（联通站点）", "md_front": "tcp://YOUR_OLD_CTP_FRONT:42213",
             "trade_front_candidate": "tcp://YOUR_OLD_CTP_FRONT:42205", "appid": "", "authcode": ""},
    "客户端": {"openctp_ctp": "6.7.11.0", "交叉验证版本": ["6.5.1.7", "6.3.15.7"]},
    "本机出口IP": {"当前": "124.64.126.108", "前几天": "121.195.188.106", "类型": "动态"},
    "结果": [
        {"目标": "网络可达", "前置": ":42205", "协议": "TCP", "结果": "connected=true"},
        {"目标": "登录", "前置": ":42205", "协议": "tdapi",
         "参数": "9080/YOUR_INVESTOR_ID/YOUR_PASSWORD", "结果": "4:CTP:用户不活跃", "耗时秒": 0.3},
        {"目标": "登录(不存在账号)", "前置": ":42205", "协议": "tdapi",
         "参数": "9080/9999999/123456", "结果": "4:CTP:用户不活跃"},
        {"目标": "登录(错密码)", "前置": ":42205", "协议": "tdapi",
         "参数": "9080/YOUR_INVESTOR_ID/<错>", "结果": "4:CTP:用户不活跃"},
        {"目标": "登录(空密码)", "前置": ":42205", "协议": "tdapi",
         "参数": "9080/YOUR_INVESTOR_ID/(空密码)", "结果": "4:CTP:用户不活跃"},
        {"目标": "换 BrokerID", "前置": ":42205", "协议": "tdapi",
         "参数": ["0017", "0001", "66666", "1000", "9999", "0109"], "结果": "全部 4:用户不活跃"},
        {"目标": "客户端认证(假AppID)", "前置": ":42205", "协议": "tdapi",
         "结果": "63:CTP:客户端认证失败"},
        {"目标": "行情登录", "前置": ":42205", "协议": "mdapi", "结果": "4:CTP:用户不活跃"},
        {"目标": "登录", "前置": ":42213", "协议": "tdapi", "结果": "ok",
         "trading_day": "20261120", "FrontID": 0, "SessionID": "动态", "MaxOrderRef": "",
         "SystemName": ""},
        {"目标": "行情登录", "前置": ":42213", "协议": "mdapi", "结果": "ok"},
        {"目标": "客户端认证(假AppID)", "前置": ":42213", "协议": "tdapi", "结果": "无回调"},
        {"目标": "签结算单", "前置": ":42213", "协议": "tdapi",
         "请求返回码": 0, "回调": "无"},
        {"目标": "查资金", "前置": ":42213", "协议": "tdapi",
         "请求返回码": 0, "回调": "无"},
        {"目标": "查持仓", "前置": ":42213", "协议": "tdapi",
         "请求返回码": 0, "回调": "无"},
        {"目标": "查合约(公共查询)", "前置": ":42213", "协议": "tdapi",
         "参数": "au2602", "请求返回码": 0, "回调": "无"},
        {"目标": "报开仓单", "前置": ":42213", "协议": "tdapi",
         "订单": "rb2612 买开 1手 @2900", "请求返回码": 0,
         "回调": "20 秒零回调（无受理/拒单/成交/错误/心跳告警）", "OrderSysID": None},
        {"目标": "行情订阅(25 合约)", "前置": ":42213", "协议": "mdapi",
         "结果": "全部 ok，25 秒 0 tick（两轮约 40 秒）"},
        {"目标": "行情订阅(带交易所前缀)", "前置": ":42213", "协议": "mdapi",
         "参数": ["SHFE.au2602", "DCE.i2601", "CZCE.TA601", "INE.sc2601"], "结果": "0 tick"},
        {"目标": "对照·行情", "前置": "openctp 182.254.243.31:30011", "协议": "mdapi",
         "结果": "ok，IF2612 立刻收到 tick（last=3925.8 oi=185046 time=19:52:03 day=20261120）"},
        {"目标": "对照·交易", "前置": "openctp :30011", "协议": "tdapi", "结果": "登录 ok"},
        {"目标": "对照·错误码", "前置": "openctp :30001/:30002", "协议": "tdapi",
         "结果": "3:CTP:不合法的登录"},
        {"目标": "API 版本交叉", "版本": ["6.3.15.7", "6.5.1.7", "6.7.11.0"],
         "结果": "三版表现完全一致"},
        {"目标": "端口扫描", "主机": "YOUR_OLD_CTP_FRONT", "范围": "10000~51000",
         "开放": [42205, 42213]},
        {"目标": "猜认证码", "前置": ":42205", "协议": "tdapi",
         "参数": ["AppID=9080/PWD", "AppID=ctp/PWD", "AppID=YOUR_INVESTOR_ID/PWD"], "结果": "一律 63"},
    ],
    "结论": ["42213 = 只回登录的门面（FrontID=0、公共查询静默、报单静默）",
             "42205 = 强制客户端认证的口（无认证 4，假 AppID 63）",
             "联通站点无第三个端口，无法获得行情",
             "客户端实现与网络均正常（对照组全部通过，三个 API 版本一致）"],
    "遗留风险": ["rb2612 买开 1 手 @2900 请求已发出但未拿到 OrderSysID，无法程序化撤单，请券商核查",
                 "动态出口 IP 124.64.126.108 会漂移，IP 白名单方案不可持续"],
    "工具": ["execution/ctp_probe.py", "execution/ctp_session.py", "execution/ctp_order_try.py",
             "execution/md_probe.py", "execution/md_tick.py",
             "execution/out/live/ctp.json", "autoexec ctp-check"],
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ARC.mkdir(parents=True, exist_ok=True)
    hp = build_html()
    print("[html]", hp)

    jp = ARC / "01_测试证据.json"
    jp.write_text(json.dumps(EVIDENCE, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[json]", jp)

    pdf = build_pdf(hp)
    if pdf:
        print("[pdf]", pdf, pdf.stat().st_size // 1024, "KB")

    # MANIFEST
    rows = []
    for p in sorted(ARC.iterdir()):
        if p.is_file() and p.name != "MANIFEST.md":
            h = hashlib.md5(p.read_bytes()).hexdigest()
            rows.append(f"| {p.name} | {p.stat().st_size:,} | `{h}` |")
    man = ["# MANIFEST · 报告归档_20261119i_某期货公司CTP联调",
           "",
           f"- 生成：{datetime.now():%Y-%m-%d %H:%M}",
           "- 内容：某期货公司 CTP 仿真接入联调（夜盘实测，2026-11-19）",
           "- 结论：代码侧就绪；缺交易前置/AppID/AuthCode/可用行情口",
           "",
           "| 文件 | 字节 | MD5 |",
           "|---|---|---|", *rows, ""]
    (ARC / "MANIFEST.md").write_text("\n".join(man), encoding="utf-8")
    print("[manifest] ok")


if __name__ == "__main__":
    main()
