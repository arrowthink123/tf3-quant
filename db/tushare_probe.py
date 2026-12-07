"""Tushare 权限自检：一个 token 到底能拉哪些期货/期权接口。

用法（token 三种来源，优先级从高到低）：
    set TUSHARE_TOKEN=xxxx
    python db/tushare_probe.py
    python db/tushare_probe.py --token xxxx
    python db/tushare_probe.py --env %USERPROFILE%\\.vibe-trading\\.env

输出：每个接口 ✅/❌ + 返回行数 + 权限提示。全部只取 1~5 行，不消耗多少配额。
"""
from __future__ import annotations

import argparse
import io
import os
import sys


def token_from_env_file(path: str) -> str | None:
    try:
        for line in io.open(path, encoding="utf-8", errors="ignore"):
            if line.strip().startswith("TUSHARE_TOKEN="):
                v = line.split("=", 1)[1].strip().strip('"').strip("'")
                return v or None
    except FileNotFoundError:
        return None
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", default="")
    ap.add_argument("--env", default=os.path.expanduser(r"~\.vibe-trading\.env"))
    args = ap.parse_args()

    tok = args.token or os.environ.get("TUSHARE_TOKEN") or token_from_env_file(args.env)
    if not tok:
        raise SystemExit("没找到 token：--token / TUSHARE_TOKEN / ~/.vibe-trading/.env")
    print(f"token: {tok[:6]}…{tok[-4:]}（{len(tok)} 字符）\n")

    import tushare as ts
    pro = ts.pro_api(tok)

    tests = [
        ("fut_basic", dict(exchange="SHFE", fut_type="1"), "期货合约清单（2000 分）"),
        ("fut_daily", dict(ts_code="RB2610.SHF", start_date="20261120", end_date="20261127"), "期货日线（2000 分）"),
        ("fut_mapping", dict(ts_code="RB.SHF", start_date="20261120", end_date="20261127"), "主力/连续映射（2000 分）"),
        ("fut_holding", dict(trade_date="20261127", symbol="RB2610"), "持仓排名（2000 分）"),
        ("fut_wsr", dict(trade_date="20261127", symbol="RB2610"), "仓单日报（2000 分）"),
        ("ft_mins", dict(ts_code="RB2610.SHF", freq="15min",
                         start_date="2026-11-27 09:00:00", end_date="2026-11-27 10:00:00"),
         "期货分钟 1/5/15/30/60m，8000 行/次，>10 年"),
        ("opt_basic", dict(exchange="SSE"), "期权合约清单（2000 分）"),
        ("opt_daily", dict(ts_code="10007976.SH", start_date="20261120", end_date="20261127"), "期权日线（2000 分）"),
        ("opt_mins", dict(ts_code="10007976.SH", freq="15min",
                          start_date="2026-11-27 09:30:00", end_date="2026-11-27 10:30:00"),
         "期权分钟，8000 行/次"),
    ]
    ok = []
    for name, kw, desc in tests:
        try:
            d = getattr(pro, name)(**kw)
            n = len(d)
            print(f"✅ {name:<12} rows={n:<5} {desc}")
            if n:
                print("   cols:", ",".join(map(str, list(d.columns)[:9])))
            ok.append(name)
        except Exception as e:  # noqa: BLE001
            msg = str(e).replace("\n", " ")[:110]
            print(f"❌ {name:<12} {desc}\n   -> {msg}")
    print(f"\n可用接口：{ok if ok else '无'}")
    if "ft_mins" not in ok:
        print("提示：分钟接口需单独开通（文档：tushare.pro/document/2?doc_id=313；"
              "权限说明 doc_id=290），120 积分只能试调 2 次。")


if __name__ == "__main__":
    main()
