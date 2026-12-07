"""天勤 TqSdk 拉 1 分钟历史（**需要账号**，先 --check 再 --fetch）

为什么单独一个脚本
------------------
免费源（新浪）每次只给 1023 根 1m（≈4 个交易日），做不了研究。
天勤 TqSdk 免费版能拿 **8964 根 ≈ 25 个交易日**，付费版才有多年数据；
但都要账号，所以单独放，且**装在独立 venv**（tqsdk 要求 pandas<3.1，
不能污染 D:\\tf3\\.venv 里的 pandas 3.1）。

安装（独立环境，别装进主 venv）
------------------------------
    %USERPROFILE%\\AppData\\Local\\Programs\\Python\\Python312\\python.exe -m venv D:\\tf3\\.venv_tq
    D:\\tf3\\.venv_tq\\Scripts\\python.exe -m pip install tqsdk

用法
----
    :: 1) 先验证账号能不能连、能拿多少根
    set TQ_USER=你的快期账号
    set TQ_PASS=你的密码
    D:\\tf3\\.venv_tq\\Scripts\\python.exe -m shortterm.tq_fetch --check

    :: 2) 拉热门 45 个合约（写 db/tables/tq_minute_1m.parquet）
    D:\\tf3\\.venv_tq\\Scripts\\python.exe -m shortterm.tq_fetch --n 45 --bars 8964

输出
----
    db/tables/tq_minute_1m.parquet     datetime / symbol / open / high / low / close / volume / oi
    db/tables/tq_coverage.parquet      每个合约的首末时间与根数
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "db" / "tables"


def tq_symbol(prod: str, yyyymm: str, exchange: str) -> str:
    """我们的合约 → TqSdk 代码（交易所.代码）。"""
    ex = (exchange or "").lower()
    yyyymm = yyyymm[-6:]
    if ex == "czce":
        code = f"{prod.upper()}{yyyymm[3]}{yyyymm[4:]}"
        return f"CZCE.{code}"
    if ex == "cffex":
        return f"CFFEX.{prod.upper()}{yyyymm[2:]}"
    pre = {"shfe": "SHFE", "dce": "DCE", "ine": "INE", "gfex": "GFEX"}.get(ex, ex.upper())
    return f"{pre}.{prod.lower()}{yyyymm[2:]}"


def hot_symbols(n: int) -> pd.DataFrame:
    sys.path.insert(0, str(ROOT))
    from db.hot_instruments import hot  # noqa: PLC0415

    d = hot(n)
    y = d["sina"].str.extract(r"([A-Z]+)(\d+)$").apply(lambda s: s, axis=1)
    y.columns = ["prod", "yymm"]
    d["yyyymm"] = ("20" + y["yymm"].str[:2] + y["yymm"].str[-2:])
    d["tq"] = [tq_symbol(p, m, e) for p, m, e in zip(d["prod"], d["yyyymm"], d["exchange"])]
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n", type=int, default=45)
    ap.add_argument("--bars", type=int, default=8964)
    args = ap.parse_args()

    user = os.environ.get("TQ_USER")
    pwd = os.environ.get("TQ_PASS")
    if not user or not pwd:
        raise SystemExit(
            "需要账号：先 set TQ_USER=... / set TQ_PASS=...\n"
            "免费版约 8964 根 1m；多年 1m 需要天勤专业版或米筐。"
        )

    try:
        from tqsdk import TqApi, TqAuth  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"没装 tqsdk（要用独立 venv）：{e}")

    d = hot_symbols(args.n)
    print(f"准备拉 {len(d)} 个合约；示例：{d['tq'].head(3).tolist()}")

    api = TqApi(auth=TqAuth(user, pwd))
    try:
        if args.check:
            q = api.get_quote(d["tq"].iloc[0])
            api.wait_update()
            print("连上了：", q.datetime, q.last_price, " 可用根数上限见下")
            kl = api.get_kline_serial(d["tq"].iloc[0], duration_seconds=60,
                                      data_length=min(args.bars, 8964))
            api.wait_update()
            print(f"1m 实际拿到 {len(kl)} 根，"
                  f"{kl['datetime'].iloc[0]} ~ {kl['datetime'].iloc[-1]}")
            return

        frames, cov = [], []
        for i, row in d.iterrows():
            sym = row["tq"]
            try:
                kl = api.get_kline_serial(sym, duration_seconds=60,
                                          data_length=min(args.bars, 8964))
                api.wait_update()
                k = kl.copy()
                k["datetime"] = pd.to_datetime(k["datetime"], unit="ns")
                k = k.rename(columns={"open_oi": "oi"})[
                    ["datetime", "open", "high", "low", "close", "volume", "oi"]]
                k["symbol"] = row["sina"]
                frames.append(k)
                cov.append({"symbol": row["sina"], "tq": sym, "bars": len(k),
                            "d0": k["datetime"].min(), "d1": k["datetime"].max()})
                print(f"  {row['sina']:<8} {len(k)} 根  {k['datetime'].iloc[0]} ~ "
                      f"{k['datetime'].iloc[-1]}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  {row['sina']} 失败: {type(e).__name__} {str(e)[:80]}", flush=True)
            if i % 10 == 9:
                pass
        if not frames:
            raise SystemExit("一根都没拿到（账号权限？合约代码？）")
        out = pd.concat(frames, ignore_index=True)
        out.to_parquet(TABLES / "tq_minute_1m.parquet", index=False)
        pd.DataFrame(cov).to_parquet(TABLES / "tq_coverage.parquet", index=False)
        print(f"写入 tq_minute_1m.parquet: {len(out):,} 行 · {out.symbol.nunique()} 合约")
    finally:
        api.close()


if __name__ == "__main__":
    main()
