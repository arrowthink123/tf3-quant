"""把每天 CTP 采集的 1 分钟线合并成一张大表（P2「1 分钟口径」的数据地基）。

背景
----
`db/ctp_md.py --loop --bars 1` 每天把分钟线写在 `db/raw/tick/<date>/bars1m.parquet`。
单日文件不能直接喂模型（TimesFM 要 ≥256 根 context，1 分钟 × 256 = 4.3 小时），
必须跨日合并、去重、按合约排序，才谈得上「1 分钟口径验证」。

验收标准（工作进度.md 第 13 节 P2）
------------------------------------
连续录满 **5 个交易日** 才允许跑 `validate_hf_vol --source 1m`；
不足 5 日 `--require-days` 会拒绝执行，避免拿 2 天数据做结论。

用法
----
    :: 合并（每天收盘后跑一次即可，幂等）
    .venv\\Scripts\\python.exe -m db.merge_bars1m

    :: 只看覆盖情况
    .venv\\Scripts\\python.exe -m db.merge_bars1m --stat

    :: 指定最少天数（不够就返回码 2，给调度脚本判断）
    .venv\\Scripts\\python.exe -m db.merge_bars1m --require-days 5
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TICK = ROOT / "db" / "raw" / "tick"
OUT = ROOT / "db" / "tables" / "bars1m_all.parquet"
COVER = ROOT / "db" / "tables" / "bars1m_coverage.parquet"


TIME_COLS = ("datetime", "bar_time", "LocalTime", "time")
KEY_COLS = ("contract", "instrumentid", "instrument", "prod")


def tcol_of(df: pd.DataFrame) -> str:
    for c in TIME_COLS:
        if c in df.columns:
            return c
    raise SystemExit(f"bars1m 缺时间列，现有列: {list(df.columns)}")


def kcol_of(df: pd.DataFrame) -> str:
    for c in KEY_COLS:
        if c in df.columns:
            return c
    raise SystemExit(f"bars1m 缺合约列，现有列: {list(df.columns)}")


def normalise(df: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    """统一成 datetime + contract（采集器历史上用过 LocalTime/instrument）。"""
    t = tcol_of(df)
    k = kcol_of(df)
    df = df.rename(columns={t: "datetime", k: "contract"})
    cols = ["datetime", "contract"] + [c for c in ("open", "high", "low", "close",
                                                   "volume", "_src") if c in df.columns]
    return df[cols].copy(), "datetime", "contract"


def day_files() -> list[Path]:
    return sorted(TICK.glob("*/bars1m.parquet"))


def load_all(force: bool = False) -> pd.DataFrame:
    """逐文件先归一化（LocalTime→datetime、instrument→contract）再合并。

    坑（2026-11-18 踩过）：旧表列名已经是 datetime，新日文件还是 LocalTime，
    先 concat 再按 `tcol_of(df)` 归一化时只会认 datetime，新文件的 300 多根全变 NaT 被丢掉。
    """
    files = day_files()
    if not files:
        raise SystemExit("db/raw/tick/*/bars1m.parquet 一个都没有，先跑 db.ctp_md")
    parts = []
    for f in files:
        d = None
        for attempt in range(3):
            try:
                d = pd.read_parquet(f)
                break
            except Exception as e:
                if attempt == 2:
                    print(f"[skip] {f}: {e}")
                else:
                    time.sleep(1.0)
        if d is None or d.empty:
            continue
        d["_src"] = str(f.parent.name)
        d, _, _ = normalise(d)
        parts.append(d)
    old = pd.read_parquet(OUT) if (OUT.exists() and not force) else None
    if old is not None and not old.empty:
        old["_src"] = old.get("_src", "old") if "_src" in old.columns else "old"
        old, _, _ = normalise(old)
        parts.append(old)
    if not parts:
        raise SystemExit("所有 bars1m 都是空的")
    df = pd.concat(parts, ignore_index=True)
    keys = ["contract", "datetime"]
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = (df.sort_values(keys + (["volume"] if "volume" in df.columns else []))
            .drop_duplicates(keys, keep="last")
            .sort_values(keys)
            .reset_index(drop=True))
    return df


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    tcol, key = "datetime", "contract"
    d = df.copy()
    d["date"] = d[tcol].dt.normalize()
    g = (d.groupby(["date", key])
           .agg(bars=(tcol, "size"),
                first=(tcol, "min"), last=(tcol, "max"),
                volume=("volume", "sum") if "volume" in d.columns else (tcol, "size"))
           .reset_index())
    return g


def main() -> None:
    ap = argparse.ArgumentParser(description="合并每日 1 分钟线")
    ap.add_argument("--stat", action="store_true", help="只打印覆盖情况")
    ap.add_argument("--force", action="store_true", help="忽略旧表，从零重建")
    ap.add_argument("--require-days", type=int, default=0,
                    help="最少要有的交易日数，不够返回码 2")
    args = ap.parse_args()

    files = day_files()
    days = sorted({f.parent.name for f in files})
    print(f"[bars1m] 单日文件 {len(files)} 个，日期 {days[0] if days else '-'} ~ "
          f"{days[-1] if days else '-'}（{len(days)} 个交易日）")

    df = load_all(force=args.force)
    print(f"[bars1m] 合计 {len(df):,} 根 · 合约 {df['contract'].nunique()} 个 "
          f"· 时间 {df['datetime'].min()} ~ {df['datetime'].max()}")

    cov = coverage(df)
    cov.to_parquet(COVER, index=False)
    key = "contract"
    per_day = cov.groupby("date").agg(contracts=(key, "size"), bars=("bars", "sum"))
    print(per_day.to_string())

    if not args.stat:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT, index=False)
        meta = dict(rows=int(len(df)), days=[str(d.date()) if hasattr(d, "date") else str(d)
                                             for d in per_day.index],
                    contracts=int(cov[key].nunique()), built=str(pd.Timestamp.now()))
        (ROOT / "db" / "tables" / "bars1m_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"-> {OUT}")

    if args.require_days and len(per_day) < args.require_days:
        print(f"[gate] 只有 {len(per_day)} 个交易日 < 要求 {args.require_days}，"
              f"1 分钟口径暂不上线（见 工作进度.md 第 13 节 P2）")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
