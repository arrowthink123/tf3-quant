"""每日纸面交易入口：信号 -> 订单票据（targets）-> 成交可行性检查。

两种信号来源
------------
1. `--signals signals.csv`（推荐，生产用）：列
       product,sleeve,entry,exit,legs[,weight]
   其中 legs = "MO202609C5000:1|MO202609P5000:-1"（合约:数量，卖为负）
2. 不传 --signals：从研究回测里取 `entry == --date` 的当日信号（用于演练/对账）。

输出
----
    execution/out/live/targets_YYYYMMDD.json
    execution/out/live/tickets_YYYYMMDD.csv

示例
----
    python -m execution.run_daily --date 2026-10-30
    python -m execution.run_daily --date 2026-10-30 --signals execution/out/live/signals.csv --fill-check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import paper, risk, targets


def _signals_from_research(date: pd.Timestamp) -> pd.DataFrame:
    t, _, _ = D.load_trades()
    t = t.reset_index(drop=True)
    t["orig_tid"] = np.arange(len(t))
    t = t[t["entry"] == date].reset_index(drop=True).copy()
    if t.empty:
        return t
    legs = D.resolve_legs(t)
    t = targets.attach_legs(t, legs)
    return t


def _signals_from_csv(path: Path) -> pd.DataFrame:
    s = pd.read_csv(path)
    need = {"product", "sleeve", "entry", "exit", "legs"}
    missing = need - set(s.columns)
    if missing:
        raise ValueError(f"signals.csv 缺列：{sorted(missing)}")
    s["entry"] = pd.to_datetime(s["entry"])
    s["exit"] = pd.to_datetime(s["exit"])
    rows = []
    _re = __import__("re").compile(r"^([A-Za-z]+)(\d{6})([CP])([\d.]+)$")
    for r in s.itertuples(index=False):
        parts = [x for x in str(r.legs).replace("|", ";").split(";") if x.strip()]
        cs, qs, ps, ks = [], [], [], []
        for p in parts:
            c, q = p.split(":")
            c = c.strip()
            m = _re.match(c)
            cs.append(c)
            qs.append(int(q))
            ps.append((m.group(1).upper() if m else str(r.product).upper()))
            ks.append(float(m.group(4)) if m else float("nan"))
        rows.append(dict(legs_contract=cs, legs_qty=qs, legs_prod=ps, legs_strike=ks))
    leg_df = pd.DataFrame(rows, index=s.index)
    s = pd.concat([s, leg_df], axis=1)
    s["sleeve_code"] = s["sleeve"].astype(str).str.split(" ").str[0]
    s["key"] = s["product"].astype(str) + "|" + s["sleeve_code"]
    s["is_intraday"] = s["entry"] == s["exit"]
    s["fwd_entry"] = np.nan
    s["margin"] = np.nan
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--signals", default=None)
    ap.add_argument("--fill-check", action="store_true")
    ap.add_argument("--out", default=str(C.OUT / "live"))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--weight-source", default="auto",
                    choices=["auto", "research", "db", "equal"],
                    help="定手数的权重来源：research=研究 pkl，db=每日现算，auto=覆盖不足时用 db")
    args = ap.parse_args()
    date = pd.Timestamp(args.date)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.signals:
        t = _signals_from_csv(Path(args.signals))
        t = t[t["entry"] == date]
    else:
        t = _signals_from_research(date)
    if t.empty:
        print(f"{date.date()} 无信号")
        return

    W, caps = D.load_weights()
    cfg = C.ReplayConfig(start=str(date.date()), end=str(date.date()), scale=args.scale)
    # 研究权重 W 的最后一期可能全 0（研究侧没更新到这一天）→ 会一条信号都出不来。
    # 这时退回「等权」，手数仍按 caps 定（W=1 × 预算 / 单组保证金）。
    src = args.weight_source
    if cfg.use_weights:
        keys = sorted(set(t["key"]))
        wv = {k: D.weight_asof(W, date, k) for k in keys}
        nz = sum(1 for v in wv.values() if v > 0)
        stale = (W.index.max() is not None
                 and (pd.Timestamp(date) - pd.Timestamp(W.index.max())).days > 10)
        use_db = src == "db" or (src == "auto" and (nz == 0 or stale
                                                   or nz < max(1, len(keys) // 2)))
        if src == "equal":
            use_db = False
            wv = {k: 1.0 for k in keys}
        if use_db:
            from . import daily_weights as DW
            try:
                alloc = DW.allocate(t, date)
            except Exception as e:                      # noqa: BLE001
                print(f"[warn] db 权重计算失败（{type(e).__name__}: {e}）→ 等权")
                alloc = pd.Series(dtype=float)
            if len(alloc) and alloc.sum() > 0:
                print(f"[info] 用 db 现算权重：{int((alloc > 0).sum())}/{len(keys)} 个信号有权重"
                      f"（研究 W 只有 {nz}/{len(keys)}，最新 {pd.Timestamp(W.index.max()).date()}）")
                for k, v in alloc.items():
                    if v <= 0:
                        print(f"       跳过 {k}：该品种未进 W 的前 {DW.K} 名")
                W = pd.DataFrame([alloc.reindex(keys).fillna(0.0).to_numpy()],
                                 index=pd.DatetimeIndex([date]), columns=keys)
            else:
                print(f"[warn] db 权重为空 → 等权（研究 W 覆盖 {nz}/{len(keys)}）")
                W = pd.DataFrame(1.0, index=pd.DatetimeIndex([date]), columns=keys)
        elif src == "equal" or nz < len(keys):
            if src == "equal":
                print(f"[info] 等权定手数（{len(keys)} 个信号）")
                W = pd.DataFrame(1.0, index=pd.DatetimeIndex([date]), columns=keys)
            else:
                print(f"[info] 研究权重覆盖 {nz}/{len(keys)} 个信号，未覆盖的不建仓")
    intents = targets.build_intents(t, W, caps, D.calendar(), cfg)
    print(f"{date.date()} 信号 {len(t)} 笔 -> 可执行 {len(intents)} 笔")

    rows = []
    all_contracts = [lg.contract for it in intents for lg in it.legs]
    dbq = D.db_quote_last(all_contracts)      # db 最新报价（新合约不在研究缓存里）
    for it in intents:
        um = 0.0
        for lg in it.legs:
            q = dbq.get(lg.contract, {})
            p = float(q.get("settle") or q.get("close") or 0.0)
            f = q.get("F")
            mult = float(q.get("mult") or C.REG[lg.prod][2])
            if p <= 0:                            # 兜底：研究缓存
                px = D.price_by_contract().get(lg.contract)
                if px is None:
                    continue
                last = px.dropna(subset=["settle"]).tail(1)
                if not len(last):
                    continue
                p = float(last["settle"].iloc[0])
                f = last["F"].iloc[0] if "F" in last else np.nan
            mr = C.REG[lg.prod][5]
            if lg.qty < 0:
                um += abs(lg.qty) * (p * mult + mr * (float(f) if f and np.isfinite(float(f)) else p) * mult)
            else:
                um += abs(lg.qty) * p * mult
        rows.append(dict(
            tid=it.tid, product=it.product, sleeve=it.sleeve, key=it.key,
            signal_date=it.entry, planned_exit=it.exit, units=it.units,
            weight=it.weight, est_margin=um * it.units,
            legs="|".join(f"{lg.contract}:{lg.qty}" for lg in it.legs),
            all_or_none=True,      # 组合腿必须一起成，否则就是裸腿（期权尤其致命）
            order_type="limit", note="期权盘口薄：限价+拆单+超时撤单，禁市价",
        ))
    tk = pd.DataFrame(rows)
    if tk.empty:
        print(f"{date.date()} 没有可执行信号（手数/保证金筛掉了）")
        return
    tk.to_csv(out / f"tickets_{date:%Y%m%d}.csv", index=False, encoding="utf-8-sig")
    (out / f"targets_{date:%Y%m%d}.json").write_text(json.dumps(
        dict(date=str(date.date()), equity=cfg.account.equity0,
             scale=args.scale, orders=rows),
        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(tk[["product", "sleeve", "units", "est_margin", "legs"]].to_string(index=False))

    if args.fill_check:
        cal = D.calendar()
        i = cal.searchsorted(date, side="right")
        if i >= len(cal):
            print("没有下一个交易日，无法做成交检查")
            return
        fd = cal[i]
        print(f"\n成交可行性（假设 {fd.date()} 成交）：")
        for it in intents:
            ok, fields = True, []
            for lg in it.legs:
                px = D.price_by_contract().get(lg.contract)
                if px is None:
                    ok = False
                    fields.append(f"{lg.contract}:无行情")
                    continue
                f, v = paper._quote(px, fd, ("open", "close", "settle"), True)
                if not f:
                    ok = False
                    fields.append(f"{lg.contract}:无有效价/无量")
                else:
                    fields.append(f"{lg.contract}:{f}@{v:g}")
            print(("[OK]" if ok else "[NG]"), it.product, it.key,
                  f"units={it.units}", " ".join(fields))


if __name__ == "__main__":
    main()
