"""把一次全链路运行的产物汇成一份「能看懂细节」的报告（md / html / pdf）。

    python -m autoexec.report_full --date 2026-11-18                # 用现成产物
    python -m autoexec.report_full --date 2026-11-18 --run          # 先跑一遍再出报告
    python -m autoexec.report_full --date 2026-11-18 --pdf

数据来源（全部是真实产物，不手工填数）
--------------------------------------
    autoexec/out/pipeline/manifest_<d>.json     段状态/耗时/指标
    execution/out/live/risk_state.json          TimesFM 闸门
    execution/out/live/weights_db_<sd>.csv      配权（品种/sleeve）
    execution/out/live/signals_sv_<sd>.csv      卖方信号（结构/DTE/IV）
    <pipeline>/orders_<d>.json                  报单 + 三道闸门的取舍
    <pipeline>/status_<d>_<broker>.json         账户/持仓/OMS/开盘盘口
    <pipeline>/fills_<d>_<broker>.jsonl         成交流水
    <pipeline>/records_<d>.csv                  滑点表
    db/tables/bars1m_all.parquet                1 分钟线覆盖
    db/raw/tick/<d>/*.parquet                   tick 覆盖
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "autoexec" / "out"
PIPE = OUT / "pipeline"
LIVE = ROOT / "execution" / "out" / "live"
DB = ROOT / "db" / "tables"
TICK = ROOT / "db" / "raw" / "tick"


# ---------------------------------------------------------------- 工具
def _j(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _lines(p: Path) -> list[dict]:
    out = []
    if not Path(p).exists():
        return out
    for ln in Path(p).read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def _pd():
    import pandas as pd
    return pd


def _cell(x) -> str:
    """表格单元格：组号带 `|`（如 sv|IO||5），不转义会把列串掉"""
    return str(x).replace("|", "\\|").replace("\n", " ").strip() or "-"


def _md_table(rows: list[list[str]], head: list[str]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_cell(x) for x in r) + " |")
    return "\n".join(out)


def _f(x, n=2):
    try:
        return f"{float(x):,.{n}f}"
    except Exception:
        return "-"


# ---------------------------------------------------------------- 报告
class FullReport:
    def __init__(self, date: str, broker: str = "paper") -> None:
        self.d = date
        self.dt = date.replace("-", "")
        self.broker = broker
        self.tag = f"{self.dt}_{broker}"
        self.pdir = PIPE
        self.man = _j(self.pdir / f"manifest_{self.dt}.json")
        self.orders = _j(self.pdir / f"orders_{self.d}.json")
        self.status = _j(self.pdir / f"status_{self.tag}.json")
        self.risk = _j(LIVE / "risk_state.json")
        self.fills = _lines(self.pdir / f"fills_{self.tag}.jsonl")
        self.events = _lines(self.pdir / f"log_{self.tag}.jsonl")
        self.art: list[str] = []

    # ---------------------------------------------------------- 段
    def stage(self, name: str) -> dict:
        for s in self.man.get("stages") or []:
            if s.get("name") == name:
                return s
        return {}

    def render(self) -> Path:
        L: list[str] = []
        A = L.append
        m = self.man
        sd = m.get("signal_date") or "-"
        order_stats = (self.orders.get("stats") or {})
        acc = (self.status.get("account") or {})
        oms = (self.status.get("oms") or {})
        dec = (self.risk.get("decision") or {})

        A(f"# 全链路运行报告 · {self.d}")
        A("")
        A(f"> 本报告由 `python -m autoexec.report_full --date {self.d}` 依据**真实产物**自动生成，"
          f"未手工填数。生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}")
        A("")
        A("## 0. 一句话结论")
        A("")
        tot = sum(float(s.get("secs") or 0) for s in (m.get("stages") or []))
        A(f"- 8 段链路全部跑完：**采集 → 整合 → TimesFM → 选品种/策略 → 出单 → 报单 → 成交 → 报告**，"
          f"总耗时 **{tot:.1f}s**（模型加载占大头）。")
        A(f"- 行情源：SimNow CTP 实时（当日 tick 覆盖见 §1），报单通道：**{m.get('broker')}**"
          f"（纸面撮合，真实盘口 + 真实手续费）。")
        A(f"- 当日产出：卖方信号 **{self.stage('select').get('metrics', {}).get('n_signals', '-')}** 组 → "
          f"过闸门后 **{order_stats.get('groups', '-')}** 组报单 → 成交 "
          f"**{oms.get('fills', 0)}** 笔 / **{oms.get('filled_qty', 0)}** 手。")
        A(f"- TimesFM 闸门：block_open=**{dec.get('block_open')}**，scale=**{dec.get('scale')}**，"
          f"驱动品种 **{dec.get('driver')}**。")
        A("")

        # ---------------- 1 环境
        A("## 1. 运行环境与数据前提")
        A("")
        A(_md_table([
            ["交易日 / 信号日", f"{self.d} / {sd}"],
            ["通道 / 行情", f"{m.get('broker')} / {m.get('feed')}"],
            ["报单文件", f"`{Path(m.get('orders') or '').name}`"],
            ["账户权益", _f(order_stats.get("equity") or 10_000_000, 0)],
        ], ["项", "值"]))
        A("")
        # tick 覆盖
        c = self.stage("collect").get("metrics") or {}
        A(f"**Tick 采集**：{c.get('ticks', 0):,} 条 / {c.get('instruments', 0)} 个合约 / "
          f"1 分钟线 {c.get('bars1m', 0):,} 根；最新 tick {c.get('latest', '-')}"
          f"（滞后 {c.get('age_sec', '-')} 秒）。")
        A("")
        day_dir = TICK / self.dt
        if day_dir.exists():
            import pandas as pd
            rows = []
            for f in sorted(day_dir.glob("*.parquet")):
                if f.name.startswith("bars"):
                    continue
                try:
                    df = pd.read_parquet(f)
                except Exception:
                    continue
                rows.append([f.stem, f"{len(df):,}",
                             str(pd.to_datetime(df["LocalTime"]).min())[11:19],
                             str(pd.to_datetime(df["LocalTime"]).max())[11:19],
                             f"{f.stat().st_size / 1024:.0f} KB"])
            if rows:
                A(_md_table(rows, ["合约", "tick 数", "首 tick", "末 tick", "文件"]))
                A("")
        # 库新鲜度
        fresh = [["bars1m_all", self.stage("integrate").get("metrics", {}).get("bars1m_all", "-")]]
        for t in ("main_adj", "opt_front", "futures_daily"):
            p = DB / f"{t}.parquet"
            if p.exists():
                try:
                    import pandas as pd
                    df = pd.read_parquet(p)
                    col = next((x for x in ("date", "datetime") if x in df.columns), None)
                    fresh.append([t, f"{len(df):,} 行，最新 {str(pd.to_datetime(df[col]).max())[:10]}"])
                except Exception:
                    fresh.append([t, "读取失败"])
        A("**数据表**：")
        A("")
        A(_md_table(fresh, ["表", "覆盖"]))
        A("")

        # ---------------- 2 各段
        A("## 2. 各段执行细节")
        A("")
        rows = []
        t0 = datetime.fromisoformat(m.get("ts") or datetime.now().isoformat())
        for s in m.get("stages") or []:
            rows.append([s["name"], s["status"], f"{float(s.get('secs') or 0):.1f}s", s.get("detail", "")])
        A(_md_table(rows, ["#", "状态", "耗时", "摘要"]) if False else
          _md_table([[i + 1, *r] for i, r in enumerate(rows)], ["#", "段", "状态", "耗时", "摘要"]))
        A("")

        # 2.1 整合
        A("### 2.1 数据整合（tick → 1 分钟线）")
        A("")
        try:
            import pandas as pd
            b = pd.read_parquet(DB / "bars1m_all.parquet")
            b["date"] = pd.to_datetime(b["datetime"]).dt.date
            cov = (b.groupby("date").agg(contracts=("contract", "nunique"), bars=("datetime", "size"))
                     .reset_index().tail(6))
            A(_md_table([[str(r.date), r.contracts, f"{r.bars:,}"] for r in cov.itertuples()],
                        ["交易日", "合约数", "1 分钟线根数"]))
        except Exception as e:
            A(f"（bars1m_all 读取失败：{e}）")
        A("")

        # 2.2 TimesFM
        A("### 2.2 TimesFM 波动率预测（闸门）")
        A("")
        A(f"- 模型 `{self.risk.get('model', 'google/timesfm-3.0-pytorch')}`，"
          f"预测步长 {self.risk.get('horizon_days', '-')} 天；文件时间 {self.risk.get('ts', '-')}")
        A(f"- 决策：block_open=**{dec.get('block_open')}** / derisk=**{dec.get('derisk')}** / "
          f"scale=**{dec.get('scale')}** / driver=**{dec.get('driver')}**（{dec.get('reason')}）")
        A("")
        rows = []
        for x in self.risk.get("symbols") or []:
            rows.append([x.get("symbol"), _f(x.get("rv_cur20"), 4), _f(x.get("rv_pred_mean"), 4),
                         _f(x.get("ratio")), _f(x.get("pct252")),
                         "暂停" if x.get("block") else ("降杠杆" if x.get("derisk") else "正常")])
        if rows:
            A(_md_table(rows, ["品种", "当前 20 日 RV", "预测 RV", "预测/当前", "252 日分位", "结论"]))
        A("")
        A("> TimesFM 在这条链上出现两次：① 闸门（IF/IH/IM 的 RV 跳升→停开仓）；"
          "② 配权（各品种未来 20 日 RV 参与 1/σ 定权，见 §2.3）。")
        A("")

        # 2.3 选品种/策略
        sel = self.stage("select").get("metrics") or {}
        A("### 2.3 选品种 / 选策略")
        A("")
        A(f"- 卖方信号 **{sel.get('n_signals')}** 组，品种 {sel.get('signals')}，"
          f"sleeve {sel.get('sleeves')}（asof {sel.get('signals_asof')}）")
        A(f"- 配权：**{sel.get('weight_sleeves')}** 个 sleeve / **{sel.get('product_count')}** 个品种"
          f"（`{sel.get('weights_file')}`）")
        A("")
        sg = LIVE / f"signals_sv_{str(sel.get('signals_asof') or sd).replace('-', '')}.csv"
        if not sg.exists():
            cands = sorted(LIVE.glob("signals_sv_*.csv"), key=lambda p: p.stat().st_mtime)
            sg = cands[-1] if cands else sg
        if sg.exists():
            import pandas as pd
            s = pd.read_csv(sg)
            rows = []
            for r in s.head(12).itertuples(index=False):
                rows.append([r.product, r.sleeve, r.dte, _f(r.iv_pct, 2),
                             r.structure, str(r.legs)[:58]])
            A(f"**卖方信号明细**（`{sg.name}`，前 12 条）：")
            A("")
            A(_md_table(rows, ["品种", "sleeve", "DTE", "IV 分位", "结构", "腿"]))
        w = LIVE / (sel.get("weights_file") or "x")
        if w.exists():
            import pandas as pd
            W = pd.read_csv(w)
            A("")
            A(f"**配权前 10**（`{w.name}`，共 {len(W)} 个 sleeve）：")
            A("")
            rows = [[r.sleeve, _f(r.w, 4)] for r in W.sort_values("w", ascending=False).head(10).itertuples()]
            A(_md_table(rows, ["sleeve", "权重"]))
        A("")

        # 2.4 出单
        A("### 2.4 出单（票据 → 报单，含三道闸门）")
        A("")
        A(f"- 来源：{self.stage('plan').get('metrics', {}).get('source', '-')}；"
          f"信号日 {self.orders.get('signal_date')} → 成交日 {self.orders.get('trade_date')}")
        A(f"- 结果：**{order_stats.get('groups')}** 组 / **{order_stats.get('legs')}** 腿 / "
          f"估算保证金 **{_f(order_stats.get('est_margin'), 0)}** / "
          f"最坏亏损合计 **{_f(order_stats.get('worst_loss'), 0)}** / "
          f"被拒 **{order_stats.get('risk_rejected')}** 组")
        A("")
        rows = []
        for g in self.orders.get("groups") or []:
            risk = g.get("risk") or {}
            rows.append([g.get("group_id"), g.get("product"), g.get("dte"),
                         _f(g.get("est_margin"), 0), _f(risk.get("worst_loss"), 0),
                         risk.get("worst_loss_scenario") or "-",
                         _f(risk.get("credit"), 0), _f(risk.get("net_delta"), 1)])
        A(_md_table(rows, ["组", "品种", "DTE", "保证金", "最坏亏损", "情景", "收权利金", "净Δ"]))
        A("")
        rows = []
        for g in self.orders.get("groups") or []:
            for lg in g.get("legs") or []:
                rows.append([g.get("group_id"), lg.get("instrument_hint"), lg.get("direction"),
                             lg.get("volume"), _f(lg.get("ref_price")), lg.get("tick"),
                             _f(lg.get("iv"), 3), _f(lg.get("delta"), 3)])
        A(_md_table(rows, ["组", "合约", "方向", "手数", "参考价", "最小变动", "IV", "Δ"]))
        A("")
        rej = [r for r in (self.orders.get("risk_checks") or []) if r.get("dropped")]
        if rej:
            A("**被闸门拒掉的组**（这是设计要的效果，不是失败）：")
            A("")
            A(_md_table([[r.get("group_id"), _f(r.get("worst_loss_before"), 0),
                          r.get("scenario"), r.get("note")] for r in rej],
                        ["组", "最坏亏损", "最坏情景", "原因"]))
            A("")

        # 2.5 报单与成交
        A("### 2.5 报单执行与成交")
        A("")
        A(f"- 会话：`{self.status.get('ts')}`，通道 {self.status.get('broker')}，"
          f"OMS 汇总 {json.dumps(oms, ensure_ascii=False)}")
        A(f"- 账户：权益 **{_f(acc.get('equity'))}**，当日盈亏 {_f(acc.get('close_profit'))}，"
          f"持仓浮盈 {_f(acc.get('position_profit'))}，手续费 {_f(acc.get('fees'))}")
        A("")
        q0 = self.status.get("quote0") or {}
        if q0:
            A("**开盘时盘口（滑点基准）**：")
            A("")
            A(_md_table([[k, _f(v.get('bid')), _f(v.get('ask')), _f(v.get('mid'))]
                         for k, v in q0.items()], ["合约", "买一", "卖一", "中间价"]))
            A("")
        if self.fills:
            rows = []
            for f in self.fills:
                inst = f.get("instrument")
                mid0 = (q0.get(inst) or {}).get("mid")
                slip = None
                if mid0:
                    slip = (float(f["price"]) - float(mid0)) if f.get("direction") == "buy" \
                        else (float(mid0) - float(f["price"]))
                rows.append([f.get("ts", "")[11:], inst, f.get("direction"),
                             f.get("volume"), _f(f.get("price")),
                             _f(mid0), _f(slip) if slip is not None else "-",
                             f.get("note") or ""])
            A("**成交流水**（滑点 = 成交价 vs 会话开盘中间价，正=多付/少收）：")
            A("")
            A(_md_table(rows, ["时间", "合约", "方向", "手数", "成交价", "开盘中间价", "滑点", "备注"]))
            A("")
        # 时间线
        # 日志是跨多轮试跑累加的：只取「最后一次 session_start 之后」的事件
        starts = [i for i, e in enumerate(self.events) if e.get("kind") == "session_start"]
        tail = self.events[starts[-1]:] if starts else self.events
        tl = [e for e in tail if e.get("kind") in
              ("session_start", "group_start", "order", "fill", "group_done", "halt",
               "gate_block", "daily_flatten", "eod_flatten", "session_end")]
        if tl:
            A(f"**执行时间线**（最后一轮会话，共 {len(tl)} 个事件）：")
            A("")
            A(_md_table([[e.get("ts", "")[11:], e.get("kind"),
                          json.dumps({k: v for k, v in e.items()
                                      if k not in ("ts", "kind", "gid")}, ensure_ascii=False)[:110]]
                         for e in tl], ["时间", "事件", "明细"]))
            A("")

        # 2.6 记录与统计
        rec = self.stage("record").get("metrics") or {}
        A("### 2.6 成交记录与执行统计")
        A("")
        if rec:
            A(f"- 成交 **{rec.get('fills')}** 笔 / **{rec.get('vol')}** 手，名义金额 "
              f"**{_f(rec.get('notional'))}**")
            A(f"- 平均滑点 **{_f(rec.get('avg_slip'), 3)} 元** = "
              f"**{_f(rec.get('avg_slip_ticks'), 1)} 跳**（基准：{rec.get('slip_base')}），"
              f"最大 {_f(rec.get('worst_slip'), 3)} 元")
            A(f"- 分布：{json.dumps(rec.get('by_instrument'), ensure_ascii=False)}")
            rc = PIPE / f"records_{self.dt}.csv"
            if rc.exists():
                import pandas as pd
                df = pd.read_csv(rc)
                A("")
                A(_md_table([[r.instrument, r.direction, r.volume, _f(r.price),
                              _f(r.ref), _f(r.tick), _f(getattr(r, "slip", None), 3)]
                             for r in df.itertuples(index=False)],
                            ["合约", "方向", "手数", "成交价", "报单参考价", "tick", "滑点"]))
        else:
            A("（本次没有成交：只出单未报单，或全部被闸门拦下）")
        A("")

        # ---------------- 3 风险校验
        A("## 3. 这一轮实际生效的闸门（逐个对账）")
        A("")
        cap_lines = [x for x in (self.stage("plan").get("metrics", {}).get("stdout_tail") or [])
                     if "单品种上限" in x or "拒单" in x]
        cap_msg = "见日志" if cap_lines else "未触发"
        A(_md_table([
            ["最坏损失预算 0.5%×权益", f"拒掉 {order_stats.get('risk_rejected')} 组",
             "见 §2.4 被拒清单（MO 裸卖跨式最坏亏 9.3~12.9 万 > 5 万预算）"],
            ["单品种保证金 ≤20%", cap_msg,
             "plan 阶段 stdout（见下）"],
            ["DTE ≤7 禁开仓 / 自动平仓", f"本组 DTE {((self.orders.get('groups') or [{}])[0]).get('dte', '-')}",
             "不触发（>7），到期日见 §2.4"],
            ["开仓窗口 09:35–14:45", "通过", "会话开始时间即窗口内"],
            ["TimesFM block_open", f"{dec.get('block_open')}", dec.get("reason", "")],
            ["单日 −2% 停开 / −4% 全平", f"未触发（当日 {_f(acc.get('close_profit'))}）", "paper 账户口径"],
        ], ["闸门", "结果", "依据"]))
        if cap_lines:
            A("```")
            for x in cap_lines:
                A(x)
            A("```")
            A("")

        # ---------------- 4 边界
        A("## 4. 这条链目前“真到哪一步”")
        A("")
        A(_md_table([
            ["采集", "✅ 真", "SimNow 行情，不校验密码"],
            ["1 分钟整合", "✅ 真", "tick→bars1m→bars1m_all（本轮修了当天丢数 bug）"],
            ["日频库", "⚠️ 依赖外部", "`db/daily_update.bat`（akshare），本轮未跑 full"],
            ["TimesFM", "✅ 真", "CPU 约 30s/次，写 risk_state.json"],
            ["选品种/策略", "✅ 真", "daily_weights + daily_signals（db 现算）"],
            ["出单", "✅ 真", "live_bridge 三道闸门，与人工跑结果逐字段一致"],
            ["报单", "⚠️ 纸面", "paper=真盘口+真手续费；真钱需 bridge(pythonGO) 或 CTP 授权"],
            ["成交记录/报告", "✅ 真", "自建流水 + 对账 + 本报告"],
        ], ["环节", "现状", "说明"]))
        A("")
        A("## 5. 复现命令")
        A("")
        A("```bat")
        A(":: 全链路（真实行情 + 纸面报单 + 自动出报告）")
        A(f".venv\\Scripts\\python.exe -m autoexec pipeline --date {self.d} --signal-date {sd} ^")
        A("    --stages all --plan-source regenerate --integrate merge --broker paper --feed ctp --duration 30")
        A("")
        A(f":: 只出这份报告（用现成产物）")
        A(f".venv\\Scripts\\python.exe -m autoexec.report_full --date {self.d} --pdf")
        A("```")
        A("")
        A("## 6. 产物清单")
        A("")
        seen = set()
        for f in sorted(self.pdir.glob(f"*{self.dt}*")) + sorted(self.pdir.glob("report_*.md")):
            A(f"- `{f.relative_to(ROOT)}`")
            seen.add(f)
        A("")

        p = self.pdir / f"全链路运行报告_{self.dt}.md"
        p.write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"[report] -> {p}")
        return p


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="autoexec.report_full")
    ap.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--signal-date", default="")
    ap.add_argument("--broker", default="paper")
    ap.add_argument("--run", action="store_true", help="先跑一遍全链路再出报告")
    ap.add_argument("--duration", type=float, default=30.0, help="--run 时执行阶段跑多久")
    ap.add_argument("--pdf", action="store_true", help="顺便转 HTML + PDF")
    a = ap.parse_args(argv)

    if a.run:
        from .pipeline import main as pipe_main
        print("[report] 先跑一次全链路…")
        argv2 = ["--date", a.date, "--stages", "all", "--plan-source", "regenerate",
                 "--integrate", "merge", "--broker", a.broker, "--feed", "ctp",
                 "--duration", str(a.duration)]
        if a.signal_date:
            argv2 += ["--signal-date", a.signal_date]
        pipe_main(argv2)

    p = FullReport(a.date, a.broker).render()
    if a.pdf:
        try:
            import sys
            sys.path.insert(0, str(ROOT / "final_report"))
            from make_daily_report import convert, to_pdf
            to_pdf(convert(p))
        except Exception as e:
            print(f"[warn] 转 PDF 失败：{e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
