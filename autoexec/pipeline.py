"""全链路编排：采集 → 整合 → TimesFM → 选品种/选策略 → 报单 → 成交 → 报告。

一条命令跑完 8 段（也可以只跑某几段）：

    python -m autoexec pipeline --date 2026-11-18 --stages all
    python -m autoexec pipeline --stages collect,integrate,forecast,select
    python -m autoexec pipeline --mode replay --broker paper --duration 60

每段都有明确的前置条件与产物，失败不静默：`manifest_<date>.json` 里记 status/耗时/产物/指标。

段与段的依赖
------------
    collect   tick 采集在跑（或按需拉起），今日 tick 新鲜
       ↓      db/raw/tick/<day>/*.parquet + bars1m
    integrate tick → 1m 表；可选补日频库（daily_update.bat）
       ↓      db/tables/{futures_daily,opt_front,main_adj,bars1m_all}
    forecast  TimesFM 波动率闸门 → execution/out/live/risk_state.json
       ↓
    select    配权（品种/sleeve 打分 + 1/σ）→ weights_<date>.csv；卖方信号 → signals_sv_<date>.csv
       ↓
    plan      票据 → orders_<trade_date>.json（过最坏损失预算/保证金/DTE 闸门）
       ↓
    execute   autoexec.engine.Session（paper/bridge/ctp）
       ↓      fills_*.jsonl / status_*.json / state_*.json
    record    成交流水归一化 + 与报单参考价对比（滑点/手续费/成交率）
       ↓
    report    report_<date>.md / .json（可再转 PDF）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import date as _date
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "autoexec" / "out"
PIPE = OUT / "pipeline"
LIVE = ROOT / "execution" / "out" / "live"
DB = ROOT / "db" / "tables"
TICK = ROOT / "db" / "raw" / "tick"
PY = sys.executable

STAGES = ["collect", "integrate", "forecast", "select", "plan", "execute", "record", "report"]


# ---------------------------------------------------------------- 小工具
def _run(cmd: list[str], cwd: Path | None = None, timeout: float = 1800.0,
         env: dict | None = None) -> tuple[int, str, float]:
    t0 = time.time()
    e = dict(os.environ)
    e.setdefault("PYTHONIOENCODING", "utf-8")
    if env:
        e.update(env)
    try:
        r = subprocess.run(cmd, cwd=str(cwd or ROOT), timeout=timeout, env=e,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired as ex:
        out = f"[timeout {timeout}s] {(ex.stdout or '')}"
        return 124, out[-4000:], time.time() - t0
    return r.returncode, out, time.time() - t0


def _tail(s: str, n: int = 12) -> str:
    return "\n".join(s.strip().splitlines()[-n:])


def _calendar() -> list[str]:
    try:
        import pandas as pd
        cal = pd.read_parquet(DB / "calendar.parquet")
        return [str(pd.Timestamp(d).date()) for d in pd.to_datetime(cal["date"])]
    except Exception:
        return []


def prev_trade_day(d: str) -> str:
    cal = [x for x in _calendar() if x < d]
    if cal:
        return cal[-1]
    x = datetime.fromisoformat(d).date() - timedelta(days=1)
    while x.weekday() >= 5:
        x -= timedelta(days=1)
    return x.isoformat()


def next_trade_day(d: str) -> str:
    cal = [x for x in _calendar() if x > d]
    if cal:
        return cal[0]
    x = datetime.fromisoformat(d).date() + timedelta(days=1)
    while x.weekday() >= 5:
        x += timedelta(days=1)
    return x.isoformat()


def _pv(path: Path) -> str:
    import pandas as pd
    try:
        d = pd.read_parquet(path)
        col = next((c for c in ("date", "LocalTime", "datetime") if c in d.columns), None)
        mx = str(pd.to_datetime(d[col]).max())[:19] if col else "-"
        return f"{d.shape[0]:,} 行, 最新 {mx}"
    except Exception as e:
        return f"读取失败 {e}"


# ---------------------------------------------------------------- 编排
@dataclass
class Stage:
    name: str
    status: str = "pending"        # pending/ok/fail/skip
    secs: float = 0.0
    detail: str = ""
    metrics: dict = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)


class Pipeline:
    def __init__(self, args) -> None:
        self.a = args
        self.date = args.date or datetime.now().strftime("%Y-%m-%d")
        self.signal_date = args.signal_date or prev_trade_day(self.date)
        self.stages: list[Stage] = []
        self.pdir = Path(args.out_dir) if getattr(args, "out_dir", None) else PIPE
        self.pdir.mkdir(parents=True, exist_ok=True)
        self.orders_path = self.pdir / f"orders_{self.date}.json"
        self.logs: list[str] = []

    # ---------------------------------------------------------- 调度
    def want(self, name: str) -> bool:
        a = self.a
        if a.stages in ("all", "", None):
            sel = STAGES
        else:
            sel = [x.strip() for x in str(a.stages).split(",") if x.strip()]
        if name not in sel:
            return False
        if a.start_at and STAGES.index(name) < STAGES.index(a.start_at):
            return False
        if a.stop_at and STAGES.index(name) > STAGES.index(a.stop_at):
            return False
        return True

    def run(self) -> dict:
        print(f"[pipe] trade_date={self.date}  signal_date={self.signal_date}  "
              f"mode={self.a.mode}  broker={self.a.broker}")
        for name in STAGES:
            if not self.want(name):
                continue
            st = Stage(name)
            self.stages.append(st)
            t0 = time.time()
            fn = getattr(self, f"stage_{name}")
            print(f"\n{'=' * 70}\n[pipe] ▶ {name}\n{'=' * 70}", flush=True)
            try:
                st.metrics, st.artifacts, st.status, st.detail = fn()
            except SystemExit as e:
                st.status, st.detail = "fail", f"中止：{e}"
            except Exception as e:
                import traceback
                st.status, st.detail = "fail", f"{type(e).__name__}: {e}"
                traceback.print_exc()
            st.secs = round(time.time() - t0, 1)
            print(f"[pipe] {st.status.upper()} {name} {st.secs}s  {st.detail}", flush=True)
            if st.status == "fail" and not self.a.continue_on_error:
                print("[pipe] 失败即停（--continue-on-error 可继续）")
                break
        man = self.manifest()
        # 只跑一两段（比如 check）时不要覆盖当天那份完整报告
        if self.want("report") or len(self.stages) >= 4:
            self.write_report(man)
        else:
            print(f"[pipe] 只有 {len(self.stages)} 段，报告不覆盖（manifest 已更新）")
        return man

    # ---------------------------------------------------------- 1 采集
    def stage_collect(self):
        d = self.date.replace("-", "")
        day_dir = TICK / d
        arts, m = [], {}
        if not day_dir.exists() and self.a.start_collector:
            print("[collect] 今日还没有 tick 目录，拉起采集器…")
            _run(["powershell", "-NoProfile", "-Command",
                  "Start-Process -FilePath 'C:\\Windows\\System32\\cmd.exe' "
                  "-ArgumentList '/c','D:\\tf3\\db\\start_md.bat bg' "
                  "-WorkingDirectory 'D:\\tf3' -WindowStyle Hidden"])
            time.sleep(12)
        files = sorted(day_dir.glob("*.parquet")) if day_dir.exists() else []
        ticks = bars = 0
        latest = ""
        if files:
            import pandas as pd
            for f in files:
                try:
                    df = pd.read_parquet(f)
                except Exception:
                    continue
                n = len(df)
                if f.name.startswith("bars"):
                    bars += n
                else:
                    ticks += n
                if "LocalTime" in df.columns and len(df):
                    latest = max(latest, str(pd.to_datetime(df["LocalTime"]).max())[:19])
        m.update(ticks=ticks, bars1m=bars, instruments=len([f for f in files
                                                            if not f.name.startswith("bars")]),
                 latest=latest)
        arts.append(str(day_dir))
        if ticks == 0:
            return m, arts, "fail", f"{d} 没有 tick（采集器没跑/非交易时段？）"
        age = None
        try:
            age = (datetime.now() - datetime.fromisoformat(latest)).total_seconds()
        except Exception:
            pass
        fresh = age is not None and age <= 600
        m["age_sec"] = round(age) if age else None
        return m, arts, "ok", (f"{ticks:,} tick / {bars:,} 根 1m / {m['instruments']} 合约 / "
                              f"最新 {latest}{'（新鲜）' if fresh else '（不新鲜）'}")

    # ---------------------------------------------------------- 2 整合
    def stage_integrate(self):
        arts, m = [], {}
        mode = self.a.integrate
        if mode == "skip":
            return m, arts, "skip", "按参数跳过"
        rc, out, sec = _run([PY, "-m", "db.merge_bars1m"], timeout=900)
        m["merge_secs"] = round(sec, 1)
        print(_tail(out, 8))
        arts.append(str(DB / "bars1m_all.parquet"))
        m["bars1m_all"] = _pv(DB / "bars1m_all.parquet")
        if mode == "full":
            print("[integrate] 补日频库（daily_update.bat，3~8 分钟）…")
            rc2, out2, sec2 = _run(["cmd", "/c", str(ROOT / "db" / "daily_update.bat"),
                                    str(self.a.data_days)], cwd=ROOT / "db", timeout=2400)
            m["daily_update_secs"] = round(sec2, 1)
            print(_tail(out2, 10))
            if rc2 != 0:
                return m, arts, "fail", f"daily_update 失败 rc={rc2}"
        for f in ("futures_daily", "opt_front", "main_adj", "bars1m_all"):
            p = DB / f"{f}.parquet"
            if p.exists():
                m[f] = _pv(p)
                arts.append(str(p))
        ok = rc == 0
        return m, arts, "ok" if ok else "fail", (f"bars1m 合并 {'OK' if ok else 'FAIL'}，"
                                                f"日频 {'已补' if mode == 'full' else '未动'}")

    # ---------------------------------------------------------- 3 TimeFM
    def stage_forecast(self):
        arts, m = [], {}
        cmd = [PY, "-m", "execution.risk_guard", "--once", "--all-hours",
               "--symbols", self.a.gate_symbols]
        rc, out, sec = _run(cmd, timeout=900)
        print(_tail(out, 10))
        rp = LIVE / "risk_state.json"
        if not rp.exists():
            return m, arts, "fail", "risk_state.json 没生成"
        st = json.loads(rp.read_text(encoding="utf-8"))
        d = st.get("decision") or {}
        m.update(ts=st.get("ts"), block_open=d.get("block_open"), scale=d.get("scale"),
                 driver=d.get("driver"), secs=round(sec, 1))
        m["symbols"] = {x["symbol"]: dict(ratio=round(x.get("ratio", 0), 2),
                                          rv_pred=round(x.get("rv_pred_mean", 0), 4))
                        for x in st.get("symbols") or []}
        arts += [str(rp)]
        return m, arts, "ok", (f"block={d.get('block_open')} scale={d.get('scale')} "
                              f"driver={d.get('driver')}（{sec:.0f}s）")

    # ---------------------------------------------------------- 4 选品种/策略
    def stage_select(self):
        arts, m = [], {}
        # a) 卖方信号（品种 + 结构）
        rc, out, sec = _run([PY, "-m", "execution.daily_signals", "--date", self.signal_date],
                            timeout=900)
        print(_tail(out, 8))
        # daily_signals 用「数据里最新的决策日」命名文件，未必等于 --date，
        # 所以按 mtime 取本次刚写出的那份
        sig_csv, n_sig = self._newest("signals_sv_*.csv")
        if sig_csv is not None:
            import pandas as pd
            s = pd.read_csv(sig_csv)
            n_sig = len(s)
            m["signals_file"] = sig_csv.name
            for c in ("entry", "data_asof", "date"):
                if c in s.columns and len(s):
                    m["signals_asof"] = str(s[c].max())
                    break
            m["signals"] = sorted(set(s.get("product", [])))
            m["sleeves"] = sorted(set(s.get("sleeve", s.get("sid", []))))
            arts.append(str(sig_csv))
        m["n_signals"] = n_sig
        # b) 配权（TimesFM 20 日 RV + 1/σ + 打分）
        cmd = [PY, "-m", "execution.daily_weights", "--date", self.signal_date, "--explain"]
        rc2, out2, sec2 = _run(cmd, timeout=1200)
        print(_tail(out2, 14))
        wcsv = LIVE / f"weights_sv_{self.signal_date.replace('-', '')}.csv"
        w = self._find_weights()
        if w is not None:
            m["weights_rows"] = int(len(w))
            m["weight_sleeves"] = int(len(w))
            m["weights_file"] = str(Path(w.attrs.get("path", "")).name)
            if "sleeve" in w.columns and "w" in w.columns:
                top = w.sort_values("w", ascending=False).head(8)
                m["top_sleeves"] = [f"{r.sleeve}={r.w:.3f}" for r in top.itertuples()]
                m["weight_products"] = sorted({str(x).split("|")[0]
                                               for x in w["sleeve"]})
                m["product_count"] = len(m["weight_products"])
            arts.append(w.attrs.get("path", ""))
        m["signals_secs"], m["weights_secs"] = round(sec, 1), round(sec2, 1)
        if n_sig == 0:
            return m, arts, "ok", "今日卖方无信号（模型不想卖波动）→ 明天不开新仓"
        return m, arts, "ok", (f"信号 {n_sig} 组（{len(m.get('signals', []))} 品种，"
                              f"asof {m.get('signals_asof')}）；权重 "
                              f"{m.get('weight_sleeves')} 个 sleeve / "
                              f"{m.get('product_count')} 品种")

    def _newest_orders(self, exclude: Path | None = None) -> Path | None:
        cands = []
        for p in LIVE.glob("orders_*.json"):
            if "EMPTY" in p.name or "demo" in p.name or (exclude and p == exclude):
                continue
            try:
                j = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if j.get("groups"):
                cands.append((p.stat().st_mtime, p))
        return sorted(cands)[-1][1] if cands else None

    def _newest(self, pattern: str, within_sec: float = 1800):
        """取本次运行刚写出的文件（mtime 在 within_sec 内），返回 (path, rows)"""
        try:
            import pandas as pd
        except Exception:
            return None, 0
        cands = sorted([p for p in LIVE.glob(pattern) if p.stat().st_mtime > time.time() - within_sec],
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            return None, 0
        return cands[0], 0

    def _find_weights(self):
        """找 daily_weights 落盘的权重（按新到旧，只看今天的）"""
        try:
            import pandas as pd
        except Exception:
            return None
        cands = sorted(LIVE.glob("weights_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in cands[:5]:
            try:
                df = pd.read_csv(p)
                if len(df):
                    df.attrs["path"] = str(p)
                    df.attrs["mtime"] = p.stat().st_mtime
                    return df
            except Exception:
                continue
        return None

    # ---------------------------------------------------------- 5 出单
    def stage_plan(self):
        arts, m = [], {}
        live_orders = LIVE / f"orders_{self.date}.json"
        if self.a.plan_source == "auto" and live_orders.exists() and not self.a.force_plan:
            self.orders_path.write_text(live_orders.read_text(encoding="utf-8"),
                                        encoding="utf-8")
            payload = json.loads(self.orders_path.read_text(encoding="utf-8"))
            st = payload.get("stats") or {}
            m.update(source="复用 live 报单", groups=st.get("groups"),
                     legs=st.get("legs"), est_margin=st.get("est_margin"),
                     signal_date_effective=payload.get("signal_date"))
            arts.append(str(self.orders_path))
            return m, arts, "ok", (f"复用 {live_orders.name}：{st.get('groups')} 组 / "
                                  f"{st.get('legs')} 腿 / 保证金 {st.get('est_margin', 0):,.0f}")

        # 重新出单：run_all_daily → 票据；live_bridge → 报单（只写到 pipeline 目录）
        rc, out, sec = _run([PY, "-m", "execution.run_all_daily", self.signal_date], timeout=1800)
        print(_tail(out, 12))
        targets = LIVE / f"all_targets_{self.signal_date.replace('-', '')}.json"
        if rc != 0 or not targets.exists():
            return m, arts, "fail", f"run_all_daily 失败 rc={rc}"
        rc2, out2, sec2 = _run([PY, "-m", "execution.live_bridge", "--targets", str(targets),
                                "--trade-date", self.date, "--out", str(self.orders_path),
                                "--equity", str(self.a.equity)], timeout=1200)
        print(_tail(out2, 12))
        payload = None
        if self.orders_path.exists():
            payload = json.loads(self.orders_path.read_text(encoding="utf-8"))
        empty = (not payload) or not (payload.get("groups") or [])
        if empty:
            # 现算 0 组：多半是信号日的数据还没入库（盘中跑 regenerate 就会这样）。
            # 回退到最近一份非空报单，但要说清楚——不静默改口径。
            alt = self._newest_orders(exclude=self.orders_path)
            if alt is not None and not self.a.strict_plan:
                payload = json.loads(alt.read_text(encoding="utf-8"))
                payload["_fallback_from"] = alt.name
                self.orders_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
                arts.append(str(alt))
                self.logs.append(f"[plan] 现算 0 组 → 回退到 {alt.name}")
                print(f"[plan] !! 现算 0 组（信号日 {self.signal_date} 的数据可能还没入库，"
                      f"收盘后 15:10 再跑），回退到 {alt.name}")
            else:
                msg = ("现算 0 组：该信号日没有新开仓票据" if rc2 == 0 else
                       f"live_bridge 失败 rc={rc2}")
                if self.orders_path.exists():
                    self.orders_path.unlink()
                return m, arts, "fail", msg
        st = payload.get("stats") or {}
        # 发布到 live：盘中 `--plan-source auto` 只认 execution/out/live/orders_<成交日>.json
        # （收盘流程原本只写到 pipeline 目录，导致次日盘中找不到当日报单）
        try:
            if (payload.get("groups") and self.a.mode == "live"
                    and self.orders_path.exists()
                    and not payload.get("_fallback_from")):
                live = LIVE / f"orders_{self.date}.json"
                live.write_text(self.orders_path.read_text(encoding="utf-8"), encoding="utf-8")
                print(f"[plan] 已发布到 {live}")
        except Exception as e:
            print(f"[plan] 发布 live 失败：{e}")
        m.update(source=("回退：" + payload["_fallback_from"]) if payload.get("_fallback_from")
                 else "现算", groups=st.get("groups"), legs=st.get("legs"),
                 est_margin=st.get("est_margin"), worst_loss=st.get("worst_loss"),
                 rejected=st.get("risk_rejected"), plan_secs=round(sec + sec2, 1),
                 signal_date_effective=payload.get("signal_date"),
                 stdout_tail=[x for x in _tail(out2, 10).splitlines() if x.strip()][-6:])
        arts += [str(targets), str(self.orders_path)]
        return m, arts, "ok", (f"现算 {st.get('groups')} 组 / {st.get('legs')} 腿 / "
                              f"保证金 {st.get('est_margin', 0):,.0f} / "
                              f"拒单 {st.get('risk_rejected')}")

    # ---------------------------------------------------------- 6 执行
    def stage_execute(self):
        arts, m = [], {}
        if self.a.mode == "plan_only":
            return m, arts, "skip", "--mode plan_only：只出单不报单"
        from .engine import Config, Session
        # 默认「每次全新跑」：清掉同日同通道的旧 state/fills，避免续跑把上一轮成交当成这一轮
        tag = f"{self.date.replace('-', '')}_{self.a.broker}"
        if not self.a.resume:
            for pat in (f"state_{tag}.json", f"fills_{tag}.jsonl"):
                (self.pdir / pat).unlink(missing_ok=True)
        cfg = Config(orders=self.orders_path, trade_date=self.date, broker=self.a.broker,
                     feed=self.a.feed, parquet_dir=self.a.parquet_dir, replay_speed=self.a.speed,
                     equity=self.a.equity, open_window=tuple(self.a.open_window.split(",")),
                     flat_at=self.a.flat_at, auto_close_dte=self.a.auto_close_dte,
                     gate_file=LIVE / "risk_state.json",
                     gate_refresh_sec=self.a.gate_refresh_sec, use_gate=not self.a.no_gate,
                     chase_ticks=self.a.chase_ticks, max_chase=self.a.max_chase,
                     timeout_sec=self.a.timeout, duration_sec=self.a.duration,
                     poll_sec=self.a.poll, heartbeat_sec=10.0,
                     out_dir=self.pdir, verbose=True, resume=bool(self.a.resume))
        sess = Session(cfg)
        rep = sess.run()
        m.update(rep)
        arts += [str(sess.status_path), str(sess.fills_path), str(sess.state_path)]
        ok = not any(g.status == "rejected" for g in (sess.oms.groups if sess.oms else []))
        return m, arts, "ok" if ok else "fail", (f"成交 {rep.get('fills')} 笔 / "
                                                f"{rep.get('filled_vol')} 手，"
                                                f"权益 {rep.get('equity')}")

    # ---------------------------------------------------------- 7 记录
    def stage_record(self):
        arts, m = [], {}
        import pandas as pd
        rows = []
        for p in self.pdir.glob(f"fills_{self.date.replace('-', '')}_*.jsonl"):
            for ln in p.read_text(encoding="utf-8").splitlines():
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    continue
        # bridge 通道的 pythonGO 流水
        bf = LIVE / f"fills_{self.date}.jsonl"
        if bf.exists():
            for ln in bf.read_text(encoding="utf-8").splitlines():
                try:
                    j = json.loads(ln)
                except Exception:
                    continue
                rows.append(dict(ts=j.get("ts"), instrument=j.get("instrument"),
                                 direction="sell" if str(j.get("direction")) in ("1", "sell") else "buy",
                                 offset="open" if str(j.get("offset")) in ("0", "open") else "close",
                                 price=j.get("price"), volume=j.get("volume"),
                                 order_id=j.get("order_id"), note="bridge"))
        if not rows:
            return m, arts, "skip", "没有成交流水（本会话没成交/只出单）"
        df = pd.DataFrame(rows)
        orders = json.loads(self.orders_path.read_text(encoding="utf-8"))
        ref, tick_of = {}, {}
        for g in orders.get("groups") or []:
            for L in g.get("legs") or []:
                inst = L.get("instrument_hint")
                ref[inst] = float(L.get("ref_price") or 0)
                tick_of[inst] = float(L.get("tick") or 0.2)
        # 滑点基准：优先用「会话开始时的盘口 mid」（纯执行成本），
        # 没有就退回报单参考价（会混进隔夜跳空，只能当粗看）
        q0 = {}
        for sp in self.pdir.glob(f"status_{self.date.replace('-', '')}_*.json"):
            try:
                q0 = (json.loads(sp.read_text(encoding="utf-8")).get("quote0") or {})
                if q0:
                    break
            except Exception:
                continue
        df["ref"] = df["instrument"].map(ref)
        df["mid0"] = df["instrument"].map({k: v.get("mid") for k, v in q0.items()})             if q0 else None
        base = df["mid0"].where(df["mid0"].notna(), df["ref"])
        df["slip"] = (df["price"] - base).where(df["direction"] == "buy",
                                                base - df["price"])
        df["tick"] = df["instrument"].map(tick_of).fillna(0.2)
        df["slip_ticks"] = (df["slip"] / df["tick"]).round(1)
        df["notional"] = df["price"] * df["volume"] * 100
        out = self.pdir / f"records_{self.date.replace('-', '')}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        arts.append(str(out))
        m.update(fills=len(df), vol=int(df["volume"].sum()),
                 notional=round(float(df["notional"].sum()), 2),
                 avg_slip=round(float(df["slip"].dropna().mean()), 4) if df["slip"].notna().any() else None,
                 avg_slip_ticks=round(float(df["slip_ticks"].dropna().mean()), 2)
                 if "slip_ticks" in df and df["slip_ticks"].notna().any() else None,
                 slip_base="quote0" if q0 else "ref_price",
                 worst_slip=round(float(df["slip"].dropna().abs().max()), 4) if df["slip"].notna().any() else None,
                 by_instrument={k: int(v) for k, v in df.groupby("instrument")["volume"].sum().items()})
        return m, arts, "ok", (f"{len(df)} 笔 / {int(df['volume'].sum())} 手 / "
                              f"平均滑点 {m['avg_slip']}")

    # ---------------------------------------------------------- 8 报告
    def stage_report(self):
        return {}, [], "ok", "报告在编排结束时统一生成"

    # ---------------------------------------------------------- 产物
    def manifest(self) -> dict:
        man = dict(schema="tf3.pipeline.v1",
                   ts=datetime.now().isoformat(timespec="seconds"),
                   trade_date=self.date, signal_date=self.signal_date,
                   mode=self.a.mode, broker=self.a.broker, feed=self.a.feed,
                   stages=[dict(name=s.name, status=s.status, secs=s.secs,
                                detail=s.detail, metrics=s.metrics,
                                artifacts=[a for a in s.artifacts if a])
                           for s in self.stages],
                   orders=str(self.orders_path) if self.orders_path.exists() else None)
        p = self.pdir / f"manifest_{self.date.replace('-', '')}.json"
        p.write_text(json.dumps(man, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        return man

    def write_report(self, man: dict) -> Path:
        by = {s["name"]: s for s in man["stages"]}
        L = [f"# 全链路执行报告 {self.date}（{self.a.mode} / {self.a.broker}）", "",
             f"- 信号日 {self.signal_date} → 交易日 {self.date}",
             f"- 报单文件 `{Path(man['orders']).name if man.get('orders') else '-'}`",
             f"- 生成时间 {man['ts']}", "", "## 各段结果", "",
             "| 段 | 状态 | 耗时 | 摘要 |", "|---|---|---|---|"]
        for s in man["stages"]:
            L.append(f"| {s['name']} | {s['status']} | {s['secs']}s | {s['detail']} |")
        f = by.get("forecast", {}).get("metrics") or {}
        if f:
            L += ["", "## TimesFM 波动率闸门", "",
                  f"- block_open={f.get('block_open')} scale={f.get('scale')} "
                  f"driver={f.get('driver')}",
                  f"- 各品种：{json.dumps(f.get('symbols'), ensure_ascii=False)}"]
        s = by.get("select", {}).get("metrics") or {}
        if s:
            L += ["", "## 选品种 / 选策略", "",
                  f"- 卖方信号 {s.get('n_signals')} 组，品种 {s.get('signals')}"
                  f"（asof {s.get('signals_asof')}，文件 {s.get('signals_file')}）",
                  f"- sleeve {s.get('sleeves')}",
                  f"- 配权 {s.get('weight_sleeves')} 个 sleeve / "
                  f"{s.get('product_count')} 品种（{s.get('weights_file')}）",
                  f"- 前 8 大权重 {s.get('top_sleeves')}"]
        p = by.get("plan", {}).get("metrics") or {}
        if p:
            L += ["", "## 报单", "",
                  f"- 来源 {p.get('source')}：{p.get('groups')} 组 / {p.get('legs')} 腿 / "
                  f"保证金 {p.get('est_margin')}"]
        e = by.get("execute", {}).get("metrics") or {}
        if e:
            L += ["", "## 执行", "",
                  f"- 成交 {e.get('fills')} 笔 / {e.get('filled_vol')} 手；"
                  f"权益 {e.get('equity')}，当日 {e.get('day_pct')}",
                  f"- 熔断 {e.get('halted')} {e.get('halt_reason')}；回滚 {e.get('rollbacks')}"]
        r = by.get("record", {}).get("metrics") or {}
        if r:
            L += ["", "## 成交记录 / 滑点", "",
                  f"- {r.get('fills')} 笔 / {r.get('vol')} 手 / 名义 {r.get('notional')}",
                  f"- 平均滑点 {r.get('avg_slip')} 元 / {r.get('avg_slip_ticks')} 跳"
                  f"（基准 {r.get('slip_base')}）",
                  f"- 分布 {json.dumps(r.get('by_instrument'), ensure_ascii=False)}"]
        p2 = self.pdir / f"report_{self.date.replace('-', '')}.md"
        p2.write_text("\n".join(L) + "\n", encoding="utf-8")
        (self.pdir / f"report_{self.date.replace('-', '')}.json").write_text(
            json.dumps(man, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"\n[pipe] 报告 -> {p2}")
        return p2


# ---------------------------------------------------------------- CLI
def add_args(ap) -> None:
    ap.add_argument("--date", default="", help="交易日（默认今天）")
    ap.add_argument("--signal-date", default="", help="信号日（默认上一交易日）")
    ap.add_argument("--stages", default="all",
                    help=f"逗号分隔，可选：{','.join(STAGES)}；all=全部")
    ap.add_argument("--start-at", default="", choices=[""] + STAGES)
    ap.add_argument("--stop-at", default="", choices=[""] + STAGES)
    ap.add_argument("--mode", default="live", choices=["live", "replay", "plan_only"])
    ap.add_argument("--broker", default="paper", choices=["paper", "bridge", "ctp"])
    ap.add_argument("--feed", default="ctp", choices=["ctp", "parquet", "fake"])
    ap.add_argument("--parquet-dir", type=Path, default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--equity", type=float, default=10_000_000.0)
    ap.add_argument("--data-days", type=int, default=3)
    ap.add_argument("--integrate", default="merge", choices=["merge", "full", "skip"])
    ap.add_argument("--plan-source", default="auto", choices=["auto", "regenerate"],
                    help="auto=复用 live 报单；regenerate=现算")
    ap.add_argument("--force-plan", action="store_true", help="即使 live 有报单也重算")
    ap.add_argument("--start-collector", action="store_true", help="没 tick 时自动拉起采集")
    ap.add_argument("--gate-symbols", default="IF,IH,IM")
    ap.add_argument("--gate-refresh-sec", type=int, default=0)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--open-window", default="09:35,14:45")
    ap.add_argument("--flat-at", default="14:55")
    ap.add_argument("--auto-close-dte", type=int, default=7)
    ap.add_argument("--chase-ticks", type=int, default=1)
    ap.add_argument("--max-chase", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--duration", type=float, default=0.0, help="执行阶段跑多久（0=常驻）")
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="续跑上一轮的组状态（默认每次全新跑）")
    ap.add_argument("--strict-plan", action="store_true",
                    help="现算 0 组时直接失败，不回退到旧报单")
    ap.add_argument("--continue-on-error", action="store_true")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="autoexec.pipeline", description="全链路编排")
    add_args(ap)
    a = ap.parse_args(argv)
    if a.mode == "replay" and not a.parquet_dir:
        d = ROOT / "db" / "raw" / "tick" / datetime.now().strftime("%Y%m%d")
        a.parquet_dir = d
    man = Pipeline(a).run()
    bad = [s for s in man["stages"] if s["status"] == "fail"]
    print(f"\n[pipe] 完成 {len(man['stages'])} 段，失败 {len(bad)}"
          + (f"：{[s['name'] for s in bad]}" if bad else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
