"""投资方案设计器：选金额 → 在帕累托前沿上选风险偏好 → 设最大可承受亏损 → 测算配比 → 全模拟 → 出报告。

启动
    sim\\run_wizard.bat          （或 .venv\\Scripts\\python.exe -X utf8 -m sim.wizard 8790）
接口
    GET  /api/bootstrap         前沿散点（Calmar/CAGR/回撤/配比）、四腿单腿净值、当前基准
    POST /api/simulate          {capital, weights, k, max_loss_pct} → 模拟结果（净值曲线/分年/月度/压力）
    POST /api/report            把当前方案渲染成 PDF 并保存，返回路径
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
OUT = BASE / "sim" / "out"
WEB = Path(__file__).parent / "web"
ARCH = BASE / "报告归档_20261207_方案测算"
ARCH.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 数据
META = json.loads((OUT / "book_meta.json").read_text(encoding="utf-8"))
BOOK = pd.read_parquet(OUT / "book_daily.parquet")
LEGS = ["trend", "sv", "arb", "cs"]
CN = {"trend": "商品趋势", "sv": "期权卖方", "arb": "期权套利", "cs": "中证1000增强"}
BASE_W = {k: META["weights"][k] for k in LEGS}
K0 = float(META["k"])
CAP0 = float(META["capital"])
MARGIN = {k: META["margin"][k] for k in LEGS}
DATES = [str(d)[:10] for d in BOOK["date"]]

# 单腿「100% 资金 / 1 倍杠杆」口径的日盈亏（把现有账本反推回去，之后任意配比都能线性组合）
UNIT = {k: (BOOK[k] / (BASE_W[k] * K0)).to_numpy(float) for k in LEGS}


def metrics(pnl: np.ndarray, capital: float) -> dict:
    eq = capital + np.cumsum(pnl)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1
    yrs = len(eq) / 252
    cagr = (eq[-1] / capital) ** (1 / yrs) - 1 if yrs > 0 and eq[-1] > 0 else -1
    sd = float(np.std(np.diff(eq) / capital) * math.sqrt(252)) if len(eq) > 2 else 0.0
    return dict(equity=float(eq[-1]), total_pct=float((eq[-1] / capital - 1) * 100),
                cagr=float(cagr * 100), mdd=float(dd.min() * 100),
                calmar=float(cagr / abs(dd.min())) if dd.min() < 0 else 0.0,
                vol=sd * 100, n=len(eq),
                worst_day=float((np.diff(eq) / capital).min() * 100),
                eq=[round(float(x), 0) for x in eq])


def simulate(weights: dict, k: float, capital: float, max_loss_pct: float,
             stress_x: float = 3.0) -> dict:
    w = {key: float(weights.get(key, 0.0)) for key in LEGS}
    tot = sum(w.values())
    if tot <= 0:
        raise ValueError("权重之和必须 > 0")
    pnl = np.zeros(len(BOOK))
    for key in LEGS:
        pnl += UNIT[key] * w[key] * k
    m = metrics(pnl, capital)
    margin_use = capital * sum(w[key] * MARGIN[key] for key in LEGS) * k
    occ = margin_use / capital * 100
    # 压力回撤（真实回撤常是回测的 2~4 倍，这里取 3 倍）
    stress_dd = m["mdd"] * stress_x
    # 在「压力回撤 ≤ 最大可承受亏损」约束下的杠杆上限
    k_cap = k * (max_loss_pct / abs(stress_dd)) if stress_dd < 0 and max_loss_pct > 0 else k
    ok = abs(stress_dd) <= max_loss_pct
    # 分年 / 月度
    eq = np.array(m["eq"])
    s = pd.Series(eq, index=pd.to_datetime(DATES))
    yr = (s.groupby(s.index.year).last() / s.groupby(s.index.year).first() - 1) * 100
    mo = (s.groupby([s.index.year, s.index.month]).last()
          / s.groupby([s.index.year, s.index.month]).first() - 1) * 100
    return dict(capital=capital, weights=w, k=float(k), occ=float(occ),
                margin_use=float(margin_use),
                **{key: v for key, v in m.items() if key != "eq"},
                eq=m["eq"],
                stress_dd=float(stress_dd), max_loss_pct=float(max_loss_pct), ok=bool(ok),
                k_cap=float(max(0.0, k_cap)),
                yearly={int(a): round(float(b), 2) for a, b in yr.items()},
                pos_months=float((mo > 0).mean() * 100), worst_month=float(mo.min()),
                best_month=float(mo.max()),
                leg_pnl={key: float(pnl_leg.sum()) for key, pnl_leg in
                         {kk: UNIT[kk] * w[kk] * k for kk in LEGS}.items()})


def frontier(n: int = 520, seed: int = 7) -> list[dict]:
    """采样配比 × 目标波动（2%~12%）→ 每个点给出「为了达到该波动需要的 k」与指标。

    这样用户选的不是「某个配比」，而是「我愿意承受多大波动」，系统反推最合适的配比与杠杆。
    """
    rng = np.random.default_rng(seed)
    caps = {"sv": 0.60, "arb": 0.35, "cs": 0.20, "trend": 0.40}
    targets = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
    pts, seen = [], set()
    for _ in range(n * 4):
        raw = rng.dirichlet([4.2, 2.4, 1.4, 2.2])
        w = {key: min(float(raw[i]), caps[key]) for i, key in enumerate(LEGS)}
        tot = sum(w.values())
        w = {key: w[key] / tot for key in LEGS}
        key = tuple(round(w[x], 2) for x in LEGS)
        if key in seen:
            continue
        seen.add(key)
        pnl0 = sum(UNIT[x] * w[x] for x in LEGS)            # 1 倍杠杆
        eq0 = CAP0 + np.cumsum(pnl0)
        vol0 = float(np.std(np.diff(eq0) / CAP0) * math.sqrt(252)) * 100
        if vol0 <= 0.2:
            continue
        for tv in targets:
            k = tv / vol0
            occ = sum(w[x] * MARGIN[x] for x in LEGS) * k * 100
            if occ > 70 or k < 0.3 or k > 6.5:
                continue
            pnl = pnl0 * k
            eq = CAP0 + np.cumsum(pnl)
            peak = np.maximum.accumulate(eq)
            mdd = float((eq / peak - 1).min())
            yrs = len(eq) / 252
            cagr = (eq[-1] / CAP0) ** (1 / yrs) - 1
            pts.append(dict(vol=round(tv, 1), cagr=round(float(cagr) * 100, 2),
                            calmar=round(float(cagr / abs(mdd)) if mdd else 0, 2),
                            mdd=round(mdd * 100, 2), occ=round(occ, 1), k=round(k, 2),
                            w={x: round(w[x], 3) for x in LEGS}))
        if len(pts) > n * len(targets):
            break
    return pts


FRONT = frontier()


def bootstrap() -> dict:
    base = simulate(BASE_W, K0, CAP0, 20.0)
    return dict(capital=CAP0, k=K0, weights=BASE_W, margin=MARGIN,
                legs=LEGS, leg_cn=CN, dates=DATES,
                dates_n=len(DATES), start=DATES[0], end=DATES[-1],
                base_metrics={key: base[key] for key in ("cagr", "mdd", "calmar", "vol", "total_pct")},
                frontier=FRONT,
                engine=dict(name="六腿组合回放引擎", n_days=len(DATES), n_pos=META["stats"]["n_pos"]))


# ---------------------------------------------------------------- 报告
def build_report(p: dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42

    sim = simulate(p["weights"], float(p["k"]), float(p["capital"]), float(p["max_loss_pct"]))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = ARCH / f"方案_{ts}.pdf"
    eq = np.array(sim["eq"], float)
    dts = pd.to_datetime(DATES)

    with PdfPages(path) as pdf:
        # ---- 第 1 页：参数与结论
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.955, "投资方案测算书", fontsize=20, weight="bold")
        fig.text(0.07, 0.930, f"生成时间 {datetime.now():%Y-%m-%d %H:%M}　·　引擎：六腿组合回放（{sim['n']} 个交易日）",
                 fontsize=9, color="#666")
        y = 0.90
        fig.text(0.07, y, "一、你的输入", fontsize=12, weight="bold"); y -= 0.022
        lines = [
            f"初始资金：{sim['capital'] / 1e4:,.0f} 万元",
            f"风险偏好（帕累托前沿选点）：目标 Calmar {p.get('pick_calmar', float('nan')):.2f}，"
            f"前沿上对应年化 {p.get('pick_cagr', float('nan')):.2f}%",
            f"最大可承受资金损失：{sim['max_loss_pct']:.1f}%（按压力回撤 = 回测回撤 × 3 检验）",
            f"选定配比：" + "、".join(f"{CN[key]} {sim['weights'][key] * 100:.0f}%" for key in LEGS),
            f"杠杆 k：{sim['k']:.2f}　·　保证金占用：{sim['occ']:.1f}%",
        ]
        for t in lines:
            fig.text(0.09, y, "· " + t, fontsize=9.5); y -= 0.019
        y -= 0.012
        ok = "通过" if sim["ok"] else "不通过（建议降杠杆）"
        fig.text(0.07, y, "二、约束检验", fontsize=12, weight="bold"); y -= 0.022
        fig.text(0.09, y, f"回测最大回撤 {sim['mdd']:.2f}%　→　压力回撤（×3）{sim['stress_dd']:.2f}%　"
                          f"vs 你的上限 {sim['max_loss_pct']:.1f}%　→　{ok}", fontsize=9.5); y -= 0.019
        fig.text(0.09, y, f"若必须满足上限，建议杠杆 ≤ {sim['k_cap']:.2f}（当前 {sim['k']:.2f}）", fontsize=9.5); y -= 0.026
        fig.text(0.07, y, "三、测算结果（回测口径）", fontsize=12, weight="bold"); y -= 0.022
        rows = [("期末资产", f"{sim['equity'] / 1e4:,.0f} 万元"),
                ("累计收益", f"{sim['total_pct']:+.2f}%"),
                ("年化收益", f"{sim['cagr']:.2f}%"),
                ("年化波动", f"{sim['vol']:.2f}%"),
                ("最大回撤", f"{sim['mdd']:.2f}%"),
                ("Calmar", f"{sim['calmar']:.2f}"),
                ("最差单日", f"{sim['worst_day']:.2f}%"),
                ("月度胜率 / 最差月", f"{sim['pos_months']:.0f}% / {sim['worst_month']:.2f}%")]
        for i, (k1, v1) in enumerate(rows):
            fig.text(0.09, y, k1, fontsize=9.5, color="#444")
            fig.text(0.29, y, v1, fontsize=9.5, weight="bold")
            y -= 0.0175
        # 净值曲线
        ax = fig.add_axes([0.09, y - 0.20, 0.82, 0.19])
        ax.plot(dts, eq / 1e4, color="#0b6fc4", lw=1.3)
        ax.fill_between(dts, eq / 1e4, (eq / 1e4).min() * 0.995, color="#0b6fc4", alpha=0.10)
        ax.set_title(f"净值曲线（{DATES[0]} ~ {DATES[-1]}，万元）", fontsize=9.5)
        ax.grid(alpha=.25); ax.tick_params(labelsize=7)
        y -= 0.235
        fig.text(0.07, y, "四、各腿贡献", fontsize=12, weight="bold"); y -= 0.022
        for key in LEGS:
            fig.text(0.09, y, f"{CN[key]}（{sim['weights'][key] * 100:.0f}%）", fontsize=9.5)
            fig.text(0.29, y, f"{sim['leg_pnl'][key] / 1e4:+,.1f} 万元", fontsize=9.5, weight="bold")
            y -= 0.0175
        y -= 0.010
        fig.text(0.07, y, "五、分年收益（%）", fontsize=12, weight="bold"); y -= 0.022
        yr = sim["yearly"]
        txt = "　".join(f"{a}: {b:+.1f}" for a, b in yr.items())
        fig.text(0.09, y, txt, fontsize=9); y -= 0.03
        fig.text(0.07, 0.072,
                 "口径说明：期权卖方腿的浮动盈亏按「最近平值合约」盯市（简化），其贡献会被低估；"
                 "趋势腿为逐日盯市 + 浮盈加仓；套利腿按到期线性确认。",
                 fontsize=7.5, color="#777")
        fig.text(0.07, 0.055,
                 "说明：本测算是「历史回放 + 3 倍回撤压力」的静态测算，不构成投资建议；"
                 "实盘会受流动性、涨跌停、交易成本与模型失效影响，真实结果可能显著低于本表。",
                 fontsize=7.5, color="#777")
        pdf.savefig(fig); plt.close(fig)

        # ---- 第 2 页：配比与前沿位置
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.955, "附：配比明细与帕累托前沿位置", fontsize=16, weight="bold")
        ax = fig.add_axes([0.10, 0.60, 0.80, 0.30])
        cagr = [x["cagr"] for x in FRONT]; cal = [x["calmar"] for x in FRONT]
        ax.scatter(cagr, cal, s=6, c="#9fb6d0", alpha=.55, label="可行配比")
        ax.scatter([sim["cagr"]], [sim["calmar"]], s=120, marker="*", c="#c0392b",
                   label="你的方案", zorder=5)
        ax.scatter([sim["cagr"]], [sim["stress_dd"] * -1 + sim["cagr"]], s=1, alpha=0)   # 占位
        ax.set_xlabel("年化收益（%）", fontsize=8); ax.set_ylabel("Calmar", fontsize=8)
        ax.set_title("你的选择在可行域里的位置", fontsize=10)
        ax.legend(fontsize=7); ax.grid(alpha=.25); ax.tick_params(labelsize=7)
        # 配比表
        ax2 = fig.add_axes([0.10, 0.30, 0.80, 0.24]); ax2.axis("off")
        cells = [["腿", "权重", "该腿累计盈亏（万元）", "保证金占用（万元）"]]
        for key in LEGS:
            cells.append([CN[key], f"{sim['weights'][key] * 100:.0f}%",
                          f"{sim['leg_pnl'][key] / 1e4:+,.1f}",
                          f"{sim['capital'] * sim['weights'][key] * MARGIN[key] * sim['k'] / 1e4:,.1f}"])
        cells.append(["合计", "100%", f"{sum(sim['leg_pnl'].values()) / 1e4:+,.1f}",
                      f"{sim['margin_use'] / 1e4:,.1f}（{sim['occ']:.1f}%）"])
        tb = ax2.table(cellText=cells, loc="center", cellLoc="right")
        tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.7)
        fig.text(0.07, 0.24, "压力情景（单月）", fontsize=11, weight="bold")
        fig.text(0.09, 0.215,
                 f"回测最差单月 {sim['worst_month']:.2f}% × 3 倍压力 ≈ {sim['worst_month'] * 3:.2f}%；"
                 f"对应金额 {abs(sim['worst_month'] * 3) / 100 * sim['capital'] / 1e4:,.0f} 万元",
                 fontsize=9)
        fig.text(0.09, 0.195,
                 f"若发生 2018-02 / 2020-03 式冲击，本方案预期单月 −{abs(sim['stress_dd']) / 3:.1f}% ~ "
                 f"−{abs(sim['stress_dd']) / 2:.1f}%（约 {abs(sim['stress_dd']) / 3 / 100 * sim['capital'] / 1e4:,.0f}"
                 f" ~ {abs(sim['stress_dd']) / 2 / 100 * sim['capital'] / 1e4:,.0f} 万元）", fontsize=9)
        fig.text(0.07, 0.10, "保存信息", fontsize=11, weight="bold")
        fig.text(0.09, 0.075, f"文件：{path.name}　·　生成器：sim/wizard.py　·　数据：sim/out/book_*.parquet",
                 fontsize=8.5, color="#555")
        pdf.savefig(fig); plt.close(fig)

    # 同时落一份配比 CSV
    pd.DataFrame([dict(leg=key, name=CN[key], weight=sim["weights"][key]) for key in LEGS]).to_csv(
        path.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    return path


# ---------------------------------------------------------------- HTTP
LOCK = threading.Lock()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        return

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(_clean(obj), ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        p = urlparse(self.path).path
        if p in ("/", "/index.html", "/wizard"):
            return self._send(200, (WEB / "wizard.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/bootstrap":
            return self._json(bootstrap())
        if p == "/api/open":
            import os
            try:
                os.startfile(str(ARCH))
            except Exception as e:                            # noqa: BLE001
                return self._json(dict(ok=False, msg=str(e)), 400)
            return self._json(dict(ok=True, path=str(ARCH)))
        if p == "/api/report/latest":
            files = sorted(ARCH.glob("方案_*.pdf"))
            return self._json(dict(ok=bool(files), path=str(files[-1]) if files else ""))
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        p = urlparse(self.path).path
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:                                        # noqa: BLE001
            body = {}
        if p == "/api/simulate":
            try:
                sim = simulate(body.get("weights", BASE_W), float(body.get("k", K0)),
                               float(body.get("capital", CAP0)), float(body.get("max_loss_pct", 20)))
            except Exception as e:                                # noqa: BLE001
                return self._json(dict(ok=False, msg=str(e)), 400)
            return self._json(dict(ok=True, sim=sim))
        if p == "/api/report":
            try:
                path = build_report(body)
            except Exception as e:                                # noqa: BLE001
                return self._json(dict(ok=False, msg=f"{e}"), 400)
            return self._json(dict(ok=True, path=str(path), name=path.name))
        return self._send(404, b"not found", "text/plain")


def _clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            return _clean(o.item())
        except Exception:                                        # noqa: BLE001
            return str(o)
    return o


def serve(port: int = 8800) -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"[wizard] http://127.0.0.1:{port}  （Ctrl+C 退出）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[wizard] bye")


if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8800)
