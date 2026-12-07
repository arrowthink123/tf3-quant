"""六份交付文档的公共底座（2026-12-07）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

from tf_leg_lab.pool_audit_report import page, para, table  # noqa: E402,F401

OUT = BASE / "portfolio" / "out"
LEGS_ALL = OUT / "legs5_all.parquet"
SPREAD = OUT / "spread_legs.parquet"
# 公开仓库不带原始行情，但带一份**派生腿收益快照**（data/legs/，几十 KB），
# 所以 clone 之后不用灌数据也能把组合回测跑出同样的数字。
_SAMPLE = BASE / "data" / "legs"
if not LEGS_ALL.exists() and (_SAMPLE / "legs5_all.parquet").exists():
    LEGS_ALL = _SAMPLE / "legs5_all.parquet"
if not SPREAD.exists() and (_SAMPLE / "spread_legs.parquet").exists():
    SPREAD = _SAMPLE / "spread_legs.parquet"
DOC = BASE / "报告归档_20261207_交付文档"
DOC.mkdir(parents=True, exist_ok=True)

VERSION = "第 1.0 版"
DATE = "2026-12-07"
DOCNO = "TF3-SYS"

# 六腿与配置（终版）
W = {"sv": 0.55, "arb": 0.10, "cs": 0.10, "trend": 0.10, "volL": 0.10, "spread": 0.05}
MARGIN = {"sv": 0.25, "arb": 0.29, "cs": 1.14, "trend": 0.12, "volL": 0.00, "spread": 0.05}
CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "中证1000增强", "trend": "商品趋势",
      "volL": "买跨式保险", "spread": "国债价差"}
CAPITAL = 11_000_000.0
K = 2.18
USAGE = 0.6436
CONSTRAINTS = dict(vol_cap=0.06, target=0.70, hard=0.75, sv_cap=0.30, arb_cap=0.65)


def load_legs() -> pd.DataFrame:
    L = pd.read_parquet(LEGS_ALL)
    sp = pd.read_parquet(SPREAD)[["T-TS"]].rename(columns={"T-TS": "spread"})
    return pd.concat([L, sp], axis=1, sort=True).dropna(how="all")


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna().astype(float)
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    sd = float(r.std() * np.sqrt(252))
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return dict(n=len(r), cagr=cagr * 100, vol=sd * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=float(r.mean() / r.std() * np.sqrt(252)) if r.std() else np.nan,
                worst_day=float(r.min() * 100), hit=float((r > 0).mean() * 100),
                pos_years=int((yr > 0).sum()), years=len(yr),
                worst_year=float(yr.min() * 100))


def port(weights: dict | None = None, k: float = K) -> pd.Series:
    w = weights or W
    L = load_legs()
    r = sum(w[x] * L[x] for x in w if x in L.columns)
    return (r * k).dropna()


SYS = dict(
    weights=W, margin=MARGIN, k=K, usage=USAGE, capital=CAPITAL,
    legs=load_legs(), port=port(),
)


def doc_head(fig, no: str, title: str, sub: str = ""):
    fig.text(0.06, 0.945, f"{DOCNO}-{no}　｛{VERSION}　{DATE}｝", fontsize=7, color="#64748b", va="top")
    return fig


def footnote(fig, text: str):
    fig.text(0.06, 0.035, text, fontsize=6.2, color="#94a3b8", va="bottom")
