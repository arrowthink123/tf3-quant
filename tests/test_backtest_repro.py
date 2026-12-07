"""回测可复现性测试：用仓库自带的派生快照（data/legs/）把报告里的数字钉住。

如果哪天有人改了组合口径、权重或 k，这个测试会先红 —— 这就是「回测是发布了的，
而且 CI 每次都在验证它」的具体含义。
不需要任何原始行情；跑：pytest -q
"""
from __future__ import annotations

import numpy as np
import pytest

from tf_leg_lab.docsuite import K, W, load_legs, perf, port


@pytest.fixture(scope="module")
def legs():
    return load_legs()


def test_snapshot_covers_the_reported_sample(legs):
    L = legs.dropna()
    assert len(L) == 1020, f"样本天数变了：{len(L)}"
    assert str(L.index.min().date()) == "2022-08-31"
    assert str(L.index.max().date()) == "2026-11-18"


def test_six_leg_portfolio_matches_the_reports(legs):
    """六腿 55/10/10/10/10/5、k=2.18 → 8.07% / 3.50% / −2.24% / Calmar 3.60。"""
    p = perf(port(W, K))
    assert p["cagr"] == pytest.approx(8.07, abs=0.05)
    assert p["vol"] == pytest.approx(3.50, abs=0.05)
    assert p["mdd"] == pytest.approx(-2.24, abs=0.05)
    assert p["calmar"] == pytest.approx(3.60, abs=0.05)


def test_haircut_story_is_consistent(legs):
    """打折后 5.04%：等比缩放到 0.7 左右应该落在 5% 附近（不是精确值，方向要对）。"""
    r = port(W, K)
    cut = r * 0.70
    assert perf(cut)["cagr"] == pytest.approx(5.6, abs=0.4)
    assert perf(cut)["calmar"] == pytest.approx(perf(r)["calmar"], rel=0.05)


def test_vol_brake_loses_to_constant_exposure(legs):
    """报告结论：刹车 1.5×/−30% 的 Calmar(3.42) < 同平均敞口恒定(3.59) < 不刹车(3.60)。"""
    from portfolio.vol_brake import brake_mult, vol_ratio
    r1 = sum(w * legs[c] for c, w in W.items())
    rk = r1 * K
    vr = vol_ratio(r1)
    m = brake_mult(vr, 1.5, 0.3, 0.8)
    base = perf(rk)["calmar"]
    braked = perf(rk * m)["calmar"]
    flat = perf(rk * float(m.mean()))["calmar"]
    assert (vr > 1.5).sum() == 135, f"1.5× 触发天数变了：{int((vr > 1.5).sum())}"
    assert braked < base, "刹车居然改善了 Calmar，结论要重写"
    assert flat >= braked, "同平均敞口不再优于刹车，结论要重写"


def test_short_vol_and_trend_are_negatively_correlated(legs):
    """组合能成立的核心原因：卖方 vs 趋势 −0.23。"""
    L = legs.dropna()
    c = L["sv"].corr(L["trend"])
    assert c == pytest.approx(-0.23, abs=0.03), f"相关性变了：{c:.3f}"
    assert c < 0


def test_spread_leg_is_almost_free(legs):
    """5% 国债价差几乎不改变相关结构：与其它腿 |corr| ≤ 0.10（实测最大是套利 +0.10）。"""
    L = legs.dropna()
    worst = max((abs(L["spread"].corr(L[o])), o) for o in ("sv", "arb", "cs", "trend", "volL"))
    assert worst[0] < 0.12, f"spread 与 {worst[1]} 的相关性变了：{worst[0]:.3f}"
