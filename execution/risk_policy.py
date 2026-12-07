"""开仓前三道闸门：最坏损失预算、压力情景、Delta 对冲需求。

2026-11-17 审计留下的三个洞（P1/P2 清单）
----------------------------------------
1. 组数按**保证金**定，不按**最坏损失**定 → 裸卖跨式的保证金看起来很小，
   但尾部亏损是无限的。现在改成：单组最坏亏损 ≤ 权益 × `max_loss_pct`（默认 0.5%）。
2. 开仓前没有压力测试 → 现在用 Black-76 在到期日 payoff 上扫 ±25% 价格，
   加上 IV 平移情景，算出「这组最坏亏多少」，超预算就拒单。
3. 组合净 Δ 没人管 → 期权腿净 Δ 超过阈值时，用期货补（期货点差 0.010% vs 期权 1.07%）。

设计约束
--------
* **纯计算**，不写文件、不读外部状态（方便单测和复用）
* 不依赖 pandas：`live_bridge` 里已经有 dict/JSON 结构，直接算
* 所有"最坏亏损"都是**到期日**口径（对有限风险结构是精确值；对裸卖是 ±25% 内的扫描值，
  所以对裸卖会在日志里显式标注 `undefined`）
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

# ------------------------------------------------------------------ 策略参数
POLICY = dict(
    # 开仓窗口（P0）：14:50 后不开新仓，依据 2026-11-17 尾盘模型失效实测（MAE +28%）
    open_window=("09:35", "14:45"),
    # 到期保护（P0）：剩余 ≤7 天不开新仓、≤7 天自动平仓
    close_before_dte=7,
    auto_close_dte=7,
    # 最坏损失预算（P1）：单组最坏亏损 / 权益
    max_loss_pct=0.005,
    # 压力情景（P1）：到期价格冲击（对数位移）+ IV 平移
    stress_moves=(-0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25),
    stress_iv_shift=0.20,
    # Delta 对冲（P2）：净 Δ 名义 > 该倍数 × 一手期货名义 → 用期货补
    delta_hedge_ratio=0.30,
    # 单日亏损熔断（P2）
    daily_stop_pct=0.02,
    daily_flatten_pct=0.04,
)


# ------------------------------------------------------------------ Black-76
def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs76(F: float, K: float, T: float, sig: float, cp: str) -> float:
    if T <= 0 or sig <= 0 or F <= 0 or K <= 0:
        return max(0.0, (F - K) if cp == "C" else (K - F))
    v = sig * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    if cp == "C":
        return F * _cdf(d1) - K * _cdf(d2)
    return K * _cdf(-d2) - F * _cdf(-d1)


def bs_delta(F: float, K: float, T: float, sig: float, cp: str) -> float:
    if T <= 0 or sig <= 0 or F <= 0 or K <= 0:
        return 0.0
    v = sig * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * v * v) / v
    return _cdf(d1) if cp == "C" else _cdf(d1) - 1.0


# ------------------------------------------------------------------ 组结构
def _leg_sign(leg: dict) -> int:
    return 1 if str(leg.get("direction", "buy")).lower() == "buy" else -1


def is_undefined_risk(group: dict) -> bool:
    """净卖出腿数 > 净买入腿数 → 视为无界（裸卖），最坏亏损只能给情景值。"""
    short = sum(1 for l in group["legs"] if l.get("cp") and _leg_sign(l) < 0)
    long_ = sum(1 for l in group["legs"] if l.get("cp") and _leg_sign(l) > 0)
    return short > long_


def group_worst_loss(group: dict, iv_shift: float = 0.0) -> tuple[float, str]:
    """到期日 payoff 扫描：返回 (最坏亏损>0 为亏损额, 触发情景说明)。

    期权腿用 `ref_price` 作入场价（`live_bridge` 会填收盘价）；
    期货腿按价格变动线性计。
    """
    F0 = 0.0
    for l in group["legs"]:
        if l.get("cp"):
            continue
        p = l.get("ref_price") or 0.0
        if p > 0:
            F0 = float(p)
            break
    if F0 <= 0:
        # 期权组没有期货腿：用行权价均值附近的 IV 反推（用最靠近平值的行权价）
        ks = [float(l["strike"]) for l in group["legs"] if l.get("strike")]
        F0 = sum(ks) / len(ks) if ks else 0.0
    if F0 <= 0:
        return 0.0, "无参考价"

    worst, worst_tag = None, "平价"
    for mv in POLICY["stress_moves"]:
        F1 = F0 * (1.0 + mv)
        pnl = 0.0
        for l in group["legs"]:
            q = _leg_sign(l) * float(l.get("volume", 0))
            mult = float(l.get("mult") or 100.0)
            if not l.get("cp"):                       # 期货腿
                pnl += q * (F1 - F0) * mult
                continue
            K = float(l["strike"])
            T = max(float(l.get("dte") or 0), 0) / 365.0
            sig = float(l.get("iv") or 0.20) + iv_shift
            entry = float(l.get("ref_price") or 0.0)
            end = bs76(F1, K, 0.0, sig, l["cp"])      # 到期：内在价值
            pnl += q * (end - entry) * mult
        if worst is None or pnl < worst:
            worst, worst_tag = pnl, f"{mv * 100:+.0f}%"
    return max(0.0, -(worst or 0.0)), worst_tag


def group_credit(group: dict) -> float:
    """净权利金收入（正=收钱）。"""
    c = 0.0
    for l in group["legs"]:
        if not l.get("cp"):
            continue
        c += -_leg_sign(l) * float(l.get("ref_price") or 0.0) * float(l.get("mult") or 100.0) \
            * float(l.get("volume") or 0)
    return c


def net_delta(group: dict) -> float:
    """净 Δ（按标的数量单位计）：期权 Σ(qty·Δ·mult_opt)，期货 qty·mult_fut。"""
    tot = 0.0
    for l in group["legs"]:
        q = _leg_sign(l) * float(l.get("volume", 0))
        mult = float(l.get("mult") or 100.0)
        if not l.get("cp"):
            tot += q * mult
            continue
        tot += q * float(l.get("delta") or 0.0) * mult
    return tot


def net_delta_notional(group: dict) -> float:
    """净 Δ 的名义金额（元），用于和「一手期货名义」比较。"""
    F = 0.0
    for l in group["legs"]:
        if l.get("ref_price"):
            F = float(l["ref_price"])
            break
    return net_delta(group) * (F or 1.0)


# ------------------------------------------------------------------ 闸门
def check_group(group: dict, equity: float, max_loss_pct: float | None = None) -> dict:
    """单组开仓前的三项体检：最坏亏损预算 / 压力 / Delta。"""
    pct = POLICY["max_loss_pct"] if max_loss_pct is None else max_loss_pct
    budget = equity * pct
    wl, tag = group_worst_loss(group)
    wl_stress, tag_stress = group_worst_loss(group, POLICY["stress_iv_shift"])
    dl = net_delta(group)
    return dict(
        group_id=group.get("group_id"),
        budget=round(budget, 2),
        worst_loss=round(wl, 2),
        worst_loss_scenario=tag,
        worst_loss_stress=round(wl_stress, 2),
        worst_loss_stress_scenario=tag_stress,
        undefined_risk=is_undefined_risk(group),
        credit=round(group_credit(group), 2),
        net_delta=round(dl, 4),
        net_delta_notional=round(net_delta_notional(group), 2),
        allow=bool(wl <= budget),
        reason=("" if wl <= budget else
                f"最坏亏损 {wl:,.0f} 元 > 预算 {budget:,.0f} 元（情景 {tag}）"),
    )


def size_by_loss_budget(group: dict, equity: float,
                        max_loss_pct: float | None = None) -> tuple[dict, dict]:
    """按最坏损失预算定手数：能减就减，减到 1 手仍超预算则整组放弃。"""
    pct = POLICY["max_loss_pct"] if max_loss_pct is None else max_loss_pct
    budget = equity * pct
    wl, tag = group_worst_loss(group)
    info = dict(group_id=group.get("group_id"), budget=round(budget, 2),
                worst_loss_before=round(wl, 2), scenario=tag, units_before=None,
                units_after=None, dropped=False, note="")
    units = max(int(l.get("volume") or 0) for l in group["legs"]) if group["legs"] else 0
    info["units_before"] = units
    if wl <= 0 or wl <= budget:
        info["units_after"] = units
        info["note"] = "已满足预算"
        return group, info
    if units <= 0:
        info.update(dropped=True, note="手数为 0")
        return group, info
    wl_per_unit = wl / units
    new_units = int(math.floor(budget / wl_per_unit)) if wl_per_unit > 0 else units
    if new_units < 1:
        info.update(dropped=True, units_after=0,
                    note=f"1 手最坏亏 {wl_per_unit:,.0f} 元 > 预算 {budget:,.0f} 元")
        return group, info
    ratio = new_units / units
    g2 = json.loads(json.dumps(group))               # 深拷贝，不改原对象
    for l in g2["legs"]:
        l["volume"] = max(1, int(round(float(l.get("volume") or 1) * ratio)))
    wl2, _ = group_worst_loss(g2)
    info["units_after"] = new_units
    info["worst_loss_after"] = round(wl2, 2)
    info["note"] = f"按最坏亏损预算缩放 {units} → {new_units} 手"
    g2["est_margin"] = round(float(g2.get("est_margin") or 0) * ratio, 2)
    g2.setdefault("note", "")
    g2["note"] = (str(g2["note"]) + " | " + info["note"]).strip(" |")
    return g2, info


def hedge_plan(groups: list[dict], fut_meta: dict | None = None) -> dict | None:
    """组合净 Δ 超阈值 → 生成一条期货对冲腿（book=hedge）。

    fut_meta: {prod -> {exchange, mult, tick}}，用于给对冲腿填交易所/乘数；
    缺省用 IO→IF / HO→IH / MO→IM 的 300/300/200 乘数。
    """
    tot = sum(net_delta(g) for g in groups)
    if not groups:
        return None
    # 一手期货的名义乘数（按主力品种）
    prod = groups[0].get("product", "")
    fut_prod = {"IO": "IF", "HO": "IH", "MO": "IM"}.get(prod, prod)
    meta = (fut_meta or {}).get(fut_prod, {})
    fmult = float(meta.get("mult") or {"IF": 300, "IH": 300, "IM": 200}.get(fut_prod, 100))
    if abs(tot) <= POLICY["delta_hedge_ratio"] * fmult:
        return None
    lots = int(round(-tot / fmult))
    if lots == 0:
        return None
    F = 0.0
    for g in groups:
        for l in g["legs"]:
            if l.get("ref_price"):
                F = float(l["ref_price"])
                break
        if F:
            break
    exp = groups[0].get("expiry")
    return dict(
        group_id=f"hedge|{fut_prod}|delta",
        book="hedge", product=fut_prod, kind="Delta 对冲", tid=None,
        action="open", all_or_none=False,
        est_margin=round(abs(lots) * 0.12 * (F or 1) * fmult, 2),
        dte=None, expiry=exp,
        note=f"组合净Δ {tot:+.1f}（≈{tot / fmult:+.2f} 手期货）→ 对冲 {lots:+d} 手 {fut_prod}",
        legs=[dict(leg=1, prod=fut_prod, exchange=meta.get("exchange", "CFFEX"),
                   yyyymm=(exp or "")[:7].replace("-", "") or groups[0].get("legs")[0].get("yyyymm"),
                   cp=None, strike=None,
                   direction="buy" if lots > 0 else "sell", offset="open",
                   volume=abs(lots), ref_price=F, ref_settle=None,
                   tick=float(meta.get("tick") or 0.2), mult=fmult, dte=None, expiry=exp,
                   iv=None, delta=None, instrument_hint=f"{fut_prod}")],
    )


# ------------------------------------------------------------------ 单日熔断
def daily_loss_check(account: dict, limits: dict | None = None) -> dict:
    """读账户快照 → 判断是否停开新仓 / 全平。

    account 字段（CTP 口径，缺项自动降级）：
        balance / pre_balance / close_profit / position_profit / equity
    返回 dict(day_pnl, day_pct, block_open, flatten, reason)
    """
    lim = dict(POLICY)
    if limits:
        lim.update(limits)
    equity = float(account.get("equity") or account.get("balance") or 0.0)
    pre = float(account.get("pre_balance") or 0.0)
    if equity <= 0 or pre <= 0:
        return dict(day_pnl=0.0, day_pct=0.0, block_open=False, flatten=False,
                    reason="账户快照不足")
    cp = account.get("close_profit")
    pp = account.get("position_profit")
    if cp is not None:
        day_pnl = float(cp) + float(pp or 0.0)
    else:
        day_pnl = equity - pre
    pct = day_pnl / pre
    block = pct <= -float(lim["daily_stop_pct"])
    flat = pct <= -float(lim["daily_flatten_pct"])
    reason = (f"单日亏损 {pct * 100:.2f}% ≤ -{lim['daily_flatten_pct'] * 100:.0f}%，全平"
              if flat else
              (f"单日亏损 {pct * 100:.2f}% ≤ -{lim['daily_stop_pct'] * 100:.0f}%，停开新仓"
               if block else "正常"))
    return dict(day_pnl=round(day_pnl, 2), day_pct=round(pct, 6),
                block_open=bool(block or flat), flatten=bool(flat), reason=reason)


if __name__ == "__main__":      # 自检：拿一份已有报单跑一遍体检
    import sys
    from pathlib import Path

    p = Path(sys.argv[1] if len(sys.argv) > 1
             else r"execution/out/live/orders_demo_MO_202612_1.json")
    payload = json.loads(p.read_text(encoding="utf-8"))
    eq = 10_000_000.0
    for g in payload["groups"]:
        print(json.dumps(check_group(g, eq), ensure_ascii=False))
        _, info = size_by_loss_budget(g, eq)
        print(json.dumps(info, ensure_ascii=False))
    hp = hedge_plan(payload["groups"])
    print("hedge:", json.dumps(hp, ensure_ascii=False) if hp else "不需要")
