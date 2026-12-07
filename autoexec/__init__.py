"""autoexec —— 自建报单交易系统（不依赖无限易 / pythonGO）。

职责边界
--------
    信号/配权/票据   execution/*      （已有，研究侧产物）
    下单             autoexec/*       ← 本包：自建 OMS + 撮合 + 会话循环
    TimesFM 风控      execution/risk_guard.py（产 risk_state.json）或本包内刷新

三层可替换
----------
    feed    CtpFeed（openctp_ctp 行情）/ ParquetFeed（历史重放）/ FakeFeed（自测）
    broker  PaperBroker（tick 撮合）/ BridgeBroker（写 orders json 给 pythonGO）
            / CtpTraderBroker（openctp_ctp 交易，需券商授权）
    oms     组/腿状态机：追单、all-or-none 回滚、持久化、断点续跑

一句话：
    `python -m autoexec run --broker paper --orders .../orders_2026-11-18.json`
    直接用真实行情跑一遍「下单 → 撮合 → 风控 → 收盘/到期平仓」全链路。
"""
__version__ = "1.0.0"
