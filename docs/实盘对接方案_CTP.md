# 实盘/仿真对接方案：某期货公司 + CTP + vn.py

> 目标：把 `<repo>` 的信号链（选品/选策略/配权/风控）接到某期货公司 CTP，先仿真、再小资金实盘。
> 日期：2026-11-16

## 0. 结论

- 可行。国内期货/期权自动交易的标准通道是 **CTP（Comprehensive Transaction Platform）**；
  某期货公司支持 CTP，仿真可用 **SimNow** 或券商自己的仿真环境。
- 本机现状：`D:\ctp_zxjt`、`TQuant9模拟版`、`wh7模拟版` 都是通达信内核的行情终端，
  **没有** CTP 的 `thostmduserapi/thosttraderapi` DLL，也没有 vn.py/TqSdk，需要新装。
- 策略是日频/周频，Python + CTP 足够，不需要 C++/FPGA。

## 1. 三条路线

| 路线 | 优点 | 缺点 | 建议 |
|---|---|---|---|
| A. vn.py + vnpy_ctp | 可控、开源、支持期权/期货 | 要自己搭 OMS/风控/监控 | **长期自建首选** |
| B. TqSdk（天勤） | 最快跑通，几十行代码 | 依赖天勤账号/券商支持 | 先验证策略 |
| C. 券商 QMT/PTrade | 免运维、仿真方便 | 沙箱限制、不能自建全套 | 先跑通再迁移 |

## 2. 架构

```
数据/信号层（每日 15:00/20:50）
  db/tables/*.parquet → build_weights → final_system → targets.json
        │
风控层（盘前/盘中）
  保证金 / 持仓限额 / 单笔上限 / 报撤频率 / 自成交 / 日内亏损熔断 / Kill Switch
        │
执行层（OMS/EMS）
  vn.py EventEngine + vnpy_ctp Gateway
  限价单 / 拆单 / 逐腿成交 / 部分成交处理 / 撤单重报
        │
柜台：某期货公司 CTP（仿真/实盘）
  TradeFront / MdFront / BrokerID / InvestorID / AppID / AuthCode
        │
账务与监控
  PostgreSQL/Redis（订单/成交/持仓/保证金/每日P&L）
  Prometheus + Grafana；钉钉/企业微信告警；日志与回放
```

## 3. 落地步骤（4 周）

1. **开户/申请（1 周）**：开商品期货/期权账户；申请 CTP 仿真；拿 BrokerID/InvestorID/密码、
   TradeFront/MdFront、AppID/AuthCode；提交程序化报备；确认看穿式采集库。
2. **环境（3 天）**：独立 venv 安装 `vnpy vnpy_ctp`；把 CTP DLL 加入 PATH；
   用 vn.py Trader 登录仿真，跑通行情/查资金/下单/撤单。
3. **信号→订单桥（1 周）**：
   - `execution/targets.py`：权重 → 合约/方向/手数（期权按 vega、期货按 delta）
   - `execution/risk.py`：保证金、限额、频率、熔断
   - `execution/broker.py`：vnpy 网关封装
   - `execution/run_live.py`：定时调度 + 状态机
   - `execution/reconcile.py`：每日对账
4. **仿真 2~4 周**：对比目标仓位/成交/回测仓位，记录滑点、部分成交、拒单。
5. **小资金实盘 1~3 个月**：单品种最小手数，逐步扩。

## 4. 必须提前知道的坑

1. **穿透式监管**：看穿式采集库 + 二次认证（AppID/AuthCode），否则登录/报单被拒。
2. **程序化报备**：不报备会被限制交易；报备后有报撤单频率限制。
3. **期权组合单**：CTP 组合报单支持有限，实务逐腿报单，要处理腿不完整的残余风险。
4. **仿真与实盘差异**：仿真成交乐观，必须用真实盘口/小资金校准。
5. **Windows 依赖**：CTP API 是 Windows DLL；建议 Windows Server。
6. **不要市价单**：期权盘口薄，一律限价 + 拆单 + 超时撤单。
7. **保证金**：卖期权保证金随波动率变化，实盘杠杆从 3× 降到 1.5~2×。

## 5. 与现有系统的对接

```
db/tables/*.parquet → build_weights → W（品种×策略权重）
→ final_system（8% 目标波动、derisk、回撤控制）
→ 目标持仓（vega/手数）→ execution/
```

只需新增 `execution/` 目录，回测/信号代码不动。

## 6. 成本与周期

- 仿真：免费；云服务器 ¥100~300/月；开发 2~4 周；仿真 2~4 周；小资金实盘 1~3 个月。


---

## 8. 实测记录（2026-11-19）

| 环节 | 结果 |
|---|---|
| 自研链路自测 | `autoexec selftest` **23/23 通过**（纸面撮合/追单/超时撤单/到期平仓/断点续跑） |
| CTP 行情 | openctp 公共前置登录成功、订阅 IO2612-C-4000 收到 tick |
| CTP 交易 | 同上前置可登录（查询/报单被该测试环境禁用：`77 无此功能`） |
| 某期货公司仿真 YOUR_INVESTOR_ID | 前置 `tcp://YOUR_OLD_CTP_FRONT:42205` **可达**，登录返回 `4 用户不活跃`；带假 AppID 返回 `63 认证失败` |
| 博易云 cfc/cfc | 终端账号，**不能**用于 CTP 程序化 |

**下一步**：夜盘 20:55 复测（排除"非交易时段"因素）；若仍 `用户不活跃`，请券商开 CTP 仿真权限或改走 SimNow。
