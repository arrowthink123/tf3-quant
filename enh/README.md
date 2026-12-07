# 波动率预测增强：协变量 + 多模型 + 加权集成

- `panel2.py`：扩展面板（对数收益/RV/OHLC-Range/成交量/持仓/IV/期限/偏斜）
- `models.py`：HAR（异质自回归）/ HAR-X（含协变量）/ Parkinson / Garman-Klass / IV
- `fc_cov.py`：TimesFM + past-only 协变量（18 个有期权的品种）
- `eval3.py`：统一口径评估 + 因果误差加权集成（权重 w ∝ 1/MAE，过去 90 天）
- `report2.py`：7 页报告（`TimesFM3.0_波动率预测增强.pdf`）

结果（62 品种、5,797 个品种-周，2020-2026，未来 20 日年化波动）：

| 方法 | MAE | 相对照抄 |
|---|---|---|
| Persistence（照抄当前） | 6.24 | — |
| EWMA（指数加权） | 5.73 | -8.2% |
| HAR（异质自回归） | 6.01 | -3.8% |
| TimesFM（直接 RV） | 6.05 | -3.2% |
| Price-Band（价格带宽） | 6.48 | -3.8% |
| **Ensemble（误差加权集成）** | **5.29** | **-15.3%** |

18 个有期权品种：TimesFM+协变量 4.45（比纯 TimesFM 好 3.5%），集成 4.34。
协变量裸 OLS（HAR-X）过拟合（5.64 vs HAR 4.93）。
