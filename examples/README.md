# examples/

三个不依赖私有数据的例子，按顺序看：

| 例子 | 需要什么 | 跑多久 | 教什么 |
|---|---|---:|---|
| `01_engine_basics.py` | 无（合成数据） | <1 s | 撮合、滑点、保证金、权益口径 —— 引擎是怎么算账的 |
| `02_multi_symbol.py` | `python scripts/fetch_sample.py` | ~2 s | 多品种共享账户：一条时间轴、一份现金、保证金闸门 |
| `03_vol_brake.py` | 无（合成收益） | <1 s | 一个「看起来合理」的风控规则怎么被判死：同平均敞口对照 |

```bash
python examples/01_engine_basics.py
python scripts/fetch_sample.py && python examples/02_multi_symbol.py
python examples/03_vol_brake.py
```

真正的研究代码在 `portfolio/`、`cs1000/`、`tf_leg_lab/`，那些需要完整数据（见 `docs/DATA.md`）。
