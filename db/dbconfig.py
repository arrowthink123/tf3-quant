"""CI-DB: 国内期货 / 期权本地数据库 —— 全局配置。

目录约定
    D:\tf3\db\
        dbconfig.py      本文件：路径 / 品种元数据 / 解析工具
        build.py         本地存量数据 -> 标准化表（不联网）
        derive.py        连续合约 / ATM 面板 / VRP 派生表
        backfill.py      联网补录（akshare / 交易所批量文件）
        qa.py            覆盖率与质量检查 -> db_report.md
        api.py           回测常用读取函数
        tables/          最终 parquet 表
        raw/             联网抓取的原始缓存（按交易所/日期）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "db"
TABLES = DB / "tables"
RAW = DB / "raw"
for _p in (TABLES, RAW, RAW / "shfe", RAW / "czce", RAW / "gfex", RAW / "sina"):
    _p.mkdir(parents=True, exist_ok=True)

GQ = Path(r"D:\gamma_quant\data")          # IF / IO / IV 面板
ODH = Path(r"D:\duanxian\out\odh")         # 期权全链 + 期货结算
DX = Path(r"D:\duanxian\data")             # screen / contracts2 / minute
QQ = Path(r"D:\qiquan\第六个报告")          # DCE+GFEX 主连 / 因子表

# ---------------------------------------------------------------- 品种元数据
# canonical 代码：郑商所/大商所/中金所大写，上期所/能源中心/广期所小写（与合约代码一致）
EXCHANGE = {}
for _p in "TA OI ZC PM RS RM WH JR SR CF RI MA FG LR SF SM CY AP CJ UR SA PF PK SH PX PR PL SO".split():
    EXCHANGE[_p] = "czce"
for _p in "V P B M I JD L PP FB Y C A J JM CS EG RR EB PG LH LG BZ".split():
    EXCHANGE[_p] = "dce"
for _p in "fu al ru zn cu au rb pb ag bu hc sn ni sp ss ao br ad op wr".split():
    EXCHANGE[_p] = "shfe"
for _p in "sc nr lu bc ec".split():
    EXCHANGE[_p] = "ine"
for _p in "IF TF IH IC TS IM IO HO MO T TL".split():
    EXCHANGE[_p] = "cffex"
for _p in "si lc ps pt pd".split():
    EXCHANGE[_p] = "gfex"

NAME = {
    "A": "豆一", "B": "豆二", "M": "豆粕", "Y": "豆油", "P": "棕榈油", "C": "玉米",
    "CS": "玉米淀粉", "I": "铁矿石", "J": "焦炭", "JM": "焦煤", "JD": "鸡蛋",
    "L": "塑料", "V": "PVC", "PP": "聚丙烯", "EG": "乙二醇", "EB": "苯乙烯",
    "PG": "液化石油气", "LH": "生猪", "RR": "粳米", "LG": "原木", "BZ": "纯苯",
    "FB": "纤维板", "TA": "PTA", "OI": "菜籽油", "RS": "菜籽", "RM": "菜粕",
    "WH": "强麦", "JR": "粳稻", "SR": "白糖", "CF": "棉花", "RI": "早籼稻",
    "MA": "甲醇", "FG": "玻璃", "LR": "晚籼稻", "SF": "硅铁", "SM": "锰硅",
    "CY": "棉纱", "AP": "苹果", "CJ": "红枣", "UR": "尿素", "SA": "纯碱",
    "PF": "短纤", "PK": "花生", "SH": "烧碱", "PX": "对二甲苯", "PR": "瓶片",
    "PL": "丙烯", "SO": "葵花籽油", "ZC": "动力煤", "PM": "普麦", "wr": "线材",
    "T": "10年国债", "TL": "30年国债", "FU": "燃料油", "AL": "铝", "RU": "天然橡胶",
    "ZN": "锌", "CU": "铜", "AU": "黄金", "RB": "螺纹钢", "PB": "铅", "AG": "白银",
    "BU": "沥青", "HC": "热轧卷板", "SN": "锡", "NI": "镍", "SP": "纸浆",
    "SS": "不锈钢", "AO": "氧化铝", "BR": "丁二烯橡胶", "AD": "铸造铝合金",
    "OP": "胶版印刷纸", "SC": "原油", "NR": "20号胶", "LU": "低硫燃料油",
    "BC": "国际铜", "EC": "集运指数欧线", "IF": "沪深300", "TF": "5年国债",
    "IH": "上证50", "IC": "中证500", "TS": "2年国债", "IM": "中证1000",
    "SI": "工业硅", "LC": "碳酸锂", "PS": "多晶硅", "PT": "铂", "PD": "钯",
    "IO": "沪深300股指期权", "HO": "上证50股指期权", "MO": "中证1000股指期权",
}

_MULT = {
    "A": 10, "AP": 10, "B": 10, "C": 10, "CF": 5, "CJ": 5, "CS": 10, "EB": 5,
    "EG": 10, "FG": 20, "I": 100, "IC": 200, "IF": 300, "IH": 300, "IM": 200,
    "J": 100, "JD": 10, "JM": 60, "L": 5, "LC": 1, "LH": 16, "M": 10, "MA": 10,
    "OI": 10, "P": 10, "PF": 5, "PG": 20, "PK": 5, "PP": 5, "PR": 5, "PX": 5,
    "RM": 10, "RR": 10, "SA": 20, "SF": 5, "SH": 30, "SI": 5, "SM": 5, "SR": 10,
    "TA": 5, "UR": 20, "V": 5, "Y": 10, "ag": 15, "al": 5, "ao": 20, "au": 1000,
    "bc": 5, "br": 5, "bu": 10, "cu": 5, "ec": 50, "fu": 10, "hc": 10, "lu": 10,
    "ni": 1, "nr": 10, "pb": 5, "rb": 10, "ru": 10, "sn": 1, "sp": 10, "ss": 5,
    "zn": 5, "sc": 1000, "AD": 5, "OP": 40, "PS": 3, "PT": 1000, "PD": 1000,
    "FB": 10, "WH": 20, "JR": 20, "RI": 20, "LR": 20, "RS": 10, "PM": 50,
    "CY": 5, "SO": 10, "TF": 10000, "T": 10000, "TS": 20000, "LG": 90, "BZ": 1,
    "IO": 100, "HO": 100, "MO": 100,
}
TICK = {
    "ag": 1, "au": 0.02, "cu": 10, "al": 5, "zn": 5, "pb": 5, "ni": 10, "sn": 10,
    "rb": 1, "hc": 1, "ru": 5, "bu": 1, "sp": 2, "ss": 5, "ao": 1, "br": 5,
    "fu": 1, "lu": 1, "nr": 5, "bc": 10, "sc": 0.1, "ec": 0.1,
    "SR": 1, "CF": 5, "TA": 2, "MA": 1, "RM": 1, "OI": 1, "ZC": 0.2, "FG": 1,
    "SA": 1, "UR": 1, "SF": 2, "SM": 2, "PF": 2, "PK": 2, "AP": 1, "CJ": 5,
    "PX": 2, "SH": 1, "PR": 2, "PL": 1, "CY": 5,
    "A": 1, "B": 1, "M": 1, "Y": 2, "P": 2, "C": 1, "CS": 1, "I": 0.5, "J": 0.5,
    "JM": 0.5, "L": 1, "PP": 1, "V": 1, "EG": 1, "EB": 1, "PG": 1, "LH": 5,
    "JD": 1, "RR": 1, "LG": 0.5, "BZ": 1,
    "SI": 5, "LC": 20, "PS": 5, "IF": 0.2, "IH": 0.2, "IC": 0.2, "IM": 0.2,
    "IO": 0.2, "HO": 0.2, "MO": 0.2,
    "TF": 0.005, "T": 0.005, "TS": 0.005,
}

OPTION_PRODS = set(
    "SR CF TA MA RM OI ZC FG SA UR PF PK AP CJ PX SH PR PL SM SF CY "
    "au ag cu al zn pb ni sn rb ru bu hc sp ss ao br ad "
    "sc lu nr bc m c i pg l v pp eg eb y p a b jd lh lg bz cs "
    "si lc ps IO HO MO".split()
)

# 品种别名（大小写统一）：'AG' -> 'ag'（上期所/能源/广期所），'sr' -> 'SR'
ALIAS = {}
for _p in EXCHANGE:
    ALIAS[_p.upper()] = _p
    ALIAS[_p.lower()] = _p


def canon_prod(x: str) -> str:
    """把任意大小写/来源的品种代码映射到 canonical。未知代码原样返回。"""
    if not isinstance(x, str):
        return x
    x = x.strip()
    return ALIAS.get(x.upper(), ALIAS.get(x, x))


def name_of(prod: str) -> str:
    p = canon_prod(prod)
    return NAME.get(p, NAME.get(str(p).upper(), p))


def mult(prod: str) -> float:
    return float(_MULT.get(canon_prod(prod), 10.0))


def exchange_of(prod: str) -> str:
    return EXCHANGE.get(canon_prod(prod), "")


def tick(prod: str) -> float:
    return float(TICK.get(canon_prod(prod), 1.0))


# ---------------------------------------------------------------- 到期月解析
def parse_czce_ym(code: str, ref: pd.Series) -> np.ndarray:
    """郑商所 3 位到期码 (YMM) -> YYYYMM，按 ref（该行日期）就近取未来月。"""
    d = code.str[0].astype(int).to_numpy()
    mm = code.str[1:].astype(int).to_numpy()
    ref_ym = (ref.dt.year * 100 + ref.dt.month).to_numpy()
    cand = np.stack([(2000 + d) * 100 + mm,
                     (2010 + d) * 100 + mm,
                     (2020 + d) * 100 + mm,
                     (2030 + d) * 100 + mm], axis=1)
    ok = cand >= (ref_ym[:, None] - 20)          # 允许已到期 20 天内
    cand2 = np.where(ok, cand, 10 ** 9)
    pick = cand2.argmin(axis=1)
    return cand[np.arange(len(cand)), pick]


def yyyymm_from_expiry(prod: str, raw: pd.Series, ref: pd.Series) -> np.ndarray:
    """期货到期标识 -> YYYYMM。
    郑商所: '209' / '601'（3 位）; 上期/能源: 'au1906'（带品种前缀）; 其他: '2401'。
    """
    raw = raw.astype(str)
    out = np.full(len(raw), -1, dtype=int)
    is3 = raw.str.len() == 3
    is6 = raw.str.len() == 6
    is4 = raw.str.len() == 4
    if is3.any():
        out[is3.to_numpy()] = parse_czce_ym(raw[is3], ref[is3])
    if is4.any():
        v = raw[is4].astype(int).to_numpy()
        out[is4.to_numpy()] = 2000 * 100 + v      # 4 位 YYMM（20YY）
    if is6.any():
        v = raw[is6].str[2:].astype(int).to_numpy()
        out[is6.to_numpy()] = 2000 * 100 + v
    return out


def contract_name(prod: str, yyyymm: int) -> str:
    return f"{prod}{int(yyyymm)}"


def option_contract(prod: str, yyyymm: int, cp: str, strike: float) -> str:
    k = f"{strike:g}"
    return f"{prod}{int(yyyymm)}{cp}{k}"


def say(msg: str = "") -> None:
    print(msg, flush=True)
