"""指数 → 代表 ETF 关联表的构建逻辑（data/const/index_etf_map.csv）。

逻辑分三段：

1. **名称规则**（``INDEX_ETF_RULES``，人工维护）：每个指数给出 ETF 简称的包含词/排除词。
   排除词用于剔除同名不同族（如「半导体设备ETF」不属于「半导体」、「港股通红利ETF」不属于「中证红利」）。
   规则里没有的指数不参与自动刷新，CSV 中保留原有行（便于人工固定或标注无对应 ETF）。
2. **跟踪误差闸门**：用 ETF 收盘价日收益与指数日收益之差，取指数最近 ``TE_WINDOW`` 个交易日，
   计算年化跟踪误差；只保留 ``TE <= 候选内最小 TE + TE_MARGIN`` 的候选。
   这一步只做簇判定（剔除名字像但实际跟踪其他指数的 ETF），不用于排序。
3. **成交额排序**：过闸候选按最近 ``LIQUIDITY_WINDOW`` 个交易日均成交额降序，第一名即代表 ETF。

刷新后写回 CSV（原子写）。有规则的指数每次刷新都会重算，人工改动会被覆盖；
需要长期手工固定的指数请从 ``INDEX_ETF_RULES`` 中移除。
"""

from __future__ import annotations

import os
import tempfile
from typing import Iterable

import numpy as np
import pandas as pd

from config import DataPath
from data_manager.etf_data_manager import get_etf_data_by_symbol
from data_manager.index_data_manager import get_index_data_by_symbol
from data_manager.providers.etf_list_provider import ETF_LIST
from data_manager.providers.index_etf_map_provider import INDEX_ETF_MAP
from data_manager.providers.index_list_provider import INDEX_LIST

#: 跟踪误差计算窗口（交易日）
TE_WINDOW = 250
#: 计算跟踪误差所需的最小重叠天数
TE_MIN_OBS = 20
#: 闸门放宽幅度（2 个百分点），仅用于剔除跟踪其他指数的 ETF
TE_MARGIN = 0.02
#: 成交额排序窗口（交易日）
LIQUIDITY_WINDOW = 20

#: 指数 symbol -> (ETF 简称包含词, ETF 简称排除词)
INDEX_ETF_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "000001": (("上证指数ETF",), ()),
    "399001": (("深证成指ETF", "深成ETF"), ()),
    "399006": (
        ("创业板ETF",),
        (
            "创业板50",
            "创业板200",
            "创业板300",
            "创业板新能源",
            "创业板人工智能",
            "创业板价值",
            "创业板医药",
            "创业板增强",
            "创业板软件",
        ),
    ),
    "000688": (("科创50ETF",), ()),
    "000016": (("上证50ETF",), ()),
    "000300": (("沪深300ETF",), ()),
    "000905": (("中证500ETF",), ()),
    "000852": (("中证1000ETF",), ()),
    "000906": (("中证800ETF",), ()),
    "000922": (
        ("红利ETF",),
        (
            "红利低波",
            "低波",
            "港股",
            "港股通",
            "央企",
            "国企",
            "红利质量",
            "质量",
            "标普",
            "A500",
            "800",
            "300",
            "100",
            "50",
            "精选",
            "价值",
            "成长",
            "高股息",
            "恒生",
            "红利国企",
            "红利港股",
        ),
    ),
    "000986": (("能源ETF",), ("央企", "新能源", "电池")),
    # 中红收益 = 中证红利全收益变体，无独立 ETF，用同一批红利 ETF 近似
    "H00922": (
        ("红利ETF",),
        (
            "红利低波",
            "低波",
            "港股",
            "港股通",
            "央企",
            "国企",
            "红利质量",
            "质量",
            "标普",
            "A500",
            "800",
            "300",
            "100",
            "50",
            "精选",
            "价值",
            "成长",
            "高股息",
            "恒生",
            "红利国企",
            "红利港股",
        ),
    ),
    "931743": (("半导体设备ETF",), ("科创",)),
    "H30184": (("半导体ETF",), ("设备", "材料", "龙头", "中韩", "科创")),
    "931160": (("通信设备", "通信ETF"), ("港股", "信息")),
    "980022": (("机器人ETF",), ()),
    "931071": (("人工智能ETF",), ("创业板",)),
    "930851": (("云计算ETF",), ()),
    "930986": (("金融科技ETF",), ()),
    "H30202": (("软件ETF",), ("工业软件", "创业板软件")),
    "931594": (("卫星",), ()),
    "930697": (("家用电器", "家电ETF"), ("家居家电", "家电龙头")),
    "930781": (("影视ETF",), ()),
    "399967": (("军工ETF",), ("军工龙头",)),
    "931994": (("电网设备",), ()),
    "950161": (("科创创新药ETF",), ()),
    "399975": (("证券ETF",), ("证券保险", "香港证券", "上证券商", "创业板", "中证500")),
    "931151": (("光伏ETF",), ("光伏龙头",)),
    "931719": (("电池ETF",), ("储能电池", "新能源电池", "锂电池", "电池龙头")),
    "930598": (("稀土ETF",), ("稀有金属",)),
    "399976": (("新能源车ETF",), ()),
    "399986": (("银行ETF",), ("银行AH",)),
    "000813": (("化工ETF",), ("能源化工", "化工行业")),
    "930901": (("游戏ETF",), ("游戏传媒",)),
    "000819": (("有色金属ETF", "有色ETF"), ("工业有色", "有色矿业")),
    "930707": (("畜牧养殖ETF", "养殖ETF"), ()),
    "930606": (("钢铁ETF",), ()),
    "H30198": (("油气ETF", "石油ETF"), ("标普", "国证")),
    "930633": (("旅游ETF",), ()),
    "931775": (("房地产ETF", "地产ETF"), ("金融地产",)),
    "931009": (("建材ETF",), ()),
    "399998": (("煤炭ETF",), ()),
}


def _to_series(data: pd.DataFrame, column: str) -> pd.Series:
    """把行情 DataFrame 的某列转成以日期为索引的 Series。"""
    return pd.Series(
        pd.to_numeric(data[column], errors="coerce").to_numpy(),
        index=pd.to_datetime(data["date"]),
    ).sort_index()


def _load_etf(symbol: str, cache: dict[str, tuple[pd.Series, float] | None]):
    """加载 ETF 的日收益与最近成交额均值（带缓存）。"""
    if symbol in cache:
        return cache[symbol]
    try:
        data = get_etf_data_by_symbol(symbol).data
    except Exception:
        cache[symbol] = None
        return None

    close = _to_series(data, "close")
    value = _to_series(data, "value")
    result = (close.pct_change(fill_method=None), float(value.tail(LIQUIDITY_WINDOW).mean()))
    cache[symbol] = result
    return result


def _load_index_returns(symbol: str) -> pd.Series | None:
    """加载指数日收益；数据缺失时返回 None。"""
    try:
        data = get_index_data_by_symbol(symbol).data
    except Exception:
        return None
    return _to_series(data, "close").pct_change(fill_method=None)


def _match_candidates(include: Iterable[str], exclude: Iterable[str], etf_names: dict[str, str]) -> list[str]:
    """按包含词/排除词筛选 ETF 简称。"""
    include = tuple(include)
    exclude = tuple(exclude)
    return [
        symbol
        for symbol, name in etf_names.items()
        if any(key in name for key in include) and not any(key in name for key in exclude)
    ]


def _annualized_te(etf_returns: pd.Series, index_returns: pd.Series) -> float | None:
    """计算 ETF 相对指数的年化跟踪误差；重叠样本不足时返回 None。"""
    window = index_returns.dropna().index[-TE_WINDOW:]
    if len(window) == 0:
        return None
    diff = etf_returns.reindex(window) - index_returns.reindex(window)
    diff = diff.dropna()
    if len(diff) < TE_MIN_OBS:
        return None
    return float(diff.std() * np.sqrt(252))


def build_index_etf_map(index_symbols: Iterable[str] | None = None) -> pd.DataFrame:
    """按规则重建映射表（只计算 ``INDEX_ETF_RULES`` 中出现的指数）。

    Args:
        index_symbols: 需要重算的指数；默认取规则表中所有已启用指数。

    Returns:
        列为 ``index_symbol,index_name,etf_symbol,etf_name,candidates,captured_at`` 的 DataFrame。
        某个指数没有任何合格候选时，``etf_symbol`` / ``etf_name`` 为空字符串。
    """
    enabled = set(INDEX_LIST.get_all_symbol())
    rule_symbols = [s for s in INDEX_ETF_RULES if s in enabled]
    if index_symbols is not None:
        wanted = [str(s).strip() for s in index_symbols]
        unknown = [s for s in wanted if s not in INDEX_ETF_RULES]
        if unknown:
            raise ValueError(f"以下指数没有名称规则，无法自动刷新: {unknown}")
        rule_symbols = wanted

    etf_names = ETF_LIST.name_dict()
    today = pd.Timestamp.now().strftime("%Y-%m-%d")
    etf_cache: dict[str, tuple[pd.Series, float] | None] = {}
    rows: list[dict[str, object]] = []

    for index_symbol in rule_symbols:
        index_name = INDEX_LIST.get_name(index_symbol)
        include, exclude = INDEX_ETF_RULES[index_symbol]
        candidates = _match_candidates(include, exclude, etf_names)

        index_returns = _load_index_returns(index_symbol)
        te_by_symbol: dict[str, float] = {}
        liquidity: dict[str, float] = {}
        if index_returns is not None:
            for symbol in candidates:
                loaded = _load_etf(symbol, etf_cache)
                if loaded is None:
                    continue
                etf_returns, avg_value = loaded
                te = _annualized_te(etf_returns, index_returns)
                if te is None:
                    continue
                te_by_symbol[symbol] = te
                liquidity[symbol] = avg_value

        if te_by_symbol:
            min_te = min(te_by_symbol.values())
            kept = [s for s, te in te_by_symbol.items() if te <= min_te + TE_MARGIN]
            kept.sort(key=lambda s: -liquidity[s])
        else:
            kept = []

        rows.append(
            {
                "index_symbol": index_symbol,
                "index_name": index_name,
                "etf_symbol": kept[0] if kept else "",
                "etf_name": ETF_LIST.get_name(kept[0]) if kept else "",
                "candidates": ",".join(kept),
                "captured_at": today,
            }
        )

    return pd.DataFrame(
        rows,
        columns=["index_symbol", "index_name", "etf_symbol", "etf_name", "candidates", "captured_at"],
    )


def _read_existing(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(
            columns=["index_symbol", "index_name", "etf_symbol", "etf_name", "candidates", "captured_at"]
        )
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)


def refresh_index_etf_map(csv_path: str | None = None) -> pd.DataFrame:
    """重算规则覆盖的指数并写回 CSV，未覆盖的指数保留原行。

    Args:
        csv_path: 目标 CSV，默认 ``DataPath.INDEX_ETF_MAP_CSV``。

    Returns:
        写盘后的完整映射表。
    """
    path = csv_path or DataPath.INDEX_ETF_MAP_CSV
    existing = _read_existing(path)
    updated = build_index_etf_map()

    merged = existing.set_index("index_symbol") if not existing.empty else pd.DataFrame(
        columns=["index_name", "etf_symbol", "etf_name", "candidates", "captured_at"]
    )
    for row in updated.to_dict("records"):
        merged.loc[row["index_symbol"], list(row.keys())[1:]] = list(row.values())[1:]

    # 行序沿用 index_name_list 顺序，表外指数追加在末尾
    manifests = [s for s in INDEX_LIST.get_all_symbol() if s in merged.index]
    extras = [s for s in merged.index if s not in set(manifests)]
    merged = merged.loc[manifests + extras]
    merged.index.name = "index_symbol"
    merged = merged.reset_index()[
        ["index_symbol", "index_name", "etf_symbol", "etf_name", "candidates", "captured_at"]
    ]

    _atomic_write_csv(merged, path)
    if os.path.abspath(path) == os.path.abspath(DataPath.INDEX_ETF_MAP_CSV):
        # 单例 provider 缓存的是旧表，刷新后同步重载，避免同进程读到过期数据
        INDEX_ETF_MAP.reload()
    refreshed = len(updated)
    changed = _count_etf_changes(existing, updated)
    print(f"指数→ETF 映射表已刷新: {path} (重算 {refreshed} 个指数, 代表 ETF 变化 {changed} 个)")
    return merged


def _count_etf_changes(existing: pd.DataFrame, updated: pd.DataFrame) -> int:
    if existing.empty:
        return len(updated)
    old = existing.set_index("index_symbol")["etf_symbol"]
    new = updated.set_index("index_symbol")["etf_symbol"]
    common = old.index.intersection(new.index)
    return int((old.loc[common] != new.loc[common]).sum())


def _atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    """先写临时文件再替换，避免中断时留下半张表。"""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
