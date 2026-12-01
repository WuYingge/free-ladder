"""index_etf_map_provider 单元测试。

Run from project root:
    PYTHONPATH=libs pytest libs/data_manager/tests/test_index_etf_map_provider.py -v
"""

from __future__ import annotations

import pandas as pd
import pytest

from config import DataPath
from data_manager.providers.etf_list_provider import ETF_LIST
from data_manager.providers.index_etf_map_provider import INDEX_ETF_MAP
from data_manager.providers.index_list_provider import INDEX_LIST


@pytest.fixture
def map_df() -> pd.DataFrame:
    """读取当前指数-ETF 映射 CSV。"""
    return pd.read_csv(
        DataPath.INDEX_ETF_MAP_CSV, dtype=str, encoding="utf-8-sig", keep_default_na=False
    )


def test_provider_loaded(map_df: pd.DataFrame):
    """provider 应加载全部行，且指数 symbol 唯一（主键）。"""
    assert not map_df.empty
    assert map_df["index_symbol"].is_unique
    assert len(INDEX_ETF_MAP.get_all_index_symbols()) == len(map_df)


def test_index_symbols_in_index_list(map_df: pd.DataFrame):
    """映射表的指数 symbol 应是 index_name_list 的子集。"""
    known = set(INDEX_LIST.get_all_symbol())
    assert set(map_df["index_symbol"]) <= known


def test_etf_symbols_in_etf_list(map_df: pd.DataFrame):
    """已配置的代表 ETF 应是 etf_name_list 的成员（缺失值为空，允许）。"""
    known = set(ETF_LIST.get_all_symbol())
    configured = [s for s in map_df["etf_symbol"] if isinstance(s, str) and s.strip()]
    assert set(configured) <= known


def test_representative_in_candidates(map_df: pd.DataFrame):
    """代表 ETF 必须出现在该指数的候选列表中。"""
    for _, row in map_df.iterrows():
        etf = str(row["etf_symbol"]).strip()
        if not etf:
            continue
        candidates = [s.strip() for s in str(row["candidates"]).split(",") if s.strip()]
        assert etf in candidates, f"{row['index_symbol']} 的代表 ETF {etf} 不在候选里"


def test_provider_lookup_consistent(map_df: pd.DataFrame):
    """provider 的查询接口与 CSV 内容一致，且反向映射可往返。"""
    for _, row in map_df.iterrows():
        index_symbol = str(row["index_symbol"]).strip()
        etf_symbol = str(row["etf_symbol"]).strip() if isinstance(row["etf_symbol"], str) else ""

        assert INDEX_ETF_MAP.get_etf(index_symbol) == etf_symbol
        assert INDEX_ETF_MAP.has_etf(index_symbol) == bool(etf_symbol)
        assert INDEX_ETF_MAP.get_etf_name(index_symbol) == str(row["etf_name"]).strip()

        if etf_symbol:
            # 多个指数可共用同一只 ETF（000922 中证红利 / H00922 中红收益），故用成员判断
            assert index_symbol in INDEX_ETF_MAP.get_indices(etf_symbol)
            assert INDEX_ETF_MAP.get_index(etf_symbol) in INDEX_ETF_MAP.get_indices(etf_symbol)
            assert etf_symbol in INDEX_ETF_MAP.get_candidates(index_symbol)

    # 缺失 ETF 的指数：查询应返回空字符串而不是异常
    missing = [i for i in INDEX_ETF_MAP.get_all_index_symbols() if not INDEX_ETF_MAP.has_etf(i)]
    assert missing, "当前映射保持至少一个指数无对应 ETF"
    for index_symbol in missing:
        assert INDEX_ETF_MAP.get_etf(index_symbol) == ""
        assert INDEX_ETF_MAP.get_index("") == ""


def test_batch_lookup_keeps_order():
    """批量查询保持输入顺序，缺失位置补空字符串。"""
    with_etf = INDEX_ETF_MAP.get_all_etf_symbols()[0]
    owner = INDEX_ETF_MAP.get_index(with_etf)
    result = INDEX_ETF_MAP.get_etfs_for_indices([owner, "不存在的指数"])
    assert result == [with_etf, ""]


def test_mapping_covers_all_rows(map_df: pd.DataFrame):
    """mapping() 覆盖全部指数，无对应 ETF 的值为空字符串。"""
    mapping = INDEX_ETF_MAP.mapping()
    assert len(mapping) == len(map_df)
    assert sum(1 for v in mapping.values() if v) == (map_df["etf_symbol"].str.strip() != "").sum()
