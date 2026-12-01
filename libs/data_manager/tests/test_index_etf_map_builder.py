"""index_etf_map_builder 单元测试。

Run from project root:
    PYTHONPATH=libs pytest libs/data_manager/tests/test_index_etf_map_builder.py -v
"""

from __future__ import annotations

import pandas as pd
import pytest

from data_manager.index_etf_map_builder import (
    INDEX_ETF_RULES,
    _match_candidates,
    build_index_etf_map,
    refresh_index_etf_map,
)
from data_manager.providers.index_list_provider import INDEX_LIST


def test_rules_keys_in_index_list():
    """规则表里的指数都应存在于 index_name_list。"""
    assert set(INDEX_ETF_RULES) <= set(INDEX_LIST.get_all_symbol())


def test_rules_have_include_keyword():
    """每个规则至少有一个包含词，且包含词/排除词互不重叠。"""
    for index_symbol, (include, exclude) in INDEX_ETF_RULES.items():
        assert include, f"{index_symbol} 缺少包含词"
        assert not set(include) & set(exclude), f"{index_symbol} 包含词与排除词冲突"


def test_match_candidates_applies_excludes():
    """排除词应剔除同名不同族的 ETF。"""
    names = {"512480": "半导体ETF国联安", "159516": "半导体设备ETF国泰"}
    matched = _match_candidates(("半导体ETF",), ("设备",), names)
    assert matched == ["512480"]


def test_build_subset_uses_liquidity_order():
    """子集构建：代表 ETF 是候选列表第一名，且候选都通过闸门。"""
    df = build_index_etf_map(["000300"])
    row = df.iloc[0]
    candidates = row["candidates"].split(",")
    assert row["etf_symbol"] == candidates[0]
    assert len(candidates) >= 2
    # 沪深300 的头名应是最活跃的 510300
    assert row["etf_symbol"] == "510300"


def test_build_unknown_symbol_raises():
    """没有名称规则的指数不能自动刷新。"""
    with pytest.raises(ValueError, match="没有名称规则"):
        build_index_etf_map(["000985"])


def test_refresh_preserves_rows_without_rule(tmp_path):
    """规则表之外的指数行保持原样，并落盘为完整表。"""
    path = tmp_path / "index_etf_map.csv"
    pd.DataFrame(
        [
            {
                "index_symbol": "000985",
                "index_name": "中证全指",
                "etf_symbol": "",
                "etf_name": "",
                "candidates": "",
                "captured_at": "2026-01-01",
            }
        ]
    ).to_csv(path, index=False, encoding="utf-8-sig")

    df = refresh_index_etf_map(str(path))
    table = df.set_index("index_symbol")

    assert "000985" in table.index
    assert table.loc["000985", "captured_at"] == "2026-01-01"
    assert table.loc["000985", "etf_symbol"] == ""
    # 规则覆盖的指数被写入，且主键唯一
    assert table.index.is_unique
    assert table.loc["000300", "etf_symbol"] == "510300"

    on_disk = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    assert set(on_disk.columns) == {"index_symbol", "index_name", "etf_symbol", "etf_name", "candidates", "captured_at"}
    assert len(on_disk) == len(df)
