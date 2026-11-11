from __future__ import annotations

from types import SimpleNamespace

import pytest

from preflight import count_variants


def _allocator(name: str):
    def allocator() -> None:  # pragma: no cover - 只作为可调用对象
        return None

    allocator.__name__ = name
    return allocator


def _valid_config(**overrides) -> SimpleNamespace:
    values = {
        "GROUPS": [("g1", object(), ()), ("g2", object(), ())],
        "GRID_TOP_N": (1, 2, 3),
        "GRID_MIN_MOMENTUM": (None,),
        "GRID_CLUSTER_MAX_PER_GROUP": (0, 1),
        "GRID_REBALANCE_INTERVAL": (5, 10),
        "GRID_EXCLUDE_BONDS": (False,),
        "GRID_HOLD_OVERLAP": (False,),
        "WEIGHT_ALLOCATORS": (_allocator("equal"), _allocator("invvol")),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_count_variants_correct_math() -> None:
    config = _valid_config()

    result = count_variants(config)

    # 3 × 1 × 2 × 2 × 1 × 1 = 12 个 grid 组合，再乘 2 个权重分配器
    assert result["grid_combos"] == 12
    assert result["allocator_count"] == 2
    assert result["per_group"] == {"g1": 24, "g2": 24}
    assert result["total"] == 48
    assert result["defaulted_dims"] == []


def test_count_variants_defaults_optional_stock_dims() -> None:
    config = _valid_config()
    del config.GRID_CLUSTER_MAX_PER_GROUP
    del config.GRID_EXCLUDE_BONDS

    result = count_variants(config)

    # 缺少股票 runner 不使用的两个维度时按 1 处理
    assert result["grid_dims"]["GRID_CLUSTER_MAX_PER_GROUP"] == 1
    assert result["grid_dims"]["GRID_EXCLUDE_BONDS"] == 1
    assert set(result["defaulted_dims"]) == {
        "GRID_CLUSTER_MAX_PER_GROUP",
        "GRID_EXCLUDE_BONDS",
    }
    assert result["grid_combos"] == 3 * 1 * 2 * 1 * 1
    assert result["total"] == 6 * 2 * 2


def test_count_variants_missing_required_field_raises() -> None:
    config = _valid_config()
    del config.GRID_MIN_MOMENTUM

    with pytest.raises(ValueError, match="GRID_MIN_MOMENTUM"):
        count_variants(config)


def test_count_variants_empty_groups_raises() -> None:
    config = _valid_config(GROUPS=[])

    with pytest.raises(ValueError, match="GROUPS 为空"):
        count_variants(config)


def test_count_variants_empty_grid_dimension_raises() -> None:
    config = _valid_config(GRID_REBALANCE_INTERVAL=())

    with pytest.raises(ValueError, match="GRID_REBALANCE_INTERVAL"):
        count_variants(config)
