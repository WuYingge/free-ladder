from __future__ import annotations

import types

from smoke import build_smoke_module


def _allocator(name: str):
    def allocator() -> None:  # pragma: no cover - 只作为可调用对象
        return None

    allocator.__name__ = name
    return allocator


def _real_config() -> types.ModuleType:
    cfg = types.ModuleType("libs.scripts.wide_momentum_configs.real_cfg")
    cfg.GROUPS = [("g1", object(), (), ()), ("g2", object(), (), ())]
    cfg.GRID_TOP_N = (1, 2, 3)
    cfg.GRID_MIN_MOMENTUM = (None, 0.05)
    cfg.GRID_CLUSTER_MAX_PER_GROUP = (0, 2)
    cfg.GRID_REBALANCE_INTERVAL = (5, 10)
    cfg.GRID_EXCLUDE_BONDS = (False, True)
    cfg.GRID_HOLD_OVERLAP = (False, True)
    cfg.WEIGHT_ALLOCATORS = (_allocator("equal"), _allocator("invvol"))
    cfg.START_DATE = "2020-01-01"
    cfg.END_DATE = "2024-06-30"
    cfg.START_DATES = ("2020-01-01", "2021-01-01")
    cfg.END_DATES = ("2024-01-01", "2024-06-30")
    cfg.SYMBOLS = ("510300", "510500")
    cfg.OUTPUT_BASE_DIR = "/mnt/c/real"
    cfg.BASENAME_TAG = "real_tag"
    cfg.TITLE = "真实标题"
    cfg.MAX_WORKERS = 16
    cfg.CROSS_GROUP_PARALLEL = True
    cfg.EXTRA_FIELD = "keep-me"
    return cfg


def test_build_smoke_module_overrides() -> None:
    cfg = _real_config()

    smoke = build_smoke_module(
        cfg,
        symbols=["510300", "159915"],
        start_date="2024-03-02",
        end_date="2024-06-30",
        output_base_dir="/tmp/out/_smoke",
        basename_tag="smoke_real_20240101_120000",
        title="SMOKE — 真实标题",
    )

    # 基础字段
    assert smoke.SYMBOLS == ("510300", "159915")
    assert smoke.START_DATE == "2024-03-02"
    assert smoke.END_DATE == "2024-06-30"
    assert smoke.START_DATES is None
    assert smoke.END_DATES is None

    # grid 维度与分配器只取第一个值
    assert smoke.GRID_TOP_N == (1,)
    assert smoke.GRID_MIN_MOMENTUM == (None,)
    assert smoke.GRID_CLUSTER_MAX_PER_GROUP == (0,)
    assert smoke.GRID_REBALANCE_INTERVAL == (5,)
    assert smoke.GRID_EXCLUDE_BONDS == (False,)
    assert smoke.GRID_HOLD_OVERLAP == (False,)
    assert smoke.WEIGHT_ALLOCATORS == (cfg.WEIGHT_ALLOCATORS[0],)

    # 输出、并发与标题
    assert smoke.OUTPUT_BASE_DIR == "/tmp/out/_smoke"
    assert smoke.BASENAME_TAG == "smoke_real_20240101_120000"
    assert smoke.TITLE == "SMOKE — 真实标题"
    assert smoke.MAX_WORKERS == 1
    assert smoke.CROSS_GROUP_PARALLEL is False

    # 其余公开属性原样复制，且不污染真实配置
    assert smoke.EXTRA_FIELD == "keep-me"
    # 默认只保留第一组，避免冒烟跑成完整实验
    assert smoke.GROUPS == (cfg.GROUPS[0],)
    assert cfg.GRID_TOP_N == (1, 2, 3)
    assert cfg.SYMBOLS == ("510300", "510500")
    assert smoke is not cfg


def test_build_smoke_module_groups_limit() -> None:
    cfg = _real_config()

    smoke_all = build_smoke_module(
        cfg,
        symbols=["510300"],
        start_date="2024-03-02",
        end_date="2024-06-30",
        output_base_dir="/tmp/out/_smoke",
        basename_tag="tag",
        groups_limit=0,
    )
    assert smoke_all.GROUPS == cfg.GROUPS

    smoke_one = build_smoke_module(
        cfg,
        symbols=["510300"],
        start_date="2024-03-02",
        end_date="2024-06-30",
        output_base_dir="/tmp/out/_smoke",
        basename_tag="tag",
        groups_limit=1,
    )
    assert len(smoke_one.GROUPS) == 1


def test_build_smoke_module_generates_name_and_default_title() -> None:
    cfg = _real_config()

    smoke = build_smoke_module(
        cfg,
        symbols=["510300"],
        start_date="2024-03-02",
        end_date="2024-06-30",
        output_base_dir="/tmp/out/_smoke",
        basename_tag="tag",
    )

    assert smoke.__name__ == "_xs_smoke_real_cfg"
    assert smoke.TITLE.startswith("SMOKE — ")


def test_build_smoke_module_tolerates_missing_optional_dims() -> None:
    cfg = _real_config()
    del cfg.GRID_CLUSTER_MAX_PER_GROUP
    del cfg.GRID_EXCLUDE_BONDS

    smoke = build_smoke_module(
        cfg,
        symbols=["510300"],
        start_date="2024-03-02",
        end_date="2024-06-30",
        output_base_dir="/tmp/out/_smoke",
        basename_tag="tag",
    )

    assert not hasattr(smoke, "GRID_CLUSTER_MAX_PER_GROUP")
    assert not hasattr(smoke, "GRID_EXCLUDE_BONDS")
