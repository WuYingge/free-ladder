#!/usr/bin/env python3
"""跑前预检：确认截面组合回测配置能导入、变体数不超预算、数据与输出目录可用。

检查项：

- 配置模块能否 import；
- ``GROUPS`` 数量；
- 各 grid 维度长度、总变体数（各组 grid 笛卡尔积之和 × 权重分配器数量）；
- 变体数是否超 ``--max-variants`` 预算；
- 标的池规模（``SYMBOLS`` 优先，否则 provider 全量）；
- 抽查 ``--sample`` 只标的的最后交易日（min/max）与缺失数量；
- ``OUTPUT_BASE_DIR`` 是否存在/可写；
- ``START_DATES`` / ``END_DATES`` 数量是否一致。

用法::

    # ETF 配置，默认抽查 20 只标的
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/preflight.py \\
        --config libs.scripts.wide_momentum_configs.c2_atr_rank_filter

    # 数据加载慢时只抽查 3 只，并检查 60 个变体的预算
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/preflight.py \\
        --config libs.scripts.wide_momentum_configs.c2_atr_rank_filter \\
        --sample 3 --max-variants 60

    # 股票配置（--kind 也可按模块名自动推断）
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/preflight.py \\
        --config libs.scripts.stock_momentum_configs.<name> --kind stock

退出码：检查结果为 ❌ 时返回 1，否则返回 0。
"""
from __future__ import annotations

import argparse
import importlib
import math
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import pandas as pd

# ETF runner 的 grid 维度；股票 runner 没有 cluster/exclude，缺失时按单值 1 处理。
REQUIRED_GRID_FIELDS: tuple[str, ...] = (
    "GRID_TOP_N",
    "GRID_MIN_MOMENTUM",
    "GRID_REBALANCE_INTERVAL",
    "GRID_HOLD_OVERLAP",
)
OPTIONAL_GRID_FIELDS: tuple[str, ...] = (
    "GRID_CLUSTER_MAX_PER_GROUP",
    "GRID_EXCLUDE_BONDS",
)
GRID_FIELDS: tuple[str, ...] = REQUIRED_GRID_FIELDS + OPTIONAL_GRID_FIELDS
_REQUIRED_FIELDS: tuple[str, ...] = (
    "GROUPS",
    "WEIGHT_ALLOCATORS",
) + REQUIRED_GRID_FIELDS


# ---------------------------------------------------------------------------
# 仓库与配置
# ---------------------------------------------------------------------------
def find_repo_root(start: Path | None = None) -> Path:
    """从脚本位置向上找到含 pyproject.toml 的仓库根目录。"""
    path = (start or Path(__file__)).resolve()
    if path.is_file():
        path = path.parent
    for candidate in (path, *path.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return path


def prepare_sys_path(repo_root: Path) -> None:
    """把仓库根与 libs/ 放进 sys.path（与 runner 一致）。"""
    for entry in (repo_root / "libs", repo_root):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)


def import_config(module_path: str, repo_root: Path) -> ModuleType:
    """导入配置模块。"""
    prepare_sys_path(repo_root)
    importlib.invalidate_caches()
    return importlib.import_module(module_path)


def _group_label(group: Any) -> str:
    """兼容 GROUPS 元素为 tuple 或带 label 的对象。"""
    if isinstance(group, (tuple, list)) and group:
        return str(group[0])
    return getattr(group, "label", repr(group))


def count_variants(module: Any) -> dict[str, Any]:
    """计算每个组的 grid 变体数与总变体数（纯函数，便于测试）。

    变体数 = 各 grid 维度长度的笛卡尔积 × ``WEIGHT_ALLOCATORS`` 数量。
    返回 ``{"per_group": {label: 变体数}, "grid_combos": int,
    "allocator_count": int, "total": int}``。

    缺少必需字段或字段为空时抛 ``ValueError``。
    """
    missing = [name for name in _REQUIRED_FIELDS if not hasattr(module, name)]
    if missing:
        raise ValueError(f"配置缺少字段: {', '.join(missing)}")

    groups = list(module.GROUPS)
    if not groups:
        raise ValueError("配置 GROUPS 为空")

    grid_dims: dict[str, int] = {}
    defaulted_dims: list[str] = []
    for field in GRID_FIELDS:
        if not hasattr(module, field):
            defaulted_dims.append(field)
            grid_dims[field] = 1
            continue
        values = getattr(module, field)
        try:
            length = len(values)
        except TypeError as exc:
            raise ValueError(f"{field} 不是可迭代序列") from exc
        if length == 0:
            raise ValueError(f"{field} 为空，无法生成变体")
        grid_dims[field] = length

    allocator_count = len(module.WEIGHT_ALLOCATORS)
    if allocator_count == 0:
        raise ValueError("WEIGHT_ALLOCATORS 为空")

    grid_combos = math.prod(grid_dims.values())
    per_group = {
        _group_label(group): grid_combos * allocator_count for group in groups
    }
    return {
        "per_group": per_group,
        "grid_dims": grid_dims,
        "defaulted_dims": defaulted_dims,
        "grid_combos": grid_combos,
        "allocator_count": allocator_count,
        "total": sum(per_group.values()),
    }


# ---------------------------------------------------------------------------
# 数据与路径检查
# ---------------------------------------------------------------------------
def resolve_universe(module: ModuleType, kind: str) -> tuple[list[str], str]:
    """返回 (标的列表, 来源说明)：配置 SYMBOLS 优先，否则 provider 全量。"""
    configured = getattr(module, "SYMBOLS", None)
    if configured:
        return [str(symbol) for symbol in configured], "配置 SYMBOLS"

    if kind == "stock":
        from data_manager.providers.stock_list_provider import STOCK_LIST

        return [str(s) for s in STOCK_LIST.get_all_symbol()], "STOCK_LIST"

    from data_manager.providers.etf_index_map_provider import ETF_INDEX_MAP

    return [str(s) for s in ETF_INDEX_MAP.get_all_symbols()], "ETF_INDEX_MAP"


def _last_trade_date(data: Any) -> str | None:
    """从 EtfData / StockDailyData 取最后交易日。"""
    frame = getattr(data, "data", None)
    if frame is None or len(frame) == 0:
        return None
    if "date" in frame.columns:
        series = frame["date"]
    else:
        series = frame.index
    try:
        parsed = pd.to_datetime(series, errors="coerce").dropna()
    except Exception:
        return None
    if len(parsed) == 0:
        return None
    return pd.Timestamp(parsed.max()).date().isoformat()


def inspect_symbols(symbols: Sequence[str], kind: str) -> dict[str, Any]:
    """抽查若干标的，统计最后交易日范围与缺失数量。"""
    if kind == "stock":
        from data_manager.stock_data_manager import get_stock_data_by_symbol as loader
    else:
        from data_manager.etf_data_manager import get_etf_data_by_symbol as loader

    last_dates: list[str] = []
    missing = 0
    errors: list[str] = []
    for symbol in symbols:
        try:
            data = loader(symbol)
        except FileNotFoundError:
            missing += 1
            continue
        except Exception as exc:  # 数据文件损坏等
            missing += 1
            errors.append(f"{symbol}: {exc}")
            continue
        last_date = _last_trade_date(data)
        if last_date is None:
            missing += 1
        else:
            last_dates.append(last_date)

    return {
        "checked": len(symbols),
        "missing": missing,
        "last_min": min(last_dates) if last_dates else None,
        "last_max": max(last_dates) if last_dates else None,
        "errors": errors,
    }


def check_output_base(path_text: str) -> dict[str, Any]:
    """检查输出目录是否存在、是否可写（不存在时检查最近的存在父目录）。"""
    path = Path(path_text).expanduser()
    exists = path.exists()
    if exists:
        writable = path.is_dir() and os.access(path, os.W_OK)
        return {"path": path, "exists": True, "writable": writable}
    parent = path
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    writable = parent.is_dir() and os.access(parent, os.W_OK)
    return {"path": path, "exists": False, "writable": writable, "parent": parent}


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def _report(status: str, title: str, detail: str = "") -> bool:
    """打印一行检查结果，返回是否通过（❌ 为不通过）。"""
    suffix = f"  {detail}" if detail else ""
    print(f"{status} {title}{suffix}")
    return status != "❌"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="截面组合回测跑前预检。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        required=True,
        help="配置模块路径，如 libs.scripts.wide_momentum_configs.c2_atr_rank_filter",
    )
    parser.add_argument(
        "--kind",
        choices=("etf", "stock"),
        help="回测品种；缺省时按模块名是否含 stock_momentum_configs 推断",
    )
    parser.add_argument("--sample", type=int, default=20, help="抽查标的数，默认 20")
    parser.add_argument(
        "--max-variants",
        type=int,
        default=0,
        help="变体数预算；0=不检查，>0 时超出预算报错并 exit 1",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        help="仓库根目录；默认从脚本位置向上查找 pyproject.toml",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo_root = (args.repo_root or find_repo_root()).expanduser().resolve()
    kind = args.kind or (
        "stock" if "stock_momentum_configs" in args.config else "etf"
    )

    passed = True
    print(f"仓库根: {repo_root}")
    print(f"配置:   {args.config}  (kind={kind})")
    print("-" * 72)

    # 1. 配置导入
    try:
        cfg = import_config(args.config, repo_root)
    except Exception as exc:
        _report("❌", "配置导入", f"{type(exc).__name__}: {exc}")
        print("-" * 72)
        print("总结: 配置无法导入，后续检查跳过。")
        return 1
    passed &= _report("✅", "配置导入")

    # 2. GROUPS 与变体数
    group_count = len(getattr(cfg, "GROUPS", []) or [])
    passed &= _report(
        "✅" if group_count > 0 else "❌",
        "GROUPS 数量",
        f"{group_count} 组",
    )

    try:
        variants = count_variants(cfg)
    except ValueError as exc:
        passed &= _report("❌", "变体数计算", str(exc))
        variants = None
    else:
        dims = ", ".join(f"{k}={v}" for k, v in variants["grid_dims"].items())
        if variants["defaulted_dims"]:
            dims += "（缺省按 1: " + ", ".join(variants["defaulted_dims"]) + "）"
        passed &= _report("✅", "grid 维度", dims)
        passed &= _report(
            "✅",
            "权重分配器",
            f"{variants['allocator_count']} 个",
        )
        passed &= _report(
            "✅",
            "总变体数",
            f"{variants['total']}（每组 grid {variants['grid_combos']} × 分配器 "
            f"{variants['allocator_count']}）",
        )

        # 3. 预算
        if args.max_variants > 0:
            if variants["total"] > args.max_variants:
                passed &= _report(
                    "❌",
                    "变体预算",
                    f"{variants['total']} > {args.max_variants}（单次实验超预算，"
                    "建议拆批次或提高 --max-variants）",
                )
            else:
                passed &= _report(
                    "✅",
                    "变体预算",
                    f"{variants['total']} <= {args.max_variants}",
                )
        else:
            _report("⚠️", "变体预算", "未检查（--max-variants 0）")

    # 4. 标的池
    try:
        symbols, source = resolve_universe(cfg, kind)
    except Exception as exc:
        passed &= _report("❌", "标的池", f"{type(exc).__name__}: {exc}")
        symbols = []
    else:
        passed &= _report(
            "✅" if symbols else "❌",
            "标的池规模",
            f"{len(symbols)} 只（{source}）",
        )

    # 5. 抽查数据
    sample = max(0, args.sample)
    if symbols and sample > 0:
        subset = symbols[:sample]
        try:
            stats = inspect_symbols(subset, kind)
        except Exception as exc:
            passed &= _report("❌", "抽查数据", f"{type(exc).__name__}: {exc}")
        else:
            detail = (
                f"{stats['checked']} 只, 缺失 {stats['missing']}, "
                f"最后交易日 {stats['last_min']} ~ {stats['last_max']}"
            )
            status = "✅" if stats["missing"] == 0 else "⚠️"
            passed &= _report(status, "抽查数据", detail)
            for error in stats["errors"][:3]:
                print(f"      ! {error}")
    elif symbols:
        _report("⚠️", "抽查数据", "已跳过（--sample 0）")

    # 6. 输出目录
    output_base = getattr(cfg, "OUTPUT_BASE_DIR", None)
    if not output_base:
        passed &= _report("❌", "OUTPUT_BASE_DIR", "未配置")
    else:
        info = check_output_base(str(output_base))
        if info["exists"] and info["writable"]:
            passed &= _report("✅", "输出目录", f"{info['path']}（存在且可写）")
        elif info["exists"] and not info["writable"]:
            passed &= _report("❌", "输出目录", f"{info['path']}（存在但不可写）")
        elif info["writable"]:
            _report(
                "⚠️",
                "输出目录",
                f"{info['path']}（不存在，运行时会自动创建；父目录可写）",
            )
        else:
            passed &= _report(
                "❌",
                "输出目录",
                f"{info['path']}（不存在且父目录不可写）",
            )

    # 7. 多日期数量一致性
    start_dates = getattr(cfg, "START_DATES", None)
    end_dates = getattr(cfg, "END_DATES", None)
    if start_dates or end_dates:
        if start_dates and end_dates and len(start_dates) == len(end_dates):
            passed &= _report(
                "✅", "多日期区间", f"{len(start_dates)} 组 START_DATES/END_DATES"
            )
        else:
            passed &= _report(
                "❌",
                "多日期区间",
                f"START_DATES={len(start_dates or ())} vs "
                f"END_DATES={len(end_dates or ())}，数量不一致",
            )
    else:
        _report("✅", "多日期区间", "未启用（使用单区间 START_DATE/END_DATE）")

    print("-" * 72)
    if passed:
        print("总结: ✅ 预检通过。")
        return 0
    print("总结: ❌ 预检未通过，请先修复上面的 ❌ 项。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
