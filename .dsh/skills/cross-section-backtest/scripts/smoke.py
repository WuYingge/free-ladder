#!/usr/bin/env python3
"""用小标的池 + 短区间对回测配置做冒烟测试，确认整条链路能跑通。

实现方式：不修改真实配置文件，而是在进程内构造一个合成配置模块
（``types.ModuleType``），复制真实配置的全部公开属性后覆盖关键字段，
注册进 ``sys.modules``，再调用对应 runner 的 ``main(合成模块名)``。

覆盖内容：

- ``SYMBOLS``：``--symbols`` 指定，或配置前 5 只，再否则 provider 前 5 只；
- ``START_DATE``：``END_DATE`` 往前推 ``--days`` 个自然日；``END_DATE`` 不变；
- 各 ``GRID_*`` 取第一个值、``WEIGHT_ALLOCATORS`` 取第一个；
- ``GROUPS`` 只保留前 ``--groups`` 组（默认 1 组），避免冒烟跑成完整实验；
- ``OUTPUT_BASE_DIR`` → ``<output-root>/_smoke``；
- ``BASENAME_TAG`` → ``<tag>_<时间戳>``，避免污染真实实验目录；
- ``MAX_WORKERS=1``、``CROSS_GROUP_PARALLEL=False``；
- ``START_DATES`` / ``END_DATES`` 置 None。

注意：因子在完整历史上预计算，``START_DATE`` 只影响回测窗口；因此短区间不会
让长窗口因子失效（但准备阶段仍可能因标的不足而空结果）。

用法::

    # 用配置自带 SYMBOLS 的前 5 只跑 250 个自然日
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/smoke.py \\
        --config libs.scripts.wide_momentum_configs.c2_atr_rank_filter

    # 指定 3 只 ETF、120 个自然日
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/smoke.py \\
        --config libs.scripts.wide_momentum_configs.c2_atr_rank_filter \\
        --symbols 510300,510500,159915 --days 120

    # 股票配置
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/smoke.py \\
        --config libs.scripts.stock_momentum_configs.stock_template --kind stock

默认输出到 ``data/backtest_results/_smoke/``，跑完打印实际输出目录并断言至少
产出一个 ``summary.csv``。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import importlib.util
import multiprocessing
import sys
import types
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

# 与 preflight 保持一致：股票配置可能没有的两个 grid 维度
GRID_FIELDS: tuple[str, ...] = (
    "GRID_TOP_N",
    "GRID_MIN_MOMENTUM",
    "GRID_CLUSTER_MAX_PER_GROUP",
    "GRID_REBALANCE_INTERVAL",
    "GRID_EXCLUDE_BONDS",
    "GRID_HOLD_OVERLAP",
)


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
    """把仓库根与 libs/ 放进 sys.path。"""
    for entry in (repo_root / "libs", repo_root):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)


# ---------------------------------------------------------------------------
# 合成配置模块（纯函数，便于测试）
# ---------------------------------------------------------------------------
def build_smoke_module(
    cfg: types.ModuleType,
    *,
    symbols: Sequence[str],
    start_date: str,
    end_date: str,
    output_base_dir: str | Path,
    basename_tag: str,
    title: str | None = None,
    groups_limit: int = 1,
) -> types.ModuleType:
    """基于真实配置构造冒烟用合成模块。

    复制真实配置的所有公开属性，再覆盖冒烟需要的字段。不会修改入参 ``cfg``。
    ``groups_limit > 0`` 时只保留前 N 组（默认 1 组），避免冒烟跑成完整实验。
    """
    source_name = getattr(cfg, "__name__", "smoke_config")
    module_name = f"_xs_smoke_{source_name.rsplit('.', 1)[-1]}"
    smoke = types.ModuleType(module_name)

    # 复制全部公开属性（含 factor 对象、GROUP 定义等）
    for name, value in vars(cfg).items():
        if name.startswith("_"):
            continue
        setattr(smoke, name, value)

    # 标的与区间
    smoke.SYMBOLS = tuple(str(symbol) for symbol in symbols)
    smoke.START_DATE = start_date
    smoke.END_DATE = end_date
    smoke.START_DATES = None
    smoke.END_DATES = None

    # 每个 grid 维度只保留第一个值；缺失维度跳过
    for field in GRID_FIELDS:
        values = getattr(cfg, field, None)
        if values:
            setattr(smoke, field, (values[0],))

    allocators = getattr(cfg, "WEIGHT_ALLOCATORS", None)
    if allocators:
        smoke.WEIGHT_ALLOCATORS = (allocators[0],)

    # 只保留前 N 组，避免冒烟跑成完整实验
    groups = getattr(smoke, "GROUPS", None)
    if groups and groups_limit > 0:
        smoke.GROUPS = tuple(groups[:groups_limit])

    # 输出与并发
    smoke.OUTPUT_BASE_DIR = str(output_base_dir)
    smoke.BASENAME_TAG = basename_tag
    smoke.TITLE = title or f"SMOKE — {getattr(cfg, 'TITLE', source_name)}"
    smoke.MAX_WORKERS = 1
    smoke.CROSS_GROUP_PARALLEL = False
    return smoke


# ---------------------------------------------------------------------------
# 标的解析
# ---------------------------------------------------------------------------
def resolve_symbols(
    cfg: types.ModuleType, explicit: str | None, kind: str, limit: int = 5
) -> tuple[list[str], str]:
    """按「命令行 → 配置 SYMBOLS → provider」顺序取前 ``limit`` 只。"""
    if explicit:
        symbols = [s.strip() for s in explicit.split(",") if s.strip()]
        return symbols, "命令行 --symbols"

    configured = getattr(cfg, "SYMBOLS", None)
    if configured:
        return [str(s) for s in configured][:limit], "配置 SYMBOLS"

    if kind == "stock":
        from data_manager.providers.stock_list_provider import STOCK_LIST

        return [str(s) for s in STOCK_LIST.get_all_symbol()][:limit], "STOCK_LIST"
    from data_manager.providers.etf_index_map_provider import ETF_INDEX_MAP

    return [str(s) for s in ETF_INDEX_MAP.get_all_symbols()][:limit], "ETF_INDEX_MAP"


# ---------------------------------------------------------------------------
# 运行
# ---------------------------------------------------------------------------
def load_runner(repo_root: Path, kind: str) -> types.ModuleType:
    """按文件路径加载对应 runner（libs/scripts 不是常规包）。"""
    filename = (
        "run_stock_momentum_custom.py" if kind == "stock" else "run_wide_momentum_custom.py"
    )
    runner_path = repo_root / "libs" / "scripts" / filename
    if not runner_path.is_file():
        raise FileNotFoundError(f"找不到 runner: {runner_path}")
    spec = importlib.util.spec_from_file_location(
        f"_xs_smoke_runner_{kind}", runner_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 runner: {runner_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def multiprocessing_available() -> bool:
    """检测当前环境能否创建 multiprocessing 信号量（受限沙箱里常常不行）。"""
    try:
        context = multiprocessing.get_context("fork")
        lock = context.Lock()
        lock.acquire()
        lock.release()
        return True
    except Exception:
        return False


def enable_serial_executor() -> type:
    """把 ProcessPoolExecutor 替换成串行执行器，仅用于无法创建信号量的沙箱。

    runner 的 prepare 阶段在 import 时引用的是 ``concurrent.futures`` 模块属性，
    因此这里替换模块属性即可；冒烟配置本身已关闭跨组并行。
    """
    from concurrent.futures import Future

    class _SerialProcessPoolExecutor:
        def __init__(self, max_workers: int | None = None, **_: Any) -> None:
            self.max_workers = max_workers

        def __enter__(self) -> "_SerialProcessPoolExecutor":
            return self

        def __exit__(self, *exc_info: Any) -> bool:
            return False

        def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Future:
            future: Future = Future()
            try:
                future.set_result(fn(*args, **kwargs))
            except BaseException as exc:  # noqa: BLE001 - 交给 as_completed 抛出
                future.set_exception(exc)
            return future

        def shutdown(self, wait: bool = True, **_: Any) -> None:
            return None

    concurrent.futures.ProcessPoolExecutor = _SerialProcessPoolExecutor  # type: ignore[assignment]
    return _SerialProcessPoolExecutor


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="截面组合回测冒烟测试（小池子 + 短区间）。",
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
    parser.add_argument(
        "--symbols",
        help="逗号分隔的标的列表；默认配置 SYMBOLS 前 5 只，再否则 provider 前 5 只",
    )
    parser.add_argument(
        "--days", type=int, default=250, help="回测窗口自然日数，默认 250"
    )
    parser.add_argument(
        "--groups", type=int, default=1, help="只跑配置里前 N 组，默认 1（0=全部）"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/backtest_results"),
        help="输出根目录，默认 data/backtest_results（实际写入其下 _smoke/）",
    )
    parser.add_argument(
        "--basename-tag",
        help="输出标签；默认 smoke_<原配置 BASENAME_TAG>，总会追加时间戳",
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
    prepare_sys_path(repo_root)
    importlib.invalidate_caches()

    kind = args.kind or (
        "stock" if "stock_momentum_configs" in args.config else "etf"
    )

    cfg = importlib.import_module(args.config)

    symbols, symbol_source = resolve_symbols(cfg, args.symbols, kind)
    if not symbols:
        print("❌ 没有可用的标的，请用 --symbols 指定。")
        return 1
    if len(symbols) < 5:
        print(f"⚠️  仅 {len(symbols)} 只标的（少于 5 只），继续执行。")

    end_date = str(cfg.END_DATE)
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    start_date = (end_dt - timedelta(days=max(1, args.days))).strftime("%Y-%m-%d")

    original_tag = getattr(cfg, "BASENAME_TAG", "") or args.config.rsplit(".", 1)[-1]
    tag = args.basename_tag or f"smoke_{original_tag}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    smoke_tag = f"{tag}_{timestamp}"

    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    smoke_root = (output_root / "_smoke").resolve()
    smoke_cfg = build_smoke_module(
        cfg,
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        output_base_dir=smoke_root,
        basename_tag=smoke_tag,
        title=f"SMOKE — {getattr(cfg, 'TITLE', original_tag)}",
        groups_limit=max(0, args.groups),
    )
    sys.modules[smoke_cfg.__name__] = smoke_cfg

    print("=" * 72)
    print(f"冒烟配置: {args.config} ({kind})")
    print(f"标的:     {len(symbols)} 只（{symbol_source}）: {','.join(symbols)}")
    print(f"区间:     {start_date} ~ {end_date}（{args.days} 自然日）")
    print(f"组数:     {len(smoke_cfg.GROUPS)}")
    print(f"输出根:   {smoke_root}")
    print(f"标签:     {smoke_tag}")
    print("=" * 72)

    runner = load_runner(repo_root, kind)
    if not multiprocessing_available():
        print("⚠️  当前环境无法创建 multiprocessing 信号量，改用串行执行。")
        serial_executor = enable_serial_executor()
        # runner 在 import 时直接绑定了 ProcessPoolExecutor，需要单独替换
        runner.ProcessPoolExecutor = serial_executor  # type: ignore[attr-defined]
    runner.main(smoke_cfg.__name__)

    # 找到实际输出目录：runner 会在 OUTPUT_BASE_DIR 下再拼 wide_momentum_* 目录
    output_dirs = sorted(
        {
            path.parent.parent.parent
            for path in smoke_root.glob(f"**/*{smoke_tag}*/**/summary.csv")
        }
    )
    summaries = sorted(smoke_root.glob(f"**/*{smoke_tag}*/**/summary.csv"))
    print("=" * 72)
    if output_dirs:
        for output_dir in output_dirs:
            print(f"输出目录: {output_dir}")
    else:
        print(f"输出目录: {smoke_root}（未匹配到带标签的子目录）")

    if not summaries:
        print("❌ 未找到任何 summary.csv，冒烟失败。")
        return 1

    print(f"✅ 冒烟通过，共找到 {len(summaries)} 个 summary.csv。")
    for summary in summaries[:5]:
        print(f"   - {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
