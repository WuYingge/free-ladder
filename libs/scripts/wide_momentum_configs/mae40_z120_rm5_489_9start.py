"""C2.mean(5) 在 489 代表池上的「起点敏感性」回测配置。

回测描述
--------
- 池子: ``ETF_INDEX_MAP`` 名称去重后的代表池（489 只）；``MIN_LISTING_DAYS=0``
  （有行情且因子可算即可交易，与 notebooks/wide_momentum_c2_rank_filter_screening.ipynb 一致）。
  注意 ``512390``/``560650`` 末尾行情早于结束日，引擎会按 stale 整体剔除，
  因此实际 ``eligible_symbol_count`` 约 487（交付时以 summary.json 为准）。
- 因子: ``(-MAE(40).zscore(120)).mean(5)``，即
  ``MaxAdverseExcursion(40)`` → ``zscore(120)`` → 取负 → ``rolling_mean(5)``，
  输出列 ``MAE_40__zscore_120__neg__rolling_mean_5``；**越大越优先**。
- 过滤: ``Volatility(120)``（收盘价日收益 120 日标准差）横截面 rank：
  剔除最低 30%；两组分别再剔除最高 10% / 最高 0%。
- 选股: 过滤后按因子降序取 Top 1 / 2 / 5。
- 调仓: 每 10 个交易日；信号日收盘出信号、次日开盘执行；``hold_overlap=True``
  （仍在 Top-N 内且已持有的标的不动，只把卖出释放的现金买新增标的）。
- 权重: 反波动率加权，weight ∝ 1/Volatility_20（归一化）。
- 成本: 单边 0.00025（引擎默认，买卖两侧各收一次）。
- 区间: 2020-01-02 → 2026-11-04（当前数据最近共同完整日；数据更新后改 ``END_DATE`` 即可）。
- 起点敏感性: 2020 年最初 9 个交易日分别作起点（10 日调仓的 0~8 号相位）。

网格: 2 组过滤 × 3 个 top_n = 6 变体/起点；9 个起点 = 共 54 条净值。

运行::

    .venv/bin/python libs/scripts/run_wide_momentum_custom.py \\
        --config libs.scripts.wide_momentum_configs.mae40_z120_rm5_489_9start

依赖: ``run_wide_momentum_custom.py`` 已支持配置项 ``MIN_LISTING_DAYS``（缺省仍为 1200）。
"""
from __future__ import annotations

# ====================================================================
# 0. 通用导入
# ====================================================================
from backtesting.wide_momentum_baseline import (
    RankFilter,
    make_factor_weighted_allocator,
)
from factors.distribution_family import MaxAdverseExcursion
from factors.meta_factor import NegateFactor, TransformFactor
from factors.volatility import Volatility


# ====================================================================
# 1. 因子定义
# ====================================================================
# C2 = negate(zscore(MAE_40))；C2.mean(5) = 其 5 日滚动均值（排名因子）
mae_40 = MaxAdverseExcursion(window=40)
mae_zscore = TransformFactor(dependency=mae_40, transform="zscore", window=120)
c2_factor = NegateFactor(mae_zscore)
c2_mean5 = TransformFactor(dependency=c2_factor, transform="rolling_mean", window=5)

vol120 = Volatility(window=120, annualize=False)   # 过滤因子
vol20 = Volatility(window=20, annualize=False)     # 反波动率加权因子


# ====================================================================
# 2. 共享管道（过滤器/权重所用的因子必须预计算）
# ====================================================================
SHARED_PIPELINE: tuple = (vol120, vol20)


# ====================================================================
# 3. 过滤器（横截面 RankFilter）
# ====================================================================
# 先剔除 vol120 rank 最低的 30%；再分两组：剔除最高 10% / 不剔除最高
FILTER_TRIM_10: tuple[RankFilter, ...] = (
    RankFilter(
        factor=vol120,
        exclude_below_pct=0.30,
        exclude_above_pct=0.10,
        name="vol120_trim_b30_a10",
    ),
)
FILTER_TRIM_0: tuple[RankFilter, ...] = (
    RankFilter(
        factor=vol120,
        exclude_below_pct=0.30,
        exclude_above_pct=0.00,
        name="vol120_trim_b30_a0",
    ),
)
NO_FILTERS: tuple = ()


# ====================================================================
# 4. 止损/止盈：不启用
# ====================================================================
SHARED_STOP_RULES: tuple = ()


# ====================================================================
# 5. ICIR 动态选因子：不启用（单因子策略）
# ====================================================================
RANKING_FACTOR_CANDIDATES: tuple = ()
IC_WINDOW: int = 120
IC_SELECTION_MODE: str = "icir"


# ====================================================================
# 6. 组定义：(label, 排名因子, 硬过滤器, 横截面过滤器)
# ====================================================================
GROUPS: list[tuple] = [
    ("volTrim30_a10", c2_mean5, NO_FILTERS, FILTER_TRIM_10),
    ("volTrim30_a0", c2_mean5, NO_FILTERS, FILTER_TRIM_0),
]


# ====================================================================
# 7. Grid Search（单值 = 不扫描）
# ====================================================================
GRID_TOP_N: tuple[int, ...] = (1, 2, 5)
GRID_MIN_MOMENTUM: tuple = (None,)
GRID_CLUSTER_MAX_PER_GROUP: tuple[int, ...] = (0,)
GRID_REBALANCE_INTERVAL: tuple[int, ...] = (10,)
GRID_EXCLUDE_BONDS: tuple[bool, ...] = (False,)
GRID_HOLD_OVERLAP: tuple[bool, ...] = (True,)


# ====================================================================
# 8. 权重分配器：反波动率加权（1/Volatility_20）
# ====================================================================
alloc_inv_vol = make_factor_weighted_allocator(
    vol20.get_output_name(), inverse=True
)
# 覆盖默认名，避免输出目录名里出现 "/" 等字符
alloc_inv_vol.__name__ = "invvol"

WEIGHT_ALLOCATORS: tuple = (alloc_inv_vol,)


# ====================================================================
# 9. 执行参数
# ====================================================================
OUTPUT_BASE_DIR: str = "data/backtest_results"

TITLE: str = "C2.mean(5) 489代表池 起点敏感性回测"
BASENAME_TAG: str = "c2m5_489_9start"

# 单区间兜底（多起点模式下列表优先）
START_DATE: str = "2020-01-02"
# 数据最近共同完整日（当前数据截至 2026-11-04）。
# 若先更新了行情，把这里改成新的截止日即可，END_DATES 会自动跟随。
# 注意：不要填数据里尚不存在的日期——所有标的会被判 stale，prepare 直接报错。
END_DATE: str = "2026-11-04"

# 9 个连续交易日作起点（2020 年最初 9 个交易日）
START_DATES: tuple[str, ...] = (
    "2020-01-02",
    "2020-01-03",
    "2020-01-06",
    "2020-01-07",
    "2020-01-08",
    "2020-01-09",
    "2020-01-10",
    "2020-01-13",
    "2020-01-14",
)
# 每个起点同一结束日（由 END_DATE 派生，跟随 END_DATE 改动）
END_DATES: tuple[str, ...] = tuple(END_DATE for _ in START_DATES)

# 池子准入：0 自然日（引擎默认 1200；runner 已支持用配置项覆盖）
MIN_LISTING_DAYS: int = 0

# 标的池：None = ETF_INDEX_MAP（489 只，名称去重后的代表池）
SYMBOLS: tuple[str, ...] | None = None

# 起始资金（只影响金额刻度，不影响收益率指标）
CASH: float = 1_000_000

# 并发：None = 自动（CPU 核数）
MAX_WORKERS: int | None = None
CROSS_GROUP_PARALLEL: bool = True

# 分段统计：按年
PERIOD_FREQ: str | None = "YE"
CUSTOM_PERIODS: tuple[tuple[str, str], ...] | None = None
