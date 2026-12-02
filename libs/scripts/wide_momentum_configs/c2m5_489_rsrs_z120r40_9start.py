"""C2.mean(5) × vol120 截尾 × RSRS(reg=40, z=120) 截尾 —— 489 代表池回测。

回测描述
--------
- 池子: ``ETF_INDEX_MAP`` 名称去重后的代表池（489 只）；``MIN_LISTING_DAYS=0``
  （有行情且因子可算即可交易）。引擎会按 stale 剔除末尾行情早于结束日的标的，
  实际 ``eligible_symbol_count`` 以 summary.json 为准。
- 排名因子: C2.mean(5) = ``MaxAdverseExcursion(40)`` → ``zscore(120)`` → 取负 →
  ``rolling_mean(5)``，输出列 ``MAE_40__zscore_120__neg__rolling_mean_5``；**越大越优先**。
- 过滤器 1（截面 rank）: ``Volatility(120)``（收盘价日收益 120 日标准差）剔除最低 30%。
- 过滤器 2（截面 rank）: ``RsrsFactor(regression_window=40, zscore_window=120,
  output="zscore")`` 剔除最低 X%，X ∈ {0%, 10%, 20%, 30%}；X=0% 即不过滤。
  两个过滤器是 AND 关系，按顺序作用在同一候选池上。
- 选股: 过滤后按 C2.mean(5) 降序取 Top 1 / 2 / 5。
- 调仓: 每 10 个交易日；信号日收盘出信号、次日开盘执行；``hold_overlap=True``
  （仍在 Top-N 内且已持有的标的不动，只把卖出释放的现金买新增标的）。
- 权重: 等权。
- 成本: 引擎固定单边 0.00025（买卖两侧各收一次）。
- 区间: 2020-01-02 → 2026-12-02（当前数据最近完整日）。
- 起点敏感性: 2020 年初 9 个连续交易日分别作起点（10 日调仓的 0~8 号相位）。

网格: 4 个 RSRS 截尾档 × 3 个 top_n = 12 变体/起点；9 个起点 = 共 108 条净值。

运行::

    .venv/bin/python libs/scripts/run_wide_momentum_custom.py \\
        --config libs.scripts.wide_momentum_configs.c2m5_489_rsrs_z120r40_9start
"""
from __future__ import annotations

from backtesting.wide_momentum_baseline import (
    RankFilter,
    equal_weight_allocator,
)
from factors.distribution_family import MaxAdverseExcursion
from factors.meta_factor import NegateFactor, TransformFactor
from factors.rsrs import RsrsFactor
from factors.volatility import Volatility


# ====================================================================
# 1. 因子定义
# ====================================================================
# C2 = negate(zscore(MAE_40))；C2.mean(5) = 其 5 日滚动均值（排名因子，越大越好）
mae_40 = MaxAdverseExcursion(window=40)
mae_zscore = TransformFactor(dependency=mae_40, transform="zscore", window=120)
c2_factor = NegateFactor(mae_zscore)
c2_mean5 = TransformFactor(dependency=c2_factor, transform="rolling_mean", window=5)

# 过滤器 1：120 日波动（收盘价日收益标准差，不年化；rank 不受年化常数影响）
vol120 = Volatility(window=120, annualize=False)

# 过滤器 2：RSRS 支撑/阻力相对强度（zscore 连续值，非离散 signal）
rsrs_z = RsrsFactor(
    regression_window=40,
    zscore_window=120,
    output="zscore",
)


# ====================================================================
# 2. 共享管道（过滤器用到的因子必须预计算；排名因子自动纳入）
# ====================================================================
SHARED_PIPELINE: tuple = (vol120, rsrs_z)


# ====================================================================
# 3. 过滤器定义
# ====================================================================
# 过滤器 1：剔除 120 日波动最低的 30%
VOL_TRIM_30 = RankFilter(
    factor=vol120,
    exclude_below_pct=0.30,
    name="vol120_trim_b30",
)


def _rsrs_trim(pct: float) -> RankFilter:
    """剔除 RSRS zscore 最低 pct 的标的。"""
    return RankFilter(
        factor=rsrs_z,
        exclude_below_pct=pct,
        name=f"rsrs_z120r40_trim_b{int(round(pct * 100))}",
    )


# X = 0% 档不加 RankFilter（等价于不过滤，避免在 rebalance_log 里留下无效过滤标签）
RSRS_TRIM_0: tuple = ()
RSRS_TRIM_10: tuple = (_rsrs_trim(0.10),)
RSRS_TRIM_20: tuple = (_rsrs_trim(0.20),)
RSRS_TRIM_30: tuple = (_rsrs_trim(0.30),)

NO_BUILTIN_FILTERS: tuple = ()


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
    ("rsrs_trim0", c2_mean5, NO_BUILTIN_FILTERS, (VOL_TRIM_30,) + RSRS_TRIM_0),
    ("rsrs_trim10", c2_mean5, NO_BUILTIN_FILTERS, (VOL_TRIM_30,) + RSRS_TRIM_10),
    ("rsrs_trim20", c2_mean5, NO_BUILTIN_FILTERS, (VOL_TRIM_30,) + RSRS_TRIM_20),
    ("rsrs_trim30", c2_mean5, NO_BUILTIN_FILTERS, (VOL_TRIM_30,) + RSRS_TRIM_30),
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
# 8. 权重分配器：等权
# ====================================================================
WEIGHT_ALLOCATORS: tuple = (equal_weight_allocator,)


# ====================================================================
# 9. 执行参数
# ====================================================================
OUTPUT_BASE_DIR: str = "data/backtest_results"

TITLE: str = "C2.mean(5) 489代表池 × vol120截尾30% × RSRS(z120,r40)截尾 — 起点敏感性"
BASENAME_TAG: str = "c2m5_489_rsrs_z120r40_9start"

# 单区间兜底（多起点模式下列表优先）
START_DATE: str = "2020-01-02"
# 数据最近完整日；若先更新了行情，把这里改成新的截止日即可，END_DATES 会自动跟随
# （不要填数据里尚不存在的日期，否则所有标会被判 stale）。
END_DATE: str = "2026-12-02"

# 9 个连续交易日作起点（2020 年最初 9 个交易日 = 10 日调仓的 0~8 号相位）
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
END_DATES: tuple[str, ...] = tuple(END_DATE for _ in START_DATES)

# 池子准入：0 自然日（引擎默认 1200）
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
