"""C2.mean(5) × vol120 截尾 × DownsideVolatility(5)/DownsideVolatility(20) < 1 —— 489 代表池回测。

回测描述
--------
- 池子: ``ETF_INDEX_MAP`` 名称去重后的代表池（489 只）；``MIN_LISTING_DAYS=0``
  （有行情且因子可算即可交易）。引擎会按 stale 剔除末尾行情早于结束日的标的，
  实际 ``eligible_symbol_count`` 以 summary.json 为准。
- 排名因子: C2.mean(5) = ``MaxAdverseExcursion(40)`` → ``zscore(120)`` → 取负 →
  ``rolling_mean(5)``，输出列 ``MAE_40__zscore_120__neg__rolling_mean_5``；**越大越优先**。
- 过滤器 1（截面 rank）: ``Volatility(120)``（收盘价日收益 120 日标准差，不年化）
  剔除最低 30%。
- 过滤器 2（硬阈值）: ``DownsideVolatility(5) / DownsideVolatility(20) < 1.0``。
  比值由 ``CombineFactor(method="ratio")`` 生成，输出列
  ``DownsideVolatility_5__ratio_DownsideVolatility_20``；保留比值 < 1 的候选，
  比值 >= 1 或无法计算（NaN，含 warmup 与分母为 0）的候选剔除。
- 选股: 过滤后按 C2.mean(5) 降序取 Top 1 / 2 / 5。
- 调仓: 每 10 个交易日；信号日收盘出信号、次日开盘执行；``hold_overlap=True``
  （仍在 Top-N 内且已持有的标的不动，只把卖出释放的现金买新增标的）。
- 权重: 等权。
- 成本: 引擎固定单边 0.00025（买卖两侧各收一次）。
- 区间: 2020-01-02 → 2026-12-02（当前数据最近完整日）。
- 起点敏感性: 2020 年初 9 个连续交易日分别作起点（10 日调仓的 0~8 号相位）。

网格: 1 个组 × 3 个 top_n = 3 变体/起点；9 个起点 = 共 27 条净值。
对照口径: 与 ``c2m5_489_rsrs_z120r40_9start`` 运行的 ``rsrs_trim0`` 组
（仅 vol120 截尾、无第二步过滤）同池同区间同成本，可直接对比。

运行::

    .venv/bin/python libs/scripts/run_wide_momentum_custom.py \\
        --config libs.scripts.wide_momentum_configs.c2m5_489_dvratio_9start
"""
from __future__ import annotations

from backtesting.wide_momentum_baseline import (
    RankFilter,
    ThresholdFilter,
    equal_weight_allocator,
)
from factors.distribution_family import MaxAdverseExcursion
from factors.meta_factor import CombineFactor, NegateFactor, TransformFactor
from factors.volatility import Volatility
from factors.volatility_family import DownsideVolatility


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

# 过滤器 2：短期下行波动 / 中期下行波动（比值 < 1 = 最近一周下行波动未放大）
# normalize 只作用于 weighted_sum，ratio 路径不需要，显式关掉避免 warmup 被算成 272。
dv5 = DownsideVolatility(window=5)
dv20 = DownsideVolatility(window=20)
dv_ratio = CombineFactor(
    factor_a=dv5,
    factor_b=dv20,
    method="ratio",
    normalize=False,
)


# ====================================================================
# 2. 共享管道（过滤器用到的因子必须预计算；排名因子自动纳入）
# ====================================================================
# ThresholdFilter 只按列名取值，不会像 RankFilter 那样自动带入因子依赖，
# 所以 dv_ratio 必须显式放进 SHARED_PIPELINE。
SHARED_PIPELINE: tuple = (vol120, dv_ratio)


# ====================================================================
# 3. 过滤器定义
# ====================================================================
# 过滤器 1：剔除 120 日波动最低的 30%
VOL_TRIM_30 = RankFilter(
    factor=vol120,
    exclude_below_pct=0.30,
    name="vol120_trim_b30",
)

# 过滤器 2：保留 DownsideVolatility(5)/DownsideVolatility(20) < 1 的候选
DV_RATIO_LT1 = ThresholdFilter(
    field=dv_ratio.get_output_name(),
    operator="<",
    value=1.0,
    name="dv_ratio_lt1",
)

DV_FILTERS: tuple = (DV_RATIO_LT1,)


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
    ("dv_ratio_lt1", c2_mean5, DV_FILTERS, (VOL_TRIM_30,)),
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

TITLE: str = "C2.mean(5) 489代表池 × vol120截尾30% × DV(5)/DV(20)<1 — 起点敏感性"
BASENAME_TAG: str = "c2m5_489_dvratio_9start"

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
