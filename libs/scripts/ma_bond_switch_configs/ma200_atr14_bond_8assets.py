"""MA200 ± ATR14 带宽切换 + 国债停泊 —— 8 资产池配置。

标的池（7 只风险资产 + 1 只防守/停泊资产）：

- 159981 能源化工ETF建信
- 159928 消费ETF汇添富
- 513180 恒生科技ETF华夏
- 515000 科技ETF华宝
- 515180 红利ETF易方达
- 518880 黄金ETF华安
- 513100 纳指ETF国泰
- 511010 国债ETF国泰（防守资产，空仓资金停在它上面）

运行::

    cd /home/gouzi/projects/invest
    .venv/bin/python libs/scripts/run_ma_bond_switch_backtest.py \\
        --config libs.scripts.ma_bond_switch_configs.ma200_atr14_bond_8assets

（``uv run python ...`` 亦可，视环境而定。）

口径要点：
- 期初等额买入 7 只风险资产，511010 期初为 0；
- 信号带：``MA200 ∓ 1.0 × ATR14``，ATR 用 Wilder 递归平滑
  （``TR=max(高−低,|高−昨收|,|低−昨收|)``，``ATR_t=(13·ATR_{t-1}+TR_t)/14``）；
- 收盘价 < MA200 − ATR14 → 次日卖出该标的全部持仓并买入 511010；
  收盘价 > MA200 + ATR14 → 次日再买入，买入金额 = 当时 511010 市值 / 当时空仓标的数；
- 每月首个交易日再平衡（slot_equal：7 个等额槽位，空仓槽位的钱合并停在 511010）；
- t 日收盘出信号、t+1 日收盘成交；价格为东财后复权（分红视同再投资）；
- 单边成本 = 佣金 0.0001 + 滑点 0.0002 = 0.0003；
- 基准 = 7 风险 + 511010 共 8 只等权买入持有（期初建仓后不再平衡）。
"""
from __future__ import annotations

RISK_SYMBOLS: tuple[str, ...] = (
    "159981",  # 能源化工ETF建信
    "159928",  # 消费ETF汇添富
    "513180",  # 恒生科技ETF华夏
    "515000",  # 科技ETF华宝
    "515180",  # 红利ETF易方达
    "518880",  # 黄金ETF华安
    "513100",  # 纳指ETF国泰
)
BOND_SYMBOL: str = "511010"  # 国债ETF国泰（防守/停泊）

WINDOW: int = 200
ATR_WINDOW: int | None = 14  # None 即退化为纯 MA 阈值
ATR_MULTIPLE: float = 1.0    # 带宽 = 1.0 × ATR14
ATR_SMOOTHING: str = "wilder"  # "wilder"（递归）| "sma"（TR 简单均线）

INITIAL_CASH: float = 1_000_000.0
COMMISSION: float = 0.0001      # 券商 ETF 单边佣金
SLIPPAGE_PERC: float = 0.0002   # 滑点假设（与佣金合计单边 0.0003）

EXEC_PRICE: str = "close"           # t+1 日收盘价成交
REBALANCE_MODE: str = "slot_equal"  # 槽位等额
REBALANCE_DAY: str = "first"        # 每月首个交易日

START_DATE: str = "2021-05-25"  # 513180 上市首日（其 MA200 自 2022-03-18 起可用）
END_DATE: str = "2026-11-04"    # 数据最近完整交易日

BENCHMARK_SYMBOLS: tuple[str, ...] = RISK_SYMBOLS + (BOND_SYMBOL,)  # 8 资产等权买入持有
RISK_FREE_RATE: float = 0.02

OUTPUT_BASE_DIR: str = "data/backtest_results"
BASENAME_TAG: str = "ma200_atr14_bond_8assets"
