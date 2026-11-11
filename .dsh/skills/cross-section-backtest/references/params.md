# 参数取值库

> 这里是**选项库**，不是默认值：跑之前把相关项列给用户选。数值来自仓库现有配置与代码，标注「代码默认」的才是仓库默认。
> 相关文件：`libs/backtesting/wide_momentum_baseline.py`、`libs/scripts/wide_momentum_configs/_template.py`、`libs/scripts/stock_momentum_configs/stock_template.py`。

## 1. 标的池

| 取值 | 规模 | 说明 |
|---|---|---|
| `ETF_INDEX_MAP`（代表池） | 489 | `run_wide_momentum_custom.py` 默认用这个 |
| `ETF_LIST`（全量 ETF） | 1612 | 库函数 `prepare_wide_momentum_universe` 默认 |
| `STOCK_LIST`（A 股） | 5355 | 含 153 只带 `delist_date` 的退市股 |
| `SYMBOLS`（指定代码） | 自定义 | 冒烟或定向研究 |

## 2. 排名因子（`GROUPS` 第 2 位）

| 因子 | 类 | 参数取值 | 含义 |
|---|---|---|---|
| 价格动量 | `PriceReturn` | `window` 10/20/60/120/252；`skip_recent` 0/1 | 过去 N 日收益 |
| 时序动量 | `TimeSeriesMomentum` | `window` 60/120/252 | 相对自身历史的趋势 |
| 高点位置 | `HighPointPosition` / `LowPointPosition` | `window` 20/60 | 价格处于区间高低位程度 |
| 趋势质量 | `TrendR2Factor` | `window` 60/120/252，`output="r2"` | 线性回归拟合优度 |
| 趋势质量 | `KaufmanEfficiencyRatio` | `window` 20/60 | 净变动/总变动 |
| 波动率 | `Volatility` | 20/60/120/252，`annualize` | 常作过滤或反向因子 |
| ATR | `AverageTrueRange` | 20/60，`normalize_by_close=True` | 归一化波动 |
| 最大不利偏移 | `MaxAdverseExcursion` | 20/40 | 回撤类底料 |
| 最大有利偏移 | `MaxFavorableExcursion` | 20/40 | 追涨质量 |
| 平均回撤 | `AvgDrawdown` | 60/120 | 回撤深度 |
| 均线位置/斜率/乖离 | `MAPosition` / `MASlope` / `BIAS` | 20/60/200 | 趋势位置 |
| RSRS | `RsrsFactor` | `regression_window` 18/25，`zscore_window` 600 | 阻力支撑相对强弱 |
| 反转 | `ShortTermReversal` / `ExtremeReversal` | 3/5/10 | 短期反转 |
| 成交额 | `AverageAmount` | 20/60 | 流动性过滤底料 |
| 量价 | `VolumePriceCorrelation` / `VolumeStd` | 20/60 | 量价结构 |
| 新高 | `NewHigh` | `high_window=50` | 突破类 |

元因子（`libs/factors/meta_factor.py`）：`TransformFactor`（`zscore`/`delta`/`rolling_mean`/`binarize_winrate`）、`NegateFactor`、`ConditionalFactor`、`MultiConditionalFactor`、`CombineFactor`、`CompositeRankFactor`。

两条硬规则：
- `ThresholdFilter` / `RankFilter` 引用的是 `factor.get_output_name()`，不是变量名。
- 过滤器、止损、ICIR、RankFilter、权重分配器用到的因子，必须放进 `SHARED_PIPELINE` 预计算（排名因子自动纳入，不必重复）。

## 3. 选股：top_n 与过滤器

| 参数 | 取值 | 说明 |
|---|---|---|
| `top_n_values` | 1 / 2 / 3 / 5 / 10 / 20 / 30 / 50 | 持仓数；池子窄时上限约池子 10% |
| `ThresholdFilter` | `field`、`operator` ∈ `>= > <= < ==`、`value` | 硬过滤，必须满足 |
| `RankFilter` | `exclude_below_pct` / `exclude_above_pct` ∈ 0/0.1/0.2/0.3 | 软过滤，剔除截面两端 |
| `make_rank_filters` | `trim_values=(0.0,0.1,0.2,0.3)` | 生成两两组合批量扫 |

执行顺序：rank 过滤（软）→ 阈值过滤（硬）→ top-N 选取 → 权重分配。
注意方向：`RankFilter(vol, exclude_above_pct=0.2)` 是剔除波动最高的 20%。

## 4. 调仓与权重

| 参数 | 取值 | 说明 |
|---|---|---|
| `rebalance_interval` | 1 / 5 / 10 / 15 / 20 | 交易日；5≈周、10≈双周、20≈月 |
| `hold_overlap` | False / True | True=仍在 top-N 的持仓不动，降换手 |
| `cluster_max_per_group` | 0（不限）/ 3 / 5 | 同 cluster 最多持仓数 |
| `exclude_clusters` | `(43, 44)`（债券） | 剔除指定 cluster |
| `min_momentum_value` | None / 0.0 / 0.02 | 排名分数下限 |

权重分配器：`equal_weight_allocator`、`score_proportional_allocator`、`make_factor_weighted_allocator(field, inverse=True)`、`make_tiered_weight_allocator`。

止损/止盈（`SHARED_STOP_RULES`）：

| 规则 | 参数取值 | 说明 |
|---|---|---|
| `fixed_stop_loss(pct)` | 0.05–0.10 | 从入场价回撤即清仓 |
| `fixed_take_profit(pct)` | 0.15–0.30 | 达到目标即止盈 |
| `trailing_stop_atr(multiple)` | 3–5 × ATR | 跟踪止损 |
| `trailing_stop_pct(drawdown_pct)` | 0.10–0.20 | 从持仓高点回撤 |
| `factor_threshold_stop(factor_col, operator, threshold)` | 视因子而定 | 因子失效即清仓 |

## 5. 成本、资金与区间

| 参数 | 取值 | 说明 |
|---|---|---|
| `commission` | ETF 0.00025；股票 0.0008 | 单边；股票口径≈佣金万 2.5 + 卖出印花税万 5 |
| `cash` | 1,000,000（默认）；用户另指定则改 | 只影响金额刻度，不影响收益率指标 |
| `risk_free_rate` | 0.015–0.03 | 夏普口径，代码默认 0.02 |
| `start_date` / `end_date` | 由用户定 | 截止日取数据最近完整交易日 |
| `START_DATES` / `END_DATES` | 连续 5–10 个起点 | 多起点敏感性 |
| `min_listing_days` | ETF 1200；股票 0 / 250 | 上市天数代理 |
| `stable_pool_size` | 50–200 | 只用于标记池子稳定起始月 |

A 股约 242 个交易日/年：1 周≈5、2 周≈10、1 月≈20、1 季≈60。

## 6. 分段统计

`PERIOD_FREQ` 取 `YE` / `QE` / `ME`；或用 `CUSTOM_PERIODS` 指定牛熊/事件窗口。

## 7. 网格预算

单次 grid 是笛卡尔积：`len(top_n) × len(rebalance) × len(weight) × len(过滤器组合) × …`。
维度每加一个任务数翻倍。跑大网格前**先和用户确认预算**；超出时先固定次要维度粗扫，再在邻域细扫。
参数敏感度看邻域分布，不追单点最优。

---

*本文件只提供选项；实际取值以用户每次确认的回测描述为准。*
