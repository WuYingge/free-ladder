# 参数范围与网格预算

> 「代码默认」列来自仓库代码；「常用范围」列是**本 skill 的暂定建议**，不是仓库约束。

## 组合回测（`WideMomentumBaselineConfig` / 配置模块）

| 参数 | 代码默认 | 常用范围 | 说明 |
|---|---|---|---|
| `top_n_values` | `(20,)` | 10 / 20 / 30 / 50 | 每次调仓持有数；池子窄时上限约池子 10% |
| `rebalance_interval` | 5 | 1 / 5 / 10 / 20 | 交易日；5≈周频，10≈双周，20≈月频 |
| `commission` | 0.00025 | ETF 0.00025；股票 0.0008 | 单边；股票模板含佣金+印花税摊薄 |
| `cash` | 100,000 | 1,000,000 | 只影响金额刻度，不影响收益率指标 |
| `risk_free_rate` | 0.02 | 0.015~0.03 | 夏普计算用 |
| `min_listing_days` | 1,200 | ETF 1200；股票 0 | 上市天数代理；股票模板默认 0 |
| `stable_pool_size` | 100 | — | 只用于标记"池子稳定起始月" |
| `hold_overlap` | False | False / True | True=仍在 top-N 的持仓不动，降低换手 |
| `cluster_limit_enabled` | False | True 时 3 | 同 cluster 最多持有数 |
| `exclude_clusters` | `()` | `(43, 44)` 常见 | 剔除债券类；需 cluster 数据可用 |
| `ic_window` | 120 | 60 / 120 / 240 | ICIR 动态选因子的回溯窗口 |
| `ic_selection_mode` | `"icir"` | `"icir"` / `"ic"` | 候选因子轮动时的选择依据 |
| `start_date` / `end_date` | 2023-12-04 / 2026-05-29（引擎默认） | 由请求决定 | 股票模板示例 2020-01-01 / 2026-07-17；**永远以用户要求为准** |

权重分配器：`equal_weight_allocator`（默认）、`score_proportional_allocator`、`make_factor_weighted_allocator(field, inverse=True)`、`make_tiered_weight_allocator`。

过滤器：
- 硬性 `ThresholdFilter(field, operator, value)`，operator ∈ `>= > <= < ==`。
- 软性 `RankFilter(factor, exclude_below_pct, exclude_above_pct)`；批量 `make_rank_filters(factor, (0.1, 0.2, 0.3))`。
- 执行顺序：rank 过滤（软）→ 阈值过滤（硬）→ top-N 选取 → 权重分配。

## 因子验证（`FactorAnalysisConfig`）

| 参数 | 默认 | 常用范围 | 说明 |
|---|---|---|---|
| `forward_periods` | `(5, 10, 20, 60)` | 5/10/20/60 | 交易日；≈1 周/2 周/1 月/1 季 |
| `min_bars` | 252 | 120 / 252 | 标的最少交易日；下调会纳入次新标的 |
| `rolling_ic_window` | 120 | 60 / 120 / 240 | 只影响滚动 IC 图的平滑 |
| `n_quantiles` | 5 | 5 / 10 | 截面窄时不要超过 10 |
| `autocorr_lags` | `(1, 5, 10, 20)` | — | 因子值 rank 自相关 |
| `layers` | `(1, 2, 3)` | `(1,)` / `(2,)` / `(1,2,3)` | 分层跑，省时间 |
| `param_grid` | `None` | 如 `{"window": [20, 60, 120]}` | 笛卡尔积 × 前向期 |

## 网格预算（建议，非仓库规则）

- 单次实验 ≤ **60** 个变体（一个变体 = 一组完整参数）。这是本 skill 的建议上限。
- 估算：`len(top_n) × len(rebalance) × len(weight) × len(filter组合)`。
  例：`4 × 3 × 2 = 24`；再加 2 种过滤器组合 → 48。
- 超过预算时：先固定次要维度跑粗扫，再在最优邻域细扫；或拆成多次运行并分别留痕。
- 参数敏感度看**邻域分布**，不追单点最优：最优点两侧同时变差 = 过拟合信号。

## 日期与交易日口径

- 池子选择先于参数：`ETF_INDEX_MAP`（489）与 `ETF_LIST`（1612）的截面宽度不同，同一套 top_n 含义不同。
- A 股约 **242 个交易日/年**：1 周≈5、2 周≈10、1 月≈20、1 季≈60。
- `forward_periods` 是**交易日**，不是自然日。
- 回测区间两端都会受各标的数据起点限制；报告里写实际生效区间，而不是请求区间。

---
*TODO（用户确认）：默认成本是否统一为股票 0.0008 / ETF 0.00025？网格上限是否就是 60？*
