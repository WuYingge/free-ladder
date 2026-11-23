# 截面回测入口地图

通用约定（数据只读、脚本位置、测试命令）以 `AGENTS.md` 为准；本文件只列截面回测相关、AGENTS.md 未逐条展开的入口。

## 数据前置

- ETF：`data/etf_data/*.csv`，经 `get_etf_data_by_symbol` 读取。**两套池子**：`ETF_INDEX_MAP`（代表 ETF，489 只，`run_wide_momentum_custom.py` 默认）；`ETF_LIST`（全量 ETF，1612 只，`prepare_wide_momentum_universe` 库函数默认）。选池前先和用户确认用哪套。
- 股票：`data/stock_data/*.csv`，经 `get_stock_data_by_symbol` 读取；`STOCK_LIST` 5355 只（含 153 只带 `delist_date` 的退市股）。
- 附加字段用 `with_*` 开关（`with_basic` / `with_adj_factor` / `with_industry` / `with_financial`），不要自己拼 CSV。
- 数据未更新先跑 `notebooks/dailyUpdate.ipynb`；复权因子体检 `libs/scripts/check_adj_factor.py`。

## 组合回测

| 标的 | 入口 | 配置 | 引擎 |
|---|---|---|---|
| ETF | `uv run python libs/scripts/run_wide_momentum_custom.py --config libs.scripts.wide_momentum_configs.<cfg>` | `libs/scripts/wide_momentum_configs/`（复制 `_template.py`） | `libs/backtesting/wide_momentum_baseline.py` |
| 股票 | `uv run python libs/scripts/run_stock_momentum_custom.py --config libs.scripts.stock_momentum_configs.<cfg>` | `libs/scripts/stock_momentum_configs/stock_template.py`（复制改） | 同上，数据源换股票 |
| ETF 快速基线 | `run_wide_momentum_baseline.py` | 命令行参数，不写配置 | `ETF_LIST` 全量池、单组参数 |
| 等权买入持有基线 | `run_equal_weight_buyhold_baseline.py --strategy-root <run> --symbols ...` | 读策略净值对齐区间 | 同结构产物，供 `compare_runs.py` 对照 |

配置模块的节结构：因子定义 → 共享管道 → 过滤器 → 止损 → ICIR 动态选择 → 组定义 → grid → 权重分配器 → 执行参数（模板里有完整注释）。

正式回测在用户自己终端执行。agent 的 bash 沙箱禁 `/dev/shm` 信号量，`ProcessPoolExecutor` 起不来；agent 只做配置和读结果。

`uv run` 不可用时（缓存/权限问题），直接用仓库虚拟环境：`.venv/bin/python libs/scripts/run_wide_momentum_custom.py ...`。

命令行 `--start-dates/--end-dates`（逗号分隔）可覆盖配置里的单区间，做多区间对照。

## MA/ATR 带 + 债券停泊回测

- 入口：`libs/scripts/run_ma_bond_switch_backtest.py --config libs.scripts.ma_bond_switch_configs.<cfg>`。
- 配置：`libs/scripts/ma_bond_switch_configs/`（如 `ma200_atr14_bond_8assets.py`）；期初等额买入 N 只风险 ETF，
  某标的收盘价跌破 `MA(window) − ATR_WINDOW·ATR` 则次日卖出并停泊在防守 ETF；站上
  `MA(window) + ATR_WINDOW·ATR` 则次日按「防守 ETF 市值 / 空仓个数」买回；月度再平衡
  可设 `REBALANCE_MODE=slot_equal|active_only`、`REBALANCE_DAY=first|last|none`；
  `ATR_WINDOW=None` 退化为纯均线阈值（旧口径）。`ATR_SMOOTHING=wilder|sma`。
- 引擎：`libs/backtesting/ma_bond_switch.py`（单进程事件驱动，不依赖多进程）。
- 输出：`<tag>_<timestamp>/ma200_bond_switch/top_<N>/`（summary.json / equity_curve.csv / trades.csv /
  state_history.csv / weights.csv / rebalance_log.csv）+ `buyhold_risk<N>/top_<M>/` 等权买入持有基准；
  根目录 `run_metadata.json`、`summary.csv`。跑完后照常跑 `deliver_artifacts.py` / `compare_runs.py`。

## 通用权重回测

- Notebook：`notebooks/portfolio_backtest.ipynb`（候选池 / 信号函数 / 结果保存）。
- 引擎：`run_portfolio_backtest_batch`；配置 `PortfolioBatchConfig`（`cash`、`commission`、`slippage_perc`、`rebalance_interval`、`max_gross_exposure`、`min/max_weight`、`allow_short`、`benchmark_weights`、`output_dir`）。
- 现成信号工厂：`libs/backtesting/rotation_signal.py::make_rotation_signal`（多因子 rank 加权、top_n、趋势过滤、等权/分数权重）。

## 组合诊断

- 因子间截面相关：`run_cross_correlation.py`、`calc_pairwise_corr.py`。
- 低相关组合：`libs/factors/portfolio/`、`discover_three_asset_extensions.py`。
- 指数/ETF 轮动构造：`libs/backtesting/index_rotation.py`。

## 输出结构

`data/backtest_results/<basename>_<timestamp>/` 下：

- `summary.csv`、`run_metadata.json`、`monthly_pool_diagnostics.csv`
- `top_<N>/summary.json`、`equity_curve.csv/.png`、`annual_returns.csv`、`rebalance_log.csv`
- 股票运行在输出根生成 `stock_momentum_report_<ts>.html`；ETF 自定义运行生成 `wide_momentum_report_<ts>.html`

`rebalance_log.csv` 含每期候选、过滤器命中、目标权重与实际执行权重——排查“为什么没买某只”先看它。
`equity_curve.csv` 用来算最长回撤周期（`summary.json` 只有最大回撤的峰谷日期，没有持续时间）。

交付前由 `scripts/deliver_artifacts.py` 补齐（写到变体目录）：

- `equity_curve.png`：净值曲线图，**必须交付**；
- `holdings.csv`：各标的持有区间与持有交易日数；
- `attribution.csv`：各标的收益贡献与占比；
- `holdings_attribution.png`：持有天数 + 收益贡献条形图。

## 已知缺口

- 没有「自然语言 → 配置」的转换器；本 skill 的步骤 1–2 承担这一层。
- 自定义 runner 不支持 `--symbols`，冒烟要用 `scripts/smoke.py`。
- 股票池状态未建模：`STOCK_LIST` 有 `is_active(symbol, date)`，但截面引擎只按数据起点 + `min_listing_days` 过滤，没有按上市/退市日做时点过滤。AGENTS.md 记录 153 只退市股中 146 只有行情文件，“死票”是否进池取决于价格文件而非 `delist_date`，用前核对。
- 股票侧未做 ST/涨跌停过滤，持仓股数为浮点（无 100 股整手约束）。
- `summary.json` 不含最长回撤周期，用 `scripts/compare_runs.py` 从净值曲线算。
- 没有统一的“通过/不通过”判定函数，本 skill 只做指标呈现与对照，不设门槛。

## 可选：先看因子再回测

用户明确要求“先验证这个因子”时，才走 `run_factor_analysis.py` / `run_alpha101_scan.py` 看 IC/分组；这不是本 skill 的主线，结果只作参考，最终仍以组合回测指标为准。
