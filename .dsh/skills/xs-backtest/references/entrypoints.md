# 截面回测入口地图

通用约定（数据只读、脚本位置、测试命令）以 `AGENTS.md` 为准；本文件只列截面回测相关、AGENTS.md 未逐条展开的入口。

## 数据前置

- ETF：`data/etf_data/*.csv`，经 `get_etf_data_by_symbol` 读取。**两套池子**：`ETF_INDEX_MAP`（代表 ETF，当前 489 只，`run_wide_momentum_custom.py` 默认用这个）；`ETF_LIST`（全量 ETF，当前 1612 只，`prepare_wide_momentum_universe` 库函数默认用这个）。选池前先说明用哪套。
- 股票：`data/stock_data/*.csv`，经 `get_stock_data_by_symbol` 读取；`STOCK_LIST.get_all_symbol()` 当前 5355 只（含 153 只带 `delist_date` 的退市股）。
- 需要附加字段时用 `with_*` 开关（`with_basic` / `with_adj_factor` / `with_industry` / `with_financial`），不要自己拼 CSV。
- 数据未更新先跑 `notebooks/dailyUpdate.ipynb`；复权因子体检 `libs/scripts/check_adj_factor.py`。

## A · 因子验证

| 用途 | 入口 | 输出 |
|---|---|---|
| 单因子 | `libs/scripts/run_factor_analysis.py --factor <类名> [--param k=v] [--layers 1 2 3]` | `data/factors/<因子输出名>/report_<日期>.json`，部分层另写 CSV；PNG 需手动调 `factor_analysis.plotting`，CLI 不生成 |
| 批量因子 | `libs/scripts/run_batch_factor_analysis.py --mode quick\|standard\|full` | `data/factors/_batch_summary/` |
| Alpha101 | `libs/scripts/run_alpha101_scan.py [--only-plain] [--universe etf\|stock]` | 同 `factor_analysis` |

实现：`libs/factor_analysis/`（Layer 1 质量、Layer 2 预测力、Layer 3 分组已实现；Layer 4/5 只有设计稿）。配置：`factor_analysis.config.FactorAnalysisConfig`；批量配置 `libs/scripts/factor_analysis_configs/`。

## B · 组合回测（截面轮动）

| 标的 | 入口 | 配置 | 引擎 |
|---|---|---|---|
| ETF | `uv run python libs/scripts/run_wide_momentum_custom.py --config libs.scripts.wide_momentum_configs.<cfg>` | `libs/scripts/wide_momentum_configs/`（当前 23 份配置） | `libs/backtesting/wide_momentum_baseline.py` |
| 股票 | `uv run python libs/scripts/run_stock_momentum_custom.py --config libs.scripts.stock_momentum_configs.<cfg>` | `libs/scripts/stock_momentum_configs/stock_template.py`（复制改） | 同上，数据源换股票 |

配置模块的节结构（模板里有完整注释）：因子定义 → 共享管道 → 过滤器 → 止损 → ICIR 动态选择 → 组定义 → grid → 权重分配器 → 执行参数。

命令行的 `--start-dates/--end-dates`（逗号分隔）可覆盖配置里的单区间，做多区间对照。

## C · 通用权重回测

- Notebook：`notebooks/portfolio_backtest.ipynb`（候选池 / 信号函数 / 结果保存）。
- 引擎：`libs/backtesting/timing_batch.py::run_portfolio_backtest_batch`；配置 `PortfolioBatchConfig`（`cash`、`commission`、`slippage_perc`、`rebalance_interval`、`max_gross_exposure`、`min/max_weight`、`allow_short`、`benchmark_weights`、`output_dir`）。
- 现成信号工厂：`libs/backtesting/rotation_signal.py::make_rotation_signal`（多因子 rank 加权、top_n、趋势过滤、等权/分数权重）。

## D · 组合诊断

- 因子间截面相关：`libs/scripts/run_cross_correlation.py`、`libs/scripts/calc_pairwise_corr.py`。
- 低相关组合：`libs/factors/portfolio/`、`libs/scripts/discover_three_asset_extensions.py`。
- 指数/ETF 轮动构造：`libs/backtesting/index_rotation.py`。

## 输出结构

`data/backtest_results/<basename>_<timestamp>/` 下：

- `summary.csv`、`run_metadata.json`、`monthly_pool_diagnostics.csv`
- `top_<N>/summary.json`、`equity_curve.csv/.png`、`annual_returns.csv`、`rebalance_log.csv`
- 股票运行在输出根生成 `stock_momentum_report_<ts>.html`；ETF 自定义运行生成 `wide_momentum_report_<ts>.html`。

`rebalance_log.csv` 含每期候选、过滤器命中、目标权重与实际执行权重——排查"为什么没买某只"先看它。

## 已知缺口

- 没有「自然语言 → 配置」的转换器；本 skill 的步骤 1–2 承担这一层。
- 没有免写配置的截面回测 CLI；B 路径需要新建一个配置模块。
- 股票池状态未建模：`STOCK_LIST` 有 `is_active(symbol, date)`，但截面引擎只按数据起点 + `min_listing_days` 过滤，没有按上市/退市日做时点过滤。AGENTS.md 记录 153 只退市股中 146 只有行情文件，所以"死票"是否进入池子取决于价格文件，不取决于 `delist_date`。用前先核对。
- 股票侧未做 ST/涨跌停过滤，持仓股数为浮点（无 100 股整手约束）——模板自述。
- Layer 4（稳健性）与 Layer 5（正交性、FM 回归）未实现，只能手工补样本外/参数敏感；`run_cross_correlation.py` 可做因子间截面相关（Layer 5.1 的替代）。
- 没有统一的「通过/不通过」判定函数；标准定义在 `validation-protocol.md`。
