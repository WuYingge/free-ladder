# 产物地图：类型 → 字段 → 缺口 → 回溯

先跑盘点脚本拿骨架，再用本文件定位细节：

```bash
.venv/bin/python .dsh/skills/backtest-audit/scripts/audit_run.py <目录> [--json]
```

## 1. 先看什么

| 想知道 | 先打开 | 说明 |
|---|---|---|
| 这是什么回测 | `run_metadata.json` | 配置快照；没有它基本不可核验 |
| 跑了什么区间 | `summary.json` / `summary.csv` 的 `date_range_start/end`；`equity_curve.csv` 首末行 | 宽动量/ma200/buyhold 可互证；`timing_run` 无净值文件，只能看 `summary.csv` + `details.json` |
| 数据截至 | `recent_complete_date` / `data_cutoff` / 数据文件末端 | 显式 `end_date` 时前两者是回填值，不能单独当数据事实；真要确认需读数据末端 |
| 成本与资金 | `run_metadata.config`（ma200 为顶层平铺键）；`summary.json` 的 `commission_pct`/`commission_bp` | 记录值 ≠ 生效值，见 checks.md 第 2 项 |
| 结论数字 | `summary.json`（单 run）/ `summary.csv`（网格） | 与 `equity_curve.csv` 重算对账 |
| 规模和池子 | `prepared_universe`、`total_symbols`、`symbols` | `symbols` 多数不落盘；`timing_run` 无池清单，宽动量从 `rebalance_log.selected_symbols`/`candidate_count` 反推 |
| 持仓与调仓 | `weights.csv`、`rebalance_log.csv`、`trades.csv` | 不是所有类型都有 |
| 失败与排除 | `load_errors`、`errors.json`、`excluded_symbols` | 要写进结论 |

## 2. 产物类型

### `timing_run/`（单标的择时批量）

- 文件：`summary.csv`（每标的一行）、`details.json`（含每标的净值曲线，可达几十 MB）、`errors.json`、`run_metadata.json`。
- `run_metadata.config`：`cash`、`commission`、`stake`、`max_workers`、`data_dir`、`strategy_cls`、`data_feed_cls`、`strategy_kwargs`、`analysis_warmup_bars`、`analysis_factors`。
- **缺口**：无 `start_date/end_date`（区间=数据全段）；老版 `config` 无 `slippage_perc`，新版写入器 `timing_batch.py:457-476` 才记；无 `risk_free_rate`（夏普实际 rf=0）；无基准字段（`summary.csv` 有 `benchmark_cumulative_return` = 同标的买入持有）。
- 可核验：区间（从 summary 反推）、成本、初始资金、策略参数；不可核验：池子构成、调仓（策略内定）。

### `wide_momentum_*` / `stock_momentum_*`（截面组合）

**宽动量**根：`summary.csv`（网格每个变体一行）、`monthly_pool_diagnostics.csv`、`run_metadata.json`（`config` + `prepared_universe` + `load_errors` + `excluded_symbols`）。

**股票动量**根只有 `<stock_momentum_GROUP>/` 与 `wide_momentum_report_*.html`；`run_metadata.json`、`summary.csv`、`monthly_pool_diagnostics.csv` 在 **grid 层**（`<GROUP>/<grid_label>/`），`top_<N>/` 再下一层。脚本 `--max-depth` 按目录层级计（输入根下文件为第 0 层），默认 3 已能覆盖 `GROUP/grid_label/top_N`；只有更深的嵌套才需要显式调大。

每个变体 `top_<N>/`：`summary.json`、`equity_curve.csv`（`date,equity,cash,daily_return,cumulative_return_pct`）、`rebalance_log.csv`（十余列，含 `commission_paid,trade_notional,turnover,period_return,portfolio_value_before/after_trade`）、`annual_returns.csv`（只有 `year,annual_return_pct`）、`equity_curve.png`，可选 `periodic_metrics.csv`；部分 run 另有 `holdings.csv`/`attribution.csv`（交付工具事后生成，不是引擎产物）。

- `config`：`top_n_values`、`min_listing_days`、`momentum_window`、`momentum_skip_recent`、`rebalance_interval`、`cash`、`commission`、`risk_free_rate`、`stable_pool_size`、`start_date`、`end_date`。
- **缺口**：无 benchmark 字段、无 slippage 字段；`commission` 只在执行链路扣一次（单边）。
- 注意：`summary.json` 的 `commission_pct` 是百分数（`0.05` = 万分之五），不是小数；`grid_summary_*.csv` 在 GROUP 层。

### `ma200_*` / `ma_bond_switch` 类（MA/ATR + 债券停泊）

- 根：`run_metadata.json`（**顶层平铺键**：`runner`、`config_module`、`initial_cash`、`commission`、`slippage_perc`、`cost_rate`、`window`、`atr_*`、`exec_price`、`rebalance_*`、`symbols` 等，没有 `config` 子对象）、`summary.csv`（策略 + buyhold 两行）。
- 变体子目录 `ma200_bond_switch/top_7/`、`buyhold_risk8/top_8/`：`summary.json`、`equity_curve.csv`（含 `benchmark_equity`）、`annual_returns.csv`、`trades.csv`（`date,signal_date,symbol,side,price,shares,notional,cost,reason`）、`weights.csv`、`state_history.csv`、`rebalance_log.csv`、`holdings.csv`、`attribution.csv`、两张 png。
- 配置：`initial_cash`、`commission`、`slippage_perc`、`exec_price`（`open|close`）、`rebalance_mode`（`slot_equal`）、`rebalance_day`（`first`）、`window`、`atr_window`、`atr_multiple`、`atr_smoothing`。
- 注意：`summary.json` 的 `rebalance_interval_days=1` 是日频检查口径，**不代表每月调仓**；调仓节奏以 `rebalance_mode`/`rebalance_day` + config 为准（`rebalance_count` 才反映期数）。
- 成本口径：`cost_rate = commission + slippage_perc` 合并成单边费率（`ma_bond_switch.py:34-35`、赋值在 `:719`）；`summary.csv` 有 `commission_bp`。
- **最可回溯**：有 `config_module` 路径 + 全参数快照 + 逐笔/逐期明细。

### `buyhold_*`（衍生产物）

- `run_metadata.json` 有 `strategy_root`、`equity_curve_sources`；子目录 `summary.json` 的 `source_equity_curve` 指向宽动量产物。`summary.csv` 的 `rebalance_interval_days=0`、`rebalance_count=1`（期初建仓算 1 次），`run_metadata.rebalance` 是中文串「期初一次性建仓，之后不再调仓」。
- `equity_curve.csv` 与宽动量同为 5 列：`date,equity,cash,daily_return,cumulative_return_pct`。
- 仓库里**没有生成脚本**；本质是宽动量净值的事后重算。审计时按「衍生产物」处理，不按独立回测。

### `RSRS/`、`three_asset_extension_search_*`、单文件 CSV

- `RSRS/<YYYYMMDD>/<symbol>.csv`：行情 + `RSRS_zscore_adj`，无 summary/run_metadata（脚本本该写 `rsrs_export_summary.json`，旧产物缺失）。
- `three_asset_extension_search_*`：`keyword_selection.csv`、`combo_results.csv`、`combo_summary_readable.md` 等，**纯筛选**，无资金/成本/净值。
- 单文件结果（如 `newhigh_50_25_full_position_all_symbols.csv`）：`symbol,start_value,end_value,pnl,pnl_pct,sharpe,max_drawdown_pct,trades_total,trades_won,trades_lost,win_rate_pct`，**无区间/参数/成本/池子**，只能做横向对比，无法核验口径。
- `*_errors.json` 伴生文件记录失败标的。

## 3. 参数在哪里

| 载体 | 位置 | 回溯质量 |
|---|---|---|
| dataclass 默认值 | `libs/backtesting/engine.py:15-77`、`timing_batch.py:73-111`、`wide_momentum_baseline.py:291-347`、`ma_bond_switch.py:75-91` | 知道默认，但不知道本次是否覆盖 |
| Python 配置模块 | `libs/scripts/ma_bond_switch_configs/*.py`、`libs/scripts/stock_momentum_configs/*.py` | 最好：`config_module` 指回文件 |
| argparse | `libs/scripts/run_wide_momentum_baseline.py:21-117` 等 | 命令行参数不落盘，需要复述命令 |
| 结果快照 | `run_metadata.config` | 次好：有值无文件路径 |

没有 yaml/json 输入配置；参数组合靠 dataclass + 配置模块 + CLI。

## 4. 回溯链

```
结果目录 ──> run_metadata.config / config_module ──> 配置模块或 CLI（本次是否覆盖？）
        ──> runner 脚本 ──> git 版本（产物未记录 commit）
        ──> 数据（recent_complete_date；行情落盘见 data/etf_data）
```

断点按「可复现性」等级记：配置路径 + 代码版本 + 数据截至日三者齐全 = 可重跑；缺任一 = 风险；只有结果表 = 无法核验。

## 5. 读取注意

- `details.json` 可达 59 MB：不要整读。需要单标的净值时用 python 流式/只取键，或只信 `summary.csv`。
- `equity_curve.csv` 列随类型变：宽动量/buyhold 为 `date,equity,cash,daily_return,cumulative_return_pct`；ma_bond 多 `benchmark_equity`。
- `summary.csv` 与 `summary.json` 同名不同义：csv 是网格汇总（每个变体一行），json 是单变体明细。
- `commission_pct`（百分数）vs `commission`（小数）vs `commission_bp`（基点）：把 0.05 当 5% 会得出离谱结论。
- 宽动量/buyhold 产物**本来就没有** benchmark 与 slippage 字段，脚本的 `NO_BENCHMARK`/`NO_SLIPPAGE` 是真实缺口，不是误报；buyhold 本身就是基准，对它报 `NO_BENCHMARK` 属正常；`timing_run` 的基准在 `summary.csv` 的 `benchmark_cumulative_return` 列，不会误报。
- ma200 的 `equity_curve.csv` 首行净值可能不等于 `initial_cash`（首日建仓先扣佣金，如 999700 vs 1000000），脚本会记 caveat，不要当成数据错误。
- 宽动量的 `recent_complete_date`/`data_cutoff` 在显式 `end_date` 下等于 `end_date`（`_resolve_recent_complete_date`），buyhold 抄自源 run——都只是回填/阈值，不能证明数据截至。
- 报告措辞：把脚本的 `NO_SLIPPAGE`/`NO_BENCHMARK` 写成「产物未记录，已知缺口」，不要写成「没有扣成本/没有基准」。
- 部分 CSV 用中文列名（如手工对照表），脚本已兼容；读取时按列名找，不按位置。
- `_smoke/`、`price_return_conditional_*` 可能是空目录或半成品；审计前先确认不是交付版本。
- 同一 run 目录可能混放多份文件（旧版 + 新版），先问用户以哪份为准。
