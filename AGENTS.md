# Project Instructions

This file provides context for AI assistants working on this project.

## Project Type: Python

### Commands
- Install: `pip install -e .`
- Test: `pytest libs/`
- Lint: `ruff check libs/`

### Documentation
See README.md for project overview.

### Version Control
This project uses Git. See .gitignore for excluded files.

## Agent Guidance
- **Language**: Prefer Simplified Chinese, never Japanese
- **Priority reading order:** README → pyproject.toml → this file (AGENTS.md) → relevant subsystem files in `libs/` → notebook entry points (only when task is workflow-facing)
- **Approach:** Start each task by mapping the request to known subsystems before broad searching. Prefer editing within the smallest subsystem boundary that satisfies the request. When uncertain, verify with source files and update assumptions.
- **Read-only surface:** `data/` is storage for inputs and generated outputs. `data/backtest_results/` is output-only research artifacts — do not use them as source of truth for new business logic.
- **Never edit:** Files generated or owned by akshare/backtrader; `data/etf_data/*.csv` directly with `pd.read_csv` — always wrap via `EtfData` or `libs/data_manager/**`.
- **Always test with:** `pytest libs/` (run relevant test file for the changed subsystem)
- **Reuse mindset:** When you write code or logic that could be reused elsewhere, extract and settle it into `libs/` proactively.
- **Script placement (硬约束):**
  - 项目根目录 (`/`) **禁止**放置任何 `.py` 脚本。禁止创建、禁止保留。
  - 可复用的 CLI 入口 → `libs/scripts/`（含 docstring 用法说明）。
  - 一次性临时脚本 → 用完即删，不得提交。如果确需保留以供日后参考，移入 `libs/scripts/`。
  - 已有根目录脚本 `_analyze_factors.py` / `_cleanup_exec.py` / `_ic_filter.py` 为历史遗留，待后续迁移。

## Architecture

A quantitative investment analysis toolkit. `libs/` contains reusable implementation, `notebooks/` contains daily interactive workflows, `data/` is storage for inputs and outputs.

### Entry Points
- `notebooks/single_symbol_timing_framework.ipynb` — 单标的择时回测主流程
- `notebooks/single_factor_backtest.ipynb` — 单标的/单因子实验
- `notebooks/dailyUpdate.ipynb` — 每日数据更新
- `notebooks/portfolio_backtest.ipynb` — 组合回测
- `libs/scripts/` — CLI 可执行入口："跑回测/导出数据/扫描因子"类任务优先查此目录，按文件名匹配
  - `run_wide_momentum_baseline.py` — 宽动量基线回测
  - `run_trend_r2_scan.py` — 趋势 R² 扫描
  - `discover_three_asset_extensions.py` — 三资产低相关组合搜索
  - `export_rsrs_local_etfs.py` — 导出 RSRS 因子
  - `tranfer_etf_columns.py` — ETF 列格式转换
  - `rename_data.py` — 数据文件重命名
  - `generate_wide_momentum_configs.py` — 从 factors_to_analyze.csv 批量生成 config
  - `update_sw_industry_clf.py` — 刷新申万行业分类历史 CSV（data/const/stock_sw_industry_clf.csv）
  - `update_adj_factor.py` — 更新 data/adj_factor 复权因子（`--all-history` 首次回填 / 默认增量）
  - `check_adj_factor.py` — vwap 硬不变量体检 `low <= vwap <= high`（不联网）
  - `run_alpha101_scan.py` — Alpha101 扫描器（101 个公式；`--alpha 001 101` / `--only-plain` / `--universe stock|etf`）

### Key Modules

| Module | Responsibility | Key Files |
|--------|---------------|-----------|
| `libs/backtesting/` | Backtrader feeds, strategies, batch execution, performance | `engine.py`, `timing_batch.py`, `data.py`, `performance.py`, `strategies/` |
| `libs/factors/` | Signal generation (timing & portfolio) | `base_factor.py`, `rsrs.py`, `new_high.py`, `average_true_range.py`, `portfolio/`, `alpha101/`（101 公式全量） |
| `libs/core/models/` | Typed wrappers: `EtfData`, `IndexDailyData`, `FinancialData` | `data_base.py`, `etf_daily_data.py`, `daily_quote_data.py` |
| `libs/data_manager/` | Persist, update, load ETF/index CSV datasets | `etf_data_manager.py`, `index_data_manager.py`, `daily_basic_manager.py`, `adj_factor_manager.py`, `financial_manager.py`, `financial_schema.py`, `financial_health.py`, `financial_provenance.py`, `financial_audit.py`, `datasets.py`, `providers/` |
| `libs/fetcher/` | Fetch ETF/index/stock market data from EastMoney / Akshare | `etf.py`, `index.py`, `stock.py`, `industry.py`, `financial.py`, `utils.py` |
| `libs/proxy/` | Proxy pool management for data fetching | `proxy.py` |
| `libs/config.py` | Shared paths and env settings (`DataPath`) | `config.py` |

### Data Flow

**Timing Backtest Flow:**
1. Load ETF CSV via `EtfData` / `data_manager` (never `pd.read_csv` directly).
2. Build normalized OHLCV DataFrame in `libs/backtesting/data.py`.
3. Compute factor signal via `BaseFactor` subclass (e.g. `NewHigh`, `RsrsFactor`).
4. Inject signal into Backtrader data feed.
5. Execute strategy in `libs/backtesting/engine.py`.
6. Aggregate batch metrics and persist results via `libs/backtesting/timing_batch.py` → `data/backtest_results/`.

**Data Update Flow:**
1. Pull latest data using `libs/fetcher/etf.py` / `libs/fetcher/index.py`.
2. Update or create symbol CSVs via `libs/data_manager/etf_data_manager.py`.
3. Orchestrate via notebooks (`dailyUpdate.ipynb`, `fetcher.ipynb`).

**Financial Data Update Flow:**
1. 新鲜度体检 `batch_check_financials_updated()`（不联网，按 `update_time` + 披露窗口判定）。
2. 抓取 `libs/fetcher/financial.py`（东财 F10 逐股三表 / 东财数据中心逐期事件表 / 巨潮股本变动），
   **默认 `proxy_first`**（代理优先、失败回退直连）；逐股表默认只取最近 2 个报告期。
3. 落盘 `upsert_table`（主键 `(symbol, report_date[, forecast_indicator_cn])` —— **`ann_date` 不进键**，
   否则"缺公告日的旧行"会让带公告日的新行无法自愈；采纳顺序=字段填充多者优先→同分取新抓行，
   数值取首版；写前强制日期规范格式；原子写 + 幂等）。
4. 消费 `get_stock_data_by_symbol(..., with_financial=True)` 按 `ann_date` 时点合并；
   或 `FINANCIAL.get_dataframe(table, asof=...)` 做横截面研究。
5. 质量守门 `libs/scripts/check_financials.py` → `data/financial/health_report.json`。

### Architecture Rules (from `.github/instructions/etf-data-architecture.instructions.md`)

- **ETF data access:** Always use `core.models.etf_daily_data.EtfData` or `libs/data_manager/**` APIs (`get_etf_data_by_symbol`, `get_etf_data_by_symbols`, `etf_data_iter`). Never `pd.read_csv` on `data/etf_data/*.csv` anywhere — libs, notebooks, playgrounds, scripts.
- **Factor development:** Keep single-symbol factors under `libs/factors/`, inherit from `BaseFactor`.
- **Backtesting:** Keep Backtrader orchestration in `libs/backtesting/`. Reusable data abstractions in `libs/core/models/`. One-off execution entry points in `libs/scripts/`; move reusable logic back into `libs/`.
- **Constants:** For `data/const/` datasets, prefer provider/wrapper classes in `libs/data_manager/providers/` over hard-coded file paths when a provider already exists.
- **Notebooks:** Keep notebooks thin — orchestrate library code, load data through `EtfData`/`data_manager`, put reusable calculations/factors/helpers in `libs/`.
- **Backtest results:** Treat `data/backtest_results/` as output-only artifacts, not input for business logic.

## Dependency Highlights

- `libs/backtesting/` depends on `libs/factors/` through `BaseFactor`.
- `libs/backtesting/data.py` loaders depend on `libs/data_manager/` conventions.
- `timing_batch` requires picklable strategy and data feed classes for multiprocessing.
- Provider singletons depend on env path configuration from `libs/config.py`.

## High Value Symbols

Key functions, classes, and entry points to be aware of:

- `run_single_factor_single_target_backtest` — single-symbol single-factor backtest runner
- `run_timing_backtest_batch` — batch timing backtest orchestrator
- `build_bt_feed_dataframe` — construct Backtrader feed from OHLCV data
- `update_etf_data` / `batch_acquire_etf_data` — ETF data persistence / bulk fetch
- `NewHigh` — new-high breakout factor (inherits `BaseFactor`)
- `Portfolio` — position-level portfolio analytics
- **CLI Entry Points (按需执行的脚本):**
  - `libs/scripts/run_wide_momentum_baseline.py --min-momentum-value 0` — 宽动量基线回测
  - `libs/scripts/run_trend_r2_scan.py` — 趋势 R² 扫描
  - `libs/scripts/discover_three_asset_extensions.py` — 三资产低相关组合搜索
  - `libs/scripts/export_rsrs_local_etfs.py` — 导出 RSRS 因子到本地
  - `libs/scripts/update_financials.py` — 抓取/落盘财报七表（`--all-history` 首次回填，默认日更最近 2 期）
  - `libs/scripts/check_financials.py` — 财务数据十三项体检（不联网）→ `data/financial/health_report.json`
  - `libs/scripts/crosscheck_financials.py` — 一次性双源公告日对拍（验收用）
  - `libs/scripts/audit_financials.py` — 跨源审计（`shares`/`quotes` 离线全量；`values` 联网分层抽样；`--provenance` 看溯源）
  - `libs/scripts/update_adj_factor.py` — 抓取/落盘复权因子（`--universe stock|etf`，`--all-history` 首次回填，默认增量）
  - `libs/scripts/check_adj_factor.py` — vwap 边界体检（不联网）→ `data/adj_factor/health_report.json`
  - `libs/scripts/run_alpha101_scan.py` — Alpha101 扫描器：101 个公式跑 Layer1/2/3 分析并出报告
    （`--only-plain` 只跑无 vwap/行业/cap 依赖的 52 个；面板全池只加载一次供所有 alpha 复用）

## Open Questions

- Canonical process for generating provider backing files is not fully documented.
- Proxy fallback behavior without proxy credentials is unclear.
- Notebook-driven workflows are primary; CLI standardization is minimal.

## Cache Stability

<!-- DeepSeek V4 uses a byte-stable prefix cache (128-token granularity). -->
<!-- Keeping these things stable turn-over-turn saves ~90% on input tokens. -->

- **Frequently-rebuilt files:** `uv.lock`, `data/backtest_results/**`, `__pycache__/`
- **Stable scaffolding:** `AGENTS.md`, `pyproject.toml`, `README.md`, `.github/**`, `libs/config.py`
- **Append, don't reorder:** New context goes at the end of the request; reordering invalidates cache

## Guidelines

- Follow existing code style and patterns (type hints, `from __future__ import annotations`, dataclasses with `slots=True`)
- Write tests for new functionality in `libs/backtesting/tests/` or `libs/proxy/tests/`
- Keep changes focused and atomic; update this file (AGENTS.md) when architecture changes
- Document public APIs with docstrings
- Update this file when project conventions change
- Treat notebooks as runtime entry points and `libs/` as reusable implementation modules
- Do not infer architecture beyond what is documented in code and the repo knowledge base
- Write code with necessary comments in critical steps; extract reusable logic into `libs/`
