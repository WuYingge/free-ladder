---
name: cross-section-backtest
description: 按本仓库口径做截面策略组合回测：自然语言 → 回测描述 → 执行 → 交付指标与对照。
disable-model-invocation: true
---

# 截面策略回测

**过程固定，数字随数据而变**：每个请求都走「成文 → 分诊 → 口径 → 执行 → 取数 → 交付」，先有回测描述，再跑数。只交付运行产出的指标和对照，不判定策略好坏。

覆盖**组合回测**：在同一时点的横截面上排序选股，按固定间隔调仓，比较净值与回测指标。ETF 轮动、股票轮动、自定义权重策略都属于这里。
不覆盖：单标的择时（用 `notebooks/single_symbol_timing_framework.ipynb`）、因子 IC/ICIR 研究。

## 铁律

1. **先成文后执行**：回测描述没和用户确认，不启动计算；skill 自己不会开跑。
2. **缺省即问**：除起始资金默认 1,000,000 外，没说的参数不替用户拍默认值。把缺项列成选项一次问齐，用户定了才算数。
3. **数字可回溯**：每个数字附「产物路径 + 实际区间 + 数据截至日」，只能来自本次运行产物。
4. **只呈现不判定**：不写“有效/无效”“更好/更差”“值得/不值得”，不给实盘或下注建议；判断权在用户。
5. **口径固定**：数据走 `libs/data_manager/**`；结果文件不作为策略逻辑输入，读取只用于对比交付；本地价格是东财后复权。
6. **回测由用户执行**：skill 只交付可运行的配置文件和命令，不在 agent 沙箱里启动回测。

## 步骤

### 1. 成文
把请求填进「回测描述」。缺的字段用 `ask_user_question` 一次问齐（附仓库里的常见取值作选项，但**不预填默认**）。复述给用户确认后才继续。
**完成判据**：所有字段都有用户确认的值；歧义清单为空。

### 2. 分诊
按「路径分诊」选引擎，说清脚本、配置模块、输出目录三项。
**完成判据**：三项明确，且与 `AGENTS.md` 的 Entry Points 无冲突。

### 3. 口径
核对池子、区间、复权、停牌/ST、成本、基准；每处与用户确认的取值一一对应。
**完成判据**：口径清单全部打勾。

### 4. 写配置
复制对应模板到 `libs/scripts/wide_momentum_configs/` 或 `libs/scripts/stock_momentum_configs/`，按回测描述逐项填值，`CASH` 默认写 `1_000_000`。
**完成判据**：配置文件已落盘；每个参数都能在回测描述里找到对应项；配置可以被 runner 导入。

### 5. 出包
交给用户三样，缺一不可：
1. **文件**：配置文件的完整路径。
2. **命令**：可直接粘贴运行的一行命令（含 `cd` 仓库根目录、runner、`--config` 模块路径，以及可选的多起点参数）。
3. **配置摘要**：一张表，列标的池、因子、top_n、调仓、权重、成本、起始资金、区间、基准，以及预期输出目录。
再附一条跑完后的对照命令（`compare_runs.py`）。
**完成判据**：用户不需要再改任何东西就能执行；摘要与回测描述一致。

### 6. 取数与交付（用户执行完之后）
用户把输出目录给回来后，先跑 `deliver_artifacts.py` 补齐交付物（净值曲线图、持仓时间表、收益贡献表），再从产物里取五个主指标、对照、换手、成本、分段（口径见 [references/evaluation.md](references/evaluation.md)），按「交付单」输出。
**完成判据**：每个数字都有产物文件路径；净值曲线图、持仓时间表、收益贡献表/图都已生成；没有未运行却给出的数值；不做优劣判断。

## 路径分诊

| 请求信号 | 路径 | 入口 |
|---|---|---|
| “选前 N 只轮动”“按动量调仓”“加过滤”（ETF） | ETF 组合回测 | `libs/scripts/run_wide_momentum_custom.py --config <配置模块>` |
| 同上，标的为 A 股 | 股票组合回测 | `libs/scripts/run_stock_momentum_custom.py --config <配置模块>` |
| “自定义信号 / 目标权重 / 任意仓位函数” | 通用权重回测 | `notebooks/portfolio_backtest.ipynb`、`run_portfolio_backtest_batch` |
| “均线/ATR 带择时 + 空仓停泊国债”（多资产，空仓资金停泊债券） | MA/ATR 带 + 债券停泊回测 | `libs/scripts/run_ma_bond_switch_backtest.py --config <配置模块>` |
| “因子相关性 / 低相关组合 / 怎么配” | 组合诊断 | `run_cross_correlation.py`、`libs/factors/portfolio/` |
| “和等权买入持有比” | 等权买入持有基线 | `libs/scripts/run_equal_weight_buyhold_baseline.py` |

入口细节、数据前置与已知缺口见 [references/entrypoints.md](references/entrypoints.md)。

## 回测描述（步骤 1 的产物）

| 字段 | 取值 | 未指定时 |
|---|---|---|
| 标的池 | ETF 代表池 / ETF 全量 / 股票池 / 指定代码 | 问 |
| 因子/信号 | 因子类名 + 参数，或自然语言 | 必填，问 |
| 方向 | 越大越好 / 越小越好 | 问（或由用户确认因子语义） |
| 选股 | top_n、硬过滤器、rank 过滤器 | 问 |
| 调仓 | 间隔、是否保留重叠 | 问 |
| 权重 | 等权 / 分数比例 / 反波动 | 问 |
| 成本 | 单边费率、是否含税 | 问 |
| 起始资金 | 默认 1,000,000 | 用户另指定才改 |
| 区间 | 起止日期、数据截止 | 问 |
| 基准 | 等权全池 / 宽基 | 问 |
| 稳健性 | 多起点、成本敏感是否做 | 问 |
| 输出 | 标签与目录 | 问 |

自然语言映射习惯、歧义处理与复述模板见 [references/nl-to-spec.md](references/nl-to-spec.md)。
仓库里各参数的常见取值见 [references/params.md](references/params.md)（是选项库，不是默认值）。

## 指标口径

五个主指标，全部来自 `summary.json` / `equity_curve.csv`：

| 指标 | 字段 | 含义 |
|---|---|---|
| 年化收益 | `annualised_return_pct` | 区间收益按 252 交易日折算 |
| 夏普 | `sharpe` | 年化超额收益 / 年化波动 |
| 卡玛 | `calmar` | 年化收益 / 最大回撤 |
| 最大回撤 | `max_drawdown_pct` | 净值峰值到谷值的最大跌幅，附峰谷日期 |
| 最长回撤周期 | `equity_curve.csv` 计算 | 峰值日到恢复前高前一日（含峰值日）的交易日数；样本末未恢复计到末日；同时报最大回撤峰→谷天数 |

辅助：月均换手（`monthly_turnover_pct`）、成本、分年/分段收益、多起点分布、与基线差异。
完整定义与计算方式见 [references/evaluation.md](references/evaluation.md)。

## 交付单（步骤 6 的产物）

1. **怎么跑**：命令、配置模块、输出目录。
2. **指标表**：基线 vs 策略，五个主指标 + 换手/成本，同区间同成本；每个数字标注来源文件。
3. **回测曲线图**（必须）：`equity_curve.png`；没有就由 `deliver_artifacts.py` 从 CSV 生成，不能省。
4. **持仓时间表**（必须）：每个标的的首次/末次持有日、持有交易日数、平均/最大权重（`holdings.csv`）。
5. **收益贡献表**（必须）：每个标的的收益贡献（%）与贡献占比（`attribution.csv`），可附 `holdings_attribution.png`。
6. **口径**：实际生效区间、数据截至日、标的池规模、复权、成本、基准。
7. **已知偏差与数据缺口**：涨跌停/ST/流动性/退市、结果文件里的 `load_errors`。
8. **数据截至日**：所有表述到此为止。


## 常见坑

- **前视**：信号 bar 收盘生成、**下一根 bar 开盘执行**；`skip_recent` 是因子自身参数，`PriceReturn` 默认 0，不是自动防前视。
- **池子口径**：`ETF_INDEX_MAP`（489）与 `ETF_LIST`（1612）截面宽度不同，同一 top_n 含义不同；选池前必须和用户确认。
- **股票退市/ST**：引擎只按数据起点 + `min_listing_days` 过滤，不按 `delist_date`/ST 状态时点过滤。
- **成本**：股票 `0.0008` 双边口径；高换手先做 `commission ×0.5/×1/×2` 敏感性。
- **模板过时**：`_template.py` 里 `RankFilter(bottom=..., allow_after=...)` 是旧签名，现行是 `exclude_below_pct` / `exclude_above_pct`。
- **数据截止**：交付里标注 `recent_complete_date`，之后信号不解读。
- **输出目录**：`OUTPUT_BASE_DIR` 固定写 `data/backtest_results`，模板里那条 Windows 路径是占位。
- **沙箱里没有多进程**：agent 的 bash 沙箱禁 `/dev/shm` 信号量，`ProcessPoolExecutor` 起不来；所以正式回测必须由用户在自己终端执行。agent 只跑 `preflight.py` 和跑完后的 `deliver_artifacts.py` / `compare_runs.py`（都不需要多进程）。
- **图不能缺**：有的 runner 只写 `equity_curve.csv` 不写 PNG；交付前必须先跑 `deliver_artifacts.py`，不能只给 CSV。

## 脚本

三个脚本在 skill 的 `scripts/` 下：

| 脚本 | 谁执行 | 用途 |
|---|---|---|
| `scripts/preflight.py` | 用户（可选） | 校验配置可导入、池子规模、数据截止日、总变体数 |
| `scripts/smoke.py` | 用户 | 小池子 + 短区间冒烟；命令一起写进出包清单 |
| `scripts/compare_runs.py` | agent（用户跑完、给出目录后） | 跨 run 对照表，含最长回撤周期 |
| `scripts/deliver_artifacts.py` | agent（用户跑完、给出目录后） | 补齐净值曲线图、持仓时间表、收益贡献表/图 |

```bash
# 用户执行预检（可选）
.venv/bin/python .dsh/skills/cross-section-backtest/scripts/preflight.py --config <模块> [--sample 20 --max-variants 60]

# 用户执行冒烟（可选，输出到 data/backtest_results/_smoke/）
.venv/bin/python .dsh/skills/cross-section-backtest/scripts/smoke.py --config <模块> [--symbols 510300,510500 --days 250 --groups 1]

# 用户跑完后，agent 补齐交付物（净值图 / 持仓时间 / 收益贡献）
.venv/bin/python .dsh/skills/cross-section-backtest/scripts/deliver_artifacts.py --run-dir <运行目录> [--kind etf|stock]

# 然后出对照表
.venv/bin/python .dsh/skills/cross-section-backtest/scripts/compare_runs.py <运行目录>... [--sort sharpe --out out.csv]
```

## 参考

- [references/nl-to-spec.md](references/nl-to-spec.md)：自然语言 → 回测描述
- [references/entrypoints.md](references/entrypoints.md)：脚本、配置、输出与已知缺口
- [references/params.md](references/params.md)：参数取值库（选项，不是默认值）
- [references/methods-and-terms.md](references/methods-and-terms.md)：回测方式、术语、指标口径
- [references/evaluation.md](references/evaluation.md)：指标口径、回撤周期定义、持仓/贡献口径、对照与核对清单
- 仓库通用约定（数据访问、脚本位置、测试）：根目录 `AGENTS.md`
