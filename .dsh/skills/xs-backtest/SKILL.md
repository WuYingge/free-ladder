---
name: xs-backtest
description: 按本仓库通行口径做截面策略回测：把自然语言请求整理成回测描述，先做因子验证（质量/IC/分层），再做组合回测（选股/调仓/成本），最后按固定结构交付。用于"帮我回测这个截面策略""验证这个因子"等请求。
disable-model-invocation: true
---

# 截面策略回测

**过程固定，结论随数据而变**：同一个请求每次都走「成文 → 分诊 → 口径 → 执行 → 判读 → 交付」六步，先有回测描述，再跑数。

本 skill 覆盖截面（同一时点跨标的比较）策略。单标的择时、时序信号不属于这里，改用 `notebooks/single_symbol_timing_framework.ipynb`。

## 铁律

1. **先成文后执行**：回测描述未与用户确认，不启动任何计算。
2. **数字可回溯**：每个结论都附「产物路径 + 区间 + 数据截至日」，来自本次运行的产物文件。
3. **先基线后策略**：先跑等权/无过滤基线，再跑策略变体，最后比较；没有基线的"有效"不下结论。
4. **口径固定**：数据读取一律走 `libs/data_manager/**`；`data/backtest_results/` 只写不读；本地价格是东财后复权（仿射口径，跨口径量需换算）。
5. **实验有预算**：单次实验变体数 ≤ 60；超出先拆批次或问用户。
6. **样本内外分开**：参数在样本内选，样本外只做一次冻结测试。

## 步骤

1. **成文**：把请求翻译成下方「回测描述」，逐项填值；缺失项用默认值并标注，歧义项用 `ask_user_question` 一次问一个。把填好的描述复述给用户，确认后才继续。
   *完成标准*：12 个字段全部有值或显式写「默认」；歧义清单为空。
2. **分诊**：按「路径分诊」表选定路径与入口，说出脚本、配置模块、输出目录三项。
   *完成标准*：三项明确，且与 [AGENTS.md](../../../AGENTS.md) 的 Entry Points 无冲突。
3. **口径**：核对标的池、区间、复权、NaN/停牌、成本、基准、样本外划分；本次与默认口径的每处偏离都写进描述。
   *完成标准*：口径清单全部打勾；偏离项有记录。
4. **执行**：命令在仓库根目录用 `uv run python ...`（或 `.venv/bin/python`）；预计 > 30 秒转后台任务。参数范围见 [references/params.md](references/params.md)。
   *完成标准*：进程退出码 0；组合回测目录含 `run_metadata.json` + `summary.csv`，因子验证目录含 `report_<日期>.json`。
5. **判读**：先看基线，再看 IC/分层/净值/回撤/换手/成本；样本内与样本外分开列。方法与阈值见 [references/methods-and-terms.md](references/methods-and-terms.md)。
   *完成标准*：每条结论都有对应数字与文件位置；样本内外均有结论。
6. **交付**：按下方「交付结构」输出。
   *完成标准*：数据截至日、区间、样本内外标注齐全；无未运行却给出的数值。

## 路径分诊

| 请求信号 | 路径 | 入口 |
|---|---|---|
| "验证这个因子""IC 怎么样""分层有效吗" | A 因子验证 | `libs/scripts/run_factor_analysis.py`（批量：`run_batch_factor_analysis.py`；Alpha101：`run_alpha101_scan.py`） |
| "选前 N 只轮动""按动量调仓""加过滤条件"（ETF） | B ETF 组合回测 | `libs/scripts/run_wide_momentum_custom.py --config <配置模块>` |
| 同上，标的为 A 股 | B 股票组合回测 | `libs/scripts/run_stock_momentum_custom.py --config <配置模块>` |
| "自定义信号函数""按目标权重调仓" | C 通用权重回测 | `notebooks/portfolio_backtest.ipynb`、`run_portfolio_backtest_batch` |
| "和等权比""组合相关性""怎么配" | D 组合诊断 | `libs/scripts/run_cross_correlation.py`、`libs/factors/portfolio/` |

入口细节、数据前置与已知缺口见 [references/entrypoints.md](references/entrypoints.md)。

> 下表标「默认」的值是**本 skill 的暂定约定**，不是仓库默认值；以用户要求为准。

## 回测描述（步骤 1 的产物）

| 字段 | 取值 | 默认 |
|---|---|---|
| 标的池 | ETF 池 / 股票池 / 自定义代码 | ETF 池 |
| 区间 | YYYY-MM-DD ~ YYYY-MM-DD | 近 3 年 |
| 因子/信号 | 因子类名 + 参数，或自然语言 | 必填 |
| 方向 | 越大越好 / 越小越好 | 由因子语义 |
| 选股 | top_n、硬过滤器、rank 过滤器 | top 20，无过滤 |
| 调仓 | 调仓间隔、是否保留重叠 | 5 个交易日，不保留 |
| 权重 | 等权 / 分数比例 / 反波动 | 等权 |
| 成本 | 单边费率 | ETF 2.5bp / 股票 8bp |
| 基准 | 等权全池 / 宽基 / 无 | 等权全池 |
| 验证深度 | 仅回测 / +IC / +分层 / 严格 | +IC+分层 |
| 样本外 | 留出区间 | 最近 1 年 |
| 输出 | 标签与目录 | `data/backtest_results/` 自动时间戳 |

自然语言到上述字段的映射习惯、歧义处理与复述模板见 [references/nl-to-spec.md](references/nl-to-spec.md)。

## 交付结构

1. **结论先行**：一句话（有效/边际/无效，以及是否值得继续）。
2. **怎么跑**：命令、配置模块、输出目录。
3. **指标**：基线 vs 策略；年化、夏普、最大回撤、换手、成本占比；IC/IR/单调性（若做了）。
4. **口径**：区间、数据截至日、标的池、复权、成本、样本内外。
5. **稳健性**：参数敏感度、成本敏感度、样本外结果。
6. **局限**：数据缺口、已知偏差、未覆盖的风险（如涨跌停/ST/流动性）。
7. **下一步**：最多 3 条可执行建议。

## 参考

- [references/nl-to-spec.md](references/nl-to-spec.md)：自然语言 → 回测描述的常见习惯
- [references/entrypoints.md](references/entrypoints.md)：脚本、配置、输出与缺口
- [references/params.md](references/params.md)：参数范围与网格预算
- [references/methods-and-terms.md](references/methods-and-terms.md)：常用方式、术语、指标判读
- [references/validation-protocol.md](references/validation-protocol.md)：通行验证协议与失败模式
- 仓库通用约定：`AGENTS.md`（数据、脚本位置、测试命令）

---

<!-- 草案标记：定稿后删除本段 -->
## 待补充（用户确认后删掉本节）

- 你的「通行要求」里，什么算通过/不通过？当前只有建议阈值，未固化。
- 默认标的池：ETF 用 `ETF_INDEX_MAP`（489）还是 `ETF_LIST`（1612），还是固定白名单？
- 默认样本外长度、默认成本、默认验证深度是否按上表？
- 是否需要固化一组「常用策略配置模板」（动量、RSRS、TrendR2、C2 等）？
