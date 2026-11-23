# 11 项检查：取证动作与判定规则

统一规则：

- 每项先写「结论」，再写「证据」，再写「影响」，最后「修复建议」。结论只能取 [SKILL.md](../SKILL.md) 的四档。
- 证据优先顺序：产物字段/文件（A）> 代码与配置（B）> 用户陈述/截图/粘贴（C）。只靠 C 的结论最高只能到「风险」或「无法核验」。
- 「需求未提」不是「不符」，但也没法判「符合」：写成「按默认口径核对」，并在影响里说明。
- 任何一项需要读行情重算、重跑回测才能确定的，不自己算，进「需授权复核」清单。

依赖：1–3 是基础层（区间/池子/成本/数据口径）；4、9 是泄漏层（未来函数、时点性）；5、8 是稳健层；6、7、11 是执行层；10 是追溯层。基础层没查清时，上层结论降为「风险」（实现存疑）或「无法核验」（证据缺失），并在报告里注明降档原因。

---

## 1. 数据范围与需求一致

**要回答**：需求写的区间、池子范围、数据频率，与产物实际生效的是否一致；不一致是否由数据可用性导致、是否披露。

**取证**

1. 需求基线的「区间」「标的池」两行。
2. 实际区间按产物类型取：宽动量/ma200/buyhold 用 `summary.json` 的 `date_range_*` + `equity_curve.csv` 首末行互证；`timing_run` **没有** `equity_curve.csv`、metadata 也没有 start/end、`summary.csv` 没有 `recent_complete_date`，只能取 `summary.csv` 的 `date_range_*`，需要更细再流式读 `details.json` 的首末日期（不整读）。
3. 数据截至：宽动量/ma200 的 `recent_complete_date`/`data_cutoff` 在显式 `end_date` 时会被回填成 `end_date`（`_resolve_recent_complete_date`），**不是数据事实**；它只证明纳入标的的末根 bar ≥ 该日。buyhold 的该字段抄自源 run，同样只是回填。真正的数据截至要读行情末端，属需授权复核。
4. 池子：`prepared_universe.source_symbol_count`（加载成功数；provider 层加载异常会被静默 `continue`）/ `eligible_symbol_count` / `excluded_symbols` / `load_errors`；`timing_run` 只有 `total_symbols`，无池清单。宽动量/股票动量**不落盘 `symbols`**，只能从 `rebalance_log.selected_symbols` 与 `candidate_count` 反推；`load_errors` 为空 ≠ 没有加载失败。
5. 有效起点：warmup 参数（`analysis_start_date`、`analysis_warmup_bars`、因子的 `window`）决定前多少根 bar 没有信号，需求区间首段是否实际空转。

**判定**

- 符合：实际区间覆盖需求区间；池子一致，或排除项有明确解释（`load_errors`/`excluded_symbols`）。
- 风险：数据截止日未证实（`recent_complete_date` 是回填）却按需求口径下结论；warmup 未披露且占区间比例不小；池子数量不一致但没有理由；池子远小于同标题/同类型 run（如宽池基线只有 3 只）且未说明。
- 不符：实际区间比需求短且未披露；池子被静默替换/缩减；频率（日/周/月）与需求不同；起点被 warmup 吃掉却没说明。
- 无法核验：没有 summary/equity；或需求没给区间且产物无区间字段。

**本仓库坑**：`timing_run` 的区间等于数据全段（配置里没有 start/end），只能从 `summary.csv` 的 `date_range_*` 与 `details.json` 推断；宽动量/ma200 的 `recent_complete_date` 在显式 `end_date` 下等于 `end_date`，不能证明数据截至。

**需要用户提供**：需求原话或客户确认的区间；标的池清单/筛选规则。

---

## 2. 成本与初始资金

**要回答**：回测的滑点、手续费、初始资金是多少；与需求一致吗；这个数字是「记录值」还是「生效值」。

**取证**

1. 三个来源分别取：`run_metadata.config`（`commission`、`slippage_perc`、`cash`、`stake`）；`summary.json`（`commission_pct` 是百分数，`commission_bp` 是基点，注意换算）；配置模块（`libs/scripts/*_configs/*.py` 的 `COMMISSION`/`SLIPPAGE_PERC`/`INITIAL_CASH`）。`ma200_*` 的 `run_metadata.json` 是**顶层平铺键**（`initial_cash`/`commission`/`slippage_perc`/`cost_rate`），没有 `config` 子对象。
2. 生效路径：核对引擎设置点是否真的把配置传进去——`libs/backtesting/engine.py:201-218`（`setcash`/`setcommission`/`set_slippage_perc`）、`libs/backtesting/timing_batch.py:156-157` 与 `:505-507`（透传）、`wide_momentum_baseline.py:1898`（只扣 commission）、`libs/backtesting/ma_bond_switch.py:719`（`cost_rate = commission + slippage_perc`，口径说明 `:34-35`）。
3. 初始资金：`cash` vs `equity_curve.csv` 首行净值；两者不等说明首行已在交易后或另有基准。
4. 费率口径：单边还是双边、是否含税，写进需求基线。本仓库 `commission` 由 broker 在每笔成交上按比例收，买卖各收一次（一次完整换手≈2×配置值）。股票模板 `COMMISSION=0.0008` 注释写「单边费率」，数值却来自「佣金万 2.5 双向 + 印花税万 5 摊薄」，标签与来源本身矛盾——以执行链路逐腿费率为准，不要按字段名想当然。

**判定**

- 符合：记录值与需求一致，且调用链确实生效。
- 风险：产物未记录但代码有默认值（如 `slippage_perc=0.0002`），只能按代码推断；或记录值与生效路径存在缺口（配置 A 却没传进去）。
- 不符：宣称含成本/滑点，实际配置为 0 或未传入；初始资金与需求/宣称不一致。
- 无法核验：既无 metadata 也无配置模块/代码，只有结果表。

**本仓库坑**：老版 `timing_run` 的 `run_metadata.config` 缺 `slippage_perc` 与 `risk_free_rate`（其余字段如 `max_workers`/`data_dir`/`strategy_cls`/`strategy_kwargs` 都在）；新版写入器 `timing_batch.py:457-476` 才会记 `slippage_perc`。宽动量产物完全没有滑点字段（全文件无 slippage）；`ma_bond_switch` 默认 `commission=0, slippage=0`，要看配置模块是否覆盖。

---

## 3. 数据正确性：复权与缺失值

**要回答**：用的是不是需求指定的复权口径；缺失值、停牌、零成交、上市前数据怎么处理，会不会污染信号。

**取证**

1. 复权口径：本地行情由东财后复权拉取（`libs/fetcher/etf.py:45,54` → `fqt=2`；股票 `libs/fetcher/stock.py:27` 默认 `adjust="hfq"`、`:100` 显式传 hfq）；落盘为 `date/open/close/...`（`etf_data_manager.py:25-35`）；相邻日收益与除权因子一致。若 run 用了 `data_dir` 或自备数据，先确认那份数据怎么来的，否则无法核验。
2. 缺失值：`libs/backtesting/data.py:37` 对 OHLCV `dropna`（整行丢弃）；`:44-49` 额外列（因子/信号）`NaN → 0.0`；`preprocessing.py` 不做 reindex/ffill；`ma_bond_switch.py:292-294` 是例外——跨停牌 `ffill`。
3. 零成交/停牌：零成交量不剔除（`data.py:37` 无 `volume > 0` 过滤）；缺 bar = 停牌，backtrader 跳过；无停牌日历。
4. 数据洁净度：产物侧看 `load_errors`、`excluded_symbols`；行情侧（重复日期、非正价、异常跳变）需要读数据文件，进「需授权复核」。

**判定**

- 符合：复权口径与需求一致，且缺失值处理不产生前视/假成交；产物无 load error。
- 风险：因子 NaN 被填 0 后仍参与阈值判断（warmup 段假信号）；`ffill` 让停牌日变成可成交；零成交量 bar 被当作可成交；有 `load_errors` 未处理。
- 不符：声明后复权实际用前复权/不复权；用不复权价算收益却按复权口径解释；缺失值被前向填充到未来。
- 无法核验：数据来源不明，或只有结果表。

**本仓库坑**：后复权是仿射变换（`H = aP + b`），历史值不会被未来除权改写，但绝对价位/整手/`close` vs `vwap` 比较都会错口径；日收益波动会被压缩（见 `docs/eastmoney_hfq_convention.md`）。

---

## 4. 未来函数

**要回答**：信号、成交、因子、财报、池子里有没有用到当时还拿不到的信息。分五类查，逐类给结论，不合并成一个「有/没有」。

**取证与判定**

| 类型 | 本仓库实现 | 结论规则 |
|---|---|---|
| 时序错位（t 日收盘信号、t 日收盘成交） | 三条执行路径（单标的 backtrader 引擎、宽动量引擎、MA/ATR 债券引擎）都是 t 收盘出信号、t+1 开盘成交：单标的 `strategies/multi_factor_strategy.py:31-45` 在 `next()` 里下市价单，`engine.py:28-29` 注释说明 next-bar open fills；宽动量 `wide_momentum_baseline.py:2808`；ma_bond `ma_bond_switch.py:741-752`（前一日 close，按配置 `open|close` 执行）；无 `cheat_on_open`/`set_coc` | 自定义策略要读 `next()`：用 `line[0]` 收盘价下市价单是安全的；用当日 close 直接撮合、或 `cheat_on_open` 则「不符」 |
| 财报时点 | `ann_date` 作事件日，`merge_asof(backward)`（`datasets.py:206-241`），行级门禁（`financial_manager.py:8-11,526-564`） | 用了财报才查；声明「按披露日」但实际按 `report_date` → 不符；`basis` 默认含 revised（追溯调整值挂首披日）→ 风险 |
| 全样本统计 | 未发现 `center=True`、负向 `shift`、全样本标准化（见 [lookahead.md](lookahead.md) 扫描命令） | 出现任一处 → 风险/不符；`cluster` 标签来自静态快照（`config.py:21`）→ 风险 |
| 信号列注入 | 信号/因子列原样进 feed，无 shift（`data.py:44-49`） | 因子按 t 日收盘值算、t+1 执行 → 符合；因子本身用到 t+1 数据 → 不符 |
| 可成交性信息前视 | 宽动量用 **t+1 开盘价是否为 NaN/≤0** 剔除候选（`wide_momentum_baseline.py:1569-1596`） | 只影响可成交性、不含收益信息 → 风险（低），要求写进报告 |

**判定汇总写法**：「已核查 A/B/C，未发现 X；B 处存在 Y，属风险」——不要写「没有未来函数」这种无法证明的绝对结论。

**本仓库坑**：`index_rotation.py:103-106,531-541` 用全窗口信息挑代表标的，属研究工具，结果不能当纯样本外；IC 研究的 `shift(rebalance_interval)` 是研究补偿，不是交易信号。

**需要用户提供**：自定义策略代码、因子代码、所用 cluster/行业映射文件的生成日期。

---

## 5. 单一起始日与偶发性

**要回答**：结论是不是只在某一起始日、某一段行情成立；换成别的起点还成立吗。

**取证**

1. 起点集合：`run_metadata.config` 的 `start_dates`/`start_date`；同目录是否有多起点版本；summary 行数是否对应多起点。
2. 子区间：`annual_returns.csv` 只有 `year,annual_return_pct` 两列（只能看各年收益、不能算贡献占比）；`periodic_metrics.csv` 有分段指标；净值曲线按年/季切片。
3. 稳定性：多起点结果的离散度（中位数 vs 最差/最好）；`rebalance_count` 与完成期数（样本太短）。
4. 结果是否只由单一时段贡献：最大回撤前后、最好/最差年份的收益绝对值与时间占比；贡献占比从 `equity_curve.csv` 分年切片算，或读 `attribution.csv`（有则用）。

**判定**

- 符合：需求要求多起点且产物有分布；或需求未提但结论未宣称稳健。
- 风险：只有单起点但结论被表述为「稳健」；多起点分布离散大（最差起点显著弱）；收益高度集中在一年/一段行情；`rebalance_count < 10`；样本 < 6 个月而报告直接引用年化/夏普（短样本年化只是外推，必须注明样本长度、不得与多年回测横向比）。
- 不符：需求明确要多起点/子区间稳健性，产物只给单起点且未说明。
- 无法核验：连单起点区间与净值都拿不到。

**本仓库坑**：`wide_momentum_baseline` 默认单起点（`2023-12-04`），多起点靠 runner 参数；`timing_run` 的区间是数据全段，起点由数据决定。

---

## 6. 仓位管理与调仓方式

**要回答**：仓位上限、现金/停泊、调仓频率、执行日与执行价、权重分配、持仓数，是否符合需求与宣称。

**取证**

1. 配置：`rebalance_interval`（宽动量 5、portfolio 1；单标的择时策略逐 bar 决策，没有这个参数）、`max_gross_exposure`（engine 默认 0.95）、`target_percent`（timing 策略 0.95）、`rebalance_day`/`rebalance_mode`（ma_bond：`first`/`slot_equal`）、`stake`（100）。
2. 行为：`weights.csv`（逐日权重）、`rebalance_log.csv`（每期换手/成本/持仓数）、`trades.csv`（逐笔）、`holdings.csv`（持有区间）。没有这些文件时读策略代码的 `next()`。
3. 空仓与停泊：择时策略空仓时资金在哪（现金 or 债券），`ma_bond_switch` 的债券腿是否按需求。
4. 持仓数：top_n 与实际持仓数（现金不足/整手/停牌会导致持仓不足）。
5. 池子稳定性标记：宽动量的 `monthly_pool_diagnostics.csv` 里 `is_pool_stable` 长期 False / `stable_start_month=null` 时，先确认它是「仅打标、不作门禁」（代码里只置标记），不是产物损坏；再看是否该在报告里披露。

**判定**

- 符合：每个需求维度都能在配置+行为产物里对上。
- 风险：配置看不出但产物行为可推断；`max_gross_exposure=0.95` 造成长期 5% 现金拖累未披露；持仓数经常少于 top_n 而未说明；调仓日遇停牌顺延规则不清。
- 不符：需求 5 日调仓实际 10 日；需求满仓实际 95%；权重方式与需求不同；执行价与需求（开盘/收盘）不同。
- 无法核验：无 weights/trades/rebalance_log 且策略代码不可读。

**本仓库坑**：`timing_run` 的 `target_percent=0.95` 不是满仓；`buyhold` 是期初一次性建仓（`summary.csv` 的 `rebalance_interval_days=0`、`rebalance_count=1`，`run_metadata.rebalance` 是中文串「期初一次性建仓，之后不再调仓」）；`ma_bond_switch` 用 `slot_equal` 按槽位等权，`exec_price` 可配 `open|close`。

---

## 7. 成本对账与收益集中度

**要回答**：配置的成本是否真的从净值里扣掉了；收益是否集中在少数标的或少数时段。

**取证**

1. 成本对账：`rebalance_log.csv` 的 `commission_paid`、`trade_notional`、`turnover`；隐含费率 = `commission_paid / trade_notional`，与配置的 `commission(+slippage)` 比（注意单边/双边、买卖两条腿）。`ma200_*` 的 `summary.csv` 有 `commission_bp` 可直读。
2. 换手合理性：`monthly_turnover_pct` 与调仓间隔是否匹配（5 日调仓、换手 47% 可解释；1 日调仓但换手 5% 要查）。
3. 收益集中度：`attribution.csv` 的 `share_pct` 前 1/前 3；净值曲线最好/最差单月（从产物算，允许）；`annual_returns.csv` 只有年度收益，只能排序不能算贡献。
4. 极端依赖：去掉最大贡献标的/时段后是否由正转负（只做算术剔除，不重跑）。

**判定**

- 符合：隐含费率 ≈ 配置费率（差异在整手/取整范围内）；集中度可解释。
- 风险：成本账对不上但差额小；**非设计预期的**单标的贡献 >50% 或单一季度贡献 >50%（top_n=1 时单标的 100% 是设计结果，写入结论但不算缺陷）；换手与调仓频率明显不匹配。
- 不符：配置有成本但净值中实际为 0；宣称「已扣双边万八」但隐含费率差一个数量级；收益全靠一只标的/一段行情。
- 无法核验：没有逐笔/逐期成本或持仓明细，且不允许重算。

**本仓库坑**：`holdings.csv`/`attribution.csv` 不是回测引擎产物，而是交付工具（`cross-section-backtest` 的 `deliver_artifacts.py`）事后生成的衍生文件，字段口径见 `cross-section-backtest/references/evaluation.md`；有些 run 没有这两份，不能因缺失就判「没做仓位管理」。timing 产物没有逐笔成本明细。

---

## 8. 统计稳健性与过拟合

**要回答**：参数是否在扫描中被挑过、只报告了最优；样本量与自由度是否匹配；有没有随机性未固定。

**取证**

1. 搜索空间：`top_n_values`、`GROUPS`、`grid_label` 数量、多 run 目录；总变体数 = 各组 × 各参数组合。
2. 报告方式：`summary.csv` 是完整网格还是只有最优一行；`grid_summary_*.csv` 是否保留。
3. 参数位置：最优参数是否落在搜索边界（`top_n=1` 或最大值、窗口最小值）；邻域结果是否剧烈变化。
4. 随机性：配置/代码里有无随机（重采样、聚类、初始化），种子是否固定。
5. 样本量：`rebalance_count` × 持仓数 vs 变体数——变体越多、独立信息越少，过拟合风险越高。

**判定**

- 符合：完整报告网格 + 参数邻域平稳 + 无未固定随机。
- 风险：只报告最优但变体数可查；参数在边界；邻域（相邻 top_n/窗口）指标断崖；样本期短于 2 年而搜索维度多。
- 不符：宣称「单次实验/无参数搜索」实际跑了网格只展示最优；同一结果被反复调参后当作独立证据。
- 无法核验：看不到网格产物，也不知道跑过几次。

**本仓库坑**：`wide_momentum_baseline` 的 `top_n_values` 是列表即网格；`generate_wide_momentum_configs.py` 从 `factors_to_analyze.csv` 批量生成配置，天然多试；`stock_momentum_*` 有 `grid_summary_*.csv` 与 HTML 报告，先看它们在不在。

---

## 9. 数据时点性与幸存者偏差

**要回答**：标的池、行业/聚类分类、复权因子、财报，是不是用了「今天才知道」的清单。

**取证**

1. ETF 池：`ETF_LIST` 是当前快照（`data/const/etf_name_list.csv` 只有 `symbol,name,type`）；宽动量还会剔除「末根 bar 早于 `recent_complete_date`」的标的（`wide_momentum_baseline.py:1184-1185,1259-1260`）→ 中途退市/停牌的 ETF 整只消失。
2. 股票池：`STOCK_LIST` 有 `list_date/delist_date`，`stock_list_provider.py:69-78` 提供 `is_active(symbol, date)`，但 `libs/backtesting`、`libs/factors` 没有任何调用 → 退市过滤在回测中未生效；ST 状态无历史快照。
3. 行业/聚类：`SW_INDUSTRY` 有生效日期，可 PIT（`sw_industry_provider.py:51-70`）；`cluster` 标签来自单个静态快照 `clustering_with_corr_valid_20260507.xlsx`（`libs/config.py:21`）→ 全期使用即含未来信息。
4. 复权因子：adj_factor 只用于 vwap，不重建历史 hfq；后复权历史值不被未来改写（见第 3 项）。

**判定**

- 符合：用户指定固定代码清单；或数据源本身就是 PIT（SW 行业按生效日、alpha101 逐日 ffill）。
- 风险：多年 ETF 回测用当前 ETF 清单（天然幸存者偏差）；股票回测未按 `delist_date` 过滤；cluster 静态快照参与全期选股。
- 不符：明确宣称「无幸存者偏差/使用历史成分股」但实现是当前快照。
- 无法核验：池子来自 `data_dir` 或外部文件，无法确认生成时点。

**本仓库坑**：ETF 池、cluster 标签是快照；SW 行业是 PIT；两者不要混在一起下结论。

---

## 10. 可复现与内部一致性

**要回答**：这份结果能不能回溯到配置和代码；summary 里的数字能不能从净值曲线重算出来；文件之间是否自相矛盾。

**取证**

1. 回溯链：产物 → 配置（`config_module`/`runner`/完整 `config` 快照）→ 代码（git commit、分支）→ 数据（数据截至日/版本）。三样缺一，可复现性就降档。配置键集与当前写入器的 `_build_run_metadata` 比对：缺 `experiment_name`/`filters`/`ranking_factor`/`hold_overlap` 等键 → 记「旧写入器/版本不明」，降为风险，不能推断当时到底用了什么参数。
2. 数字对账：有 `equity_curve.csv` 的产物，重算 `cumulative_return_pct`、`max_drawdown_pct`、`annualised_return_pct` 与 `summary.*` 比，差异 > 0.1 个百分点要解释；`timing_run` 没有净值曲线文件（在 `details.json` 里），默认不做重算，只核对 `summary.csv` 内部与 `details.json` 首末日期是否自洽，重算需授权。
3. 交易日历：equity 的日期集合应与交易日历逐日一致（数量、首末、缺口；日历只读 `config.CALANDAR_DF`）；`rebalance_log.period_return` 逐期复利通常不等于 `cumulative_return_pct`（跨期成本/末段未计入），只能核对量级，别当内部矛盾。
4. 文件内部矛盾：`periodic_metrics.csv` 的 `start_date > end_date`（旧产物已知问题，见 buyhold 的 2022/2026 行）；`benchmark` 首日 NaN；同一 run 目录里多份 `summary` 并存；空目录/半成品目录。
5. 失败与排除：`load_errors`、`errors.json`、`excluded_symbols` 是否被写进结论（失败标的会改变策略真实表现）。

**判定**

- 符合：配置 + 代码 + 数据截至日齐全；指标重算一致；无 `load_errors`。
- 风险：缺 git commit 或数据版本；重算差异 0.1–1 个百分点；`load_errors` 非空但比例小；`timing_run` 只有 summary、无法重算。
- 不符：重算差异 > 1 个百分点；summary 与净值曲线方向都不一致；同一目录两份互相矛盾的 summary。
- 无法核验：只有结果表，无配置/代码/净值。

**本仓库坑**：`timing_run/details.json` 可达几十 MB，别整读，用 `summary.csv` 与脚本；`buyhold_8etf_*` 是从宽动量净值事后重算的衍生产物，仓库里没有生成脚本；`holdings/attribution` 由交付工具事后生成（见第 7 项）。

---

## 11. 容量与流动性

**要回答**：资金规模、涨跌停、停牌、成交量限制，回测里有没有建模；没有的话，结果在真实资金下还成立吗。

**取证**

1. 执行链路是否读成交量/成交额：`data.py:44-49` 只把列注入 feed，执行不看 volume；`wide_momentum_baseline.py:1948-1990` 不读 volume/value → 容量未建模。
2. 涨跌停/停牌：无 PIT 数据源（`financial_schema.py:458-459` 自述），引擎不判断涨跌停/停牌，缺 bar 直接跳过；退市/长期停牌持仓以 `.asof` 最后价强平（`wide_momentum_baseline.py:1961-1968`）。
3. 整手：股票模板自述持仓股数为浮点、无 100 股整手（`stock_template.py:10-12`）。
4. 规模匹配：`initial_cash` vs 池子（ETF 大盘 vs 小盘股）；`rebalance_log.trade_notional` vs 标的日成交额（后者要读行情，属「需授权复核」）。读行情只能走 `libs/data_manager/**` 的类型化封装（`get_etf_data_by_symbol` / `get_stock_data_by_symbol`），不直接 `pd.read_csv` 数据文件。
5. 需求是否要求容量约束（用户明确要求「考虑流动性/冲击成本」时）。

**判定**

- 符合：池子为流动性好的 ETF 且资金量级合理；或用户明确接受「不计容量」。
- 风险：小盘股/低流动性标的 + 大资金；调仓首日冲击未计；退市/停牌用陈旧价成交；无整手取整。
- 不符：需求明确要求容量/流动性约束，实现完全没有。
- 无法核验：不知道资金规模与标的成交额。

**本仓库坑**：单标的引擎、宽动量引擎、MA/ATR 债券引擎都不建模容量、涨跌停、停牌；`stock_momentum` 模板自述无涨跌停/ST 过滤；后复权价与真实成交价差一个仿射变换，按 hfq 价算股数会偏离真实整手。

---

## 需授权复核的常见项

默认不执行，列入报告后等用户逐项批准。写清「要算什么、为什么、产出什么、写到哪里」。授权粒度：一次授权只覆盖当次复核；**不修改原产物**，重跑结果写新目录，审计报告不写进 `data/backtest_results/`。

| 场景 | 命令/做法 | 产出 |
|---|---|---|
| 多起点稳健性 | 用 runner 的 `START_DATES` 连续 5–10 个起点重跑（产物写新目录） | 指标中位数/最差/最好 |
| 成本敏感性 | `commission ×0.5/×1/×2` 重跑 | 成本翻倍后指标 |
| 容量核查 | 经 `get_etf_data_by_symbol` / `get_stock_data_by_symbol` 读行情算 ADV/成交额占比 | 单日成交占 ADV 比例 |
| 数据洁净度 | 经同一封装读行情查重复日期/非正价/异常跳变/停牌 | 数据质量清单 |
| 因子前视复现 | 用同一因子在 t 与 t+1 数据上重算对比 | 相关性/差异 |
| timing 净值重算 | 流式读 `details.json` 的净值序列，重算指标 | 重算值/声明值/差异 |

授权前，报告里只能写「无法核验（需授权复核：<动作>）」，这是「无法核验」档的具体写法。
