# 未来函数：分类、扫描与本仓库已确认事实

未来函数的本质：**在做决策的那一刻，用了那一刻还拿不到的信息**。判定必须落到「信息何时可得」与「代码何时使用」两条时间轴，不能只看代码像不像。

## 1. 分类

| 类型 | 长什么样 | 本仓库怎么查 |
|---|---|---|
| 时序错位 | t 日收盘出信号，却按 t 日收盘价成交；订单用了当根 bar 的 close/high/low | 读策略 `next()`：`buy`/`sell` 用市价单 → 下一根 bar 成交（安全）；用 `close` 限价单或 `cheat_on_open` → 可疑 |
| 财报时点 | 用 `report_date`（报告期末）而不是 `ann_date`（公告日）；改版数值挂到首披日 | `datasets.py` 的 `merge_asof`、`financial_manager.py` 门禁、`basis` 口径 |
| 复权/价格口径 | 前复权历史被未来除权改写；不复权价算收益；hfq 价与 `value/volume` 混算 | 数据来源（fetcher 的 `adjust`）、`adj_factor` 用途 |
| 全样本统计 | 全区间 zscore/分位数/标准化；`center=True` 滚动窗口；用全窗口挑池子/挑代表标的；静态聚类快照 | 因子实现、组合构建、池子生成脚本 |
| 可成交性前视 | 用 t+1 的价格/成交量决定 t 日选谁；用当天涨跌停/停牌信息决定当天成交 | 选股合格性过滤、执行链路 |
| 参数选择泄漏 | 在同一段样本上扫参数、只报最优，再把结果当样本外 | 网格产物、run 目录数量、报告方式 |

## 2. 扫描命令（用 grep 工具，非 shell）

在 `libs/` 下搜：

| 模式 | 找什么 | 命中后 |
|---|---|---|
| `shift\(-` | 负向 shift | 看是否进交易信号；只有 `factor_analysis/forward_returns.py`、`run_trend_r2_scan.py` 属研究用途 |
| `center\s*=\s*True` | 居中滚动窗口 | 先判是否进交易链路；进交易信号即「不符」，研究/评估代码不算前视但结论不得外推 |
| `cheat_on_open\|set_coc\|set_coo` | backtrader 作弊模式 | 命中即「不符」候选 |
| `ann_date\|merge_asof` | 财报时点 | 核对 `basis` 与门禁 |
| `rank\(axis=1\)\|zscore\|normalize` | 横截面/全样本统计 | 同日横截面 rank 安全；跨期全样本不安全 |
| `delist_date\|is_active\|list_date` | 退市/上市过滤是否真被调用 | 只有定义没有调用 = 未生效 |
| `recent_complete_date` | 幸存者偏差剔除 | 看剔除规则是否把中途退市标的排掉 |
| `next_open\|next_bar` | t+1 信息使用 | 只影响可成交性 → 低风险；含收益信息 → 不符 |

## 3. 本仓库已确认事实（核对时先确认行号，代码可能已变）

**价格与复权**

- 行情来源是东财后复权：`libs/fetcher/etf.py:45,54`（`adjust="hfq"` → `fqt=2`）、`libs/fetcher/stock.py:27`（默认 `adjust="hfq"`）与 `:100`（显式传 hfq）。
- 落盘后历史行不被重写：增量更新只重取末段 `combine_first`（`etf_data_manager.py:180-196`）。
- 后复权是仿射 `H = aP + b`，锚定上市首日，**历史值不被未来除权改写**；但水平不是真实成交价，日收益波动被压缩（`docs/eastmoney_hfq_convention.md`）。
- `adj_factor` 只用于 `vwap_hfq = value/(volume*100)*adj_factor`（`adj_factor_manager.py:4-20`、`alpha101/panel.py:358-376`），**不参与行情复权重建**。

**财报**

- 事件日 = `ann_date`，`pd.merge_asof(direction="backward")`（`datasets.py:206-241`）→ 公告前取不到。
- 行级门禁：`ann_date` 缺失 / 早于报告期末 / 越出行情区间一律排除（`financial_manager.py:8-11,526-564`）。
- `basis` 默认 `None` = 含 `revised` 行：**追溯调整后的数值挂在首披 ann_date 下**（`financial_schema.py:16-26`、`providers/financial_provider.py:150-160,177-188`）→ 用了财报就记「风险」，除非显式用 `first_reported`。

**执行时序**

三条执行路径：单标的 backtrader 引擎（`engine.py` + `strategies/`）、宽动量引擎（`wide_momentum_baseline.py`）、MA/ATR 债券引擎（`ma_bond_switch.py`）。

- 单标的：t 收盘信号 → t+1 开盘成交（`strategies/multi_factor_strategy.py:31-45` 在 `next()` 下市价单；`engine.py:28-29` 注释 next-bar open fills；组合策略 `strategies/base.py:86-115`）。
- 宽动量：`execution_date = calendar[bar_index+1]`（`wide_momentum_baseline.py:2808`），开盘价执行（`:1948-1965`）。
- MA/ATR：信号取前一日 close/band，t+1 按 `open|close` 执行（`ma_bond_switch.py:741-752`；`exec_price` 配置 `:87`）。
- 全仓无 `cheat_on_open`/`set_coc`/`set_coo`，信号列原样进 feed（`data.py:44-49`）无 shift。

**已发现的观察项（非确定错误）**

- 宽动量用 **t+1 开盘价是否为 NaN/≤0** 剔除候选（`wide_momentum_baseline.py:1569-1596`）：可成交性信息前视，影响通常小，记「风险（低）」。
- cluster 标签来自静态快照 `clustering_with_corr_valid_20260507.xlsx`（`libs/config.py:21`）：全期使用含未来信息，记「风险」。
- `index_rotation.py:103-106,531-541` 用全窗口 avg_value/相关性挑代表标的：研究/选池工具，不能当纯样本外结论。
- `stock_template.py:15` 自述无涨跌停/ST 过滤：可交易性缺口，记「风险/不符（若需求要求）」。
- 安全写法参考：`reversal.py:108-113` 滚动 rank、`rsrs.py:158-170` 先 `shift(1)` 再 rolling、`ma.py:349` 同日横截面 rank、SW 行业逐日 ffill（`alpha101/panel.py:390-430`）。
- `skip_recent` 是因子自身参数，**不是**自动防前视机制；不要拿它当挡箭牌。

## 4. 判定规则

- 只有「代码行 + 时间轴」两条证据都指向同一结论，才给「不符」。
- 证据显示可疑但影响无法量化（如 next_open 过滤、静态 cluster）→「风险」，写清触发条件与影响方向。
- 代码与数据都不透明 →「无法核验」，不要用「大概率没问题」结案。
- 结论必须限定范围：写「已核查 X/Y/Z，未发现 A/B」，不写「无未来函数」。

## 5. 自定义策略/因子的最小核对清单

1. `next()` 里的成交价来自哪根 bar？是市价单还是当根收盘价？
2. 信号列是 t 日算完、t+1 才用吗？中间有没有 `shift` 方向错误？
3. 因子是否用了 `center=True`、全样本分位数、未来收益？
4. 选股/过滤是否用了 t+1 的价格或成交额？
5. 财报是否按 `ann_date` 对齐、`basis` 是什么？
6. 池子/行业/聚类映射的生成日期，是否晚于回测期？
7. 参数是不是在同一段样本上扫出来的？
