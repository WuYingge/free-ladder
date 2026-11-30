#!/usr/bin/env python
"""MA/ATR 带切换 + 国债停泊 组合回测 runner。

规则（无前视：t 日收盘出信号，t+1 日按成交价执行）：
  1. 7 个风险 ETF 期初等额买入（各 1/7 初始资金），511010 期初不持有；
  2. 某风险标的收盘价 < 其 MA(window) − atr_multiple·ATR(atr_window)
     → t+1 卖出该标的全部持仓，所得买入 511010；
  3. 某空仓标的重回 MA(window) + atr_multiple·ATR(atr_window) 之上
     → t+1 再买入，买入金额 = 当时 511010 市值 / 当时空仓标的数；
  4. 每月首/末交易日再平衡一次（slot_equal：7 个等额槽位，空仓槽位的钱合并停在 511010）。

不配置 ``ATR_WINDOW`` 时退化为纯 MA 阈值（与旧版一致）。

同日顺序：先卖 → 再平衡 → 再买。

用法::

    cd /home/gouzi/projects/invest
    uv run python libs/scripts/run_ma_bond_switch_backtest.py \\
        --config libs.scripts.ma_bond_switch_configs.ma200_atr14_bond_8assets

跑完后用 skill 的对照脚本出表::

    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/compare_runs.py \\
        data/backtest_results/ma200_atr14_bond_8assets_<timestamp>

输出目录（``OUTPUT_BASE_DIR/<basename>_<timestamp>/``）：

- ``ma200_bond_switch/top_<N>/``：summary.json / equity_curve.csv / annual_returns.csv /
  trades.csv / state_history.csv / weights.csv / rebalance_log.csv
- ``buyhold_risk<N>/top_<N>/``：等权买入持有基准的 summary.json / equity_curve.csv / annual_returns.csv
- 根目录：run_metadata.json、summary.csv
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "libs"))

from backtesting.ma_bond_switch import (  # noqa: E402
    MABondSwitchConfig,
    simulate_ma_bond_switch,
)
from backtesting.performance import (  # noqa: E402
    annualised_return,
    annualised_volatility,
    compute_periodic_metrics,
    cumulative_return,
    sharpe_ratio,
)
from data_manager.etf_data_manager import get_etf_data_by_symbol  # noqa: E402


# ---------------------------------------------------------------------------
# 数据加载与通用计算
# ---------------------------------------------------------------------------
def load_price_map(symbols: list[str]) -> dict[str, pd.DataFrame]:
    """通过 data_manager 读取 ETF 行情，返回 ``{symbol: DataFrame[open, high, low, close]}``。

    价格口径为东财后复权（分红已并入价格），索引为 DatetimeIndex、升序唯一。
    ``high`` / ``low`` 只有 ATR 带模式下会被引擎使用，普通 MA 模式忽略。
    """
    price_map: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for symbol in symbols:
        try:
            etf = get_etf_data_by_symbol(symbol)
        except Exception:  # noqa: BLE001 - 统一报缺失
            missing.append(symbol)
            continue
        frame = etf.data
        out = pd.DataFrame(
            {
                "open": pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float),
                "high": pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float),
                "low": pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float),
                "close": pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float),
            },
            index=pd.to_datetime(frame["date"]),
        )
        out = out[~out.index.duplicated(keep="last")].sort_index()
        out = out.loc[out["close"] > 0]
        price_map[symbol] = out
    if missing:
        raise SystemExit(f"行情缺失: {missing}")
    return price_map


def build_returns(equity: pd.Series, initial_cash: float) -> pd.Series:
    """由净值序列构造日收益；首日收益 = 期初建仓成本造成的净额变化。"""
    returns = equity.pct_change()
    if len(returns) > 0:
        returns.iloc[0] = float(equity.iloc[0]) / float(initial_cash) - 1.0
    return returns


def drawdown_details(equity: pd.Series) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None]:
    """返回 (最大回撤绝对值, 峰值日, 谷值日)。"""
    if equity.empty:
        return float("nan"), None, None
    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1.0
    trough = pd.Timestamp(drawdown.idxmin())
    peak = pd.Timestamp(equity.loc[:trough].idxmax())
    return abs(float(drawdown.min())), peak, trough


def compute_monthly_turnover(trades: pd.DataFrame, equity: pd.Series) -> float:
    """月均换手（%）= 各月「单边成交额 / 月均组合市值」的月度均值。

    单边成交额 = 当月所有买卖 notional 之和 / 2。
    """
    if trades.empty or equity.empty:
        return 0.0
    notionals = trades.copy()
    notionals["date"] = pd.to_datetime(notionals["date"])
    per_month = notionals.groupby(notionals["date"].dt.to_period("M"))["notional"].sum() / 2.0
    avg_equity = equity.groupby(equity.index.to_period("M")).mean()
    ratio = (per_month / avg_equity).dropna()
    return float(ratio.mean() * 100.0) if not ratio.empty else 0.0


def annual_returns_table(returns: pd.Series) -> pd.DataFrame:
    """自然年收益表。"""
    if returns.empty:
        return pd.DataFrame(columns=["year", "annual_return_pct"])
    rows = [
        {
            "year": int(year),
            "annual_return_pct": round(float((1.0 + group).prod() - 1.0) * 100.0, 4),
        }
        for year, group in returns.groupby(returns.index.year)
    ]
    return pd.DataFrame(rows)


def build_summary(
    *,
    equity: pd.Series,
    returns: pd.Series,
    initial_cash: float,
    risk_free_rate: float,
    commission: float,
    experiment_name: str,
    top_n: int,
    rebalance_interval_days: int,
    monthly_turnover_pct: float,
    rebalance_count: int,
    eligible_symbol_count: int,
    recent_complete_date: str,
) -> dict:
    """按 wide_momentum 运行产物的字段口径生成 summary dict。"""
    cumulative = cumulative_return(returns) if not returns.empty else float("nan")
    annualised = annualised_return(returns) if not returns.empty else float("nan")
    volatility = annualised_volatility(returns) if len(returns) >= 2 else float("nan")
    sharpe = sharpe_ratio(returns, risk_free_rate=risk_free_rate) if len(returns) >= 2 else None
    max_drawdown, peak_date, trough_date = drawdown_details(equity)
    calmar = None
    if (
        not math.isnan(annualised)
        and not math.isnan(max_drawdown)
        and max_drawdown > 0
    ):
        calmar = annualised / max_drawdown

    periodic_metrics = None
    if len(returns) >= 2:
        try:
            periodic_df = compute_periodic_metrics(
                returns, freq="YE", risk_free_rate=risk_free_rate
            )
            if not periodic_df.empty:
                periodic_metrics = [
                    {key: (float(value) if isinstance(value, (int, float)) else value)
                     for key, value in record.items()}
                    for record in periodic_df.to_dict(orient="records")
                ]
        except Exception:  # noqa: BLE001 - 分段统计失败不影响主指标
            periodic_metrics = None

    def _round(value: float | None, digits: int = 4) -> float | None:
        if value is None:
            return None
        if isinstance(value, float) and math.isnan(value):
            return None
        return round(float(value), digits)

    return {
        "top_n": int(top_n),
        "experiment_name": experiment_name,
        "date_range_start": str(equity.index[0].date()) if len(equity) else "",
        "date_range_end": str(equity.index[-1].date()) if len(equity) else "",
        "recent_complete_date": recent_complete_date,
        "eligible_symbol_count": int(eligible_symbol_count),
        "pool_stable_start_month": None,
        "risk_free_rate_pct": _round(risk_free_rate * 100.0),
        "commission_pct": _round(commission * 100.0),
        "rebalance_interval_days": int(rebalance_interval_days),
        "cumulative_return_pct": _round(cumulative * 100.0),
        "annualised_return_pct": _round(annualised * 100.0),
        "annualised_volatility_pct": _round(volatility * 100.0),
        "sharpe": _round(sharpe),
        "max_drawdown_pct": _round(max_drawdown * 100.0),
        "max_drawdown_peak_date": str(peak_date.date()) if peak_date is not None else None,
        "max_drawdown_trough_date": str(trough_date.date()) if trough_date is not None else None,
        "calmar": _round(calmar),
        "rebalance_win_rate_pct": None,
        "monthly_turnover_pct": _round(monthly_turnover_pct),
        "rebalance_count": int(rebalance_count),
        "completed_period_count": int(len(returns)),
        "stop_count": None,
        "stop_avg_pnl_pct": None,
        "stop_total_commission": None,
        "periodic_metrics": periodic_metrics,
    }


def build_equal_weight_buyhold(
    price_map: dict[str, pd.DataFrame],
    symbols: tuple[str, ...],
    trading_dates: pd.DatetimeIndex,
    initial_cash: float,
    cost_rate: float,
    exec_price: str,
) -> pd.Series:
    """等权买入持有（期初一次性建仓、之后不再平衡）的净值序列。"""
    exec_col = "open" if exec_price == "open" else "close"
    close_frame = pd.DataFrame(
        {symbol: price_map[symbol]["close"].reindex(trading_dates).ffill() for symbol in symbols}
    )
    exec_frame = pd.DataFrame(
        {symbol: price_map[symbol][exec_col].reindex(trading_dates).ffill() for symbol in symbols}
    )
    if close_frame.isna().any().any() or exec_frame.isna().any().any():
        raise ValueError("基准构建失败：存在起始日之前无行情的标的")
    slot_cash = initial_cash / float(len(symbols))
    equity = pd.Series(0.0, index=trading_dates, dtype=float)
    for symbol in symbols:
        entry_price = float(exec_frame[symbol].iloc[0])
        shares = slot_cash / (entry_price * (1.0 + cost_rate))
        equity = equity + close_frame[symbol] * shares
    return equity


# ---------------------------------------------------------------------------
# 落盘
# ---------------------------------------------------------------------------
def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _write_equity_curve(
    path: Path,
    equity: pd.Series,
    returns: pd.Series,
    *,
    initial_cash: float,
    extra: dict[str, pd.Series] | None = None,
) -> None:
    frame = pd.DataFrame({"equity": equity, "daily_return": returns})
    # 累计收益以期初资金为基准（首日的建仓成本计入）
    frame["cumulative_return_pct"] = (equity / float(initial_cash) - 1.0) * 100.0
    if extra:
        for column, series in extra.items():
            frame[column] = series.reindex(frame.index)
    frame.index.name = "date"
    frame.to_csv(path, encoding="utf-8-sig", float_format="%.10g")


def _plot_equity_curve(
    path: Path,
    equity: pd.Series,
    *,
    initial_cash: float,
    title: str,
    benchmark_equity: pd.Series | None = None,
) -> None:
    """把累计收益渲染成 PNG（策略 vs 基准），与 CSV 一起落盘。"""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    strategy_cum = (equity.astype(float) / float(initial_cash) - 1.0) * 100.0
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(strategy_cum.index, strategy_cum.to_numpy(), linewidth=1.8, label="Strategy")
    if benchmark_equity is not None:
        bench = benchmark_equity.reindex(equity.index).astype(float)
        bench_cum = (bench / float(initial_cash) - 1.0) * 100.0
        ax.plot(bench_cum.index, bench_cum.to_numpy(), linewidth=1.2, alpha=0.8, label="Benchmark")
        ax.legend(frameon=False)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (%)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_variant(
    directory: Path,
    *,
    summary: dict,
    equity: pd.Series,
    returns: pd.Series,
    annual: pd.DataFrame,
    initial_cash: float,
    extra: dict[str, pd.Series] | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "summary.json", summary)
    _write_equity_curve(
        directory / "equity_curve.csv",
        equity,
        returns,
        initial_cash=initial_cash,
        extra=extra,
    )
    annual.to_csv(directory / "annual_returns.csv", index=False, encoding="utf-8-sig")
    _plot_equity_curve(
        directory / "equity_curve.png",
        equity,
        initial_cash=initial_cash,
        title=str(summary.get("experiment_name", "equity curve")),
        benchmark_equity=(extra or {}).get("benchmark_equity"),
    )


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MA/ATR 带切换 + 国债停泊 组合回测（t 日信号，t+1 成交）"
    )
    parser.add_argument(
        "--config",
        default="libs.scripts.ma_bond_switch_configs.ma200_bond_8assets",
        help="配置模块路径",
    )
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--cash", type=float, default=None)
    parser.add_argument("--commission", type=float, default=None)
    parser.add_argument("--slippage", type=float, default=None, help="单边滑点（小数）")
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument(
        "--atr-window", type=int, default=None, help="ATR 窗口；传入 0 表示关闭 ATR 带"
    )
    parser.add_argument("--atr-multiple", type=float, default=None, help="带宽 = ATR 的倍数")
    parser.add_argument("--atr-smoothing", choices=("wilder", "sma"), default=None)
    parser.add_argument("--exec-price", choices=("open", "close"), default=None)
    parser.add_argument("--rebalance-day", choices=("first", "last", "none"), default=None)
    parser.add_argument("--rebalance-mode", choices=("slot_equal", "active_only"), default=None)
    parser.add_argument("--tag", default=None, help="输出目录标签")
    args = parser.parse_args(argv)

    try:
        cfg = importlib.import_module(args.config)
    except ModuleNotFoundError as exc:
        raise SystemExit(f"无法导入配置模块 {args.config}: {exc}") from exc

    risk_symbols = tuple(getattr(cfg, "RISK_SYMBOLS"))
    bond_symbol = str(getattr(cfg, "BOND_SYMBOL"))
    benchmark_symbols = tuple(getattr(cfg, "BENCHMARK_SYMBOLS", risk_symbols))
    window = int(args.window if args.window is not None else getattr(cfg, "WINDOW", 200))
    raw_atr_window = (
        args.atr_window if args.atr_window is not None else getattr(cfg, "ATR_WINDOW", None)
    )
    atr_window = int(raw_atr_window) if raw_atr_window is not None else None
    if atr_window is not None and atr_window <= 0:
        atr_window = None  # 0 / 负数 = 关闭 ATR 带
    atr_multiple = float(
        args.atr_multiple
        if args.atr_multiple is not None
        else getattr(cfg, "ATR_MULTIPLE", 1.0)
    )
    atr_smoothing = args.atr_smoothing or str(getattr(cfg, "ATR_SMOOTHING", "wilder"))
    initial_cash = float(args.cash if args.cash is not None else getattr(cfg, "INITIAL_CASH", 1_000_000.0))
    commission = float(
        args.commission if args.commission is not None else getattr(cfg, "COMMISSION", 0.0)
    )
    slippage_perc = float(
        args.slippage if args.slippage is not None else getattr(cfg, "SLIPPAGE_PERC", 0.0)
    )
    exec_price = args.exec_price or str(getattr(cfg, "EXEC_PRICE", "close"))
    rebalance_day = args.rebalance_day or str(getattr(cfg, "REBALANCE_DAY", "first"))
    rebalance_mode = args.rebalance_mode or str(getattr(cfg, "REBALANCE_MODE", "slot_equal"))
    start_date = args.start_date or getattr(cfg, "START_DATE", None)
    end_date = args.end_date or getattr(cfg, "END_DATE", None)
    risk_free_rate = float(getattr(cfg, "RISK_FREE_RATE", 0.02))
    output_base_dir = Path(getattr(cfg, "OUTPUT_BASE_DIR", "data/backtest_results"))
    tag = args.tag or str(getattr(cfg, "BASENAME_TAG", "ma_bond_switch"))
    cost_rate = commission + slippage_perc

    all_symbols = list(risk_symbols) + [bond_symbol]
    if len(set(all_symbols)) != len(all_symbols):
        raise SystemExit(f"标的池存在重复代码: {all_symbols}")
    price_map = load_price_map(all_symbols)

    engine_config = MABondSwitchConfig(
        risk_symbols=risk_symbols,
        bond_symbol=bond_symbol,
        window=window,
        atr_window=atr_window,
        atr_multiple=atr_multiple,
        atr_smoothing=atr_smoothing,
        initial_cash=initial_cash,
        commission=commission,
        slippage_perc=slippage_perc,
        exec_price=exec_price,
        rebalance_mode=rebalance_mode,
        rebalance_day=rebalance_day,
        start_date=start_date,
        end_date=end_date,
    )
    result = simulate_ma_bond_switch(price_map, engine_config)

    equity = result.equity_curve["value"].astype(float)
    if len(equity) < 2:
        raise SystemExit("回测区间不足 2 个交易日，请检查 start_date/end_date 与行情覆盖")
    trading_dates = pd.DatetimeIndex(equity.index)
    returns = build_returns(equity, initial_cash)
    recent_complete_date = str(max(frame.index[-1] for frame in price_map.values()).date())

    # ── 基准：等权买入持有（不再平衡） ──
    benchmark_equity = build_equal_weight_buyhold(
        price_map,
        benchmark_symbols,
        trading_dates,
        initial_cash,
        cost_rate,
        exec_price,
    )
    benchmark_returns = build_returns(benchmark_equity, initial_cash)

    # ── 指标 ──
    strategy_summary = build_summary(
        equity=equity,
        returns=returns,
        initial_cash=initial_cash,
        risk_free_rate=risk_free_rate,
        commission=cost_rate,
        experiment_name="ma200_bond_switch",
        top_n=len(risk_symbols),
        rebalance_interval_days=1,
        monthly_turnover_pct=compute_monthly_turnover(result.trades, equity),
        rebalance_count=int(
            (result.rebalance_log["kind"] == "monthly").sum()
            if "kind" in result.rebalance_log.columns
            else 0
        ),
        eligible_symbol_count=len(all_symbols),
        recent_complete_date=recent_complete_date,
    )
    benchmark_summary = build_summary(
        equity=benchmark_equity,
        returns=benchmark_returns,
        initial_cash=initial_cash,
        risk_free_rate=risk_free_rate,
        commission=cost_rate,
        experiment_name="equal_weight_buyhold",
        top_n=len(benchmark_symbols),
        rebalance_interval_days=0,
        monthly_turnover_pct=0.0,
        rebalance_count=0,
        eligible_symbol_count=len(benchmark_symbols),
        recent_complete_date=recent_complete_date,
    )

    # ── 落盘 ──
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_base_dir / f"{tag}_{timestamp}"
    strategy_dir = run_dir / "ma200_bond_switch" / f"top_{len(risk_symbols)}"
    benchmark_dir = run_dir / f"buyhold_risk{len(benchmark_symbols)}" / f"top_{len(benchmark_symbols)}"

    save_variant(
        strategy_dir,
        summary=strategy_summary,
        equity=equity,
        returns=returns,
        annual=annual_returns_table(returns),
        initial_cash=initial_cash,
        extra={"benchmark_equity": benchmark_equity.reindex(equity.index)},
    )
    save_variant(
        benchmark_dir,
        summary=benchmark_summary,
        equity=benchmark_equity,
        returns=benchmark_returns,
        annual=annual_returns_table(benchmark_returns),
        initial_cash=initial_cash,
    )
    result.trades.to_csv(strategy_dir / "trades.csv", index=False, encoding="utf-8-sig")
    result.state_history.to_csv(strategy_dir / "state_history.csv", encoding="utf-8-sig")
    result.weights.to_csv(strategy_dir / "weights.csv", encoding="utf-8-sig")
    result.rebalance_log.to_csv(strategy_dir / "rebalance_log.csv", index=False, encoding="utf-8-sig")

    summary_rows = []
    for label, summary in (("ma200_bond_switch", strategy_summary), ("buyhold", benchmark_summary)):
        summary_rows.append(
            {
                "run": run_dir.name,
                "variant": label,
                "top_n": summary["top_n"],
                "period": f"{summary['date_range_start']} ~ {summary['date_range_end']}",
                "annualised_return_pct": summary["annualised_return_pct"],
                "annualised_volatility_pct": summary["annualised_volatility_pct"],
                "sharpe": summary["sharpe"],
                "calmar": summary["calmar"],
                "max_drawdown_pct": summary["max_drawdown_pct"],
                "max_drawdown_peak_date": summary["max_drawdown_peak_date"],
                "max_drawdown_trough_date": summary["max_drawdown_trough_date"],
                "monthly_turnover_pct": summary["monthly_turnover_pct"],
                "rebalance_count": summary["rebalance_count"],
                "commission_bp": round(cost_rate * 10000.0, 4),
            }
        )
    pd.DataFrame(summary_rows).to_csv(run_dir / "summary.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "generated_at": timestamp,
        "runner": "libs/scripts/run_ma_bond_switch_backtest.py",
        "config_module": args.config,
        "symbols": all_symbols,
        "risk_symbols": list(risk_symbols),
        "bond_symbol": bond_symbol,
        "benchmark_symbols": list(benchmark_symbols),
        "window": window,
        "atr_window": atr_window,
        "atr_multiple": atr_multiple,
        "atr_smoothing": atr_smoothing,
        "initial_cash": initial_cash,
        "commission": commission,
        "slippage_perc": slippage_perc,
        "cost_rate": cost_rate,
        "exec_price": exec_price,
        "rebalance_mode": rebalance_mode,
        "rebalance_day": rebalance_day,
        "start_date": strategy_summary["date_range_start"],
        "end_date": strategy_summary["date_range_end"],
        "data_cutoff": recent_complete_date,
        "trading_days": int(len(trading_dates)),
        "risk_free_rate": risk_free_rate,
        "strategy_dir": str(strategy_dir),
        "benchmark_dir": str(benchmark_dir),
        "notes": (
            "t 日收盘出信号、t+1 日按 exec_price 成交；价格口径为东财后复权；"
            f"信号带 = MA{window} {'±' if atr_window is not None else ''} "
            + (
                f"{atr_multiple:g}*ATR{atr_window}({atr_smoothing})"
                if atr_window is not None
                else "(无 ATR 带，纯均线阈值)"
            )
        ),
    }
    _write_json(run_dir / "run_metadata.json", metadata)

    print(f"输出目录: {run_dir}")
    print(
        f"区间: {strategy_summary['date_range_start']} ~ {strategy_summary['date_range_end']}"
        f"  交易日: {len(trading_dates)}  数据截至: {recent_complete_date}"
    )
    print(
        "策略: 年化 {:.2f}%  夏普 {:.2f}  卡玛 {:.2f}  最大回撤 {:.2f}%".format(
            strategy_summary["annualised_return_pct"] or 0.0,
            strategy_summary["sharpe"] or 0.0,
            strategy_summary["calmar"] or 0.0,
            strategy_summary["max_drawdown_pct"] or 0.0,
        )
    )
    print(
        "基准: 年化 {:.2f}%  夏普 {:.2f}  卡玛 {:.2f}  最大回撤 {:.2f}%".format(
            benchmark_summary["annualised_return_pct"] or 0.0,
            benchmark_summary["sharpe"] or 0.0,
            benchmark_summary["calmar"] or 0.0,
            benchmark_summary["max_drawdown_pct"] or 0.0,
        )
    )
    print(
        "对照命令: .venv/bin/python "
        ".dsh/skills/cross-section-backtest/scripts/compare_runs.py "
        f"{strategy_dir} {benchmark_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
