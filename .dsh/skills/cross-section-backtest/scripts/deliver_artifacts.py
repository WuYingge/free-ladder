#!/usr/bin/env python3
"""为一次回测批量补齐交付物：净值曲线图、持仓时间表、标的收益贡献表。

读取运行目录下每个变体（含 ``equity_curve.csv`` 的目录），输出到同目录：

- ``equity_curve.png``：累计收益曲线（有 ``benchmark_equity`` 列时叠加基准）；已存在则跳过；
- ``holdings.csv``：每个标的的首次/末次持有日、持有交易日数、平均/最大权重；
- ``attribution.csv``：每个标的的收益贡献（%）与贡献占比；
- ``holdings_attribution.png``：持有天数与收益贡献并排条形图。

权重来源按优先级自动识别：

1. ``weights.csv``：逐日权重（如 ma_bond 切换回测）；
2. ``rebalance_log.csv``：逐期权重（``executed_weights_open``，如宽动量/股票动量回测），
   从执行日持有到下一执行日前一天。

收益贡献口径：``contribution_t = w_{t-1} * r_t``，其中 ``r_t`` 为标的收盘价日收益，
``w`` 为 ``executed_weights_open``（无成本分摊、不含现金仓位）。用于横向比较，
不等于逐笔交易盈亏。

用法::

    # 处理整个运行目录（所有变体）
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/deliver_artifacts.py \\
        --run-dir data/backtest_results/ma200_bond_8assets_20261111_233816

    # 股票回测需显式指定 --kind stock
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/deliver_artifacts.py \\
        --run-dir data/backtest_results/<stock_run> --kind stock

    # 强制重画净值曲线
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/deliver_artifacts.py \\
        --run-dir <run> --force-equity-plot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[4]
for _entry in (PROJECT_ROOT, PROJECT_ROOT / "libs"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

_EPS = 1e-9
_TOP_N_PLOT = 20


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------
def load_equity_curve(variant_dir: Path) -> pd.DataFrame:
    """读取 ``equity_curve.csv``，返回以交易日为索引的 DataFrame。"""
    frame = pd.read_csv(
        variant_dir / "equity_curve.csv",
        encoding="utf-8-sig",
        parse_dates=["date"],
        index_col="date",
    )
    frame.index = pd.DatetimeIndex(frame.index)
    return frame.sort_index()


def _parse_weights_json(value: object) -> dict[str, float]:
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        raw = json.loads(value)
    except json.JSONDecodeError:
        return {}
    if not isinstance(raw, dict):
        return {}
    result: dict[str, float] = {}
    for symbol, weight in raw.items():
        try:
            result[str(symbol)] = float(weight)
        except (TypeError, ValueError):
            continue
    return result


def build_daily_weights(variant_dir: Path, equity_index: pd.DatetimeIndex) -> pd.DataFrame | None:
    """构造逐日权重矩阵（行=交易日，列=标的）；无权重文件时返回 None。"""
    weights_path = variant_dir / "weights.csv"
    if weights_path.exists():
        frame = pd.read_csv(
            weights_path, encoding="utf-8-sig", parse_dates=["date"], index_col="date"
        )
        frame.index = pd.DatetimeIndex(frame.index)
        frame = frame.reindex(equity_index).ffill().fillna(0.0).astype(float)
        return frame

    rebalance_path = variant_dir / "rebalance_log.csv"
    if not rebalance_path.exists():
        return None
    log = pd.read_csv(rebalance_path, encoding="utf-8-sig")
    if "execution_date" not in log.columns or "executed_weights_open" not in log.columns:
        return None
    rows: list[dict[str, float]] = []
    dates: list[pd.Timestamp] = []
    for _, record in log.iterrows():
        weights = _parse_weights_json(record.get("executed_weights_open"))
        if not weights:
            continue
        dates.append(pd.Timestamp(record["execution_date"]))
        rows.append(weights)
    if not rows:
        return None
    frame = pd.DataFrame(rows, index=pd.DatetimeIndex(dates)).fillna(0.0)
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.reindex(equity_index, method="ffill").fillna(0.0)
    return frame.astype(float)


def _load_close_loader(kind: str):
    if kind == "stock":
        from data_manager.stock_data_manager import get_stock_data_by_symbol as loader

        return loader
    from data_manager.etf_data_manager import get_etf_data_by_symbol as loader

    return loader


def load_daily_closes(
    symbols: Iterable[str], equity_index: pd.DatetimeIndex, kind: str
) -> pd.DataFrame:
    """用 data_manager 取标的收盘价，对齐到回测交易日并前向填充。"""
    loader = _load_close_loader(kind)
    columns: dict[str, pd.Series] = {}
    for symbol in symbols:
        try:
            data = loader(str(symbol)).data.copy()
        except Exception as exc:  # noqa: BLE001 - 缺失标的不阻塞其他标的
            print(f"  ⚠️  跳过 {symbol}：{exc}")
            continue
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data = data.dropna(subset=["date"]).set_index("date").sort_index()
        close = pd.to_numeric(data["close"], errors="coerce").astype(float)
        close = close[~close.index.duplicated(keep="last")].reindex(equity_index).ffill()
        columns[str(symbol)] = close
    if not columns:
        return pd.DataFrame(index=equity_index)
    return pd.DataFrame(columns).reindex(equity_index)


def load_daily_returns(
    symbols: Iterable[str], equity_index: pd.DatetimeIndex, kind: str
) -> pd.DataFrame:
    """取对齐后的日收益矩阵（收益 = 收盘价 pct_change）。"""
    closes = load_daily_closes(symbols, equity_index, kind)
    if closes.empty:
        return closes
    return closes.pct_change()


def build_weights_from_trades(
    variant_dir: Path,
    equity: pd.Series,
    equity_index: pd.DatetimeIndex,
    kind: str,
) -> pd.DataFrame | None:
    """无权重文件时，用 ``trades.csv`` 的持仓股数 × 收盘价 / 净值反推逐日权重。"""
    trades_path = variant_dir / "trades.csv"
    if not trades_path.exists():
        return None
    trades = pd.read_csv(trades_path, encoding="utf-8-sig")
    required = {"date", "symbol", "side", "shares"}
    if not required.issubset(trades.columns):
        return None
    trades["date"] = pd.to_datetime(trades["date"], errors="coerce")
    trades = trades.dropna(subset=["date"])
    trades["shares"] = pd.to_numeric(trades["shares"], errors="coerce").fillna(0.0)
    sign = np.where(
        trades["side"].astype(str).str.lower().str.startswith("s"), -1.0, 1.0
    )
    trades["signed_shares"] = trades["shares"] * sign
    pivot = (
        trades.groupby(["date", "symbol"])["signed_shares"]
        .sum()
        .unstack(fill_value=0.0)
        .sort_index()
    )
    shares = pivot.reindex(equity_index, fill_value=0.0).cumsum().ffill().fillna(0.0)
    closes = load_daily_closes(shares.columns, equity_index, kind)
    common = [c for c in shares.columns if c in closes.columns]
    if not common:
        return None
    values = shares[common] * closes[common]
    weights = values.div(equity.reindex(equity_index).replace(0.0, np.nan), axis=0)
    return weights.fillna(0.0).clip(lower=0.0).astype(float)


def build_weights_from_metadata(
    variant_dir: Path, equity_index: pd.DatetimeIndex
) -> pd.DataFrame | None:
    """无权重、无交易记录时（如买入持有基准），用 run_metadata 的标的池构造等权。"""
    metadata_path = next(
        (anchor / "run_metadata.json" for anchor in (variant_dir, *variant_dir.parents) if (anchor / "run_metadata.json").exists()),
        None,
    )
    if metadata_path is None:
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    symbols = metadata.get("benchmark_symbols") or metadata.get("risk_symbols") or metadata.get("symbols")
    if not symbols:
        return None
    symbols = [str(symbol) for symbol in symbols]
    weight = 1.0 / float(len(symbols))
    return pd.DataFrame(
        {symbol: weight for symbol in symbols}, index=pd.DatetimeIndex(equity_index)
    )


# ---------------------------------------------------------------------------
# 计算
# ---------------------------------------------------------------------------
def compute_holdings(weights: pd.DataFrame) -> pd.DataFrame:
    """按逐日权重计算每个标的的持有区间与持有天数。"""
    if weights.empty:
        return pd.DataFrame(
            columns=["symbol", "first_hold_date", "last_hold_date", "holding_days", "avg_weight", "max_weight"]
        )
    records: list[dict[str, object]] = []
    for symbol in weights.columns:
        series = weights[symbol].astype(float)
        held = series[series > _EPS]
        if held.empty:
            continue
        records.append(
            {
                "symbol": str(symbol),
                "first_hold_date": held.index[0].date().isoformat(),
                "last_hold_date": held.index[-1].date().isoformat(),
                "holding_days": int(held.shape[0]),
                "avg_weight": round(float(held.mean()), 6),
                "max_weight": round(float(held.max()), 6),
            }
        )
    result = pd.DataFrame(records)
    if result.empty:
        return result
    return result.sort_values("holding_days", ascending=False).reset_index(drop=True)


def compute_contribution(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """收益贡献 = 上一交易日权重 × 当日收益；不含成本与现金。"""
    common = [c for c in weights.columns if c in returns.columns]
    if not common:
        return pd.DataFrame(columns=["symbol", "contribution_pct", "share_pct"])
    aligned_returns = returns[common].reindex(weights.index).fillna(0.0)
    daily = weights[common].shift(1).fillna(0.0) * aligned_returns
    total = daily.sum(axis=0) * 100.0
    gross = float(total.abs().sum())
    records = [
        {
            "symbol": str(symbol),
            "contribution_pct": round(float(value), 4),
            "share_pct": round(float(value) / gross * 100.0, 2) if gross > 0 else 0.0,
        }
        for symbol, value in total.items()
    ]
    result = pd.DataFrame(records)
    if result.empty:
        return result
    return result.sort_values("contribution_pct", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------
def ensure_equity_plot(variant_dir: Path, *, force: bool = False) -> Path | None:
    """确保 ``equity_curve.png`` 存在；缺失时从 CSV 画累计收益曲线。"""
    output = variant_dir / "equity_curve.png"
    if output.exists() and not force:
        return output
    frame = load_equity_curve(variant_dir)
    initial = float(frame["equity"].iloc[0])
    initial_cash = initial if initial > 0 else 1.0
    cumulative = (frame["equity"].astype(float) / initial_cash - 1.0) * 100.0
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frame.index, cumulative.to_numpy(), linewidth=1.8, label="Strategy")
    if "benchmark_equity" in frame.columns:
        bench = frame["benchmark_equity"].astype(float)
        bench_cum = (bench / bench.dropna().iloc[0] - 1.0) * 100.0
        ax.plot(bench.index, bench_cum.to_numpy(), linewidth=1.2, alpha=0.8, label="Benchmark")
        ax.legend(frameon=False)
    ax.set_title(variant_dir.name)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (%)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_holdings_attribution(
    holdings: pd.DataFrame, contribution: pd.DataFrame, output: Path
) -> None:
    """持有天数与收益贡献并排条形图。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    hold = holdings.head(_TOP_N_PLOT).iloc[::-1]
    axes[0].barh(hold["symbol"].astype(str), hold["holding_days"].astype(float), color="#4C78A8")
    axes[0].set_title("Holding days")
    axes[0].set_xlabel("Trading days")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].tick_params(axis="y", labelsize=7)

    contrib = contribution.copy()
    contrib = pd.concat(
        [contrib.head(_TOP_N_PLOT // 2), contrib.tail(_TOP_N_PLOT // 2)]
    ).drop_duplicates(subset=["symbol"])
    contrib = contrib.sort_values("contribution_pct")
    colors = ["#E45756" if v < 0 else "#54A24B" for v in contrib["contribution_pct"]]
    axes[1].barh(contrib["symbol"].astype(str), contrib["contribution_pct"].astype(float), color=colors)
    axes[1].set_title("Return contribution (%)")
    axes[1].set_xlabel("Contribution (%)")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].tick_params(axis="y", labelsize=7)

    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def find_variants(run_dir: Path) -> list[Path]:
    return sorted({path.parent for path in run_dir.rglob("equity_curve.csv")})


def process_variant(variant_dir: Path, *, kind: str, force_equity_plot: bool) -> dict[str, object]:
    frame = load_equity_curve(variant_dir)
    equity_index = pd.DatetimeIndex(frame.index)
    ensure_equity_plot(variant_dir, force=force_equity_plot)

    weights = build_daily_weights(variant_dir, equity_index)
    if weights is None or weights.empty:
        weights = build_weights_from_trades(
            variant_dir, frame["equity"].astype(float), equity_index, kind
        )
    if weights is None or weights.empty:
        weights = build_weights_from_metadata(variant_dir, equity_index)
    if weights is None or weights.empty:
        print(f"  ⚠️  {variant_dir}: 找不到可用的权重文件，只能交付净值曲线")
        return {"variant": str(variant_dir), "holdings": 0, "symbols": 0}

    holdings = compute_holdings(weights)
    returns = load_daily_returns(weights.columns, equity_index, kind)
    contribution = compute_contribution(weights, returns)

    holdings.to_csv(variant_dir / "holdings.csv", index=False, encoding="utf-8-sig")
    contribution.to_csv(variant_dir / "attribution.csv", index=False, encoding="utf-8-sig")
    plot_holdings_attribution(holdings, contribution, variant_dir / "holdings_attribution.png")
    print(
        f"  ✅ {variant_dir}: {len(holdings)} 个标的，持有天数合计 "
        f"{int(holdings['holding_days'].sum()) if not holdings.empty else 0}，"
        f"输出 holdings.csv / attribution.csv / holdings_attribution.png"
    )
    return {"variant": str(variant_dir), "holdings": len(holdings), "symbols": len(weights.columns)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="补齐回测交付物：净值曲线图、持仓时间表、收益贡献表。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="回测运行目录")
    parser.add_argument("--kind", choices=("etf", "stock"), default="etf", help="标的类型，默认 etf")
    parser.add_argument("--force-equity-plot", action="store_true", help="强制重画净值曲线")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.expanduser().resolve()
    variants = find_variants(run_dir)
    if not variants:
        print(f"❌ {run_dir} 下找不到 equity_curve.csv")
        return 1
    print(f"运行目录: {run_dir}")
    print(f"变体数:   {len(variants)}")
    for variant in variants:
        print(f"\n▶ {variant}")
        process_variant(variant, kind=args.kind, force_equity_plot=args.force_equity_plot)
    print("\n完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
