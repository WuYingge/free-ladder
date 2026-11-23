from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from deliver_artifacts import (
    build_daily_weights,
    build_weights_from_metadata,
    compute_contribution,
    compute_holdings,
    ensure_equity_plot,
)


def _trading_days() -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-02", periods=6)


def _write_equity(variant_dir: Path, dates: pd.DatetimeIndex, values: list[float]) -> None:
    pd.DataFrame(
        {
            "equity": values,
            "daily_return": pd.Series(values).pct_change().to_numpy(),
        },
        index=pd.DatetimeIndex(dates),
    ).rename_axis("date").to_csv(variant_dir / "equity_curve.csv", encoding="utf-8-sig")


def test_build_daily_weights_from_rebalance_log(tmp_path: Path) -> None:
    dates = _trading_days()
    variant = tmp_path / "run" / "grp" / "grid" / "top_2"
    variant.mkdir(parents=True)
    _write_equity(variant, dates, [100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    # 两个执行日：index 1 与 index 4
    weights_rows = [
        {"execution_date": dates[1].date().isoformat(), "executed_weights_open": json.dumps({"A": 0.5, "B": 0.5})},
        {"execution_date": dates[4].date().isoformat(), "executed_weights_open": json.dumps({"A": 1.0})},
    ]
    pd.DataFrame(weights_rows).to_csv(variant / "rebalance_log.csv", index=False)

    weights = build_daily_weights(variant, dates)
    assert weights is not None
    assert list(weights.columns) == ["A", "B"]
    assert weights.loc[dates[0], "A"] == 0.0  # 执行日前空仓
    assert weights.loc[dates[1], "A"] == 0.5
    assert weights.loc[dates[3], "B"] == 0.5  # 持有到下一次执行日前
    assert weights.loc[dates[4], "B"] == 0.0  # 新一期不再持有
    assert weights.loc[dates[5], "A"] == 1.0


def test_build_daily_weights_prefers_weights_csv(tmp_path: Path) -> None:
    dates = _trading_days()
    variant = tmp_path / "v"
    variant.mkdir()
    _write_equity(variant, dates, [100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    pd.DataFrame({"A": [0.0, 0.2, 0.4, 0.4, 0.4, 0.4], "B": [0.8, 0.8, 0.6, 0.6, 0.6, 0.6]}, index=dates).rename_axis("date").to_csv(
        variant / "weights.csv", encoding="utf-8-sig"
    )
    weights = build_daily_weights(variant, dates)
    assert weights is not None
    assert weights.loc[dates[2], "A"] == 0.4


def test_compute_holdings_counts_held_days() -> None:
    dates = _trading_days()
    weights = pd.DataFrame(
        {"A": [0.0, 0.5, 0.5, 0.5, 0.0, 0.0], "B": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]},
        index=dates,
    )
    holdings = compute_holdings(weights).set_index("symbol")
    assert holdings.loc["A", "holding_days"] == 3
    assert holdings.loc["B", "holding_days"] == 2
    assert holdings.loc["A", "first_hold_date"] == dates[1].date().isoformat()
    assert holdings.loc["B", "avg_weight"] == 1.0


def test_compute_contribution_uses_previous_day_weight() -> None:
    dates = _trading_days()
    weights = pd.DataFrame(
        {"A": [0.0, 0.5, 0.5, 0.0, 0.0, 0.0]}, index=dates
    )
    returns = pd.DataFrame(
        {"A": [0.0, 0.02, 0.01, 0.0, 0.0, 0.0]}, index=dates
    )
    contribution = compute_contribution(weights, returns).set_index("symbol")
    # 0.5*0.01 = 0.5%，不含前一日的 0.5*0.02（当时尚未持有）
    assert contribution.loc["A", "contribution_pct"] == 0.5
    assert contribution.loc["A", "share_pct"] == 100.0


def test_build_weights_from_metadata_uses_benchmark_symbols(tmp_path: Path) -> None:
    dates = _trading_days()
    run_dir = tmp_path / "run"
    variant = run_dir / "buyhold" / "top_2"
    variant.mkdir(parents=True)
    (run_dir / "run_metadata.json").write_text(
        json.dumps({"benchmark_symbols": ["A", "B"]}), encoding="utf-8"
    )
    weights = build_weights_from_metadata(variant, dates)
    assert weights is not None
    assert weights.shape == (len(dates), 2)
    assert float(weights.iloc[0].sum()) == 1.0


def test_ensure_equity_plot_creates_png(tmp_path: Path) -> None:
    dates = _trading_days()
    variant = tmp_path / "v"
    variant.mkdir()
    _write_equity(variant, dates, [100.0, 99.0, 101.0, 102.0, 103.0, 104.0])
    output = ensure_equity_plot(variant)
    assert output is not None and output.exists()
    assert output.stat().st_size > 0
