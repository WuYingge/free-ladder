from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from compare_runs import (
    build_records,
    compute_drawdown_durations,
    discover_summaries,
    parse_location,
)


def test_compute_drawdown_durations_known_series() -> None:
    """一段深回撤 + 一段更长且末尾未恢复的水下期。"""
    dates = pd.bdate_range("2024-01-02", periods=30)
    values = [
        100, 110, 115, 120,          # 0-3 新高，峰值 120
        118, 112, 105, 100, 95, 92, 90,  # 4-10 水下，谷底 90
        95, 105, 115, 120,           # 11-14 恢复前高
        122, 125,                    # 15-16 新高，峰值 125
        124, 121, 118, 115, 112,     # 17-21 水下
        108, 104, 101, 99, 98, 97, 96, 95,  # 22-29 继续下跌，未恢复
    ]
    equity = pd.Series(values, index=dates, dtype=float)

    result = compute_drawdown_durations(equity)

    # 最大回撤：峰值 index[3]=120 → 谷底 index[10]=90，位置差 7 个交易日
    assert result["max_drawdown_days"] == 7
    # 最长水下期：峰值 index[16]=125 → 样本末 index[29]，含端点共 14 个交易日
    assert result["longest_underwater_days"] == 14
    assert result["longest_underwater_start"] == dates[16].date().isoformat()
    assert result["longest_underwater_end"] == dates[29].date().isoformat()


def test_compute_drawdown_durations_monotonic() -> None:
    dates = pd.bdate_range("2024-01-02", periods=5)
    equity = pd.Series([100, 101, 102, 103, 104], index=dates, dtype=float)

    result = compute_drawdown_durations(equity)

    assert result["max_drawdown_days"] == 0
    assert result["longest_underwater_days"] == 0
    assert result["longest_underwater_start"] is None
    assert result["longest_underwater_end"] is None


def _write_variant(
    root: Path,
    group: str,
    grid: str,
    top_n: int,
    start: str = "2024-01-02",
) -> Path:
    """造一个新版结构的变体目录，返回 summary.json 路径。"""
    variant_dir = root / group / grid / f"top_{top_n}"
    variant_dir.mkdir(parents=True)
    summary = {
        "top_n": top_n,
        "experiment_name": f"exp_{top_n}",
        "date_range_start": start,
        "date_range_end": "2024-02-01",
        "recent_complete_date": "2024-02-01",
        "commission_pct": 0.025,
        "annualised_return_pct": 20.0 + top_n,
        "annualised_volatility_pct": 15.0,
        "sharpe": 1.5,
        "calmar": 2.0,
        "max_drawdown_pct": 10.0,
        "max_drawdown_peak_date": start,
        "max_drawdown_trough_date": "2024-01-10",
        "monthly_turnover_pct": 30.0,
        "rebalance_count": 12,
    }
    summary_path = variant_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")

    dates = pd.bdate_range(start, periods=4)
    pd.DataFrame(
        {
            "date": dates,
            "equity": [100.0, 105.0, 95.0, 102.0],
            "cash": 0.0,
            "daily_return": 0.0,
            "cumulative_return_pct": 0.0,
        }
    ).to_csv(variant_dir / "equity_curve.csv", index=False, encoding="utf-8-sig")
    return summary_path


def test_discover_and_parse_new_layout(tmp_path: Path) -> None:
    root = tmp_path / "run_a"
    _write_variant(root, "wide_momentum_grpA", "top5_sd20240102", 5)
    _write_variant(root, "wide_momentum_grpA", "top10_sd20240102", 10)
    # 旧版根 summary.csv 存在时不应重复计入
    (root / "summary.csv").write_text("top_n,sharpe\n5,1.0\n", encoding="utf-8-sig")

    discovered = discover_summaries([root])
    assert len(discovered) == 2
    assert {path.name for _, path, _ in discovered} == {"summary.json"}

    locations = {parse_location(path) for _, path, _ in discovered}
    assert locations == {("grpA", "top5_sd20240102"), ("grpA", "top10_sd20240102")}

    records = build_records([root])
    assert len(records) == 2
    assert {record["group"] for record in records} == {"grpA"}
    assert {record["top_n"] for record in records} == {5, 10}
    assert all(record["mdd_days"] == 1 for record in records)
    assert all(record["longest_underwater_days"] > 0 for record in records)


def test_discover_falls_back_to_root_summary_csv(tmp_path: Path) -> None:
    root = tmp_path / "legacy_run"
    root.mkdir()
    pd.DataFrame(
        [
            {
                "top_n": 20,
                "date_range_start": "2024-01-02",
                "date_range_end": "2024-02-01",
                "commission_pct": 0.025,
                "annualised_return_pct": 30.0,
                "annualised_volatility_pct": 20.0,
                "sharpe": 1.2,
                "calmar": 1.8,
                "max_drawdown_pct": 12.0,
                "monthly_turnover_pct": 40.0,
                "rebalance_count": 10,
            }
        ]
    ).to_csv(root / "summary.csv", index=False, encoding="utf-8-sig")

    discovered = discover_summaries([root])
    assert len(discovered) == 1
    assert discovered[0][0] == "csv"

    records = build_records([root])
    assert len(records) == 1
    record = records[0]
    assert record["top_n"] == 20
    assert record["commission_bp"] == 2.5
    assert record["mdd_days"] is None
    assert record["longest_underwater_days"] is None
