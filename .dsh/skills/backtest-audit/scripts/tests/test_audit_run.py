"""audit_run.py 的行为测试：用 tmp_path 造合成产物，不依赖真实 data/。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import pytest

import audit_run

SCRIPT_PATH = Path(audit_run.__file__).resolve()


# ---------------------------------------------------------------------------
# 造数工具
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: Any) -> None:
    """写一个 UTF-8 JSON 文件（自动建父目录）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """写一个最小 CSV（自动建父目录）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(header)] + [",".join(str(cell) for cell in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _expected_metrics(values: Sequence[float]) -> dict[str, float]:
    """按脚本口径重算累计收益/最大回撤/年化，用于造「自洽」的 summary。"""
    first = float(values[0])
    last = float(values[-1])
    peak = float(values[0])
    drawdown = 0.0
    for value in values:
        peak = max(peak, float(value))
        drawdown = min(drawdown, float(value) / peak - 1.0)
    return {
        "cumulative_return_pct": (last / first - 1.0) * 100.0,
        "max_drawdown_pct": abs(drawdown) * 100.0,
        "annualised_return_pct": ((last / first) ** (252.0 / (len(values) - 1)) - 1.0)
        * 100.0,
    }


def _dates(count: int) -> list[str]:
    """生成连续日期字符串（2026-01-05 起）。"""
    return [f"2026-01-{5 + index:02d}" for index in range(count)]


def _make_wide_run(
    root: Path,
    values: Sequence[float],
    override: dict[str, float] | None = None,
) -> Path:
    """造一个 wide_momentum 结构：root + top_1，summary/equity 自洽。"""
    dates = _dates(len(values))
    metrics = _expected_metrics(values)
    if override:
        metrics.update(override)
    _write_json(
        root / "run_metadata.json",
        {
            "config": {
                "top_n_values": [1],
                "cash": 100000.0,
                "commission": 0.0005,
                "rebalance_interval": 5,
                "start_date": dates[0],
                "end_date": dates[-1],
            },
            "load_errors": [],
            "excluded_symbols": {},
        },
    )
    _write_csv(
        root / "summary.csv",
        [
            "top_n",
            "date_range_start",
            "date_range_end",
            "cumulative_return_pct",
            "annualised_return_pct",
            "max_drawdown_pct",
        ],
        [
            [
                1,
                dates[0],
                dates[-1],
                metrics["cumulative_return_pct"],
                metrics["annualised_return_pct"],
                metrics["max_drawdown_pct"],
            ]
        ],
    )
    _write_json(
        root / "top_1" / "summary.json",
        {
            "top_n": 1,
            "date_range_start": dates[0],
            "date_range_end": dates[-1],
            **metrics,
        },
    )
    _write_csv(
        root / "top_1" / "equity_curve.csv",
        ["date", "equity"],
        [[dates[index], values[index]] for index in range(len(values))],
    )
    return root


def _run_json(
    capsys: pytest.CaptureFixture[str], *paths: Path, extra: Sequence[str] = ()
) -> dict[str, Any]:
    """调用 main 并解析 JSON 输出。"""
    code = audit_run.main([str(path) for path in paths] + list(extra) + ["--json"])
    assert code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    return json.loads(captured.out)


def _codes(report: dict[str, Any]) -> set[str]:
    """取出所有警告代码。"""
    return {item["code"] for item in report["warnings"]}


def _find_fact(report: dict[str, Any], key: str) -> dict[str, str] | None:
    """在关键参数/其它参数里按路径找一条事实。"""
    for item in report["key_facts"] + report["other_facts"]:
        if item["key"] == key:
            return item
    return None


# ---------------------------------------------------------------------------
# 1. wide_momentum 识别与参数抽取
# ---------------------------------------------------------------------------


def test_wide_momentum_kind_and_top_n(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """wide_momentum 结构应被识别，并抽出 top_1 对应参数。"""
    run = _make_wide_run(tmp_path / "wide_run", [100000.0, 101000.0, 102000.0])
    report = _run_json(capsys, run)

    item = report["inputs"][0]
    assert item["kind"] == "wide_momentum"
    evidence = " ".join(item["kind_evidence"])
    assert "top_n_values" in evidence
    assert "top_1" in evidence
    assert item["missing_expected"] == []

    top_values = _find_fact(report, "config.top_n_values")
    assert top_values is not None
    assert top_values["value"] == "[1]"
    top_n = _find_fact(report, "top_n")
    assert top_n is not None and top_n["value"] == "1"
    assert _find_fact(report, "config.cash")["value"] == "100000"
    assert _find_fact(report, "config.commission")["value"] == "0.0005"
    assert _find_fact(report, "config.start_date")["value"] == "2026-01-05"
    assert _find_fact(report, "config.rebalance_interval")["value"] == "5"


# ---------------------------------------------------------------------------
# 2. timing_run 识别与 CSV 概览
# ---------------------------------------------------------------------------


def test_timing_run_kind_and_summary_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """timing_run 靠 config.strategy_cls 识别，summary.csv 给出行数与列。"""
    run = tmp_path / "timing_run"
    run.mkdir()
    _write_json(
        run / "run_metadata.json",
        {
            "run_timestamp": "2026-04-02T22:27:55",
            "total_symbols": 2,
            "config": {
                "strategy_cls": "backtesting.strategies.multi_factor_strategy.MultiFactorTimingStrategy",
                "cash": 100000.0,
                "commission": 0.0005,
            },
            "load_errors": [],
        },
    )
    _write_json(run / "details.json", {"per_symbol": {}})
    _write_json(run / "errors.json", [])
    _write_csv(
        run / "summary.csv",
        [
            "symbol",
            "name",
            "date_range_start",
            "date_range_end",
            "strategy_cumulative_return",
            "benchmark_cumulative_return",
        ],
        [
            ["159972", "地债ETF", "2019-11-08", "2026-04-02", 0.13, 0.26],
            ["511220", "城投债ETF", "2015-02-02", "2026-04-02", 0.29, 0.52],
        ],
    )
    report = _run_json(capsys, run)

    item = report["inputs"][0]
    assert item["kind"] == "timing_run"
    assert any("strategy_cls" in reason for reason in item["kind_evidence"])
    assert item["missing_expected"] == []
    assert report["csv_overview"][0]["rows"] == 2
    assert "symbol" in report["csv_overview"][0]["columns"]
    assert _find_fact(report, "config.strategy_cls") is not None
    codes = _codes(report)
    assert "NO_DATE_RANGE" not in codes
    assert "NO_BENCHMARK" not in codes
    assert "MISSING_SUMMARY" not in codes
    assert "MISSING_EQUITY_CURVE" not in codes


# ---------------------------------------------------------------------------
# 3. 净值与 summary 一致 / 不一致
# ---------------------------------------------------------------------------


def test_equity_and_summary_consistent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """自洽的 summary 与 equity 不应产生 SUMMARY_METRIC_MISMATCH。"""
    run = _make_wide_run(
        tmp_path / "consistent", [100000.0, 100500.0, 101000.0, 100800.0, 102000.0]
    )
    report = _run_json(capsys, run)
    assert "SUMMARY_METRIC_MISMATCH" not in _codes(report)
    assert report["equity_checks"][0]["consistent"] is True
    assert report["equity_checks"][0]["date_min"] == "2026-01-05"


def test_equity_and_summary_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """声明累计收益与净值重算明显不符时应报 SUMMARY_METRIC_MISMATCH。"""
    run = _make_wide_run(
        tmp_path / "mismatch",
        [100000.0, 101000.0, 102000.0],
        override={"cumulative_return_pct": 50.0},
    )
    report = _run_json(capsys, run)
    codes = _codes(report)
    assert "SUMMARY_METRIC_MISMATCH" in codes
    warning = next(item for item in report["warnings"] if item["code"] == "SUMMARY_METRIC_MISMATCH")
    assert "重算" in warning["message"] and "声明" in warning["message"]


# ---------------------------------------------------------------------------
# 4. 重复日期 / 非单调 / 空目录 / periodic 倒置
# ---------------------------------------------------------------------------


def test_equity_duplicate_non_monotonic_and_empty_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """重复日期、日期倒退、空目录都要各自出警告。"""
    run = _make_wide_run(tmp_path / "dup", [100000.0, 101000.0, 102000.0])
    _write_csv(
        run / "top_1" / "equity_curve.csv",
        ["date", "equity"],
        [
            ["2026-01-05", 100000.0],
            ["2026-01-05", 101000.0],
            ["2026-01-04", 102000.0],
        ],
    )
    empty = tmp_path / "empty_dir"
    empty.mkdir()

    report = _run_json(capsys, run, empty)
    codes = _codes(report)
    assert "EQUITY_DUPLICATE_DATES" in codes
    assert "EQUITY_NON_MONOTONIC" in codes
    assert "EMPTY_DIR" in codes
    empty_input = next(item for item in report["inputs"] if item["path"].endswith("empty_dir"))
    assert empty_input["kind"] == "unknown"
    assert report["equity_checks"][0]["duplicate_dates"] == 1
    assert report["equity_checks"][0]["non_monotonic_steps"] == 1


def test_periodic_metrics_inverted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """periodic_metrics.csv 中 start_date > end_date 应报 PERIOD_RANGE_INVERTED。"""
    periodic = tmp_path / "periodic"
    periodic.mkdir()
    _write_csv(
        periodic / "periodic_metrics.csv",
        ["period", "start_date", "end_date", "cumulative_return_pct"],
        [
            [2022, "2022-12-31", "2022-12-30", -8.5],
            [2023, "2023-12-31", "2023-12-29", 4.3],
        ],
    )
    report = _run_json(capsys, periodic)
    assert "PERIOD_RANGE_INVERTED" in _codes(report)


# ---------------------------------------------------------------------------
# 5. 单文件 csv 输入
# ---------------------------------------------------------------------------


def test_single_csv_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """单个 newhigh 风格 csv 应识别为 flat_result_csv 并给出概览。"""
    csv_path = tmp_path / "newhigh_50_25_all_symbols.csv"
    _write_csv(
        csv_path,
        ["symbol", "start_value", "end_value", "pnl", "pnl_pct"],
        [["159941", 100000, 243059.9, 143059.9, 143.06], ["159934", 100000, 240177.0, 140177.0, 140.17]],
    )
    report = _run_json(capsys, csv_path)
    item = report["inputs"][0]
    assert item["kind"] == "flat_result_csv"
    assert item["files_total"] == 1
    overview = report["csv_overview"][0]
    assert overview["rows"] == 2
    assert overview["columns"][0] == "symbol"
    assert overview["sample"][0]["symbol"] == "159941"
    assert report["warnings"] == []


# ---------------------------------------------------------------------------
# 6. --json 可解析 + Markdown 固定小节
# ---------------------------------------------------------------------------


def test_json_output_is_loadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--json 输出必须是单个可 json.loads 的对象，且字段齐全。"""
    run = _make_wide_run(tmp_path / "json_run", [100000.0, 100500.0, 101000.0])
    report = _run_json(capsys, run)
    assert set(report) == {
        "generated_at",
        "script",
        "inputs",
        "key_facts",
        "other_facts",
        "csv_overview",
        "equity_checks",
        "warnings",
        "notes",
    }
    assert report["script"] == "audit_run.py"
    json.dumps(report, ensure_ascii=False)


def test_markdown_sections(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """默认输出 Markdown，且固定小节标题齐全。"""
    run = _make_wide_run(tmp_path / "md_run", [100000.0, 100500.0, 101000.0])
    code = audit_run.main([str(run)])
    assert code == 0
    out = capsys.readouterr().out
    for heading in (
        "# 回测产物审计事实清单",
        "## 1. 产物清单",
        "## 2. 关键参数",
        "## 3. 其它参数",
        "## 4. CSV 概览",
        "## 5. 净值曲线自检",
        "## 6. 警告",
        "## 7. 需要人工查看",
    ):
        assert heading in out
    assert "wide_momentum" in out


# ---------------------------------------------------------------------------
# 7. 不存在路径 → exit 2
# ---------------------------------------------------------------------------


def test_missing_path_returns_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """main 对不存在的路径返回 2，并在 stderr 报错。"""
    code = audit_run.main([str(tmp_path / "not_exists")])
    assert code == 2
    assert "路径不存在" in capsys.readouterr().err


def test_missing_path_subprocess(tmp_path: Path) -> None:
    """真实 CLI 进程对不存在路径返回 2。"""
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(tmp_path / "not_exists")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "路径不存在" in proc.stderr
    assert proc.stdout == ""


# ---------------------------------------------------------------------------
# 容错：BOM / 中文列名 / 无表头 / 空 CSV
# ---------------------------------------------------------------------------


def test_bom_chinese_columns_equity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """BOM + 中文列名（日期/净值）的净值曲线要能识别并重算。"""
    run = tmp_path / "bom_run"
    (run / "top_1").mkdir(parents=True)
    _write_json(
        run / "run_metadata.json",
        {"config": {"top_n_values": [1], "cash": 100000.0}},
    )
    (run / "top_1" / "equity_curve.csv").write_text(
        "\ufeff日期,净值\n2026-01-05,100000\n2026-01-06,101000\n2026-01-07,102000\n",
        encoding="utf-8",
    )
    report = _run_json(capsys, run)
    check = report["equity_checks"][0]
    assert check["date_column"] == "日期"
    assert check["equity_column"] == "净值"
    assert check["rows"] == 3
    assert check["recomputed"]["cumulative_return_pct"] == pytest.approx(2.0)
    assert "EQUITY_MISSING_COLUMNS" not in _codes(report)


def test_headerless_and_empty_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """无表头与空 CSV 不应崩溃，分别给出生成列名与 0 行。"""
    headerless = tmp_path / "headerless.csv"
    headerless.write_text("1,2\n3,4\n", encoding="utf-8")
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")

    report = _run_json(capsys, headerless, empty)
    assert [item["rows"] for item in report["csv_overview"]] == [2, 0]
    assert report["csv_overview"][0]["columns"] == ["列1", "列2"]
    assert report["csv_overview"][0]["note"] == "首行不是表头，已生成列名"


# ---------------------------------------------------------------------------
# 8. 日期区间不一致 / 缺失 metadata 与净值 / 加载错误
# ---------------------------------------------------------------------------


def test_summary_date_range_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """summary 起始日与净值首日差 1 天应报 SUMMARY_DATE_RANGE_MISMATCH。"""
    run = _make_wide_run(tmp_path / "date_diff", [100000.0, 101000.0, 102000.0])
    summary_path = run / "top_1" / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    payload["date_range_start"] = "2026-01-06"
    _write_json(summary_path, payload)

    report = _run_json(capsys, run)
    codes = _codes(report)
    assert "SUMMARY_DATE_RANGE_MISMATCH" in codes
    warning = next(item for item in report["warnings"] if item["code"] == "SUMMARY_DATE_RANGE_MISMATCH")
    assert "首日差 1 天" in warning["message"]


def test_missing_metadata_and_equity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """有 summary 无 metadata 报 MISSING_RUN_METADATA；wide 无净值报 MISSING_EQUITY_CURVE。"""
    no_meta = tmp_path / "no_meta"
    _write_csv(no_meta / "summary.csv", ["top_n", "cumulative_return_pct"], [[1, 5.0]])

    wide_no_equity = tmp_path / "wide_no_equity"
    _write_json(
        wide_no_equity / "run_metadata.json",
        {"config": {"top_n_values": [1], "cash": 100000.0}},
    )
    _write_csv(wide_no_equity / "summary.csv", ["top_n", "cumulative_return_pct"], [[1, 5.0]])

    report = _run_json(capsys, no_meta, wide_no_equity)
    codes = _codes(report)
    assert "MISSING_RUN_METADATA" in codes
    assert "MISSING_EQUITY_CURVE" in codes
    kinds = {item["path"].rsplit("/", 1)[-1]: item["kind"] for item in report["inputs"]}
    assert kinds["wide_no_equity"] == "wide_momentum"


def test_load_errors_and_excluded_symbols(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """load_errors / excluded_symbols 非空时分别报 LOAD_ERRORS_PRESENT 与 EXCLUDED_SYMBOLS_PRESENT。"""
    run = tmp_path / "with_errors"
    _write_json(
        run / "run_metadata.json",
        {
            "config": {"top_n_values": [1], "cash": 100000.0, "commission": 0.0005},
            "load_errors": [{"symbol": "000001", "error": "empty"}],
            "excluded_symbols": {"000002": "stale_before_recent_complete_date"},
        },
    )
    _write_csv(run / "summary.csv", ["top_n", "cumulative_return_pct"], [[1, 0.0]])

    report = _run_json(capsys, run)
    codes = _codes(report)
    assert "LOAD_ERRORS_PRESENT" in codes
    assert "EXCLUDED_SYMBOLS_PRESENT" in codes
    load_warning = next(item for item in report["warnings"] if item["code"] == "LOAD_ERRORS_PRESENT")
    assert "load_errors 有 1 项" in load_warning["message"]
