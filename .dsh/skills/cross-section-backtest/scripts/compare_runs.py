#!/usr/bin/env python3
"""对比一个或多个截面组合回测运行目录，输出「基线 vs 变体」指标表。

支持两种运行目录结构：

1. 新版 runner（``run_wide_momentum_custom.py`` / ``run_stock_momentum_custom.py``）
   输出根 → ``wide_momentum_<group>/<grid_label>/top_<N>/summary.json``；
2. 旧版扁平结构：输出根 → ``top_<N>/summary.json``；
   如果某个输入目录下完全没有 ``summary.json``，则回退读取该目录的 ``summary.csv``。

除 ``summary.json`` 自带的指标外，本脚本还会从同级 ``equity_curve.csv`` 计算：

- ``mdd_days``：最大回撤峰 → 谷的交易日数；
- ``longest_underwater_days``：最长水下期（净值低于前高的最长连续交易日数，
  从最后一个历史高点算到恢复前高前一天；样本结束仍未恢复则算到样本末）。

用法::

    # 单个运行目录，按夏普排序，Markdown 表格
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/compare_runs.py \\
        data/backtest_results/wide_momentum_baseline_20260602_232633

    # 多个运行目录，按卡玛排序，只显示前 10 行，并写 CSV
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/compare_runs.py \\
        data/backtest_results/run_a data/backtest_results/run_b \\
        --sort calmar --top 10 --out /tmp/compare.csv

    # 纯文本（便于贴进日志）
    .venv/bin/python .dsh/skills/cross-section-backtest/scripts/compare_runs.py \\
        data/backtest_results/run_a --format plain
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

# 内部字段 → 表头（CSV 与终端共用同一套中文表头）
COLUMNS: tuple[tuple[str, str], ...] = (
    ("run", "运行"),
    ("group", "组"),
    ("grid", "变体"),
    ("top_n", "TopN"),
    ("period", "区间"),
    ("annualised_return_pct", "年化%"),
    ("annualised_volatility_pct", "波动%"),
    ("sharpe", "夏普"),
    ("calmar", "卡玛"),
    ("max_drawdown_pct", "最大回撤%"),
    ("mdd_peak", "回撤峰"),
    ("mdd_trough", "回撤谷"),
    ("mdd_days", "峰谷天数"),
    ("longest_underwater_days", "最长回撤周期(交易日)"),
    ("monthly_turnover_pct", "月均换手%"),
    ("rebalance_count", "调仓期数"),
    ("commission_bp", "成本(bp)"),
)

# 保留两位小数的数值列
_FLOAT_FIELDS = {
    "annualised_return_pct",
    "annualised_volatility_pct",
    "sharpe",
    "calmar",
    "max_drawdown_pct",
    "monthly_turnover_pct",
    "commission_bp",
}
_INT_FIELDS = {"top_n", "mdd_days", "longest_underwater_days", "rebalance_count"}
_SORT_FIELDS = {
    "sharpe",
    "calmar",
    "annualised_return_pct",
    "max_drawdown_pct",
}


# ---------------------------------------------------------------------------
# 发现与解析
# ---------------------------------------------------------------------------
def discover_summaries(paths: Iterable[str | Path]) -> list[tuple[str, Path, Path]]:
    """递归发现运行目录下的汇总文件。

    返回 ``(格式, 文件路径, 输入根路径)`` 列表，格式为 ``"json"`` 或 ``"csv"``。
    同一个文件被多个输入路径覆盖时只保留一次。
    """
    discovered: list[tuple[str, Path, Path]] = []
    seen: set[Path] = set()

    for raw in paths:
        root = Path(raw).expanduser().resolve()
        if not root.exists():
            continue

        json_files: list[Path] = []
        if root.is_file():
            if root.name == "summary.json":
                json_files = [root]
            elif root.name == "summary.csv":
                key = root.resolve()
                if key not in seen:
                    seen.add(key)
                    discovered.append(("csv", root, root.parent))
                continue
        else:
            json_files = sorted(root.glob("**/summary.json"))

        for summary_path in json_files:
            key = summary_path.resolve()
            if key in seen:
                continue
            seen.add(key)
            discovered.append(("json", summary_path, root))

        # 旧版扁平运行根只有 summary.csv，没有 summary.json。
        if root.is_dir() and not json_files:
            csv_path = root / "summary.csv"
            if csv_path.exists():
                key = csv_path.resolve()
                if key not in seen:
                    seen.add(key)
                    discovered.append(("csv", csv_path, root))

    return discovered


def parse_location(summary_path: Path) -> tuple[str, str]:
    """从汇总文件路径解析 ``(group, grid)``；识别不了的部分返回空串。

    新版结构：``.../wide_momentum_<group>/<grid_label>/top_<N>/summary.json``；
    旧版结构：``.../<run>/top_<N>/summary.json``（group/grid 都为空）。
    """
    path = Path(summary_path)
    if path.name == "summary.json" and path.parent.name.startswith("top_"):
        variant_dir = path.parent.parent
    else:
        variant_dir = path.parent

    # 旧版扁平结构：variant_dir 就是运行根目录（名字可能以 wide_momentum_ 开头）。
    if variant_dir.name.startswith("wide_momentum_"):
        return "", ""

    group_dir = variant_dir.parent
    if group_dir.name.startswith("wide_momentum_"):
        return group_dir.name[len("wide_momentum_") :], variant_dir.name
    return "", ""


def _run_label(root: Path) -> str:
    """输入根路径的名称；文件路径取父目录名。"""
    return root.parent.name if root.is_file() else root.name


# ---------------------------------------------------------------------------
# 回撤时长（纯函数，便于测试）
# ---------------------------------------------------------------------------
def _iso_date(value: Any) -> str | None:
    """把索引值转成 ISO 日期字符串；转换失败则原样转字符串。"""
    if value is None:
        return None
    try:
        return pd.Timestamp(value).date().isoformat()
    except Exception:
        return str(value)


def compute_drawdown_durations(equity: pd.Series) -> dict[str, Any]:
    """计算最大回撤持续期与最长水下期。

    定义：

    - ``max_drawdown_days``：最大回撤峰值日到谷底日的交易日数（位置差）；
    - ``longest_underwater_days``：净值低于前高的最长连续交易日数。区间从该段之前
      最后一个历史高点算起，到恢复前高的前一天为止；若样本结束仍未恢复，则算到
      样本最后一个交易日（含端点，因此峰值日本身计入 1 天）。

    返回键：``max_drawdown_days / longest_underwater_days /
    longest_underwater_start / longest_underwater_end``（起止为 ISO 日期或 None）。
    """
    series = pd.Series(equity)
    series = pd.to_numeric(series, errors="coerce").dropna()
    if series.empty:
        return {
            "max_drawdown_days": 0,
            "longest_underwater_days": 0,
            "longest_underwater_start": None,
            "longest_underwater_end": None,
        }

    # 按交易日排序，保证位置差即交易日数
    series = series.sort_index()
    values = series.to_numpy(dtype=float)
    index = series.index
    n = len(values)

    running_max = np.maximum.accumulate(values)
    drawdown = values / running_max - 1.0
    trough_pos = int(np.argmin(drawdown))

    max_drawdown_days = 0
    if drawdown[trough_pos] < 0:
        # 谷底之前最后一个历史高点
        peak_level = running_max[trough_pos]
        peak_pos = trough_pos
        while peak_pos > 0 and not np.isclose(values[peak_pos], peak_level):
            peak_pos -= 1
        while peak_pos > 0 and np.isclose(values[peak_pos - 1], peak_level):
            peak_pos -= 1
        max_drawdown_days = trough_pos - peak_pos

    # 切分连续水下区间（严格低于前高）
    underwater = values < running_max
    longest_days = 0
    longest_start: str | None = None
    longest_end: str | None = None
    pos = 0
    while pos < n:
        if not underwater[pos]:
            pos += 1
            continue
        seg_start = pos
        while pos < n and underwater[pos]:
            pos += 1
        seg_end = pos - 1  # 恢复日前一天，或样本最后一天
        # 非水下日必然是历史高点，因此段前最后一个高点就是 seg_start - 1
        peak_pos = seg_start - 1
        days = seg_end - peak_pos + 1
        if days > longest_days:
            longest_days = days
            longest_start = _iso_date(index[peak_pos])
            longest_end = _iso_date(index[seg_end])

    return {
        "max_drawdown_days": int(max_drawdown_days),
        "longest_underwater_days": int(longest_days),
        "longest_underwater_start": longest_start,
        "longest_underwater_end": longest_end,
    }


def _load_equity(summary_path: Path) -> pd.Series | None:
    """读取与汇总文件同级的 equity_curve.csv，返回以日期为索引的净值序列。"""
    equity_path = summary_path.parent / "equity_curve.csv"
    if not equity_path.exists():
        return None
    try:
        df = pd.read_csv(equity_path, encoding="utf-8-sig")
    except Exception:
        return None
    if "date" not in df.columns or "equity" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    if df.empty:
        return None
    return df.set_index("date")["equity"]


def _summary_rows(metric: dict[str, Any]) -> dict[str, Any]:
    """把 summary.json / summary.csv 的一行标准化为内部字段。"""
    commission = metric.get("commission_pct")
    try:
        commission_bp = float(commission) * 100.0 if commission is not None else None
    except (TypeError, ValueError):
        commission_bp = None

    start = metric.get("date_range_start")
    end = metric.get("date_range_end")
    period = f"{start} ~ {end}" if start and end else ""

    return {
        "top_n": metric.get("top_n"),
        "period": period,
        "annualised_return_pct": metric.get("annualised_return_pct"),
        "annualised_volatility_pct": metric.get("annualised_volatility_pct"),
        "sharpe": metric.get("sharpe"),
        "calmar": metric.get("calmar"),
        "max_drawdown_pct": metric.get("max_drawdown_pct"),
        "mdd_peak": metric.get("max_drawdown_peak_date"),
        "mdd_trough": metric.get("max_drawdown_trough_date"),
        "monthly_turnover_pct": metric.get("monthly_turnover_pct"),
        "rebalance_count": metric.get("rebalance_count"),
        "commission_bp": commission_bp,
    }


def _read_metrics(kind: str, path: Path) -> list[dict[str, Any]]:
    """读取汇总文件，返回一行或多行原始指标。"""
    if kind == "json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
        return [payload] if isinstance(payload, dict) else []

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return []
    return df.to_dict(orient="records")


def _mdd_days_from_summary(
    metric: dict[str, Any], equity: pd.Series | None
) -> int | None:
    """优先用 summary 的峰谷日期（必须都能在净值索引中定位），否则自算。"""
    if equity is None:
        return None
    peak = metric.get("max_drawdown_peak_date")
    trough = metric.get("max_drawdown_trough_date")
    if not peak or not trough:
        return None
    index = equity.index
    try:
        peak_pos = index.get_loc(pd.Timestamp(peak))
        trough_pos = index.get_loc(pd.Timestamp(trough))
    except (KeyError, TypeError):
        return None
    if not isinstance(peak_pos, (int, np.integer)) or not isinstance(
        trough_pos, (int, np.integer)
    ):
        return None
    if trough_pos < peak_pos:
        return None
    return int(trough_pos - peak_pos)


def build_records(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """发现并汇总所有运行记录。"""
    records: list[dict[str, Any]] = []
    for kind, path, root in discover_summaries(paths):
        group, grid = parse_location(path)
        equity = _load_equity(path)
        durations = compute_drawdown_durations(equity) if equity is not None else None

        for metric in _read_metrics(kind, path):
            record: dict[str, Any] = {
                "run": _run_label(root),
                "group": group,
                "grid": grid,
            }
            record.update(_summary_rows(metric))

            if equity is not None:
                mdd_days = _mdd_days_from_summary(metric, equity)
                if mdd_days is None and durations is not None:
                    mdd_days = durations["max_drawdown_days"]
                record["mdd_days"] = mdd_days
                record["longest_underwater_days"] = (
                    durations["longest_underwater_days"] if durations else None
                )
            else:
                record["mdd_days"] = None
                record["longest_underwater_days"] = None
            records.append(record)
    return records


# ---------------------------------------------------------------------------
# 排序与渲染
# ---------------------------------------------------------------------------
def _sort_value(record: dict[str, Any], field: str, descending: bool) -> float:
    """构造排序键；缺失值永远排在最后。"""
    raw = record.get(field)
    missing = raw is None or (isinstance(raw, float) and np.isnan(raw))
    if missing:
        return float("inf")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float("inf")
    return -value if descending else value


def sort_records(
    records: list[dict[str, Any]], field: str, top: int | None = None
) -> list[dict[str, Any]]:
    """按指定字段排序；最大回撤按升序（越小越好），其余按降序。"""
    # 回撤越小越好，其余指标越大越好
    descending = field != "max_drawdown_pct"
    ordered = sorted(records, key=lambda r: _sort_value(r, field, descending))
    if top is not None and top > 0:
        ordered = ordered[:top]
    return ordered


def _format_cell(field: str, value: Any) -> str:
    """按列类型格式化单元格。"""
    if value is None:
        return "-"
    if isinstance(value, float) and np.isnan(value):
        return "-"
    if field in _FLOAT_FIELDS:
        try:
            return f"{float(value):.2f}"
        except (TypeError, ValueError):
            return str(value)
    if field in _INT_FIELDS:
        try:
            return str(int(float(value)))
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _display_width(text: str) -> int:
    """终端显示宽度（中日韩全角字符按 2 列计）。"""
    return sum(
        2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1 for ch in text
    )


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def render_table(records: list[dict[str, Any]], fmt: str) -> str:
    """渲染 Markdown 或纯文本表格。"""
    headers = [header for _, header in COLUMNS]
    rows = [
        [_format_cell(field, record.get(field)) for field, _ in COLUMNS]
        for record in records
    ]

    if fmt == "markdown":
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---:" for _ in headers) + " |",
        ]
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        return "\n".join(lines)

    widths = [
        max(_display_width(headers[idx]), *(_display_width(row[idx]) for row in rows))
        for idx in range(len(headers))
    ]
    lines = ["  ".join(_pad(headers[idx], widths[idx]) for idx in range(len(headers)))]
    lines.append("  ".join("-" * width for width in widths))
    lines.extend(
        "  ".join(_pad(row[idx], widths[idx]) for idx in range(len(headers)))
        for row in rows
    )
    return "\n".join(lines)


def write_csv(records: list[dict[str, Any]], out_path: Path) -> None:
    """按中文表头写 CSV（utf-8-sig，Excel 可直接打开）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    headers = [header for _, header in COLUMNS]
    rows = [
        [_format_cell(field, record.get(field)) for field, _ in COLUMNS]
        for record in records
    ]
    pd.DataFrame(rows, columns=headers).to_csv(
        out_path, index=False, encoding="utf-8-sig"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="对比一个或多个截面组合回测运行目录（基线 vs 变体）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="一个或多个运行目录（输出根或单个变体目录），也可直接传 summary.json/csv",
    )
    parser.add_argument(
        "--sort",
        choices=sorted(_SORT_FIELDS),
        default="sharpe",
        help="排序字段，默认 sharpe；最大回撤按升序（越小越好），其余降序",
    )
    parser.add_argument("--top", type=int, default=0, help="只显示前 K 行（0=全部）")
    parser.add_argument("--out", type=Path, help="把完整结果写到 CSV（utf-8-sig）")
    parser.add_argument(
        "--format",
        choices=("markdown", "plain"),
        default="markdown",
        help="终端输出格式，默认 markdown",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    records = build_records(args.paths)
    if not records:
        print("未发现任何 summary.json / summary.csv，请检查输入路径。")
        return 1

    records = sort_records(records, args.sort, top=args.top or None)
    print(render_table(records, args.format))

    if args.out is not None:
        write_csv(records, args.out)
        print(f"\nCSV 已写入: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
