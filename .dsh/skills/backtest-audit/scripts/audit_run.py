#!/usr/bin/env python3
"""只读盘点回测结果产物并抽取审计事实。

本脚本不联网、不跑回测、不读行情数据、不修改任何文件：只把 run 目录（或单个
结果 csv/json）里「有什么文件、参数是什么、CSV 长什么样、净值曲线自洽吗」整理成
Markdown 或 JSON，交给审计 agent 引用。产物类型只给「可能类型 + 判断依据」，不下
绝对结论。

用法示例::

    # 盘点一个 run 目录（默认 Markdown，输出到 stdout）
    .venv/bin/python .dsh/skills/backtest-audit/scripts/audit_run.py \\
        data/backtest_results/wide_momentum_baseline_20260521_235321

    # 单文件输入 + JSON 输出
    .venv/bin/python .dsh/skills/backtest-audit/scripts/audit_run.py \\
        data/backtest_results/newhigh_50_25_full_position_all_symbols.csv --json

    # 一次盘点多个输入，并加深递归（stock_momentum 的 GROUP/grid/top_N 结构）
    .venv/bin/python .dsh/skills/backtest-audit/scripts/audit_run.py \\
        data/backtest_results/stock_momentum_xxx --max-depth 5 --max-entries 100

退出码：0 成功；2 参数错误或输入路径不存在。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import warnings as _warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, Sequence

import pandas as pd

SCRIPT_NAME = "audit_run.py"
DEFAULT_MAX_DEPTH = 3
DEFAULT_MAX_ENTRIES = 60

#: 单个 JSON 文件的体积上限；超过则不整读，只登记「过大，已跳过」。
OVERSIZED_JSON_BYTES = 20 * 1024 * 1024
#: 产物清单最多展示的文件条数。
MAX_FILE_ENTRIES = 200
#: 单个输入最多展开的 CSV 条数。
MAX_CSV_ENTRIES = 40
#: JSON 标量叶子的最大嵌套深度。
MAX_LEAF_DEPTH = 6
#: list 长度超过该值时折叠为 ``[list len=N]``。
LIST_LEAF_LIMIT = 8
#: CSV 概览的样例行数。
SAMPLE_ROWS = 3
#: CSV 样例单元格的展示字符数。
CELL_CHARS = 40
#: 单个输入的 CSV 最多缓存/扫描的数据行数（防御超大文件）。
MAX_TABLE_ROWS = 300_000
#: Markdown 中「其它参数」最多渲染的条数。
MAX_OTHER_FACTS_RENDER = 200
#: 重算值与声明值允许的绝对差（百分点）。
MISMATCH_TOLERANCE_PCT = 0.1

SEVERITY_ORDER = {"高": 0, "中": 1, "低": 2}

#: 输出时优先展示的关键参数叶子名。
KEY_PARAM_KEYS = frozenset(
    {
        "date_range_start",
        "date_range_end",
        "start_date",
        "end_date",
        "recent_complete_date",
        "run_timestamp",
        "generated_at",
        "commission",
        "commission_pct",
        "commission_bp",
        "slippage_perc",
        "slippage",
        "cost_rate",
        "cash",
        "initial_cash",
        "stake",
        "rebalance_interval",
        "rebalance_interval_days",
        "rebalance_day",
        "rebalance_mode",
        "risk_free_rate",
        "top_n",
        "top_n_values",
        "universe",
        "eligible_symbol_count",
        "total_symbols",
        "config_module",
        "runner",
        "strategy_cls",
    }
)

BENCHMARK_PREFIX = "benchmark_"

DATE_RANGE_LEAF_NAMES = frozenset(
    {
        "date_range_start",
        "date_range_end",
        "start_date",
        "end_date",
        "date_start",
        "date_end",
    }
)

METRIC_KEYS = (
    "cumulative_return_pct",
    "max_drawdown_pct",
    "annualised_return_pct",
)

EQUITY_COLUMN_NAMES = (
    "equity",
    "portfolio_value",
    "nav",
    "cumulative_equity",
    "净值",
    "权益",
    "账户权益",
)

#: 不是净值、但常和净值同表的列；找不到净名列时尽量避免误选。
NON_EQUITY_NUMERIC_NAMES = frozenset(
    {
        "cash",
        "daily_return",
        "cumulative_return_pct",
        "benchmark_equity",
        "turnover",
        "positions",
        "trades",
    }
)

#: 需要检查参数缺失的产物类型。
PARAM_CHECK_KINDS = frozenset(
    {"timing_run", "ma_bond_switch", "wide_momentum", "stock_momentum", "buyhold"}
)

#: 应有净值曲线的产物类型（timing_run 的净值在 details.json 里，不在此列）。
EQUITY_EXPECTED_KINDS = frozenset(
    {"ma_bond_switch", "wide_momentum", "stock_momentum", "buyhold"}
)

_DATE_TEXT_RE = re.compile(
    r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?:[ T].*)?$"
    r"|^\d{8}$"
    r"|^\d{4}年\d{1,2}月\d{1,2}日(?:.*)?$"
)
_TOP_DIR_RE = re.compile(r"^top_?(\d+)$", re.IGNORECASE)
_RSRS_DIR_RE = re.compile(r"^\d{8}$")


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FileEntry:
    """产物清单里的一个文件。"""

    rel: str
    size: int

    def to_dict(self) -> dict[str, Any]:
        """转成 JSON 可序列化字典。"""
        return {"path": self.rel, "bytes": int(self.size)}


@dataclass(slots=True)
class Fact:
    """一个标量参数事实（路径 → 值 → 来源文件）。"""

    key: str
    value: str
    source: str
    is_key: bool = False

    def to_dict(self) -> dict[str, str]:
        """转成 JSON 可序列化字典（不含内部分类标记）。"""
        return {"key": self.key, "value": self.value, "source": self.source}


@dataclass(slots=True)
class Warning:
    """一条审计警告。"""

    severity: str
    code: str
    message: str
    evidence: str

    def to_dict(self) -> dict[str, str]:
        """转成 JSON 可序列化字典。"""
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "evidence": self.evidence,
        }


@dataclass(slots=True)
class InputFacts:
    """单个输入的产物盘点结果。"""

    path: str
    kind: str
    kind_evidence: list[str]
    files: list[FileEntry]
    files_total: int
    files_truncated: bool
    missing_expected: list[str]

    def to_dict(self) -> dict[str, Any]:
        """转成 JSON 可序列化字典。"""
        return {
            "path": self.path,
            "kind": self.kind,
            "kind_evidence": list(self.kind_evidence),
            "files": [entry.to_dict() for entry in self.files],
            "files_total": int(self.files_total),
            "files_truncated": bool(self.files_truncated),
            "missing_expected": list(self.missing_expected),
        }


@dataclass(slots=True)
class CsvFacts:
    """一个 CSV 的概览事实。"""

    path: str
    rows: int
    columns: list[str]
    columns_total: int
    date_column: str | None
    date_min: str | None
    date_max: str | None
    sample: list[dict[str, str]]
    scan_truncated: bool = False
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """转成 JSON 可序列化字典。"""
        payload: dict[str, Any] = {
            "path": self.path,
            "rows": int(self.rows),
            "columns": list(self.columns),
            "columns_total": int(self.columns_total),
            "date_column": self.date_column,
            "date_min": self.date_min,
            "date_max": self.date_max,
            "sample": [dict(row) for row in self.sample],
            "scan_truncated": bool(self.scan_truncated),
        }
        if self.note:
            payload["note"] = self.note
        return payload


@dataclass(slots=True)
class EquityCheck:
    """一条净值曲线的自检结果。"""

    path: str
    rows: int
    date_column: str | None
    equity_column: str | None
    date_min: str | None
    date_max: str | None
    duplicate_dates: int
    non_monotonic_steps: int
    missing_values: int
    nonpositive_values: int
    recomputed: dict[str, float]
    declared: dict[str, float]
    declared_source: str | None
    declared_start: str | None
    declared_end: str | None
    diffs: dict[str, float]
    consistent: bool | None
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """转成 JSON 可序列化字典。"""
        return {
            "path": self.path,
            "rows": int(self.rows),
            "date_column": self.date_column,
            "equity_column": self.equity_column,
            "date_min": self.date_min,
            "date_max": self.date_max,
            "duplicate_dates": int(self.duplicate_dates),
            "non_monotonic_steps": int(self.non_monotonic_steps),
            "missing_values": int(self.missing_values),
            "nonpositive_values": int(self.nonpositive_values),
            "recomputed": {k: _round(v) for k, v in self.recomputed.items()},
            "declared": {k: _round(v) for k, v in self.declared.items()},
            "declared_source": self.declared_source,
            "declared_date_range": {
                "start": self.declared_start,
                "end": self.declared_end,
            },
            "diffs": {k: _round(v) for k, v in self.diffs.items()},
            "consistent": self.consistent,
            "caveats": list(self.caveats),
        }


@dataclass(slots=True)
class OneResult:
    """``audit_one`` 的汇总返回。"""

    input: InputFacts
    facts: list[Fact]
    csvs: list[CsvFacts]
    equities: list[EquityCheck]
    warnings: list[Warning]
    notes: list[str]


@dataclass(slots=True)
class Report:
    """一次审计的完整结果，可渲染为 JSON 或 Markdown。"""

    generated_at: str
    max_depth: int
    max_entries: int
    inputs: list[InputFacts]
    key_facts: list[Fact]
    other_facts: list[Fact]
    csv_overview: list[CsvFacts]
    equity_checks: list[EquityCheck]
    warnings: list[Warning]
    notes: list[str]

    def to_json(self) -> dict[str, Any]:
        """按约定字段顺序组装 JSON 对象。"""
        return {
            "generated_at": self.generated_at,
            "script": SCRIPT_NAME,
            "inputs": [item.to_dict() for item in self.inputs],
            "key_facts": [fact.to_dict() for fact in self.key_facts],
            "other_facts": [fact.to_dict() for fact in self.other_facts],
            "csv_overview": [item.to_dict() for item in self.csv_overview],
            "equity_checks": [item.to_dict() for item in self.equity_checks],
            "warnings": [item.to_dict() for item in self.warnings],
            "notes": list(self.notes),
        }

    def render_markdown(self) -> str:
        """渲染固定小节的 Markdown 报告。"""
        lines: list[str] = []
        lines.append("# 回测产物审计事实清单")
        lines.append("")
        lines.append(f"- 生成时间：{self.generated_at}")
        lines.append(f"- 输入：{_format_inputs(self.inputs)}")
        lines.append(
            f"- 递归深度：{self.max_depth}（目录层级；文件内容抽取同此深度）"
        )
        lines.append(f"- 每 JSON 参数上限：{self.max_entries} 条")
        lines.append("")

        lines.extend(_render_section_inputs(self.inputs))
        lines.extend(_render_section_facts("## 2. 关键参数", self.key_facts, None))
        lines.extend(
            _render_section_facts("## 3. 其它参数", self.other_facts, MAX_OTHER_FACTS_RENDER)
        )
        lines.extend(_render_section_csv(self.csv_overview))
        lines.extend(_render_section_equity(self.equity_checks))
        lines.extend(_render_section_warnings(self.warnings))
        lines.extend(_render_section_manual(self.warnings, self.notes))
        return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """返回带本地时区的 ISO 时间字符串（秒精度）。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _size_of(path: Path) -> int:
    """安全获取文件字节数；失败返回 0。"""
    try:
        return int(path.stat().st_size)
    except OSError:
        return 0


def _round(value: float, digits: int = 6) -> float:
    """把浮点数收敛到固定小数位；非有限值返回 0.0，保证 JSON 可序列化。"""
    number = float(value)
    if not math.isfinite(number):
        return 0.0
    rounded = round(number, digits)
    return 0.0 if rounded == 0 else rounded


def _to_float(value: Any) -> float | None:
    """尽量把标量转成有限浮点数；失败返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _fmt_number(value: float, digits: int = 6) -> str:
    """数字转字符串：去掉多余小数位，整数不带 ``.0``。"""
    number = float(value)
    if not math.isfinite(number):
        return "NaN"
    if abs(number) < 0.5 * 10 ** (-digits):
        return "0"
    if abs(number) >= 1e15:
        return f"{number:.{digits}g}"
    if number == int(number) and abs(number) < 1e15:
        return str(int(number))
    text = f"{number:.{digits}f}".rstrip("0").rstrip(".")
    return text or "0"


def _fmt_scalar(value: Any) -> str | None:
    """把 JSON 标量格式化为展示字符串；None/NaN 返回 None（跳过）。"""
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return _fmt_number(value)
    text = str(value)
    if len(text) > 200:
        text = text[:199] + "…"
    return text


def _clip(text: Any, limit: int = 80) -> str:
    """把任意值裁成单行文本（不转义 Markdown 管道符）。"""
    if text is None:
        return ""
    value = str(text).replace("\r", " ").replace("\n", " ")
    if len(value) > limit:
        value = value[: max(limit - 1, 0)] + "…"
    return value


def _cell(text: Any, limit: int = 80) -> str:
    """把任意值变成 Markdown 表格安全的一行文本。"""
    if text is None:
        return ""
    value = str(text).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    if len(value) > limit:
        value = value[: max(limit - 1, 0)] + "…"
    return value


def _format_inputs(inputs: Sequence[InputFacts]) -> str:
    """把输入列表渲染为 Markdown 行内代码列表。"""
    return "、".join(f"`{item.path}`" for item in inputs) if inputs else "（无）"


def _join_source(input_label: str, rel: str, single_file: bool) -> str:
    """把输入路径与相对路径拼成可回溯的来源路径。"""
    if single_file:
        return input_label
    base = input_label.rstrip("/")
    return f"{base}/{rel}" if base else rel


def _leaf_name(key_path: str) -> str:
    """取参数路径的叶子名（去掉 list 下标）。"""
    leaf = key_path.rsplit(".", 1)[-1]
    return leaf.split("[", 1)[0].strip()


def _is_key_param(key_path: str) -> bool:
    """判断参数路径是否属于「关键参数」（periodic_metrics 里的分年明细不算）。"""
    if "periodic_metrics[" in key_path:
        return False
    leaf = _leaf_name(key_path).lower()
    return leaf in KEY_PARAM_KEYS or leaf.startswith(BENCHMARK_PREFIX)


# ---------------------------------------------------------------------------
# 文件遍历
# ---------------------------------------------------------------------------


def walk_tree(root: Path, max_depth: int) -> tuple[list[FileEntry], list[str], list[str]]:
    """按目录层级遍历 root，返回（文件清单、目录清单、遍历错误）。

    ``max_depth`` 按目录层级计数：0 表示只看 root 自身的文件；1 表示再看一层
    子目录里的文件，依此类推。目录深度到达上限后不再下钻。
    """
    files: list[FileEntry] = []
    dirs: list[str] = []
    errors: list[str] = []

    def _on_error(exc: OSError) -> None:
        """记录 os.walk 无法进入的目录（权限等）。"""
        errors.append(f"{getattr(exc, 'filename', '?')}: {exc}")

    for current, dirnames, filenames in os.walk(root, onerror=_on_error):
        dirnames.sort()
        current_path = Path(current)
        try:
            rel_dir = current_path.relative_to(root)
        except ValueError:
            rel_dir = Path(".")
        depth = 0 if str(rel_dir) == "." else len(rel_dir.parts)
        if depth >= max_depth:
            dirnames[:] = []
        for name in dirnames:
            rel = PurePosixPath(rel_dir.as_posix()) / name
            dirs.append(str(rel))
        for name in sorted(filenames):
            rel = PurePosixPath(rel_dir.as_posix()) / name
            files.append(FileEntry(rel=str(rel), size=_size_of(current_path / name)))

    files.sort(key=lambda item: item.rel)
    dirs.sort()
    return files, dirs, errors


# ---------------------------------------------------------------------------
# JSON 读取与参数抽取
# ---------------------------------------------------------------------------


def _load_json_doc(path: Path) -> tuple[Any | None, str | None]:
    """读取 JSON 文件；返回（对象, 错误说明）。错误说明非空表示未解析成功。"""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return None, f"读取失败：{exc}"
    except UnicodeDecodeError as exc:
        return None, f"编码非 UTF-8：{exc}"
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, f"JSON 解析失败：{exc}"


def _iter_leaves(obj: Any, prefix: str = "", depth: int = 0) -> Iterator[tuple[str, Any]]:
    """深度优先产出（参数路径, 标量值）。

    - dict 正常下钻；list 长度 > 8 折叠成 ``[list len=N]``；
    - 长度 ≤ 8 的纯标量 list 折叠成一行文本；
    - 嵌套超过 ``MAX_LEAF_DEPTH`` 的容器折叠为占位文本。
    """
    if depth >= MAX_LEAF_DEPTH and isinstance(obj, (dict, list)):
        if prefix:
            yield prefix, "[嵌套过深，已省略]"
        return
    if not prefix and isinstance(obj, (dict, list)) and len(obj) == 0:
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                yield from _iter_leaves(value, child, depth + 1)
            else:
                yield child, value
    elif isinstance(obj, list):
        if len(obj) > LIST_LEAF_LIMIT:
            yield prefix or "list", f"[list len={len(obj)}]"
            return
        if all(not isinstance(item, (dict, list)) for item in obj):
            rendered = ", ".join(_fmt_scalar(item) or "null" for item in obj)
            yield prefix or "list", f"[{rendered}]"
            return
        for index, value in enumerate(obj):
            yield from _iter_leaves(value, f"{prefix}[{index}]", depth + 1)
    else:
        yield prefix or "value", obj


def _find_first_value(obj: Any, key: str, max_depth: int = 4) -> Any:
    """在嵌套结构中广度搜索第一个名为 ``key`` 的值。"""
    if max_depth < 0:
        return None
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find_first_value(value, key, max_depth - 1)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_first_value(value, key, max_depth - 1)
            if found is not None:
                return found
    return None


def _find_numeric_leaf(
    docs: Sequence[tuple[str, Any]], names: Sequence[str]
) -> float | None:
    """在所有 JSON 文档里找第一个名为 names 之一且可转数字的标量。"""
    wanted = {name.lower() for name in names}
    for _rel, doc in docs:
        for key, value in _iter_leaves(doc):
            if _leaf_name(key).lower() in wanted:
                number = _to_float(value)
                if number is not None:
                    return number
    return None


def _merge_facts(facts: Sequence[Fact]) -> list[Fact]:
    """按（参数路径, 值）去重，把来源合并成一条；保持首次出现顺序。"""
    merged: list[Fact] = []
    index: dict[tuple[str, str], int] = {}
    sources: dict[int, list[str]] = {}
    for fact in facts:
        token = (fact.key, fact.value)
        if token in index:
            bucket = sources[index[token]]
            if fact.source not in bucket:
                bucket.append(fact.source)
            continue
        index[token] = len(merged)
        sources[len(merged)] = [fact.source]
        merged.append(Fact(key=fact.key, value=fact.value, source=fact.source, is_key=fact.is_key))
    for position, fact in enumerate(merged):
        fact.source = "；".join(sources[position])
    return merged


# ---------------------------------------------------------------------------
# CSV 读取
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Table:
    """一个 CSV 的内存视图。"""

    header: list[str]
    rows: list[list[str]]
    total_rows: int
    encoding: str
    truncated: bool
    note: str | None = None


def _read_text_table(path: Path, store_limit: int = MAX_TABLE_ROWS) -> Table:
    """容错读取 CSV：自动去 BOM、回退编码、补齐列数、缺表头时生成列名。"""
    raw_rows: list[list[str]] = []
    total = 0
    encoding = "utf-8-sig"
    truncated = False
    last_error: str | None = None

    for candidate in ("utf-8-sig", "gbk", "latin-1"):
        raw_rows = []
        total = 0
        try:
            with path.open("r", encoding=candidate, newline="", errors="strict") as handle:
                reader = csv.reader(handle)
                for row in reader:
                    total += 1
                    if len(raw_rows) < store_limit:
                        raw_rows.append(row)
            encoding = candidate
            last_error = None
            break
        except UnicodeDecodeError as exc:
            last_error = f"编码回退（{candidate} 失败：{exc}）"
            continue
        except (OSError, csv.Error) as exc:
            return Table([], [], 0, candidate, False, f"读取失败：{exc}")

    if last_error:
        return Table([], [], 0, encoding, False, last_error)

    truncated = total > len(raw_rows)
    if not raw_rows:
        return Table([], [], 0, encoding, False, "空文件")

    width = max(len(row) for row in raw_rows)
    if truncated:
        # 被截断时，宽度只按已扫描部分估算；不足的行稍后补齐。
        width = max(width, max((len(row) for row in raw_rows[:50]), default=0))

    first = raw_rows[0]
    has_header = _row_looks_like_header(first)
    if has_header:
        header = [cell.strip() for cell in first]
        data_rows = raw_rows[1:]
    else:
        header = [f"列{index + 1}" for index in range(max(len(first), width))]
        data_rows = raw_rows

    header = _normalise_header(header, width)
    padded = [_pad_row(row, len(header)) for row in data_rows]
    note: str | None = None
    if not has_header:
        note = "首行不是表头，已生成列名"
    data_total = max(0, total - 1) if has_header else total
    return Table(header, padded, data_total, encoding, truncated, note)


def _row_looks_like_header(row: Sequence[str]) -> bool:
    """判断首行是否像表头：只要有一个非数字非空单元格就视为表头。"""
    populated = [cell.strip() for cell in row if cell.strip()]
    if not populated:
        return True
    for cell in populated:
        try:
            float(cell.replace(",", ""))
        except ValueError:
            return True
    return False


def _normalise_header(header: Sequence[str], width: int) -> list[str]:
    """补齐列名、去空、去重，保证每列都有唯一名字。"""
    names: list[str] = []
    for index in range(width):
        name = header[index].strip() if index < len(header) else ""
        name = name.lstrip("\ufeff").strip()
        if not name:
            name = f"列{index + 1}"
        names.append(name)
    seen: dict[str, int] = {}
    unique: list[str] = []
    for name in names:
        if name in seen:
            seen[name] += 1
            unique.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            unique.append(name)
    return unique


def _pad_row(row: Sequence[str], width: int) -> list[str]:
    """把数据行补齐到 width 列。"""
    cells = [str(cell) for cell in row]
    if len(cells) < width:
        cells.extend([""] * (width - len(cells)))
    return cells[:width]


def _parse_dates(values: Sequence[str]) -> pd.Series:
    """尽力把字符串列解析为日期序列；无法解析的位置为 NaT。"""
    series = pd.Series([str(value).strip() for value in values], dtype="object")
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        except (ValueError, TypeError):
            try:
                parsed = pd.to_datetime(series, errors="coerce")
            except (ValueError, TypeError, OverflowError):
                return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    parsed = pd.Series(parsed)
    if parsed.notna().any():
        in_range = (parsed >= pd.Timestamp("1990-01-01")) & (
            parsed <= pd.Timestamp("2100-12-31")
        )
        parsed = parsed.where(in_range)
    return parsed


def _looks_dateish(values: Sequence[str]) -> bool:
    """判断一列文本是否大部分像日期（用于无表头日期列探测）。"""
    populated = [str(value).strip() for value in values if str(value).strip()]
    if not populated:
        return False
    hits = sum(1 for value in populated if _DATE_TEXT_RE.match(value))
    return hits >= max(1, int(len(populated) * 0.8))


def _date_column_candidates(header: Sequence[str]) -> list[int]:
    """返回「行日期」候选列下标：仅 date/日期/trade_date/datetime 等常见列名。

    刻意不接受 ``*_date`` 通配（first_hold_date/start_date/end_date 这类区间或
    端点字段会把「日期范围」误导成单列范围）；没有命名日期列时再退回首列探测。
    """
    lower = [name.strip().lower() for name in header]
    ordered: list[int] = []
    for wanted in ("date", "日期", "trade_date", "datetime"):
        if wanted in lower:
            index = lower.index(wanted)
            if index not in ordered:
                ordered.append(index)
    return ordered


def _pick_date_column(
    header: Sequence[str], rows: Sequence[Sequence[str]]
) -> tuple[int | None, pd.Series | None]:
    """定位日期列并解析：先按列名，再按「首列且像日期」的内容。"""
    for index in _date_column_candidates(header):
        column = [row[index] for row in rows]
        populated = [value for value in column if str(value).strip()]
        if not populated:
            continue
        parsed = _parse_dates(column)
        hits = int(parsed.notna().sum())
        if hits >= max(1, int(len(populated) * 0.5)):
            return index, parsed
    if header and rows and _looks_dateish([row[0] for row in rows]):
        parsed = _parse_dates([row[0] for row in rows])
        if parsed.notna().any():
            return 0, parsed
    return None, None


def _numeric_ratio(column: Sequence[str]) -> float:
    """返回一列可转数字的比例（忽略空值）。"""
    populated = [str(value).strip() for value in column if str(value).strip()]
    if not populated:
        return 0.0
    numbers = pd.to_numeric(pd.Series(populated), errors="coerce")
    return float(numbers.notna().sum()) / len(populated)


# ---------------------------------------------------------------------------
# 产物类型识别
# ---------------------------------------------------------------------------


def _presence_evidence(rel_set: set[str], names: Sequence[str], label: str) -> str | None:
    """若给定文件名都存在，返回一条「同时存在」的证据文本。"""
    found = [name for name in names if name in rel_set]
    if len(found) == len(names) and found:
        return f"{label}：" + "、".join(found)
    return None


def _top_dirs(dirs: Sequence[str]) -> list[tuple[str, int]]:
    """返回形如 top_N 的目录及其层级。"""
    result: list[tuple[str, int]] = []
    for rel in dirs:
        name = PurePosixPath(rel).name
        if _TOP_DIR_RE.match(name):
            result.append((rel, len(PurePosixPath(rel).parts)))
    return result


def _find_trades_weights_dirs(rel_set: set[str], dirs: Sequence[str]) -> list[str]:
    """找出同时包含 trades.csv 与 weights.csv 的目录。"""
    hits: list[str] = []
    for rel in dirs:
        prefix = "" if rel == "." else f"{rel}/"
        if f"{prefix}trades.csv" in rel_set and f"{prefix}weights.csv" in rel_set:
            hits.append(rel)
    return hits


def _summary_csv_mentions(base: Path, files: Sequence[FileEntry], needle: str) -> list[str]:
    """在 summary*.csv 文本里搜索关键词，返回命中的相对路径。"""
    hits: list[str] = []
    for entry in files:
        name = PurePosixPath(entry.rel).name.lower()
        if not name.endswith(".csv") or not name.startswith("summary"):
            continue
        if entry.size > 5 * 1024 * 1024:
            continue
        try:
            text = (base / entry.rel).read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        if needle.lower() in text.lower():
            hits.append(entry.rel)
    return hits


def classify_kind(
    base: Path,
    files: Sequence[FileEntry],
    dirs: Sequence[str],
    json_docs: Sequence[tuple[str, Any]],
) -> tuple[str, list[str]]:
    """根据目录内文件模式给出「可能的产物类型」与判断依据。"""
    names = {PurePosixPath(entry.rel).name for entry in files}
    rel_set = {entry.rel for entry in files}
    evidence: list[str] = []

    for rel, doc in json_docs:
        if PurePosixPath(rel).name != "run_metadata.json":
            continue
        config = doc.get("config") if isinstance(doc, dict) else None
        config = config if isinstance(config, dict) else {}
        strategy_cls = config.get("strategy_cls")
        if isinstance(strategy_cls, str) and strategy_cls.strip():
            evidence.append(f"`{rel}` 的 config.strategy_cls = `{strategy_cls}`")
            support = _presence_evidence(
                names, ("summary.csv", "details.json", "errors.json"), "同时存在"
            )
            if support:
                evidence.append(support)
            return "timing_run", evidence

    for rel, doc in json_docs:
        if PurePosixPath(rel).name != "run_metadata.json" or not isinstance(doc, dict):
            continue
        for key in ("strategy_root", "equity_curve_sources"):
            if key in doc:
                evidence.append(f"`{rel}` 含 `{key}`")
                return "buyhold", evidence

    trades_dirs = _find_trades_weights_dirs(rel_set, dirs)
    if trades_dirs:
        evidence.append(
            "子目录同时包含 trades.csv 与 weights.csv："
            + "、".join(f"`{item}`" for item in trades_dirs[:3])
        )
        return "ma_bond_switch", evidence
    mentions = _summary_csv_mentions(base, files, "ma200_bond_switch")
    if mentions:
        evidence.append(
            "summary.csv 含 ma200_bond_switch 字样：" + "、".join(f"`{item}`" for item in mentions[:3])
        )
        return "ma_bond_switch", evidence

    for rel, doc in json_docs:
        if PurePosixPath(rel).name != "run_metadata.json":
            continue
        top_values = _find_first_value(doc, "top_n_values")
        if top_values is None:
            continue
        rendered = _fmt_scalar(top_values) or str(top_values)
        top_candidates = _top_dirs(dirs)
        levels = sorted({level for _rel, level in top_candidates})
        is_stock = any(level >= 3 for level in levels)
        detail = "、".join(f"`{item}`（层级 {level}）" for item, level in top_candidates[:4])
        evidence.append(f"`{rel}` 的 config 含 top_n_values = {rendered}")
        evidence.append(
            "top_* 子目录：" + (detail if detail else "（未发现，按默认层级判断）")
        )
        if is_stock:
            evidence.append("top_* 出现在第 3 层及以上，符合 stock_momentum 的 GROUP/grid_label/top_N 结构")
            return "stock_momentum", evidence
        return "wide_momentum", evidence

    date_dirs: list[str] = []
    for rel in dirs:
        if len(PurePosixPath(rel).parts) != 1 or not _RSRS_DIR_RE.match(PurePosixPath(rel).name):
            continue
        prefix = f"{rel}/"
        csv_count = sum(1 for entry in files if entry.rel.startswith(prefix) and entry.rel.lower().endswith(".csv"))
        if csv_count:
            date_dirs.append(f"`{rel}`（{csv_count} 个 csv）")
    if date_dirs:
        evidence.append("根下为 YYYYMMDD 日期目录，其下为 csv：" + "、".join(date_dirs[:3]))
        return "rsrs_export", evidence

    csv_files = [entry.rel for entry in files if entry.rel.lower().endswith(".csv")]
    if csv_files and "run_metadata.json" not in names:
        evidence.append(
            "仅发现 csv 文件、无 run_metadata.json：" + "、".join(f"`{item}`" for item in csv_files[:3])
        )
        return "flat_result_csv", evidence

    if not files:
        evidence.append("输入内没有任何文件")
    elif len(files) == 1 and "/" not in files[0].rel:
        kind_hint = "JSON" if files[0].rel.lower().endswith(".json") else "文件"
        evidence.append(
            f"单文件 {kind_hint} 输入，仅按扩展名抽取内容，无法判定所属 run 的产物类型"
        )
    else:
        evidence.append("未匹配到已知产物模式")
    return "unknown", evidence


def _expected_missing(
    kind: str,
    names: set[str],
    rel_set: set[str],
    dirs: Sequence[str],
) -> list[str]:
    """按产物类型返回「预期但缺失」的关键文件清单。"""
    has_summary = "summary.csv" in names or "summary.json" in names
    has_equity = "equity_curve.csv" in names
    has_trades_weights = bool(_find_trades_weights_dirs(rel_set, dirs))
    missing: list[str] = []

    if kind in {"timing_run", "ma_bond_switch", "wide_momentum", "stock_momentum", "buyhold"}:
        if "run_metadata.json" not in names:
            missing.append("run_metadata.json")
    if kind in {"timing_run", "ma_bond_switch", "wide_momentum", "stock_momentum", "buyhold"}:
        if not has_summary:
            missing.append("summary.csv 或 summary.json")
    if kind in {"timing_run"} and "details.json" not in names:
        missing.append("details.json")
    if kind in {"wide_momentum", "stock_momentum", "buyhold", "ma_bond_switch"}:
        if not has_equity:
            missing.append("equity_curve.csv")
    if kind == "ma_bond_switch" and not has_trades_weights:
        missing.append("trades.csv + weights.csv")
    if kind == "rsrs_export" and not rel_set:
        missing.append("<YYYYMMDD>/*.csv")
    return missing


# ---------------------------------------------------------------------------
# summary 定位与指标声明
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SummaryRef:
    """净值曲线对应的 summary 指标声明。"""

    source: str
    metrics: dict[str, float]
    start: str | None
    end: str | None
    caveat: str | None = None


def _ancestor_dirs(rel: str) -> list[str]:
    """返回 rel 所在目录及其所有上级目录（由深到浅，含 ``.``）。"""
    current = PurePosixPath(rel).parent
    levels: list[str] = []
    while True:
        levels.append(str(current))
        if str(current) in {".", ""}:
            break
        current = current.parent
    return levels


def _rel_join(level: str, name: str) -> str:
    """把目录层级与文件名拼成相对路径。"""
    return name if level in {".", ""} else f"{level}/{name}"


def _extract_pct_metrics(mapping: dict[str, Any]) -> dict[str, float]:
    """从扁平字典中取出可比较的百分比指标。"""
    metrics: dict[str, float] = {}
    for key in METRIC_KEYS:
        if key in mapping:
            number = _to_float(mapping[key])
            if number is not None:
                metrics[key] = number
    return metrics


def _parse_summary_json(
    base: Path, rel: str
) -> tuple[dict[str, float], str | None, str | None, str | None] | None:
    """解析 summary.json，返回（指标, 起始日, 结束日, caveat）。"""
    doc, error = _load_json_doc(base / rel)
    if error or not isinstance(doc, dict):
        return None
    merged: dict[str, Any] = dict(doc)
    nested = doc.get("metrics")
    if isinstance(nested, dict):
        merged.update(nested)
    metrics = _extract_pct_metrics(merged)
    start = merged.get("date_range_start") or merged.get("start_date")
    end = merged.get("date_range_end") or merged.get("end_date")
    return metrics, str(start) if start else None, str(end) if end else None, None


def _target_top_n(rel: str) -> int | None:
    """从 equity 曲线所在路径里解析 top_N。"""
    for part in PurePosixPath(rel).parts:
        match = _TOP_DIR_RE.match(part)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                return None
    return None


def _parse_summary_csv(
    base: Path, rel: str, target_top_n: int | None
) -> tuple[dict[str, float], str | None, str | None, str | None] | None:
    """解析 summary.csv，按 top_n 匹配对应行，返回（指标, 起始日, 结束日, caveat）。"""
    table = _read_text_table(base / rel)
    if not table.header or not table.rows:
        return None
    lower = [name.lower() for name in table.header]
    row: list[str] | None = None
    if "top_n" in lower:
        index = lower.index("top_n")
        if target_top_n is not None:
            for candidate in table.rows:
                if _to_float(candidate[index]) == float(target_top_n):
                    row = candidate
                    break
            if row is None:
                return None
        elif len(table.rows) == 1:
            row = table.rows[0]
        else:
            return None
    elif len(table.rows) == 1:
        row = table.rows[0]
    else:
        return None
    mapping = {name: row[index] for index, name in enumerate(table.header) if index < len(row)}
    metrics = _extract_pct_metrics(mapping)
    start = mapping.get("date_range_start") or mapping.get("start_date")
    end = mapping.get("date_range_end") or mapping.get("end_date")
    return metrics, start or None, end or None, None


def find_summary(base: Path, equity_rel: str, by_dir: dict[str, list[str]]) -> SummaryRef | None:
    """为一条净值曲线查找同目录/父目录的 summary 指标声明。"""
    target_top_n = _target_top_n(equity_rel)
    for level in _ancestor_dirs(equity_rel):
        existing = by_dir.get(level, [])
        if "summary.json" in existing:
            parsed = _parse_summary_json(base, _rel_join(level, "summary.json"))
            if parsed and (parsed[0] or parsed[1] or parsed[2]):
                metrics, start, end, caveat = parsed
                return SummaryRef(
                    source=_rel_join(level, "summary.json"),
                    metrics=metrics,
                    start=start,
                    end=end,
                    caveat=caveat,
                )
        if "summary.csv" in existing:
            parsed = _parse_summary_csv(base, _rel_join(level, "summary.csv"), target_top_n)
            if parsed and (parsed[0] or parsed[1] or parsed[2]):
                metrics, start, end, caveat = parsed
                return SummaryRef(
                    source=_rel_join(level, "summary.csv"),
                    metrics=metrics,
                    start=start,
                    end=end,
                    caveat=caveat,
                )
    return None


# ---------------------------------------------------------------------------
# CSV 概览
# ---------------------------------------------------------------------------


def describe_csv(base: Path, rel: str, source: str) -> CsvFacts:
    """读取一个 CSV 并抽取行数、列名、日期范围与 3 行样例。"""
    table = _read_text_table(base / rel)
    if not table.header:
        return CsvFacts(
            path=source,
            rows=table.total_rows,
            columns=[],
            columns_total=0,
            date_column=None,
            date_min=None,
            date_max=None,
            sample=[],
            scan_truncated=table.truncated,
            note=table.note or "无表头",
        )

    date_index, parsed_dates = _pick_date_column(table.header, table.rows)
    date_min: str | None = None
    date_max: str | None = None
    if date_index is not None and parsed_dates is not None:
        valid = parsed_dates.dropna()
        if not valid.empty:
            date_min = valid.min().strftime("%Y-%m-%d")
            date_max = valid.max().strftime("%Y-%m-%d")

    sample: list[dict[str, str]] = []
    for row in table.rows[:SAMPLE_ROWS]:
        sample.append(
            {
                name: (_clip(row[index], CELL_CHARS) if index < len(row) else "")
                for index, name in enumerate(table.header)
            }
        )

    columns = table.header[:200]
    note_parts: list[str] = []
    if table.note:
        note_parts.append(table.note)
    if table.truncated:
        note_parts.append(
            f"行数超过扫描上限 {MAX_TABLE_ROWS}，日期范围仅基于已扫描部分"
        )
    return CsvFacts(
        path=source,
        rows=table.total_rows,
        columns=columns,
        columns_total=len(table.header),
        date_column=table.header[date_index] if date_index is not None else None,
        date_min=date_min,
        date_max=date_max,
        sample=sample,
        scan_truncated=table.truncated,
        note="；".join(note_parts) if note_parts else None,
    )


# ---------------------------------------------------------------------------
# 净值曲线自检
# ---------------------------------------------------------------------------


def _pick_equity_column(
    header: Sequence[str], rows: Sequence[Sequence[str]], date_index: int | None
) -> tuple[int | None, str | None]:
    """定位净值列，返回（列下标, caveat）。"""
    lower = [name.strip().lower() for name in header]
    for wanted in EQUITY_COLUMN_NAMES:
        if wanted in lower:
            return lower.index(wanted), None
    numeric_columns: list[int] = []
    for index in range(len(header)):
        if index == date_index:
            continue
        if _numeric_ratio([row[index] for row in rows]) >= 0.8:
            numeric_columns.append(index)
    if not numeric_columns:
        return None, None
    for index in numeric_columns:
        if lower[index] not in NON_EQUITY_NUMERIC_NAMES:
            return index, f"未识别净值列名，使用首个数值列 `{header[index]}`（可能不是净值）"
    return numeric_columns[0], f"未识别净值列名，使用首个数值列 `{header[numeric_columns[0]]}`"


def check_equity(
    base: Path,
    rel: str,
    source: str,
    summary: SummaryRef | None,
    initial_cash: float | None,
) -> tuple[EquityCheck, list[Warning], list[str]]:
    """对一条 equity_curve.csv 做结构自检，并重算指标与 summary 对比。"""
    warnings: list[Warning] = []
    notes: list[str] = []
    table = _read_text_table(base / rel)
    header = table.header
    rows = table.rows

    date_index, parsed_dates = _pick_date_column(header, rows)
    equity_index, equity_caveat = _pick_equity_column(header, rows, date_index)
    caveats: list[str] = []
    if equity_caveat:
        caveats.append(equity_caveat)
    if date_index is None:
        caveats.append("未识别到日期列，日期相关检查已跳过")
        warnings.append(
            Warning(
                "高",
                "EQUITY_MISSING_COLUMNS",
                "净值曲线缺少可识别的日期列（date/日期 或可解析日期的首列）",
                source,
            )
        )
    if equity_index is None:
        caveats.append("未识别到净值列，无法重算指标")
        warnings.append(
            Warning(
                "高",
                "EQUITY_MISSING_COLUMNS",
                "净值曲线缺少可识别的净值列（equity/nav/portfolio_value/cumulative_equity 或数值列）",
                source,
            )
        )
    if not header:
        notes.append(f"净值曲线为空或不可读：`{source}`（{table.note or '无内容'}）")

    dates = parsed_dates if parsed_dates is not None else pd.Series(pd.NaT, index=range(len(rows)))
    equity = pd.Series(pd.NA, index=range(len(rows)), dtype="Float64")
    if equity_index is not None and rows:
        equity = pd.to_numeric(
            pd.Series([row[equity_index] for row in rows], dtype="object"), errors="coerce"
        )

    duplicate_dates = int(dates.dropna().duplicated().sum()) if dates.notna().any() else 0
    if dates.notna().any():
        diffs = dates.dropna().diff()
        non_monotonic = int((diffs < pd.Timedelta(0)).sum())
    else:
        non_monotonic = 0
    missing_values = int(equity.isna().sum())
    numeric_equity = equity.dropna().astype(float)
    nonpositive = int((numeric_equity <= 0).sum())

    date_min = dates.dropna().min().strftime("%Y-%m-%d") if dates.notna().any() else None
    date_max = dates.dropna().max().strftime("%Y-%m-%d") if dates.notna().any() else None

    if duplicate_dates:
        warnings.append(
            Warning(
                "高",
                "EQUITY_DUPLICATE_DATES",
                f"净值曲线存在 {duplicate_dates} 个重复日期",
                source,
            )
        )
    if non_monotonic:
        warnings.append(
            Warning(
                "高",
                "EQUITY_NON_MONOTONIC",
                f"净值曲线日期非单调递增，出现 {non_monotonic} 处日期倒退",
                source,
            )
        )
    if nonpositive:
        warnings.append(
            Warning(
                "高",
                "EQUITY_NONPOSITIVE",
                f"净值曲线存在 {nonpositive} 个非正净值",
                source,
            )
        )
    if missing_values:
        notes.append(f"净值曲线存在 {missing_values} 个空值：`{source}`")

    recomputed: dict[str, float] = {}
    valid_mask = dates.notna() & equity.notna()
    valid_equity = equity[valid_mask].astype(float)
    if len(valid_equity) >= 2 and valid_equity.iloc[0] > 0 and valid_equity.iloc[-1] > 0:
        first = float(valid_equity.iloc[0])
        last = float(valid_equity.iloc[-1])
        periods = len(valid_equity) - 1
        recomputed["cumulative_return_pct"] = (last / first - 1.0) * 100.0
        drawdown = float((valid_equity / valid_equity.cummax() - 1.0).min()) * 100.0
        recomputed["max_drawdown_pct"] = abs(drawdown)
        if periods > 0:
            try:
                recomputed["annualised_return_pct"] = ((last / first) ** (252.0 / periods) - 1.0) * 100.0
            except (OverflowError, ValueError):
                caveats.append("年化收益重算溢出，已跳过")
    elif len(valid_equity) >= 2:
        caveats.append("首/末净值非正，累计收益与年化无法重算")

    declared: dict[str, float] = {}
    declared_source: str | None = None
    declared_start: str | None = None
    declared_end: str | None = None
    if summary is not None:
        declared = dict(summary.metrics)
        declared_source = summary.source
        declared_start = summary.start
        declared_end = summary.end
        if summary.caveat:
            caveats.append(summary.caveat)
    if not declared:
        caveats.append("未找到可对比的 summary 指标（cumulative_return_pct/max_drawdown_pct/annualised_return_pct）")

    if initial_cash is not None and len(valid_equity) >= 1:
        first_equity = float(valid_equity.iloc[0])
        if abs(first_equity - initial_cash) > 0.01:
            caveats.append(
                f"首行净值 {_fmt_number(first_equity, 4)} 与初始资金 {_fmt_number(initial_cash, 4)} 不一致，"
                "累计口径可能含首日成本/费用"
            )

    diffs: dict[str, float] = {}
    for key, value in declared.items():
        if key in recomputed:
            diffs[key] = recomputed[key] - value
    consistent: bool | None
    if diffs:
        consistent = all(abs(diff) <= MISMATCH_TOLERANCE_PCT + 1e-12 for diff in diffs.values())
    else:
        consistent = None

    if consistent is False:
        parts: list[str] = []
        for key, diff in diffs.items():
            if abs(diff) > MISMATCH_TOLERANCE_PCT + 1e-12:
                parts.append(
                    f"{key} 重算 {_fmt_number(recomputed[key], 4)} / 声明 "
                    f"{_fmt_number(declared[key], 4)} / 差 {_fmt_number(diff, 4)}pp"
                )
        warnings.append(
            Warning(
                "中",
                "SUMMARY_METRIC_MISMATCH",
                "净值曲线重算指标与声明值差异超过 0.1pp：" + "；".join(parts),
                f"{source}；{declared_source or 'summary'}",
            )
        )

    if declared_start and date_min:
        start_diff = _day_diff(declared_start, date_min)
    else:
        start_diff = None
    if declared_end and date_max:
        end_diff = _day_diff(declared_end, date_max)
    else:
        end_diff = None
    if declared_start or declared_end:
        bad = (start_diff not in (None, 0)) or (end_diff not in (None, 0))
        if bad:
            warnings.append(
                Warning(
                    "中",
                    "SUMMARY_DATE_RANGE_MISMATCH",
                    "summary 区间 "
                    f"{declared_start or '?'} ~ {declared_end or '?'}；净值曲线 "
                    f"{date_min or '?'} ~ {date_max or '?'}；首日差 "
                    f"{start_diff if start_diff is not None else '?'} 天，末日差 "
                    f"{end_diff if end_diff is not None else '?'} 天",
                    f"{source}；{declared_source or 'summary'}",
                )
            )

    check = EquityCheck(
        path=source,
        rows=len(rows),
        date_column=header[date_index] if date_index is not None else None,
        equity_column=header[equity_index] if equity_index is not None else None,
        date_min=date_min,
        date_max=date_max,
        duplicate_dates=duplicate_dates,
        non_monotonic_steps=non_monotonic,
        missing_values=missing_values,
        nonpositive_values=nonpositive,
        recomputed=recomputed,
        declared=declared,
        declared_source=declared_source,
        declared_start=declared_start,
        declared_end=declared_end,
        diffs=diffs,
        consistent=consistent,
        caveats=caveats,
    )
    return check, warnings, notes


def _day_diff(left: str, right: str) -> int | None:
    """计算两个日期字符串相差的天数（left - right）；无法解析返回 None。"""
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        try:
            left_dt = pd.to_datetime(left, errors="coerce")
            right_dt = pd.to_datetime(right, errors="coerce")
        except (ValueError, TypeError):
            return None
    if pd.isna(left_dt) or pd.isna(right_dt):
        return None
    return int((left_dt - right_dt).days)


# ---------------------------------------------------------------------------
# periodic_metrics 区间倒置检查
# ---------------------------------------------------------------------------


def check_periodic_csv(base: Path, rel: str, source: str) -> Warning | None:
    """检查 periodic_metrics.csv 中 start_date > end_date 的行。"""
    table = _read_text_table(base / rel)
    if not table.header or not table.rows:
        return None
    lower = [name.strip().lower() for name in table.header]
    if "start_date" not in lower or "end_date" not in lower:
        return None
    start_index = lower.index("start_date")
    end_index = lower.index("end_date")
    inverted = 0
    samples: list[str] = []
    for row in table.rows:
        start = row[start_index].strip()
        end = row[end_index].strip()
        if not start or not end:
            continue
        start_ts = pd.to_datetime(start, errors="coerce")
        end_ts = pd.to_datetime(end, errors="coerce")
        if pd.isna(start_ts) or pd.isna(end_ts):
            continue
        if start_ts > end_ts:
            inverted += 1
            if len(samples) < 3:
                samples.append(f"{start} > {end}")
    if not inverted:
        return None
    return Warning(
        "低",
        "PERIOD_RANGE_INVERTED",
        f"periodic_metrics.csv 有 {inverted} 行 start_date > end_date（如 {', '.join(samples)}）",
        source,
    )


def check_periodic_json(rel: str, doc: Any) -> Warning | None:
    """检查 summary.json 里 periodic_metrics 列表的区间倒置。"""
    if not isinstance(doc, dict):
        return None
    periods = doc.get("periodic_metrics")
    if not isinstance(periods, list):
        return None
    inverted = 0
    samples: list[str] = []
    for item in periods:
        if not isinstance(item, dict):
            continue
        start = item.get("start_date")
        end = item.get("end_date")
        if not start or not end:
            continue
        start_ts = pd.to_datetime(str(start), errors="coerce")
        end_ts = pd.to_datetime(str(end), errors="coerce")
        if pd.isna(start_ts) or pd.isna(end_ts):
            continue
        if start_ts > end_ts:
            inverted += 1
            if len(samples) < 3:
                samples.append(f"{start} > {end}")
    if not inverted:
        return None
    return Warning(
        "低",
        "PERIOD_RANGE_INVERTED",
        f"summary.json 的 periodic_metrics 有 {inverted} 个区间 start_date > end_date"
        f"（如 {', '.join(samples)}）",
        rel,
    )


# ---------------------------------------------------------------------------
# 单输入审计
# ---------------------------------------------------------------------------


def _build_json_facts(
    json_docs: Sequence[tuple[str, Any]],
    base: Path,
    input_label: str,
    single_file: bool,
    max_entries: int,
) -> tuple[list[Fact], list[str]]:
    """把每个 JSON 文件展开成参数事实，按文件条数上限截断。"""
    facts: list[Fact] = []
    notes: list[str] = []
    for rel, doc in json_docs:
        key_items: list[Fact] = []
        other_items: list[Fact] = []
        source = _join_source(input_label, rel, single_file)
        for key, value in _iter_leaves(doc):
            text = _fmt_scalar(value)
            if text is None:
                continue
            fact = Fact(key=key, value=text, source=source, is_key=_is_key_param(key))
            if fact.is_key:
                key_items.append(fact)
            else:
                other_items.append(fact)
        selected = key_items[:max_entries]
        remaining = max(0, max_entries - len(selected))
        selected = selected + other_items[:remaining]
        if len(key_items) + len(other_items) > max_entries:
            notes.append(
                f"参数抽取截断：`{source}` 共 {len(key_items) + len(other_items)} 条标量，"
                f"仅保留 {max_entries} 条（关键参数优先）"
            )
        facts.extend(selected)
    return facts, notes


def _param_warnings(
    kind: str,
    all_leaf_names: set[str],
    all_column_names: set[str],
    input_label: str,
) -> list[Warning]:
    """根据参数是否出现，生成 NO_DATE_RANGE / NO_CASH / NO_COST 等警告。"""
    warnings: list[Warning] = []
    if kind not in PARAM_CHECK_KINDS:
        return warnings
    leaf_names = {name.lower() for name in all_leaf_names}
    column_names = {name.lower() for name in all_column_names}
    combined = leaf_names | column_names

    def _has(predicate: Any) -> bool:
        """组合 JSON 叶子名与 CSV 列名，判断是否存在满足条件的字段。"""
        return any(predicate(name) for name in combined)

    checks: list[tuple[bool, str, str, str]] = [
        (
            _has(lambda name: name in DATE_RANGE_LEAF_NAMES),
            "NO_DATE_RANGE",
            "metadata/summary 中找不到任何起止日期字段（date_range_start/date_range_end/start_date/end_date）",
            "run_metadata.json / summary.*",
        ),
        (
            _has(lambda name: name in {"cash", "initial_cash", "start_cash", "capital"}),
            "NO_CASH",
            "所有 JSON/CSV 中找不到 cash / initial_cash 等初始资金字段",
            "run_metadata.json / summary.*",
        ),
        (
            _has(
                lambda name: name.startswith("commission")
                or name in {"cost_rate", "fee", "fees", "cost"}
            ),
            "NO_COST",
            "所有 JSON/CSV 中找不到 commission / commission_pct / cost_rate 等成本字段",
            "run_metadata.json / summary.*",
        ),
        (
            _has(lambda name: "slippage" in name),
            "NO_SLIPPAGE",
            "所有 JSON/CSV 中找不到 slippage / slippage_perc 等滑点字段",
            "run_metadata.json / summary.*",
        ),
        (
            _has(lambda name: name.startswith(BENCHMARK_PREFIX)),
            "NO_BENCHMARK",
            "所有 JSON/CSV 中找不到 benchmark_* 字段，产物未声明基准",
            "run_metadata.json / summary.*",
        ),
    ]
    for ok, code, message, fallback in checks:
        if ok:
            continue
        evidence = f"{input_label}（{fallback}）" if input_label else fallback
        warnings.append(Warning("中", code, message, evidence))
    return warnings


def audit_one(path: Path, *, max_depth: int, max_entries: int) -> OneResult:
    """审计单个输入路径（目录或单个 csv/json 文件）。"""
    notes: list[str] = []
    warnings: list[Warning] = []
    single_file = path.is_file()
    if single_file:
        base = path.parent
        files = [FileEntry(rel=path.name, size=_size_of(path))]
        dirs: list[str] = []
    else:
        base = path
        files, dirs, walk_errors = walk_tree(path, max_depth)
        for error in walk_errors:
            notes.append(f"目录遍历受限：`{path}`：{error}")

    input_label = str(path)
    rel_set = {entry.rel for entry in files}
    names = {PurePosixPath(entry.rel).name for entry in files}

    json_rels = [entry.rel for entry in files if entry.rel.lower().endswith(".json")]
    json_docs: list[tuple[str, Any]] = []
    oversized: list[str] = []
    for rel in json_rels:
        abs_path = base / rel
        size = _size_of(abs_path)
        if size > OVERSIZED_JSON_BYTES:
            oversized.append(
                f"{_join_source(input_label, rel, single_file)}（{size} 字节）"
            )
            continue
        doc, error = _load_json_doc(abs_path)
        if error:
            notes.append(f"JSON 跳过：`{_join_source(input_label, rel, single_file)}`（{error}）")
            continue
        json_docs.append((rel, doc))
    if oversized:
        notes.append("过大 JSON 已跳过（>20MB）：" + "、".join(oversized))
        warnings.append(
            Warning(
                "低",
                "OVERSIZED_JSON_SKIPPED",
                "存在超过 20MB 的 JSON，未整读：" + "、".join(oversized),
                oversized[0].split("（")[0],  # 已带输入前缀
            )
        )

    kind, kind_evidence = classify_kind(base, files, dirs, json_docs)
    missing_expected = _expected_missing(kind, names, rel_set, dirs)

    if not files:
        warnings.append(
            Warning("高", "EMPTY_DIR", "输入内没有任何文件", input_label)
        )
        if not dirs:
            notes.append(f"输入为空目录：`{input_label}`")
    elif max_depth >= 1:
        empty_subdirs = [
            rel
            for rel in dirs
            if len(PurePosixPath(rel).parts) == 1
            and not any(entry.rel.startswith(f"{rel}/") for entry in files)
        ]
        if empty_subdirs:
            shown = "、".join(f"`{item}`" for item in empty_subdirs[:5])
            if len(empty_subdirs) > 5:
                shown += f" 等 {len(empty_subdirs)} 个"
            warnings.append(
                Warning("低", "EMPTY_DIR", f"顶层子目录没有任何文件：{shown}", input_label)
            )

    if kind == "unknown" and files:
        warnings.append(
            Warning(
                "中",
                "KIND_UNKNOWN",
                "未能识别产物类型，仅能按文件与参数抽取处理",
                "、".join(f"`{entry.rel}`" for entry in files[:5]),
            )
        )

    has_summary = "summary.csv" in names or "summary.json" in names
    has_equity = "equity_curve.csv" in names
    any_artifact = has_summary or has_equity
    if files and "run_metadata.json" not in names and any_artifact:
        warnings.append(
            Warning(
                "高",
                "MISSING_RUN_METADATA",
                "存在 summary/净值曲线但没有 run_metadata.json，无法确认运行参数来源",
                "、".join(
                    f"`{entry.rel}`"
                    for entry in files
                    if PurePosixPath(entry.rel).name
                    in {"summary.csv", "summary.json", "equity_curve.csv"}
                )
                or input_label,
            )
        )
    if kind in {"timing_run", "ma_bond_switch", "wide_momentum", "stock_momentum", "buyhold"}:
        if not has_summary:
            warnings.append(
                Warning(
                    "高",
                    "MISSING_SUMMARY",
                    "该类型应有 summary.csv/summary.json，但未找到",
                    input_label,
                )
            )
        if kind in EQUITY_EXPECTED_KINDS and not has_equity:
            warnings.append(
                Warning(
                    "高",
                    "MISSING_EQUITY_CURVE",
                    "该类型应有 equity_curve.csv，但未找到，净值无法自检",
                    input_label,
                )
            )

    load_error_messages: list[str] = []
    load_error_sources: list[str] = []
    excluded_message: str | None = None
    excluded_source: str | None = None
    for rel, doc in json_docs:
        name = PurePosixPath(rel).name
        source = _join_source(input_label, rel, single_file)
        if name == "run_metadata.json" and isinstance(doc, dict):
            load_errors = doc.get("load_errors")
            if isinstance(load_errors, (list, dict)) and len(load_errors) > 0:
                load_error_messages.append(f"`{source}` 的 load_errors 有 {len(load_errors)} 项")
                load_error_sources.append(source)
            excluded = doc.get("excluded_symbols")
            if isinstance(excluded, (list, dict)) and len(excluded) > 0:
                samples: list[str] = []
                if isinstance(excluded, dict):
                    samples = [str(key) for key in list(excluded)[:3]]
                else:
                    samples = [str(item) for item in excluded[:3]]
                excluded_message = (
                    f"`{source}` 的 excluded_symbols 有 {len(excluded)} 项"
                    f"（如 {', '.join(samples)}）"
                )
                excluded_source = source
        elif name == "errors.json" and isinstance(doc, (list, dict)) and len(doc) > 0:
            load_error_messages.append(f"`{source}` 非空（{len(doc)} 项）")
            load_error_sources.append(source)

    if load_error_messages:
        warnings.append(
            Warning(
                "中",
                "LOAD_ERRORS_PRESENT",
                "运行记录里存在加载错误：" + "；".join(load_error_messages),
                "；".join(load_error_sources[:3]),
            )
        )
    if excluded_message:
        warnings.append(
            Warning(
                "低",
                "EXCLUDED_SYMBOLS_PRESENT",
                "运行排除了部分标的，可能影响可交易池：" + excluded_message,
                excluded_source or input_label,
            )
        )

    facts, fact_notes = _build_json_facts(
        json_docs, base, input_label, single_file, max_entries
    )
    notes.extend(fact_notes)

    csv_rels = [entry.rel for entry in files if entry.rel.lower().endswith(".csv")]
    csv_overview: list[CsvFacts] = []
    for rel in csv_rels[:MAX_CSV_ENTRIES]:
        source = _join_source(input_label, rel, single_file)
        try:
            csv_overview.append(describe_csv(base, rel, source))
        except Exception as exc:  # noqa: BLE001 - 单文件失败只降级
            notes.append(f"CSV 处理失败，已跳过：`{source}`（{type(exc).__name__}: {exc}）")
    if len(csv_rels) > MAX_CSV_ENTRIES:
        notes.append(
            f"`{input_label}` 共 {len(csv_rels)} 个 csv，仅展开前 {MAX_CSV_ENTRIES} 个（按路径排序）"
        )

    by_dir: dict[str, list[str]] = {".": []}
    for entry in files:
        parent = str(PurePosixPath(entry.rel).parent)
        parent = "." if parent in {"", "."} else parent
        by_dir.setdefault(parent, []).append(PurePosixPath(entry.rel).name)

    initial_cash = _find_numeric_leaf(json_docs, ("initial_cash", "cash"))
    equity_checks: list[EquityCheck] = []
    equity_rels = [
        entry.rel for entry in files if PurePosixPath(entry.rel).name.lower() == "equity_curve.csv"
    ]
    for rel in equity_rels:
        source = _join_source(input_label, rel, single_file)
        summary = find_summary(base, rel, by_dir)
        try:
            check, check_warnings, check_notes = check_equity(
                base, rel, source, summary, initial_cash
            )
        except Exception as exc:  # noqa: BLE001 - 单文件失败只降级
            notes.append(
                f"净值自检失败，已跳过：`{source}`（{type(exc).__name__}: {exc}）"
            )
            continue
        equity_checks.append(check)
        warnings.extend(check_warnings)
        notes.extend(check_notes)

    periodic_warnings: list[Warning] = []
    periodic_csv_dirs: set[str] = set()
    for rel in files:
        if PurePosixPath(rel.rel).name != "periodic_metrics.csv":
            continue
        periodic_csv_dirs.add(str(PurePosixPath(rel.rel).parent))
        source = _join_source(input_label, rel.rel, single_file)
        try:
            warning = check_periodic_csv(base, rel.rel, source)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"periodic_metrics 检查失败：`{source}`（{exc}）")
            continue
        if warning:
            periodic_warnings.append(warning)
    for rel, doc in json_docs:
        if PurePosixPath(rel).name != "summary.json":
            continue
        # 同目录已有 periodic_metrics.csv 时以 csv 为准，避免同一问题重复报警。
        if str(PurePosixPath(rel).parent) in periodic_csv_dirs:
            continue
        warning = check_periodic_json(_join_source(input_label, rel, single_file), doc)
        if warning:
            periodic_warnings.append(warning)
    warnings.extend(periodic_warnings)

    all_leaf_names: set[str] = set()
    for _rel, doc in json_docs:
        for key, _value in _iter_leaves(doc):
            all_leaf_names.add(_leaf_name(key))
    all_column_names: set[str] = set()
    for item in csv_overview:
        all_column_names.update(item.columns)
    warnings.extend(_param_warnings(kind, all_leaf_names, all_column_names, input_label))

    truncated = len(files) > MAX_FILE_ENTRIES
    input_facts = InputFacts(
        path=input_label,
        kind=kind,
        kind_evidence=kind_evidence,
        files=files[:MAX_FILE_ENTRIES],
        files_total=len(files),
        files_truncated=truncated,
        missing_expected=missing_expected,
    )
    if truncated:
        notes.append(
            f"文件清单已截断：`{input_label}` 共 {len(files)} 个文件，仅列前 {MAX_FILE_ENTRIES} 个"
        )
    return OneResult(
        input=input_facts,
        facts=facts,
        csvs=csv_overview,
        equities=equity_checks,
        warnings=warnings,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------


def audit_paths(paths: Sequence[Path], max_depth: int, max_entries: int) -> Report:
    """依次审计多个输入并汇总为 Report。"""
    inputs: list[InputFacts] = []
    facts: list[Fact] = []
    csvs: list[CsvFacts] = []
    equities: list[EquityCheck] = []
    warnings: list[Warning] = []
    notes: list[str] = []

    for path in paths:
        result = audit_one(path, max_depth=max_depth, max_entries=max_entries)
        inputs.append(result.input)
        facts.extend(result.facts)
        csvs.extend(result.csvs)
        equities.extend(result.equities)
        warnings.extend(result.warnings)
        notes.extend(result.notes)

    merged = _merge_facts(facts)
    key_facts = [fact for fact in merged if fact.is_key]
    other_facts = [fact for fact in merged if not fact.is_key]
    warnings.sort(
        key=lambda item: (
            SEVERITY_ORDER.get(item.severity, 9),
            item.code,
            item.evidence,
        )
    )
    return Report(
        generated_at=_now_iso(),
        max_depth=max_depth,
        max_entries=max_entries,
        inputs=inputs,
        key_facts=key_facts,
        other_facts=other_facts,
        csv_overview=csvs,
        equity_checks=equities,
        warnings=warnings,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Markdown 渲染
# ---------------------------------------------------------------------------


def _render_section_inputs(inputs: Sequence[InputFacts]) -> list[str]:
    """渲染「## 1. 产物清单」。"""
    lines = ["## 1. 产物清单", ""]
    if not inputs:
        lines.extend(["（无输入）", ""])
        return lines
    for index, item in enumerate(inputs, start=1):
        total_bytes = sum(entry.size for entry in item.files)
        lines.append(f"### 1.{index} `{item.path}`")
        lines.append("")
        lines.append(f"- 类型：`{item.kind}`")
        lines.append("- 判断依据：")
        for reason in item.kind_evidence:
            lines.append(f"  - {reason}")
        lines.append(
            f"- 文件数：{item.files_total}（本表合计 {total_bytes} 字节）"
        )
        if item.files_truncated:
            lines.append(
                f"- 文件表已截断：仅列前 {len(item.files)} / 共 {item.files_total} 个"
            )
        if item.files:
            lines.append("")
            lines.append("| 相对路径 | 字节 |")
            lines.append("|---|---|")
            for entry in item.files:
                lines.append(f"| `{_cell(entry.rel, 120)}` | {entry.size} |")
        lines.append("")
        if item.missing_expected:
            labels = "、".join(f"`{name}`" for name in item.missing_expected)
            lines.append(f"- 预期但缺失：{labels}")
        else:
            lines.append("- 预期但缺失：无")
        lines.append("")
    return lines


def _render_fact_table(facts: Sequence[Fact]) -> list[str]:
    """把参数事实渲染成 Markdown 表格。"""
    lines = ["| 参数 | 值 | 来源 |", "|---|---|---|"]
    for fact in facts:
        lines.append(
            f"| {_cell(fact.key, 100)} | {_cell(fact.value, 100)} | {_cell(fact.source, 160)} |"
        )
    return lines


def _render_section_facts(
    heading: str, facts: Sequence[Fact], limit: int | None
) -> list[str]:
    """渲染关键参数/其它参数小节。"""
    lines = [heading, ""]
    if not facts:
        lines.extend(["（未抽取到参数）", ""])
        return lines
    shown = list(facts) if limit is None else list(facts[:limit])
    lines.extend(_render_fact_table(shown))
    if limit is not None and len(facts) > limit:
        lines.append("")
        lines.append(f"（共 {len(facts)} 条，仅显示前 {limit} 条）")
    lines.append("")
    return lines


def _render_section_csv(csvs: Sequence[CsvFacts]) -> list[str]:
    """渲染「## 4. CSV 概览」。"""
    lines = ["## 4. CSV 概览", ""]
    if not csvs:
        lines.extend(["（未发现 CSV 文件）", ""])
        return lines
    for index, item in enumerate(csvs, start=1):
        lines.append(f"### 4.{index} `{item.path}`")
        lines.append("")
        lines.append(f"- 行数：{item.rows}；列数：{item.columns_total}")
        if item.columns:
            preview = "、".join(item.columns[:15])
            if item.columns_total > 15:
                preview += f"（其余 {item.columns_total - 15} 列省略）"
            lines.append(f"- 列：{_cell(preview, 400)}")
        else:
            lines.append("- 列：（无）")
        if item.date_column:
            lines.append(
                f"- 日期列：`{item.date_column}`，范围 {item.date_min or '?'} ~ {item.date_max or '?'}"
            )
        else:
            lines.append("- 日期列：无")
        if item.note:
            lines.append(f"- 备注：{item.note}")
        if item.sample:
            lines.append("")
            shown_columns = item.columns[:15]
            header_cells = [_cell(name, 28) for name in shown_columns]
            lines.append("| " + " | ".join(header_cells) + " |")
            lines.append("|" + "---|" * len(shown_columns))
            for row in item.sample:
                cells = [_cell(row.get(name, ""), CELL_CHARS) for name in shown_columns]
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def _metric_text(mapping: dict[str, float], key: str, digits: int = 4) -> str:
    """从指标字典取出一个百分比并格式化。"""
    if key not in mapping:
        return "—"
    return _fmt_number(mapping[key], digits)


def _render_section_equity(checks: Sequence[EquityCheck]) -> list[str]:
    """渲染「## 5. 净值曲线自检」。"""
    lines = ["## 5. 净值曲线自检", ""]
    if not checks:
        lines.extend(["（未发现 equity_curve.csv）", ""])
        return lines
    for index, item in enumerate(checks, start=1):
        lines.append(f"### 5.{index} `{item.path}`")
        lines.append("")
        lines.append(
            f"- 净值列：`{item.equity_column or '未识别'}`；日期列：`{item.date_column or '未识别'}`"
        )
        lines.append(
            f"- 行数：{item.rows}；日期范围：{item.date_min or '?'} ~ {item.date_max or '?'}"
        )
        lines.append(
            f"- 重复日期：{item.duplicate_dates}；日期非单调步数：{item.non_monotonic_steps}；"
            f"空值：{item.missing_values}；非正净值：{item.nonpositive_values}"
        )
        lines.append(
            "- 重算：累计收益 "
            f"{_metric_text(item.recomputed, 'cumulative_return_pct')}% / 最大回撤 "
            f"{_metric_text(item.recomputed, 'max_drawdown_pct')}% / 年化 "
            f"{_metric_text(item.recomputed, 'annualised_return_pct')}%"
        )
        if item.declared:
            lines.append(
                f"- 声明（{_cell(item.declared_source, 120)}）：累计收益 "
                f"{_metric_text(item.declared, 'cumulative_return_pct')}% / 最大回撤 "
                f"{_metric_text(item.declared, 'max_drawdown_pct')}% / 年化 "
                f"{_metric_text(item.declared, 'annualised_return_pct')}%"
            )
            lines.append(
                "- 差异（重算 - 声明）：累计收益 "
                f"{_metric_text(item.diffs, 'cumulative_return_pct')}pp / 最大回撤 "
                f"{_metric_text(item.diffs, 'max_drawdown_pct')}pp / 年化 "
                f"{_metric_text(item.diffs, 'annualised_return_pct')}pp"
            )
        else:
            lines.append("- 声明：未找到可对比的 summary 指标")
        if item.consistent is True:
            lines.append("- 结论：一致（绝对差 ≤0.1 个百分点）")
        elif item.consistent is False:
            lines.append("- 结论：不一致（见 SUMMARY_METRIC_MISMATCH）")
        else:
            lines.append("- 结论：无法对比（缺少重算值或声明值）")
        if item.caveats:
            lines.append("- 说明：")
            for caveat in item.caveats:
                lines.append(f"  - {caveat}")
        lines.append("")
    return lines


def _render_section_warnings(warnings: Sequence[Warning]) -> list[str]:
    """渲染「## 6. 警告」，按级别排序。"""
    lines = ["## 6. 警告", ""]
    if not warnings:
        lines.extend(["（无）", ""])
        return lines
    counts: dict[str, int] = {"高": 0, "中": 0, "低": 0}
    for item in warnings:
        counts[item.severity] = counts.get(item.severity, 0) + 1
    lines.append(
        f"- 高：{counts.get('高', 0)} / 中：{counts.get('中', 0)} / 低：{counts.get('低', 0)}"
    )
    lines.append("")
    lines.append("| 级别 | 代码 | 说明 | 证据 |")
    lines.append("|---|---|---|---|")
    for item in warnings:
        lines.append(
            f"| {item.severity} | `{item.code}` | {_cell(item.message, 200)} | "
            f"{_cell(item.evidence, 140)} |"
        )
    lines.append("")
    return lines


def _render_section_manual(warnings: Sequence[Warning], notes: Sequence[str]) -> list[str]:
    """渲染「## 7. 需要人工查看」与备注。"""
    lines = ["## 7. 需要人工查看", ""]
    actionable = [item for item in warnings if item.severity in {"高", "中"}]
    if actionable:
        for index, item in enumerate(actionable, start=1):
            lines.append(
                f"{index}. [{item.severity}] `{item.code}`：{_cell(item.message, 300)}"
                f"（证据：{_cell(item.evidence, 160)}）"
            )
    else:
        lines.append("（无高危/中危项）")
    lines.append("")
    lines.append("### 备注")
    lines.append("")
    if notes:
        for note in notes:
            lines.append(f"- {note}")
    else:
        lines.append("- 无")
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """构建命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog=SCRIPT_NAME,
        description=(
            "只读盘点回测结果产物：识别可能的产物类型、抽取参数与 CSV 概览、"
            "自检净值曲线、汇总警告。不联网、不跑回测、不修改任何文件。"
        ),
        epilog=(
            "示例：\n"
            "  audit_run.py data/backtest_results/timing_run\n"
            "  audit_run.py data/backtest_results/wide_momentum_baseline_20260521_235321 --json\n"
            "  audit_run.py data/backtest_results/newhigh_50_25_full_position_all_symbols.csv\n"
            "  audit_run.py RUN_DIR --max-depth 5 --max-entries 100 --json\n"
            "\n退出码：0 成功；2 参数错误或路径不存在。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help="run 目录或结果文件（csv/json）的路径，可给多个",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_DEPTH,
        metavar="N",
        help=f"目录递归深度（目录层级；0 只看目录自身），默认 {DEFAULT_MAX_DEPTH}",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="输出单个 JSON 对象（默认输出 Markdown）",
    )
    parser.add_argument(
        "--max-entries",
        type=int,
        default=DEFAULT_MAX_ENTRIES,
        metavar="N",
        help=f"单个 JSON 文件最多抽取的参数条数，默认 {DEFAULT_MAX_ENTRIES}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口；返回进程退出码。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_depth < 0:
        parser.error("--max-depth 必须 >= 0")
    if args.max_entries < 1:
        parser.error("--max-entries 必须 >= 1")

    paths: list[Path] = []
    missing: list[str] = []
    for raw in args.paths:
        candidate = Path(raw)
        if not candidate.exists():
            missing.append(raw)
        else:
            paths.append(candidate)
    if missing:
        for raw in missing:
            print(f"错误：路径不存在：{raw}", file=sys.stderr)
        return 2

    report = audit_paths(paths, args.max_depth, args.max_entries)
    if args.as_json:
        json.dump(report.to_json(), sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(report.render_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
