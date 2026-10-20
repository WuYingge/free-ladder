#!/usr/bin/env python
"""比较三种"资金进场时点"方案：越跌买 vs 固定节奏 vs 一次性投入；并对照现金流约束下的用法。

**第一段（无约束）**——三者**总投入完全相同、成交窗口完全相同**，唯一差别是"什么时候把钱放进去"：

  1. **越跌买**：T 日收盘 < MA(N) - K·σ → T+1 收盘买入 ``--amount``（买入规则同
     ``run_band_dca_backtest.py``，本脚本只做不卖出）；
  2. **固定节奏**：在与方案 1 相同的窗口内均匀铺开**同样笔数**的买入（每 ~N/笔数 个交易日一笔），
     不看价格，即"无脑定投"；
  3. **一次性投入**：在窗口首日把全部本金一次性买入（下界参考——它假设你一开始就有这么多钱，
     现实中通常不成立，作用是量化"晚进场"的机会成本）。

为什么可以只看绝对收益：三个方案的总投入相同，所以绝对收益是**同分母**比较；
又因为买入后账户恒为满仓该指数（不卖出），三者的净值 TWR / 夏普 / 卡玛**完全相同**，
差异 100% 来自资金进场时点。年化统一用 MIRR@0%（回款不生息，此场景无中途回款）。

**第二段（现金流约束，更贴近工资流）**——每 N 个交易日到账固定金额，三种用法：
A 到账即买（月度定投）、B 攒着等信号（现金池）、C 一半即买+一半等信号。
这一段才回答"钱不是一开始就有"时该怎么用：
A 与 B 的总投入相同，差异只在于 B 会让现金在牛市里闲置等信号。

用法:
    uv run python libs/scripts/compare_entry_schedules.py
    uv run python libs/scripts/compare_entry_schedules.py --symbol H00922 --k 1.5 --amount 10000
    uv run python libs/scripts/compare_entry_schedules.py --years 5
    uv run python libs/scripts/compare_entry_schedules.py --inflow-amount 5000 --inflow-every 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data_manager.index_data_manager import get_index_data_by_symbol  # noqa: E402
from run_band_dca_backtest import _mirr  # noqa: E402


def _load_close(symbol: str) -> tuple[pd.Series, str]:
    index_data = get_index_data_by_symbol(symbol)
    frame = index_data.data.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"]).set_index("date").sort_index()
    close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
    return close[close > 0].dropna(), index_data.name


def _summarize(dates: list[pd.Timestamp], amount: float, close: pd.Series, end: pd.Timestamp, label: str) -> dict:
    invested = amount * len(dates)
    shares = float(np.sum(amount / close[list(dates)]))
    final_value = shares * float(close[end])
    flows = [(dt, -amount) for dt in dates] + [(end, final_value)]
    return {
        "label": label,
        "n": len(dates),
        "invested": invested,
        "final_value": final_value,
        "profit": final_value - invested,
        "return": final_value / invested - 1.0,
        "mirr": _mirr(flows),
        "avg_buy_price": invested / shares,
        "first_buy": min(dates).date(),
    }


def _constrained_rows(window: pd.Series, dip_dates: pd.Index, every: int, inflow: float) -> list[dict]:
    """现金流约束下的三种用法：钱按固定节奏到账，总到账额相同。

    - A 到账即买：每到账日把当期 inflow 全额买入；
    - B 攒着等信号：现金池累积，只在越跌买信号执行日把池子全投出（可能长期闲置）；
    - C 一半即买 + 一半等信号：当期投一半，另一半进池子等信号。
    """
    arrivals = set(window.index[::every])
    signals = set(dip_dates)
    rows: list[dict] = []
    schemes = [
        ("A", f"A 到账即买(每{every}日{inflow:,.0f}元)"),
        ("B", "B 攒着等信号(现金池)"),
        ("C", "C 一半即买+一半等信号"),
    ]
    for scheme, label in schemes:
        cash = shares = total = 0.0
        for dt in window.index:
            price = float(window[dt])
            if dt in arrivals:
                cash += inflow
                total += inflow
                if scheme in ("A", "C"):
                    take = cash if scheme == "A" else cash * 0.5
                    shares += take / price
                    cash -= take
            if dt in signals and cash > 1e-9:
                shares += cash / price
                cash = 0.0
        final_value = shares * float(window.iloc[-1]) + cash
        deployed = total - cash  # 真正投出去的钱（闲置现金不能算进买入均价）
        rows.append({
            "label": label,
            "periods": len(arrivals),
            "invested": total,
            "final_value": final_value,
            "profit": final_value - total,
            "ret": final_value / total - 1.0,
            "avg_buy_price": deployed / shares if shares else float("nan"),
            "idle_cash": cash,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="越跌买 / 固定节奏 / 一次性投入 三方案对照。")
    parser.add_argument("--symbol", default="H00922")
    parser.add_argument("--window", type=int, default=60, help="均线窗口（默认 60）")
    parser.add_argument("--k", type=float, default=1.5, help="买入通道倍数（默认 1.5）")
    parser.add_argument("--amount", type=float, default=10_000.0, help="每次买入金额（默认 10000）")
    parser.add_argument("--years", type=float, default=None, help="只回测最近 N 年（默认全历史）")
    parser.add_argument("--inflow-amount", type=float, default=10_000.0, help="每期新增资金（默认 10000）")
    parser.add_argument("--inflow-every", type=int, default=21, help="每多少个交易日到账一次（默认 21≈1个月）")
    args = parser.parse_args()

    close, name = _load_close(args.symbol)
    ma = close.rolling(args.window, min_periods=args.window).mean()
    std = close.rolling(args.window, min_periods=args.window).std(ddof=0)
    dip_dates = close.index[(close < ma - args.k * std).shift(1, fill_value=False)]
    if len(dip_dates) == 0:
        raise SystemExit("该参数下没有买入信号")

    end = close.index[-1]
    if args.years is not None:
        start = end - pd.Timedelta(days=int(round(365.25 * args.years)))
        dip_dates = dip_dates[dip_dates >= start]
    first = dip_dates[0]
    n = len(dip_dates)

    # 固定节奏：同一窗口内均匀铺开同样笔数
    window_index = close.index[close.index >= first]
    positions = np.unique(np.round(np.linspace(0, len(window_index) - 1, n)).astype(int))
    cadence_dates = list(window_index[positions])

    rows = [
        _summarize(list(dip_dates), args.amount, close, end, f"越跌买(MA{args.window}-{args.k:g}σ)"),
        _summarize(cadence_dates, args.amount, close, end,
                   f"固定节奏(每~{len(window_index) / n:.1f}交易日)"),
        _summarize([first], n * args.amount, close, end, "一次性投入全部本金"),
    ]

    print("=" * 128)
    print(f"{name}（{args.symbol}）  进场时点对照   窗口 {first.date()} ~ {end.date()}"
          f"   各方案总投入均 = {n * args.amount:,.0f} 元")
    print("=" * 128)
    header = f"{'方案':<26}{'笔数':>5}{'累计投入':>13}{'期末市值':>15}{'绝对收益':>15}{'收益率':>10}{'年化MIRR':>10}{'平均买入点位':>13}"
    print(header)
    print("-" * 128)
    for r in rows:
        print(f"{r['label']:<26}{r['n']:>5}{r['invested']:>13,.0f}{r['final_value']:>15,.0f}"
              f"{r['profit']:>15,.0f}{r['return']:>10.2%}{r['mirr']:>10.2%}{r['avg_buy_price']:>13,.2f}")
    print("-" * 128)
    best = max(rows, key=lambda r: r["profit"])
    dip, cad = rows[0], rows[1]
    print(f"越跌买 vs 固定节奏：绝对收益 {dip['profit'] - cad['profit']:+,.0f} 元 "
          f"（{dip['profit'] / cad['profit'] - 1:+.2%}），平均买入点位 {cad['avg_buy_price'] - dip['avg_buy_price']:+,.2f}")
    print(f"最高绝对收益：{best['label']}  {best['profit']:,.0f} 元")
    print("提示：一次性方案假设窗口首日即握有全部本金，是「早上车」的下界参考，不是可执行方案。")
    print("    三者净值 TWR / 夏普 / 卡玛相同（买入后恒满仓），差异全部来自进场时点。")

    # ---- 第二段：现金流约束（更贴近真实工资流）----
    window = close[close.index >= first]
    crows = _constrained_rows(window, dip_dates, args.inflow_every, args.inflow_amount)
    print()
    print("=" * 118)
    print(f"现金流约束对照：每 {args.inflow_every} 个交易日到账 {args.inflow_amount:,.0f} 元"
          f"（共 {crows[0]['periods']} 期，各用法总投入相同 = {crows[0]['invested']:,.0f} 元）")
    print("=" * 118)
    print(f"{'用法':<30}{'累计投入':>13}{'期末市值':>14}{'绝对收益':>14}{'收益率':>10}{'平均买入点位':>13}{'期末闲置现金':>13}")
    print("-" * 118)
    for r in crows:
        print(f"{r['label']:<30}{r['invested']:>13,.0f}{r['final_value']:>14,.0f}{r['profit']:>14,.0f}"
              f"{r['ret']:>10.2%}{r['avg_buy_price']:>13,.2f}{r['idle_cash']:>13,.0f}")
    print("-" * 118)
    a, b = crows[0], crows[1]
    verdict = "到账即买 更优" if a["profit"] >= b["profit"] else "攒着等信号 更优"
    print(f"A vs B：绝对收益 {a['profit'] - b['profit']:+,.0f} 元（{a['profit'] / b['profit'] - 1:+.2%}）→ {verdict}")
    print("注意：A→B 的差异全部来自「等信号」——信号次数通常远多于到账期数，但钱可能在牛市里长期闲置，")
    print("     等到的『低点』相对你的到账时点未必便宜（对比两者平均买入点位即可看出）。")


if __name__ == "__main__":
    main()
