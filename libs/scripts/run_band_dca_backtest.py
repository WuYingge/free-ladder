#!/usr/bin/env python
"""均线通道「越跌买入 / 越涨卖半」回测（T 日信号 → T+1 收盘成交）。

买入规则（与调用方约定一致，无未来函数）：
  1. 通道用收盘价序列计算：``MA = close.rolling(N).mean()``，``σ = rolling(N).std(ddof=0)``
     （总体标准差，布林带经典口径）；
  2. **T 日收盘**满足 ``close[T] < MA[N][T] - K·σ[T]`` 即触发买入信号；
  3. 在 **T+1 收盘价**买入 ``--amount`` 元，可买小数份额，买后账户内现金为 0。

卖出规则（``--sell-k`` 开启，默认关闭）：
  4. **T 日收盘**满足 ``close[T] > MA[N][T] + Ks·σ[T]`` 即触发卖出信号，**边沿触发**：
     持续在上轨上方只卖一次，跌回上轨下方后才重新武装（``cond & ~cond.shift(1)``）；
  5. 在 **T+1 收盘价**卖出 ``--sell-fraction``（默认一半）的当前持仓；
     卖出回款**落袋**、离开账户，并即时抵扣你的本金占用（不计利息、不再投）。

指标口径（README 级说明，避免歧义）：
  - **累计投入** = amount × 买入次数（买入金额永远是新钱，不因卖出而改变）；
  - **累计卖出回款** = Σ 每次卖出的成交额（落袋）；
  - **累计收益** = 累计卖出回款 + 期末持仓市值 - 累计投入；
  - **收益率(资金加权)** = 累计收益 / 累计投入 —— "我这笔钱一共赚了百分之几"；
  - **年化(资金加权)** = XIRR（每笔投入为负流、每笔回款与期末持仓市值为正流）；
  - **最大所需启动资金** = ``max_t(累计投入 - 累计卖出回款)``：卖出回款可以随时抵扣本金占用时，
    你全程**最多需要同时垫付**的钱 —— 这是"要准备多少钱才能跑完这套规则"的答案。
    （若回款不回笼、每次买入都必须拿新钱，则退化为你必须准备等于"累计投入"的总额。）
  - **夏普 / 卡玛**建立在**单位净值（TWR）**上：资金在 T+1 收盘到账并当场成交，不参与当日收益，
    故 ``r_t = (V_t + 回款_t - 投入_t) / V_{t-1} - 1``（V 只含持仓市值，回款已离开账户）。
    夏普 = (日均收益 × 252 - rf) / (日收益标准差 × √252)（标准差 ddof=1）；
    卡玛 = 年化(净值) / |最大回撤(净值)|，年化(净值) = 净值末值^(252/交易日数) - 1。
    **注意**：本策略在首次买入后账户始终 100% 持有该指数（买后无现金、卖后回款离开账户），
    因此 TWR 恒等于指数日收益 —— 夏普/卡玛**只由标的决定，与买卖时机无关**；
    择时规则改变的是资金加权收益与"最大所需启动资金"，不是风险调整后收益。

数据来源：经 ``data_manager.index_data_manager.get_index_data_by_symbol`` 读取本地指数库，
不直接 ``pd.read_csv``。注意中证全收益指数（如 H00922）**只提供收盘价**，`open/high/low` 全空，
因此本脚本只用收盘价——它同时是"分红再投"口径，作为红利基金净值代理比 ETF 市价更贴近。

用法:
    uv run python libs/scripts/run_band_dca_backtest.py
    uv run python libs/scripts/run_band_dca_backtest.py --symbol H00922 --window 60 --k 1.5 --amount 10000
    uv run python libs/scripts/run_band_dca_backtest.py --sell-k 1.5 --sell-fraction 0.5   # 打开上轨卖半
    uv run python libs/scripts/run_band_dca_backtest.py --years 5 --json out.json          # 只跑近 5 年并落盘
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from data_manager.index_data_manager import get_index_data_by_symbol  # noqa: E402

TRADING_DAYS = 252


@dataclass(slots=True)
class BandDcaResult:
    symbol: str
    name: str
    window: int
    band_k: float
    sell_k: float | None
    sell_fraction: float
    sell_rearm: str
    amount: float
    start: str
    end: str
    n_days: int
    n_buy_signals: int
    n_sell_signals: int
    n_buys: int
    n_sells: int
    invested: float
    sell_proceeds: float
    holdings_value: float
    profit: float
    return_on_invested: float
    peak_capital: float
    return_on_peak_capital: float
    capital_trough: float
    negative_capital_days: int
    irr_reliable: bool
    xirr: float | None
    mirr: float | None
    twr_total: float
    twr_annualized: float | None
    sharpe: float | None
    max_drawdown: float
    calmar: float | None
    avg_buy_price: float
    avg_sell_price: float | None
    final_shares_ratio: float
    final_price: float


def _load_close(symbol: str) -> tuple[pd.Series, str]:
    index_data = get_index_data_by_symbol(symbol)
    frame = index_data.data.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"]).set_index("date").sort_index()
    close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
    close = close[close > 0].dropna()
    if close.empty:
        raise ValueError(f"{symbol} 没有可用的收盘价序列")
    return close, index_data.name


def _xirr(flows: list[tuple[pd.Timestamp, float]]) -> float | None:
    """解 Σ cf_i / (1+r)^(days_i/365) = 0；二分法，失败返回 None。"""
    if len(flows) < 2:
        return None
    t0 = min(dt for dt, _ in flows)
    years = [(dt - t0).days / 365.0 for dt, _ in flows]
    amounts = [cf for _, cf in flows]

    def npv(rate: float) -> float:
        return sum(cf / (1.0 + rate) ** y for cf, y in zip(amounts, years))

    lo, hi = -0.9999, 10.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


def _mirr(flows: list[tuple[pd.Timestamp, float]], rate: float = 0.0) -> float | None:
    """修正内部收益率（再投资率/融资率同为 rate，默认 0 = 回款不生息）。

    现金流量表出现"多次变号"（净占用资金一度转负，即回款早于投入）时 IRR 的经济含义不成立，
    此时用 MIRR 才可比。
    """
    if len(flows) < 2:
        return None
    t0 = min(dt for dt, _ in flows)
    t_end = max(dt for dt, _ in flows)
    total_years = (t_end - t0).days / 365.0
    if total_years <= 0:
        return None
    fv_pos = sum(cf * (1.0 + rate) ** ((t_end - dt).days / 365.0) for dt, cf in flows if cf > 0)
    pv_neg = sum(-cf / (1.0 + rate) ** ((dt - t0).days / 365.0) for dt, cf in flows if cf < 0)
    if pv_neg <= 0 or fv_pos <= 0:
        return None
    return (fv_pos / pv_neg) ** (1.0 / total_years) - 1.0


def backtest(
    symbol: str,
    window: int,
    band_k: float,
    amount: float,
    years: float | None = None,
    rf: float = 0.0,
    sell_k: float | None = None,
    sell_fraction: float = 0.5,
    sell_rearm: str = "upper",
) -> tuple[BandDcaResult, pd.DataFrame]:
    close_all, name = _load_close(symbol)

    # 通道在完整历史上计算：先裁剪再滚动会让区间左端出现 window 长度的空洞
    ma = close_all.rolling(window, min_periods=window).mean()
    std = close_all.rolling(window, min_periods=window).std(ddof=0)
    lower = ma - band_k * std
    buy_signal = close_all < lower                  # T 日收盘触发
    buy_exec = buy_signal.shift(1, fill_value=False)  # T+1 执行

    if sell_k is not None:
        upper = ma + sell_k * std
        if sell_rearm == "lower":
            # 状态机：卖出后必须等收盘跌回**下轨之下**才重新武装（避免在上轨附近反复减仓）
            ups = (close_all > upper).tolist()
            lows = (close_all < lower).tolist()
            armed = True
            flags: list[bool] = []
            for is_up, is_low in zip(ups, lows):
                if is_low:
                    armed = True
                fire = armed and is_up
                if fire:
                    armed = False
                flags.append(fire)
            sell_signal = pd.Series(flags, index=close_all.index)
        else:
            cond_up = close_all > upper
            # 边沿触发：突破上轨当天发一次信号，跌回上轨下方后重新武装
            sell_signal = cond_up & ~cond_up.shift(1, fill_value=False)
        sell_exec = sell_signal.shift(1, fill_value=False)
    else:
        upper = pd.Series(float("nan"), index=close_all.index)
        sell_signal = pd.Series(False, index=close_all.index)
        sell_exec = pd.Series(False, index=close_all.index)

    frame = pd.DataFrame({"close": close_all, "ma": ma, "lower": lower, "upper": upper,
                          "buy_signal": buy_signal, "buy_exec": buy_exec,
                          "sell_signal": sell_signal, "sell_exec": sell_exec})
    if years is not None:
        start_date = close_all.index.max() - pd.Timedelta(days=int(round(365.25 * years)))
        frame = frame.loc[frame.index >= start_date]
        frame = frame[frame["ma"].notna()]

    if frame.empty:
        raise ValueError("回测区间为空")

    # 逐日推进：买/卖都在 T+1 收盘成交，成交后账户内现金为 0（买全额买入、卖回款落袋）
    shares = 0.0
    bought_shares = 0.0
    sold_shares = 0.0
    invested = 0.0
    proceeds = 0.0
    buy_count = 0
    sell_count = 0
    running_net = 0.0       # 累计投入 - 累计回款（= 当前被占用的本金）
    peak_capital = 0.0
    capital_trough = 0.0
    negative_capital_days = 0
    prev_value = 0.0
    unit_nav = 1.0
    navs: list[float] = []
    daily_returns: list[float] = []
    flows: list[tuple[pd.Timestamp, float]] = []
    first_buy_date: pd.Timestamp | None = None

    for dt, row in frame.iterrows():
        price = float(row["close"])
        deposit = 0.0
        payout = 0.0

        if bool(row["buy_exec"]):
            deposit = amount
            shares += deposit / price
            bought_shares += deposit / price
            invested += deposit
            buy_count += 1
            flows.append((dt, -deposit))
            if first_buy_date is None:
                first_buy_date = dt

        if bool(row["sell_exec"]) and shares > 0:
            sold = shares * sell_fraction
            shares -= sold
            sold_shares += sold
            payout = sold * price
            proceeds += payout
            sell_count += 1
            flows.append((dt, payout))

        value = shares * price
        # 期末入金/出金口径：当日到账的钱不参与当日收益，当日卖出的回款也不留在账户里
        daily_ret = ((value + payout - deposit) / prev_value - 1.0) if prev_value > 0 else 0.0
        unit_nav *= 1.0 + daily_ret
        navs.append(unit_nav)
        daily_returns.append(daily_ret)
        running_net += deposit - payout
        peak_capital = max(peak_capital, running_net)
        capital_trough = min(capital_trough, running_net)
        if running_net < 0:
            negative_capital_days += 1
        prev_value = value
        last_date, last_value = dt, value

    nav = pd.Series(navs, index=frame.index, name="nav")
    rets = pd.Series(daily_returns, index=frame.index, name="ret")

    # 夏普/卡玛只看首次买入之后的样本（之前没有持仓，净值恒为 1）
    live = rets[first_buy_date:] if first_buy_date is not None else rets.iloc[0:0]
    live_nav = nav[first_buy_date:] if first_buy_date is not None else nav.iloc[0:0]
    n_live = int(live.count())
    if n_live > 1 and float(live.std(ddof=1)) > 0:
        sharpe = (float(live.mean()) * TRADING_DAYS - rf) / (float(live.std(ddof=1)) * math.sqrt(TRADING_DAYS))
    else:
        sharpe = None
    twr_total = float(live_nav.iloc[-1] / live_nav.iloc[0]) - 1.0 if n_live > 0 else 0.0
    twr_annual = (1.0 + twr_total) ** (TRADING_DAYS / n_live) - 1.0 if n_live > 0 else None
    live_dd = float((live_nav / live_nav.cummax() - 1.0).min()) if n_live > 0 else 0.0
    calmar = (twr_annual / abs(live_dd)) if (twr_annual is not None and live_dd < 0) else None

    flows.append((last_date, last_value))
    xirr = _xirr(flows)
    mirr = _mirr(flows)

    total_profit = proceeds + last_value - invested
    result = BandDcaResult(
        symbol=symbol,
        name=name,
        window=window,
        band_k=band_k,
        sell_k=sell_k,
        sell_fraction=sell_fraction,
        sell_rearm=sell_rearm,
        amount=amount,
        start=str(frame.index.min().date()),
        end=str(frame.index.max().date()),
        n_days=int(len(frame)),
        n_buy_signals=int(frame["buy_signal"].sum()),
        n_sell_signals=int(frame["sell_signal"].sum()),
        n_buys=buy_count,
        n_sells=sell_count,
        invested=invested,
        sell_proceeds=proceeds,
        holdings_value=float(last_value),
        profit=float(total_profit),
        return_on_invested=float(total_profit / invested) if invested else 0.0,
        peak_capital=float(peak_capital),
        return_on_peak_capital=float(total_profit / peak_capital) if peak_capital else 0.0,
        capital_trough=float(capital_trough),
        negative_capital_days=negative_capital_days,
        irr_reliable=negative_capital_days == 0,
        xirr=xirr,
        mirr=mirr,
        twr_total=twr_total,
        twr_annualized=twr_annual,
        sharpe=sharpe,
        max_drawdown=live_dd,
        calmar=calmar,
        avg_buy_price=float(invested / bought_shares) if bought_shares else 0.0,
        avg_sell_price=float(proceeds / sold_shares) if sold_shares else None,
        final_shares_ratio=float(shares / bought_shares) if bought_shares else 0.0,
        final_price=float(frame["close"].iloc[-1]),
    )
    return result, frame


def _fmt_pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:,.2f}%"


def _fmt_num(x: float | None) -> str:
    return "—" if x is None else f"{x:,.3f}"


def _fmt_money(x: float | None) -> str:
    return "—" if x is None else f"{x:,.2f}"


def print_result(r: BandDcaResult) -> None:
    print("=" * 68)
    print(f"{r.name}（{r.symbol}）  均线通道定投回测")
    rule = f"规则: 收盘 < MA({r.window}) - {r.band_k:g}σ → 次日收盘买入 {r.amount:,.0f} 元"
    print(rule)
    if r.sell_k is not None:
        rearm = "跌回下轨之下" if r.sell_rearm == "lower" else "跌回上轨下方"
        print(f"      收盘 > MA({r.window}) + {r.sell_k:g}σ → 次日收盘卖出 {r.sell_fraction:.0%} 持仓"
              f"（边沿触发，卖出后需{rearm}才重新武装）")
    print(f"区间: {r.start} ~ {r.end}（{r.n_days} 个交易日）")
    print("-" * 68)
    print(f"买入信号 / 实际买入  : {r.n_buy_signals} / {r.n_buys}")
    print(f"卖出信号 / 实际卖出  : {r.n_sell_signals} / {r.n_sells}")
    print(f"累计投入             : {_fmt_money(r.invested)} 元")
    print(f"累计卖出回款         : {_fmt_money(r.sell_proceeds)} 元")
    print(f"期末持仓市值         : {_fmt_money(r.holdings_value)} 元")
    print(f"累计收益             : {_fmt_money(r.profit)} 元")
    print(f"收益率(资金加权)     : {_fmt_pct(r.return_on_invested)}")
    print(f"年化(资金加权 XIRR)  : {_fmt_pct(r.xirr)}" + ("" if r.irr_reliable else "   ← 不可用，见下"))
    print(f"年化(MIRR, 回款不生息): {_fmt_pct(r.mirr)}")
    print("-" * 68)
    print(f"最大所需启动资金     : {_fmt_money(r.peak_capital)} 元   （回款可抵扣本金占用）")
    print(f"收益 / 最大占用资金  : {_fmt_pct(r.return_on_peak_capital)}")
    if not r.irr_reliable:
        print("-" * 68)
        print("⚠ 现金流量表多次变号：净占用资金谷值 "
              f"{_fmt_money(r.capital_trough)} 元，{r.negative_capital_days} 个交易日为负")
        print("  → 回款早于投入（卖出不断把本金抽回、后续再用新钱买入），")
        print("    IRR/XIRR 的经济含义不成立（会算出虚高的年化），请以"
              "「收益率(资金加权)」+「收益/最大占用资金」+「MIRR」为准。")
    print("-" * 68)
    print(f"区间总收益(净值 TWR) : {_fmt_pct(r.twr_total)}")
    print(f"年化收益(净值 TWR)   : {_fmt_pct(r.twr_annualized)}")
    print(f"夏普比率             : {_fmt_num(r.sharpe)}")
    print(f"最大回撤(净值)       : {_fmt_pct(r.max_drawdown)}")
    print(f"卡玛比率             : {_fmt_num(r.calmar)}")
    print("-" * 68)
    print(f"平均买入点位         : {r.avg_buy_price:,.2f}")
    print(f"平均卖出点位         : {_fmt_num(r.avg_sell_price)}")
    print(f"期末剩余持仓占比     : {_fmt_pct(r.final_shares_ratio)}")
    print(f"期末点位             : {r.final_price:,.2f}")
    print("=" * 68)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="均线通道越跌买入（可选越涨卖半）回测。")
    parser.add_argument("--symbol", default="H00922", help="指数代码（默认 H00922 中证红利全收益）")
    parser.add_argument("--window", type=int, default=60, help="均线窗口（默认 60）")
    parser.add_argument("--k", type=float, default=1.5, help="买入通道倍数 K（默认 1.5）")
    parser.add_argument("--amount", type=float, default=10_000.0, help="每次买入金额（默认 10000）")
    parser.add_argument("--sell-k", type=float, default=None, help="卖出上轨倍数（默认不卖出）")
    parser.add_argument("--sell-fraction", type=float, default=0.5, help="每次卖出占当前持仓的比例（默认 0.5）")
    parser.add_argument("--sell-rearm", choices=["upper", "lower"], default="upper",
                        help="卖出后重新武装的条件：upper=跌回上轨下方（默认），lower=必须跌回下轨之下")
    parser.add_argument("--years", type=float, default=None, help="只回测最近 N 年（默认全历史）")
    parser.add_argument("--rf", type=float, default=0.0, help="夏普的无风险利率（年化，默认 0）")
    parser.add_argument("--json", default=None, help="把结果另存为 JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result, _ = backtest(
        symbol=args.symbol,
        window=args.window,
        band_k=args.k,
        amount=args.amount,
        years=args.years,
        rf=args.rf,
        sell_k=args.sell_k,
        sell_fraction=args.sell_fraction,
        sell_rearm=args.sell_rearm,
    )
    print_result(result)
    if args.json:
        Path(args.json).write_text(
            json.dumps(asdict(result), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"结果已写入 {args.json}")


if __name__ == "__main__":
    main()
