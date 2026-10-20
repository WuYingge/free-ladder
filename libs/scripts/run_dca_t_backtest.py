#!/usr/bin/env python
"""「越跌定投建仓 + 上轨做 T」组合回测（515080，T 日收盘信号 → T+1 收盘成交）。

两个策略叠在一起，起点**空仓**：

  建仓（越跌买）：T 日收盘 ``close < MA(N) − Kd·σ`` → T+1 收盘投入 ``--amount`` 元（新钱）。
      边沿触发 = **每一段水下只买一次**（``--amount`` 5 万 / 段）。
  做 T（在已有持仓上）：T 日收盘 ``close > MA(N) + Ks·σ`` → T+1 收盘**卖出当前持仓的一半**；
      T 日收盘 ``close < MA(N)`` → T+1 收盘**把 T 出去的那部分补回**。一次只做一张 T。

现金被拆成两个**互不挪用**的池子（"分红从不复投"按字面执行）：
  - **T 池**：卖出回款，只用来补回 T。价格继续涨导致回款买不回原份额时，
    只能补多少算多少（``sold > bought``，明细里标 ★）——不拿分红去填。
  - **分红池**：除权日按持仓份额发现金，只进不出，永不买入。

价格口径同 ``run_band_t_backtest.py``：后复权算信号、**不复权价**成交、分红记为现金。
基准 = 同一批定投日、同样的钱，**不做 T**（分红同样落袋），两者总投入完全相同。

用法:
    uv run python libs/scripts/run_dca_t_backtest.py
    uv run python libs/scripts/run_dca_t_backtest.py --amount 50000 --dip-k 1.5 --sell-k 2.0
    uv run python libs/scripts/run_dca_t_backtest.py --grid --plot
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from run_band_t_backtest import TRADING_DAYS, TEpisode, _fmt_pct, _load_prices, _xirr  # noqa: E402
from data_manager.index_data_manager import get_index_data_by_symbol  # noqa: E402


def _load_index_prices(symbol: str) -> pd.DataFrame:
    """指数口径：中证全收益（H00922）**只提供收盘价**，且分红已内含在指数里（再投资口径），
    因此不存在"分红取现金"这一步 —— ``div=0``，成交价即指数点位。"""
    idx = get_index_data_by_symbol(symbol)
    frame = idx.data.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"]).set_index("date").sort_index()
    close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
    close = close[close > 0].dropna()
    return pd.DataFrame({"hfq": close, "raw": close, "div": 0.0})


def _pnl(e: TEpisode) -> float:
    """一张 T 的盈亏（元）：补回后**多拿回来的份额**值多少钱。
    钱口径下卖出所得 C 全部花掉，赚的是"同一笔钱在更低价买到更多份"。"""
    return (e.bought_shares - e.sold_shares) * e.avg_buy_price


@dataclass(slots=True)
class DcaTResult:
    symbol: str
    window: int
    dip_k: float
    sell_k: float
    amount: float
    start: str
    end: str
    n_days: int
    # 做 T 一侧
    n_buys: int
    invested: float
    final_shares: float
    final_value: float
    t_cash: float
    div_cash: float
    dividends: float
    profit: float
    ret: float
    xirr: float | None
    max_drawdown: float
    peak_capital: float
    n_sells: int
    n_filled: int
    half_days: int
    empty_days: int
    realized_pnl: float
    unfilled_shares: float
    sold_shares: float
    bought_shares: float
    # 基准：纯定投不做 T
    bh_final_value: float
    bh_div_cash: float
    bh_dividends: float
    bh_xirr: float | None
    bh_max_drawdown: float
    avg_exposure: float
    mix_final_value: float
    mix_max_drawdown: float
    episodes: list[TEpisode] = field(default_factory=list)

    @property
    def edge(self) -> float:
        return self.final_value - self.bh_final_value

    @property
    def avg_cost(self) -> float:
        return self.invested / self.final_shares if self.final_shares else 0.0


def backtest(
    symbol: str = "515080",
    window: int = 120,
    dip_k: float = 1.5,
    sell_k: float = 2.0,
    amount: float = 50_000.0,
    years: float | None = None,
    cost_bps: float = 5.0,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
    source: str = "etf",
    rearm: str = "partial",
) -> tuple[DcaTResult, pd.DataFrame]:
    px = _load_index_prices(symbol) if source == "index" else _load_prices(symbol)
    close = px["hfq"]

    ma = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std(ddof=0)
    dip_line = ma - dip_k * std
    sell_line = ma + sell_k * std

    dip = close < dip_line
    dip_fire = dip & ~dip.shift(1, fill_value=False)
    up = close > sell_line
    sell_fire = up & ~up.shift(1, fill_value=False)
    dn = close < ma
    bb_fire = dn & ~dn.shift(1, fill_value=False)

    px = px.assign(ma=ma, std=std, dip_line=dip_line, sell_line=sell_line,
                   dip_sig=dip_fire, sell_sig=sell_fire, bb_sig=bb_fire,
                   dip_exec=dip_fire.shift(1, fill_value=False),
                   sell_exec=sell_fire.shift(1, fill_value=False),
                   bb_exec=bb_fire.shift(1, fill_value=False))

    px = px.loc[px["ma"].first_valid_index():]
    if start_date is not None:
        px = px.loc[px.index >= start_date]
    if end_date is not None:
        px = px.loc[px.index <= end_date]
    if years is not None:
        px = px.loc[px.index >= px.index.max() - pd.Timedelta(days=int(round(365.25 * years)))]

    cost = cost_bps / 1e4

    # ---------- 账户 A：定投 + 做 T ----------
    # 全部以「元」记账：卖出 → T 现金 +C；补回 → 把 C 花掉。份额只是 C 的换算结果，
    # 不是状态变量 —— 所以不存在"补不满就卡死"，钱花完这张 T 就结束。
    shares = 0.0
    t_cash = 0.0          # T 现金桶：卖出回款，等着在 MA 之下买回
    div_cash = 0.0        # 分红现金桶：只进不出
    dividends = 0.0
    invested = 0.0
    episodes: list[TEpisode] = []
    live: TEpisode | None = None
    n_buys = n_sells = half_days = empty_days = 0
    flows: list[tuple[pd.Timestamp, float]] = []
    equity: list[float] = []
    net_capital = peak_capital = 0.0

    for dt, row in px.iterrows():
        raw = float(row["raw"])
        d = float(row["div"])
        if d > 0 and shares > 0:
            div_cash += shares * d
            dividends += shares * d

        if bool(row["dip_exec"]):                     # 越跌买：新钱进场
            shares += amount * (1.0 - cost) / raw
            invested += amount
            n_buys += 1
            flows.append((dt, -amount))
            net_capital += amount
            peak_capital = max(peak_capital, net_capital)

        # 卖出：卖掉当前持仓市值的 50%，全额进 T 现金桶
        if bool(row["sell_exec"]) and t_cash <= 1e-9 and shares > 0:
            sold_value = shares * raw * 0.5
            sold_shares = sold_value / raw
            shares -= sold_shares
            t_cash += sold_value * (1.0 - cost)
            live = TEpisode(sell_date=str(dt.date()), sell_price=raw,
                            sold_shares=sold_shares)
            n_sells += 1

        # 补回：把 T 现金桶花光（花多少钱买多少份额，不设"份额必须补齐"的结案条件）
        if bool(row["bb_exec"]) and t_cash > 1e-9:
            spent = t_cash
            got = spent / (raw * (1.0 + cost))
            shares += got
            t_cash = 0.0
            if live is not None:
                live.bought_shares += got
                live.cost += spent
                live.last_buy_date = str(dt.date())
                episodes.append(live)
                live = None

        if t_cash > 1e-9:
            half_days += 1
        if shares == 0.0:
            empty_days += 1
        equity.append(shares * raw + t_cash + div_cash)

    # ---------- 账户 B：纯定投，不做 T ----------
    b_shares = b_div = b_dividends = b_invested = 0.0
    b_flows: list[tuple[pd.Timestamp, float]] = []
    b_equity: list[float] = []
    b_net = b_peak = 0.0
    for dt, row in px.iterrows():
        raw = float(row["raw"])
        d = float(row["div"])
        if d > 0 and b_shares > 0:
            b_div += b_shares * d
            b_dividends += b_shares * d
        if bool(row["dip_exec"]):
            b_shares += amount * (1.0 - cost) / raw
            b_invested += amount
            b_flows.append((dt, -amount))
            b_net += amount
            b_peak = max(b_peak, b_net)
        b_equity.append(b_shares * raw + b_div)

    # ---------- 账户 C：同平均仓位的纯定投（每笔只投 exposure 比例，其余留现金）----------
    avg_exposure = 1.0 - 0.5 * half_days / len(px)
    m_shares = m_cash = 0.0
    m_equity: list[float] = []
    m_flows: list[tuple[pd.Timestamp, float]] = []
    for dt, row in px.iterrows():
        raw = float(row["raw"])
        d = float(row["div"])
        if d > 0 and m_shares > 0:
            m_cash += m_shares * d
        if bool(row["dip_exec"]):
            m_shares += amount * avg_exposure * (1.0 - cost) / raw
            m_cash += amount * (1.0 - avg_exposure)
            m_flows.append((dt, -amount))
        m_equity.append(m_shares * raw + m_cash)

    last_dt = px.index[-1]
    last_raw = float(px["raw"].iloc[-1])
    final_value = shares * last_raw + t_cash + div_cash
    bh_final = b_shares * last_raw + b_div
    flows.append((last_dt, final_value))
    b_flows.append((last_dt, bh_final))

    eq = pd.Series(equity, index=px.index)
    b_eq = pd.Series(b_equity, index=px.index)
    # 回撤用**单位净值**：新入金会抬高总资产的历史高点，直接用总资产算会把回撤算小
    dd = _twr_drawdown(eq, flows)
    b_dd = _twr_drawdown(b_eq, b_flows)

    result = DcaTResult(
        symbol=symbol, window=window, dip_k=dip_k, sell_k=sell_k, amount=amount,
        start=str(px.index[0].date()), end=str(last_dt.date()), n_days=int(len(px)),
        n_buys=n_buys, invested=invested,
        final_shares=shares, final_value=final_value, t_cash=t_cash, div_cash=div_cash,
        dividends=dividends, profit=final_value - invested,
        ret=final_value / invested - 1.0 if invested else 0.0,
        xirr=_xirr(flows), max_drawdown=dd, peak_capital=peak_capital,
        n_sells=n_sells, n_filled=sum(1 for e in episodes if _pnl(e) > 0),
        half_days=half_days, empty_days=empty_days, realized_pnl=sum(_pnl(e) for e in episodes),
        unfilled_shares=0.0, episodes=episodes,
        sold_shares=sum(e.sold_shares for e in episodes),
        bought_shares=sum(e.bought_shares for e in episodes),
        bh_final_value=bh_final, bh_div_cash=b_div, bh_dividends=b_dividends,
        bh_xirr=_xirr(b_flows), bh_max_drawdown=b_dd,
        avg_exposure=avg_exposure,
        mix_final_value=float(m_equity[-1]),
        mix_max_drawdown=_twr_drawdown(pd.Series(m_equity, index=px.index), m_flows),
    )
    return result, px.assign(equity=eq, bh_equity=b_eq,
                             mix_equity=pd.Series(m_equity, index=px.index))


def _twr_drawdown(equity: pd.Series, flows: list[tuple[pd.Timestamp, float]]) -> float:
    """按外部现金流（定投入金）剥离后的单位净值回撤。"""
    deposits = pd.Series(0.0, index=equity.index)
    for dt, cf in flows[:-1]:          # 最后一笔是期末估值，不是入金
        if dt in deposits.index:
            deposits.loc[dt] += -cf
    nav = 1.0
    peak = 1.0
    worst = 0.0
    prev = 0.0
    for dt in equity.index:
        v = float(equity.loc[dt])
        r = (v - deposits.loc[dt]) / prev - 1.0 if prev > 0 else 0.0
        nav *= 1.0 + r
        peak = max(peak, nav)
        worst = min(worst, nav / peak - 1.0)
        prev = v
    return worst


def print_report(res: DcaTResult) -> None:
    print(f"\n{res.symbol} 空仓起步｜越跌买 MA{res.window}−{res.dip_k}σ 每段 {res.amount:,.0f} 元"
          f"｜做 T 卖 MA+{res.sell_k}σ / 补 MA")
    print(f"区间 {res.start} ~ {res.end}（{res.n_days} 个交易日，{res.n_days / TRADING_DAYS:.2f} 年）\n")

    print("每张 T 明细（★ = 卖出后价格涨了，同一笔钱只能买回更少份额）：")
    if not res.episodes:
        print("  （无）")
    else:
        print(f"  {'卖出日':<11} {'卖价':>6} {'补回日':<11} {'均价':>6} {'天数':>5}"
              f" {'卖出份额':>10} {'补回份额':>10} {'盈亏':>10} {'收益率':>8}")
        for e in res.episodes:
            mark = " " if _pnl(e) >= 0 else "★"
            pnl = _pnl(e)
            print(f"{mark} {e.sell_date:<11} {e.sell_price:>6.3f} {e.last_buy_date:<11}"
                  f" {e.avg_buy_price:>6.3f} {e.days:>5} {e.sold_shares:>10,.0f}"
                  f" {e.bought_shares:>10,.0f} {pnl:>+10,.0f}"
                  f" {(pnl / (e.sold_shares * e.sell_price)):>+8.2%}")

    print("\n对照（同一批定投日、同样的钱）：")
    rows = [
        ("累计投入", f"{res.invested:,.0f}", f"{res.invested:,.0f}", "同"),
        ("期末总资产", f"{res.final_value:,.0f}", f"{res.bh_final_value:,.0f}", f"{res.edge:+,.0f}"),
        (f"　同仓位{res.avg_exposure:.0%}", f"{res.final_value:,.0f}", f"{res.mix_final_value:,.0f}",
         f"{res.final_value - res.mix_final_value:+,.0f}"),
        ("收益率", _fmt_pct(res.ret), _fmt_pct(res.bh_final_value / res.invested - 1.0), ""),
        ("XIRR", _fmt_pct(res.xirr), _fmt_pct(res.bh_xirr), ""),
        ("最大回撤", _fmt_pct(res.max_drawdown), _fmt_pct(res.bh_max_drawdown), ""),
        ("期末持股", f"{res.final_shares:,.0f}", "—", ""),
        ("累计分红", f"{res.dividends:,.0f}", f"{res.bh_dividends:,.0f}", f"{res.dividends - res.bh_dividends:+,.0f}"),
        ("T 池现金", f"{res.t_cash:,.0f}", "—", ""),
        ("分红池现金", f"{res.div_cash:,.0f}", f"{res.bh_div_cash:,.0f}", ""),
    ]
    print(f"  {'':<12}{'定投+做T':>15}{'纯定投':>15}{'差值':>13}")
    for label, a, b, c in rows:
        print(f"  {label:<12}{a:>15}{b:>15}{c:>13}")

    print(f"\n定投 {res.n_buys} 次；做 T 卖出 {res.n_sells} 张，完整补回 {res.n_filled} 张")
    if res.episodes:
        win = sum(1 for e in res.episodes if _pnl(e) > 0)
        print(f"做 T 胜率 {win}/{len(res.episodes)} = {win / len(res.episodes):.0%}，"
              f"逐张累计 {res.realized_pnl:+,.0f} 元，"
              f"平均持有 {np.mean([e.days for e in res.episodes]):.0f} 天")
    print(f"空仓天数占比 {res.empty_days / res.n_days:.1%}，半仓天数占比 {res.half_days / res.n_days:.1%}")
    print(f"平均仓位 {res.avg_exposure:.1%}；做 T 净贡献 {res.edge:+,.0f} 元"
          f"（{res.edge / res.bh_final_value:+.2%} 的满仓定投期末资产）")
    print(f"相对**同仓位**定投的贡献 {res.final_value - res.mix_final_value:+,.0f} 元")
    print(f"累计卖出 {res.sold_shares:,.0f} 份 / 补回 {res.bought_shares:,.0f} 份"
          f"（净{'多' if res.bought_shares >= res.sold_shares else '少'} "
          f"{abs(res.bought_shares / res.sold_shares - 1):.1%}）")


def _plot(res: DcaTResult, px: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("WenQuanYi Micro Hei", "Noto Sans CJK SC", "SimHei", "Microsoft YaHei"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), height_ratios=[1.3, 1],
                                   gridspec_kw={"hspace": 0.18})
    ax1.plot(px.index, px["hfq"], color="#333", lw=1.1, label=f"{res.symbol} 收盘")
    ax1.plot(px.index, px["ma"], color="#1f77b4", lw=1.1, label=f"MA{res.window}")
    ax1.plot(px.index, px["dip_line"], color="#2ca02c", lw=1.0, ls="--",
             label=f"定投线 MA−{res.dip_k}σ")
    ax1.plot(px.index, px["sell_line"], color="#d62728", lw=1.0, ls="--",
             label=f"做T卖点 MA+{res.sell_k}σ")
    dips = px.index[px["dip_sig"]]
    ax1.scatter(dips, px.loc[dips, "hfq"], marker="^", s=42, color="#2ca02c", zorder=5,
                label=f"定投 {len(dips)} 次")
    if res.episodes:
        sx = [pd.Timestamp(e.sell_date) for e in res.episodes]
        bx = [pd.Timestamp(e.last_buy_date) for e in res.episodes if e.filled]
        ax1.scatter(sx, px.loc[sx, "hfq"], marker="v", s=55, color="#d62728", zorder=6,
                    label=f"T 卖 {len(sx)} 次")
        ax1.scatter(bx, px.loc[bx, "hfq"], marker="^", s=48, color="#ff7f0e", zorder=6,
                    label=f"T 补回 {len(bx)} 次")
    ax1.set_ylabel("后复权价")
    ax1.set_title(f"{res.symbol} 空仓起步：越跌定投 + MA{res.window}±{res.sell_k}σ 做 T"
                  f"（{res.start} ~ {res.end}）", fontsize=13, loc="left")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
    ax1.grid(alpha=0.25)

    ax2.plot(px.index, px["equity"] / 1e4, color="#d62728", lw=1.5,
             label=f"定投+做T  期末 {res.final_value / 1e4:,.1f}万")
    ax2.plot(px.index, px["bh_equity"] / 1e4, color="#1f77b4", lw=1.4, ls="--",
             label=f"纯定投  期末 {res.bh_final_value / 1e4:,.1f}万")
    ax2.set_ylabel("总资产（万）")
    ax2.set_xlabel("日期")
    ax2.legend(loc="upper left", fontsize=9, frameon=False)
    ax2.grid(alpha=0.25)

    fig.text(0.01, 0.005,
             f"投入 {res.invested / 1e4:,.0f}万 ｜ 做T 净贡献 {res.edge:+,.0f} 元 ｜ "
             f"回撤 {_fmt_pct(res.max_drawdown)} vs {_fmt_pct(res.bh_max_drawdown)} ｜ "
             f"空仓 {res.empty_days / res.n_days:.0%} / 半仓 {res.half_days / res.n_days:.0%}",
             fontsize=9, color="#555")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="越跌定投建仓 + 上轨做 T 组合回测。")
    parser.add_argument("--symbol", default="515080")
    parser.add_argument("--source", choices=["etf", "index"], default="etf",
                        help="etf = 后复权+分红现金；index = 全收益指数（分红内含，无现金分红）")
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--dip-k", type=float, default=1.5, help="定投线下偏倍数（默认 1.5）")
    parser.add_argument("--sell-k", type=float, default=2.0, help="做 T 上轨倍数（默认 2.0）")
    parser.add_argument("--amount", type=float, default=50_000.0, help="每段定投金额（默认 5 万）")
    parser.add_argument("--years", type=float, default=None)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    parser.add_argument("--rearm", choices=["partial", "strict"], default="partial",
                        help="partial=补不回就认了并重新武装（默认）；strict=必须补满，会死锁")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()

    res, px = backtest(args.symbol, args.window, args.dip_k, args.sell_k,
                       args.amount, args.years, args.cost_bps, source=args.source,
                       rearm=args.rearm)
    print_report(res)

    if args.grid:
        print("\n敏感性（期末总资产，万；括号内为做 T 净贡献，万）：")
        dips = [1.0, 1.5, 2.0]
        sells = [1.5, 2.0, 2.5]
        print("  （每格 = 期末总资产万 / 净贡献万；各行投入不同，因定投线越低触发越少）")
        print(f"  {'定投K':>6}" + "".join(f"{f'卖K={s}':>22}" for s in sells))
        for dk in dips:
            line = f"  {dk:>6.1f}"
            for sk in sells:
                r, _ = backtest(args.symbol, args.window, dk, sk, args.amount, args.years,
                                args.cost_bps, source=args.source, rearm=args.rearm)
                line += f"{r.final_value / 1e4:>13,.1f}入{r.invested / 1e4:>3,.0f}({r.edge / 1e4:+,.1f})"
            print(line)

    if args.plot:
        out = Path("output") / f"{args.symbol}_定投做T.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        _plot(res, px, out)
        print(f"\n图已保存 {out}")

    if args.json:
        payload = {k: v for k, v in vars(res).items() if k != "episodes"}
        payload["episodes"] = [vars(e) | {"ret": e.ret, "filled": e.filled} for e in res.episodes]
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
