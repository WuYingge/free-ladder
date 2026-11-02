#!/usr/bin/env python
"""ETF「上轨减半 / 中轨补回」做 T 回测（T 日收盘信号 → T+1 收盘成交）。

规则（与调用方约定一致，无未来函数）：
  1. 通道用**后复权收盘价**计算（分红造成的价格缺口已消除，通道连续）：
     ``MA = close.rolling(N).mean()``，``σ = rolling(N).std(ddof=0)``（布林带经典口径）；
  2. **T 日收盘**``close > MA + K·σ`` → **T+1 收盘卖出当前持仓的一半**，
     边沿触发（``cond & ~cond.shift(1)``），持续在上轨上方只卖一次；
  3. **T 日收盘**``close < MA`` → **T+1 收盘把 T 出去的那部分份额补回**
     （``--bb-k`` 可把补回线放宽到 ``MA + bb_k·σ``，负数即"更深才补"），同样边沿触发；
  4. 一次只做一张 T：T 出去未补回期间不再重复卖；补回后才重新武装。

成交与现金口径（为什么不能直接用后复权价成交）：
  - 东财后复权是**仿射**口径 ``H = P + b``（b = 累计现金分红，段内恒定，只在除权日跳增），
    所以**真实成交价**是 ``P = H − b``；ETF 分红是**现金到手、不自动再投**，
    持仓 x 股在除权日收到 ``x·Δb`` 元现金。
  - 本脚本按后复权价算信号、按**不复权价成交**、把分红按持仓份额记入现金 ——
    这才是"你账户里真的会发生的事"。若直接用 H 成交，等于假设分红自动再投，
    会系统性地低估/高估成本（b 已达 0.42 元，约合价格的 26%）。

**卖出回款可能买不回原份额**：T 出去之后价格若继续涨，回款不足以在更高的价位补回，
只能有多少现金补多少 —— 这张 T 就是"卖飞了"，``sold_shares > bought_shares``。
脚本不回避这一点，明细表里用 ★ 标出。

基准对照（三列）：
  - **一直持有**：同起点、同本金一次性买入，不做 T，分红同样落袋；
  - **静态同仓位**：固定持有"做 T 的平均仓位"（= 1 − 0.5×半仓天数占比），其余现金，
    每日再平衡。做 T 天然是轻仓策略（常年半仓占一半时间），不加这一列就无法区分
    "择时有 alpha" 和 "只是仓位轻所以回撤小"；
  - **XIRR**：本脚本无外部追加资金，XIRR 即整体年化；回款不生息（``--cash-rate 0``）。

输出：每张 T 的明细（卖价/补回均价/份额/天数/盈亏）、三列对照、分年收益、
参数敏感性网格（K × 补回线）、滚动起点稳健性（``--rolling``），``--plot`` 另存图。

用法:
    uv run python libs/scripts/run_band_t_backtest.py
    uv run python libs/scripts/run_band_t_backtest.py --amount 1000000 --k 2.0 --window 120
    uv run python libs/scripts/run_band_t_backtest.py --bb-k -0.5 --years 3 --plot
    uv run python libs/scripts/run_band_t_backtest.py --grid --rolling --cost-bps 5
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data_manager.etf_data_manager import get_etf_data_by_symbol  # noqa: E402
from run_band_dca_backtest import _mirr, _xirr  # noqa: E402

TRADING_DAYS = 252
DIV_EPS = 1e-6      # 小于 0.000001 元/份的 b 变化视为浮点噪声，不是分红
ADJ_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "adj_factor"


@dataclass(slots=True)
class TEpisode:
    """一张 T：一次卖出 + 之后（可能分几天）的补回。"""

    sell_date: str
    sell_price: float
    sold_shares: float
    bought_shares: float = 0.0
    cost: float = 0.0            # 补回实际花掉的钱
    last_buy_date: str = ""

    @property
    def avg_buy_price(self) -> float:
        return self.cost / self.bought_shares if self.bought_shares else 0.0

    @property
    def filled(self) -> bool:
        return self.bought_shares >= self.sold_shares - 1e-6

    @property
    def pnl(self) -> float:
        """已实现盈亏：卖出回款 − 补回成本（未补回部分不算，见 unfilled_value）。"""
        return self.sold_shares * self.sell_price - self.cost

    @property
    def days(self) -> int:
        if not self.last_buy_date:
            return 0
        return int((pd.Timestamp(self.last_buy_date) - pd.Timestamp(self.sell_date)).days)

    @property
    def ret(self) -> float:
        return self.pnl / (self.sold_shares * self.sell_price) if self.sold_shares else 0.0


@dataclass(slots=True)
class TBacktestResult:
    symbol: str
    window: int
    band_k: float
    bb_k: float
    amount: float
    start: str
    end: str
    n_days: int
    # 做 T 一侧
    final_total: float
    final_shares: float
    final_cash: float
    dividends: float
    xirr: float | None
    mirr: float | None
    max_drawdown: float
    twr_annual: float | None
    n_sell_signals: int
    n_bb_signals: int
    n_sells: int
    n_buybacks: int
    n_open_lots: int
    unfilled_shares: float
    half_days: int
    # 基准
    bh_final_total: float
    bh_final_shares: float
    bh_final_cash: float
    bh_dividends: float
    bh_xirr: float | None
    bh_max_drawdown: float
    # 同仓位静态对照（平均仓位 = 1 − 0.5×半仓天数占比）
    avg_exposure: float
    mix_exposure: float
    mix_final_total: float
    mix_max_drawdown: float
    episodes: list[TEpisode] = field(default_factory=list)

    @property
    def edge(self) -> float:
        return self.final_total - self.bh_final_total

    @property
    def edge_pct(self) -> float:
        return self.edge / self.bh_final_total if self.bh_final_total else 0.0

    @property
    def realized_pnl(self) -> float:
        return sum(e.pnl for e in self.episodes)


@functools.lru_cache(maxsize=8)
def _load_prices(symbol: str) -> pd.DataFrame:
    """返回 index=date 的 ``hfq / raw / div`` 三列（hfq 为本地后复权收盘）。"""
    etf = get_etf_data_by_symbol(symbol)
    frame = etf.data.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"]).set_index("date").sort_index()
    hfq = pd.to_numeric(frame["close"], errors="coerce").astype(float)

    adj_fp = ADJ_PATH / f"{symbol}.csv"
    if not adj_fp.exists():
        raise FileNotFoundError(f"缺少复权因子文件 {adj_fp}（先跑 libs/scripts/update_adj_factor.py）")
    adj = pd.read_csv(adj_fp, encoding="utf-8-sig")
    adj["date"] = pd.to_datetime(adj["date"], errors="coerce")
    adj = adj.dropna(subset=["date"]).set_index("date").sort_index()
    close_raw = pd.to_numeric(adj["close_raw"], errors="coerce").astype(float)

    # 份额拆分会同时让 close_raw 折半、adj_factor 翻倍（H 连续），若直接算 H − P
    # 会把整条价格路径当成"分红"（512890 2021-10 拆分后 adj 恒为 2.0，就是这么错的）。
    # 这里先用 adj_factor 的单日跳增识别拆分，把拆分段之前的原始价乘回去，使 P 连续。
    adj = pd.to_numeric(adj["adj_factor"], errors="coerce").astype(float)
    jump = adj / adj.shift(1)
    split = (jump >= 1.15).reindex(hfq.index).fillna(False)
    cum_split = jump.where(jump >= 1.15, 1.0).reindex(hfq.index).fillna(1.0).cumprod()
    close_raw = (close_raw * cum_split).round(6)

    # b = H − P（累计现金分红）。除权日之外段内恒定，末尾几天用最后一个已知值外推。
    # round(6) 是为了抹掉两个三位小数相减产生的 2e-16 级浮点残差 ——
    # 否则每个交易日都会diff出一个"假分红"，把事件数从 17 个变成 255 个。
    b = (hfq - close_raw).dropna().round(6)
    b = b.reindex(hfq.index).ffill()
    div = b.diff().fillna(0.0)
    div = div.where(div > DIV_EPS, 0.0)          # 只在 b 真实跳增的除权日产生股息
    raw = (hfq - b).round(6)

    df = pd.DataFrame({"hfq": hfq, "raw": raw, "div": div})
    df = df[(df["raw"] > 0) & df["hfq"].notna()].dropna()
    return df


def backtest(
    symbol: str = "515080",
    window: int = 120,
    band_k: float = 2.0,
    bb_k: float = 0.0,
    amount: float = 1_000_000.0,
    years: float | None = None,
    cash_rate: float = 0.0,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
    cost_bps: float = 0.0,
) -> tuple[TBacktestResult, pd.DataFrame]:
    px = _load_prices(symbol)
    close = px["hfq"]

    # 通道在完整历史上计算：先裁剪再滚动会在区间左端挖出 window 长度的空洞
    ma = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std(ddof=0)
    upper = ma + band_k * std
    lower = ma + bb_k * std

    up = close > upper
    sell_fire = up & ~up.shift(1, fill_value=False)
    dn = close < lower
    bb_fire = dn & ~dn.shift(1, fill_value=False)

    px = px.assign(ma=ma, std=std, upper=upper, lower=lower,
                   sell_fire=sell_fire, bb_fire=bb_fire,
                   sell_exec=sell_fire.shift(1, fill_value=False),
                   bb_exec=bb_fire.shift(1, fill_value=False))

    start = px["ma"].first_valid_index()
    px = px.loc[start:]
    if start_date is not None:
        px = px.loc[px.index >= start_date]
    if end_date is not None:
        px = px.loc[px.index <= end_date]
    if years is not None:
        px = px.loc[px.index >= px.index.max() - pd.Timedelta(days=int(round(365.25 * years)))]

    daily_rate = (1.0 + cash_rate) ** (1.0 / TRADING_DAYS) - 1.0
    cost = cost_bps / 1e4          # 单边成本（佣金+冲击/价差），买卖各扣一次

    # ---------- 账户 1：做 T ----------
    shares = cash = pending = 0.0
    dividends = 0.0
    episodes: list[TEpisode] = []
    live: TEpisode | None = None
    n_sells = half_days = 0
    flows: list[tuple[pd.Timestamp, float]] = []
    equity: list[float] = []

    for dt, row in px.iterrows():
        raw = float(row["raw"])
        cash *= 1.0 + daily_rate

        # 除权日：按除权前持仓份额发现金（分红是现金，不自动再投）
        d = float(row["div"])
        if d > 0 and shares > 0:
            cash += shares * d
            dividends += shares * d

        if shares == 0.0 and not flows:          # 首次建仓：一次性满仓
            shares = amount / raw
            flows.append((dt, -amount))

        # 昨天收盘的信号，今天收盘成交
        if bool(row["sell_exec"]) and pending == 0.0 and shares > 0:
            sold = shares * 0.5
            shares -= sold
            pending = sold
            cash += sold * raw * (1.0 - cost)
            live = TEpisode(sell_date=str(dt.date()), sell_price=raw, sold_shares=sold)
            n_sells += 1

        if bool(row["bb_exec"]) and pending > 0:
            # 只能拿账上现金补：卖出后若价格反而上涨，回款买不回同样份额，
            # 这次 T 就变成"卖飞了"，只能分批或认亏 —— 这是规则的真实代价，不回避。
            take = min(pending, cash / (raw * (1.0 + cost)))
            if take > 0:
                shares += take
                cash -= take * raw * (1.0 + cost)
                pending -= take
                if live is not None:
                    live.bought_shares += take
                    live.cost += take * raw * (1.0 + cost)
                    live.last_buy_date = str(dt.date())
                    if pending <= 1e-9:
                        episodes.append(live)
                        live = None
                        pending = 0.0

        if pending > 0:
            half_days += 1
        equity.append(shares * raw + cash)

    # ---------- 账户 2：一直持有 ----------
    bh_shares, bh_cash, bh_div = 0.0, 0.0, 0.0
    bh_equity: list[float] = []
    for dt, row in px.iterrows():
        raw = float(row["raw"])
        bh_cash *= 1.0 + daily_rate
        d = float(row["div"])
        if d > 0 and bh_shares > 0:
            bh_cash += bh_shares * d
            bh_div += bh_shares * d
        if bh_shares == 0.0:
            bh_shares = amount / raw
        bh_equity.append(bh_shares * raw + bh_cash)

    last_dt = px.index[-1]
    last_raw = float(px["raw"].iloc[-1])
    final_total = shares * last_raw + cash
    bh_final_total = bh_shares * last_raw + bh_cash
    flows.append((last_dt, final_total))
    bh_flows: list[tuple[pd.Timestamp, float]] = []
    bh_flows.append((px.index[0], -amount))
    bh_flows.append((last_dt, bh_final_total))

    eq = pd.Series(equity, index=px.index)
    bh_eq = pd.Series(bh_equity, index=px.index)
    dd = float((eq / eq.cummax() - 1.0).min())
    bh_dd = float((bh_eq / bh_eq.cummax() - 1.0).min())

    # ---------- 账户 3：同平均仓位的静态混合（每日再平衡、零成本）----------
    # 做 T 的仓位时间里约一半是半仓 ⇒ 平均仓位 < 1。若不控制这一点，
    # "做 T 更赚/回撤更小" 可能只是"仓位更轻"的副作用，与择时无关。
    avg_exposure = 1.0 - 0.5 * half_days / len(px)
    mix_eq = _static_mix(px, avg_exposure, amount, daily_rate)
    mix_dd = float((mix_eq / mix_eq.cummax() - 1.0).min())

    rets = eq.pct_change().dropna()
    twr_annual = None
    if len(rets) > 1:
        twr_annual = float((1.0 + _geo_mean(rets)) ** (TRADING_DAYS / len(rets)) - 1.0)

    result = TBacktestResult(
        symbol=symbol,
        window=window,
        band_k=band_k,
        bb_k=bb_k,
        amount=amount,
        start=str(px.index[0].date()),
        end=str(last_dt.date()),
        n_days=int(len(px)),
        final_total=final_total,
        final_shares=shares,
        final_cash=cash,
        dividends=dividends,
        xirr=_xirr(flows),
        mirr=_mirr(flows),
        max_drawdown=dd,
        twr_annual=twr_annual,
        n_sell_signals=int(px["sell_fire"].sum()),
        n_bb_signals=int(px["bb_fire"].sum()),
        n_sells=n_sells,
        n_buybacks=sum(1 for e in episodes if e.filled),
        n_open_lots=1 if pending > 0 else 0,
        unfilled_shares=pending,
        half_days=half_days,
        bh_final_total=bh_final_total,
        bh_final_shares=bh_shares,
        bh_final_cash=bh_cash,
        bh_dividends=bh_div,
        bh_xirr=_xirr(bh_flows),
        bh_max_drawdown=bh_dd,
        avg_exposure=avg_exposure,
        mix_exposure=avg_exposure,
        mix_final_total=float(mix_eq.iloc[-1]),
        mix_max_drawdown=mix_dd,
        episodes=episodes,
    )
    px = px.assign(equity=eq, bh_equity=bh_eq, mix_equity=mix_eq)
    return result, px


def rolling_study(
    symbol: str = "515080",
    window: int = 120,
    band_k: float = 2.0,
    bb_k: float = 0.0,
    amount: float = 1_000_000.0,
    horizon_years: float = 3.0,
    step_days: int = 21,
    cost_bps: float = 0.0,
) -> pd.DataFrame:
    """滚动起点：每个起点跑满 ``horizon_years`` 年，统计做 T 相对两种基准的胜负。

    单窗口结论最容易被"恰好赶上某一段行情"骗到；滚动起点把起点全铺开，
    看的是分布而不是一次结果。
    """
    px_all = _load_prices(symbol)
    first = px_all["hfq"].rolling(window, min_periods=window).mean().first_valid_index()
    grid = pd.date_range(first, px_all.index[-1] - pd.Timedelta(days=int(365.25 * horizon_years)),
                         freq=f"{step_days}D")
    rows = []
    for st in grid:
        en = st + pd.Timedelta(days=int(365.25 * horizon_years))
        res, _ = backtest(symbol, window, band_k, bb_k, amount, None, 0.0,
                          start_date=st, end_date=en, cost_bps=cost_bps)
        bh_ann = (res.bh_final_total / amount) ** (TRADING_DAYS / res.n_days) - 1.0
        mix_ann = (res.mix_final_total / amount) ** (TRADING_DAYS / res.n_days) - 1.0
        rows.append({
            "start": st.date(),
            "n_t": res.n_sells,
            "ret": res.final_total / amount - 1.0,
            "bh_ret": res.bh_final_total / amount - 1.0,
            "mix_ret": res.mix_final_total / amount - 1.0,
            "edge_bh": res.edge,
            "edge_mix": res.final_total - res.mix_final_total,
            "ann": (res.final_total / amount) ** (TRADING_DAYS / res.n_days) - 1.0,
            "bh_ann": bh_ann,
            "mix_ann": mix_ann,
            "dd": res.max_drawdown,
            "bh_dd": res.bh_max_drawdown,
        })
    return pd.DataFrame(rows)


def print_rolling(df: pd.DataFrame, horizon_years: float) -> None:
    n = len(df)
    print(f"\n滚动起点（{horizon_years:.0f} 年窗口，{n} 个起点，每 21 个交易日一个）：")
    print(f"  做T 跑赢一直持有   {(df['edge_bh'] > 0).mean():.1%}   中位差 {df['edge_bh'].median():+,.0f} 元")
    print(f"  做T 跑赢静态同仓位 {(df['edge_mix'] > 0).mean():.1%}   中位差 {df['edge_mix'].median():+,.0f} 元")
    print(f"  做T 收益中位 {df['ret'].median():+.2%}  持有 {df['bh_ret'].median():+.2%}  静态 {df['mix_ret'].median():+.2%}")
    print(f"  做T 回撤中位 {df['dd'].median():+.2%} vs 持有 {df['bh_dd'].median():+.2%}"
          f"（回撤更浅的起点占 {(df['dd'] > df['bh_dd']).mean():.1%}）")
    print(f"  每窗口成交 T 张数：中位 {df['n_t'].median():.0f}，最少 {df['n_t'].min():.0f}，最多 {df['n_t'].max():.0f}")
    print(f"  做T 收益最差起点 {df['ret'].min():+.2%}，持有同期 {df.loc[df['ret'].idxmin(), 'bh_ret']:+.2%}")


def _static_mix(px: pd.DataFrame, target: float, amount: float, daily_rate: float) -> pd.Series:
    """固定 ``target`` 比例持股、其余现金，每日再平衡；分红同样落袋。"""
    target = float(min(max(target, 0.0), 1.0))
    shares = cash = 0.0
    curve: list[float] = []
    for _, row in px.iterrows():
        raw = float(row["raw"])
        cash *= 1.0 + daily_rate
        d = float(row["div"])
        if shares > 0:
            cash += shares * d
        total = shares * raw + cash
        if total == 0.0:
            total = amount
        shares = target * total / raw
        cash = total - shares * raw
        curve.append(shares * raw + cash)
    return pd.Series(curve, index=px.index)


def _geo_mean(rets: pd.Series) -> float:
    return float((1.0 + rets).prod() ** (1.0 / len(rets)) - 1.0) if len(rets) else 0.0


def _fmt_pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:,.2f}%"


def print_report(res: TBacktestResult, px: pd.DataFrame) -> None:
    print(f"\n{res.symbol}  MA{res.window}  上轨 MA+{res.band_k}σ  补回线 MA{res.bb_k:+.1f}σ")
    print(f"区间 {res.start} ~ {res.end}（{res.n_days} 个交易日，{res.n_days / TRADING_DAYS:.2f} 年）")
    print(f"本金 {res.amount:,.0f} 元，一次性建仓，分红取现金不再投\n")

    print("每张 T 明细（★ = 补回时份额没买够，卖出后价格反而涨了）：")
    if not res.episodes:
        print("  （没有完成的 T）")
    else:
        print(f"  {'卖出日':<11} {'卖价':>6} {'补回日':<11} {'均价':>6} {'天数':>5}"
              f" {'卖出份额':>10} {'补回份额':>10} {'盈亏':>11} {'收益率':>8}")
        for e in res.episodes:
            mark = " " if e.filled else "★"
            print(f"{mark} {e.sell_date:<11} {e.sell_price:>6.3f} {e.last_buy_date:<11} {e.avg_buy_price:>6.3f}"
                  f" {e.days:>5} {e.sold_shares:>10,.0f} {e.bought_shares:>10,.0f}"
                  f" {e.pnl:>+11,.0f} {_fmt_pct(e.ret):>8}")

    print("\n对照（第三列 = 平均仓位相同的静态混合，每日再平衡，用来剥离\"只是仓位轻\"的影响）：")
    mix_label = f"静态 {res.mix_exposure:.0%} 仓"
    rows = [
        ("期末总资产", f"{res.final_total:,.0f}", f"{res.bh_final_total:,.0f}",
         f"{res.mix_final_total:,.0f}", f"{res.final_total - res.mix_final_total:+,.0f}"),
        ("累计分红", f"{res.dividends:,.0f}", f"{res.bh_dividends:,.0f}", "—", ""),
        ("年化", _fmt_pct(res.xirr), _fmt_pct(res.bh_xirr),
         _fmt_pct((res.mix_final_total / res.amount) ** (TRADING_DAYS / res.n_days) - 1.0),
         _fmt_pct(res.xirr - ((res.mix_final_total / res.amount) ** (TRADING_DAYS / res.n_days) - 1.0))),
        ("最大回撤", _fmt_pct(res.max_drawdown), _fmt_pct(res.bh_max_drawdown),
         _fmt_pct(res.mix_max_drawdown), _fmt_pct(res.max_drawdown - res.mix_max_drawdown)),
        ("平均仓位", _fmt_pct(res.avg_exposure), "100%", _fmt_pct(res.mix_exposure), ""),
    ]
    print(f"  {'':<12}{'做T':>13}{'一直持有':>13}{mix_label:>15}{'做T−静态':>13}")
    for label, a, b, c, d in rows:
        print(f"  {label:<12}{a:>13}{b:>13}{c:>15}{d:>13}")

    # 分年：做 T 只有熬过"卖飞期"才见到效果，逐列看比看总数诚实
    yr = px[["equity", "bh_equity", "mix_equity"]].copy()
    yr["year"] = yr.index.year
    ends = yr.groupby("year").tail(1).set_index("year")
    ends.loc[ends.index.min() - 1] = yr.iloc[0]
    ends = ends.sort_index()
    yearly = (ends / ends.shift(1) - 1.0).dropna() * 100
    print("\n分年收益（%）:")
    print(f"  {'年份':<6}{'做T':>9}{'一直持有':>10}{'静态同仓位':>12}")
    for y, row in yearly.iterrows():
        print(f"  {int(y):<6}{row['equity']:>9.1f}{row['bh_equity']:>10.1f}{row['mix_equity']:>12.1f}")

    print(f"\n卖出信号 {res.n_sell_signals} 个 / 实际卖出 {res.n_sells} 张"
          f"（一次只做一张，其余信号在 T 未补回期间跳过）")
    full = sum(1 for e in res.episodes if e.filled)
    print(f"补回信号 {res.n_bb_signals} 个 / 完整补回 {full} 张"
          f"{f'，期末还有 {res.unfilled_shares:,.0f} 份没补回来' if res.unfilled_shares > 0 else ''}")
    if res.episodes:
        win = sum(1 for e in res.episodes if e.pnl > 0)
        print(f"做 T 胜率 {win}/{len(res.episodes)} = {win / len(res.episodes):.0%}，"
              f"已实现盈亏 {res.realized_pnl:+,.0f} 元，"
              f"平均持有 {np.mean([e.days for e in res.episodes]):.0f} 天（中位 {np.median([e.days for e in res.episodes]):.0f}）")
    print(f"半仓（T 未补回）天数 {res.half_days} / {res.n_days} = {res.half_days / res.n_days:.1%}")
    print(f"做 T 净贡献 {res.edge:+,.0f} 元（{res.edge_pct:+.2%} 的基准期末资产）")


def _plot(res: TBacktestResult, px: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("WenQuanYi Micro Hei", "Noto Sans CJK SC", "SimHei", "Microsoft YaHei"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), height_ratios=[1.35, 1],
                                   gridspec_kw={"hspace": 0.18})
    ax1.plot(px.index, px["hfq"], color="#333", lw=1.1, label="515080 后复权收盘")
    ax1.plot(px.index, px["ma"], color="#1f77b4", lw=1.2, label=f"MA{res.window}")
    ax1.plot(px.index, px["upper"], color="#d62728", lw=1.0, ls="--", label=f"MA+{res.band_k}σ")
    ax1.plot(px.index, px["lower"], color="#2ca02c", lw=1.0, ls="--",
             label=f"补回线 MA{res.bb_k:+.1f}σ")
    # 标记画在**后复权**价位上（信号就是在后复权价上触发的），成交价见明细表
    if res.episodes:
        sell_x = [pd.Timestamp(e.sell_date) for e in res.episodes]
        buy_x = [pd.Timestamp(e.last_buy_date) for e in res.episodes if e.filled]
        ax1.scatter(sell_x, px.loc[sell_x, "hfq"], marker="v", s=55, color="#d62728",
                    zorder=5, label=f"卖出 {len(sell_x)} 次")
        ax1.scatter(buy_x, px.loc[buy_x, "hfq"], marker="^", s=45, color="#2ca02c",
                    zorder=5, label=f"补回 {len(buy_x)} 次")
        ax1.legend(loc="upper left", fontsize=9, frameon=False)
    ax1.set_title(f"{res.symbol}  MA{res.window} ± {res.band_k}σ 做 T（{res.start} ~ {res.end}）",
                  fontsize=13, loc="left")
    ax1.set_ylabel("后复权价")
    ax1.legend(loc="upper left", fontsize=9, frameon=False)
    ax1.grid(alpha=0.25)

    ax2.plot(px.index, px["equity"] / res.amount, color="#d62728", lw=1.4,
             label=f"做T  期末 {res.final_total / 1e4:,.0f}万")
    ax2.plot(px.index, px["bh_equity"] / res.amount, color="#1f77b4", lw=1.3, ls="--",
             label=f"一直持有  期末 {res.bh_final_total / 1e4:,.0f}万")
    ax2.plot(px.index, px["mix_equity"] / res.amount, color="#7f7f7f", lw=1.2, ls=":",
             label=f"静态{res.mix_exposure:.0%}仓  期末 {res.mix_final_total / 1e4:,.0f}万")
    ax2.set_ylabel("资产 / 本金（倍）")
    ax2.set_xlabel("日期")
    ax2.legend(loc="upper left", fontsize=9, frameon=False)
    ax2.grid(alpha=0.25)

    txt = (f"T {res.n_buybacks}/{res.n_sells} 张平掉   净贡献 {res.edge:+,.0f} 元 "
           f"({res.edge_pct:+.2%})\n"
           f"做T 回撤 {_fmt_pct(res.max_drawdown)}  vs  持有 {_fmt_pct(res.bh_max_drawdown)}")
    fig.text(0.01, 0.005, txt, fontsize=9, color="#555")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="MA 上轨减半 / 中轨补回 做 T 回测。")
    parser.add_argument("--symbol", default="515080")
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--k", type=float, default=2.0, help="卖出上轨倍数（默认 2.0）")
    parser.add_argument("--bb-k", type=float, default=0.0,
                        help="补回线 = MA + bb_k·σ（默认 0，负数更深）")
    parser.add_argument("--amount", type=float, default=1_000_000.0, help="初始本金（默认 100 万）")
    parser.add_argument("--years", type=float, default=None)
    parser.add_argument("--cash-rate", type=float, default=0.0, help="闲置现金年化收益（默认 0）")
    parser.add_argument("--cost-bps", type=float, default=5.0,
                        help="单边交易成本（bps，默认 5 = 万5，含佣金+价差；买卖各扣一次）")
    parser.add_argument("--grid", action="store_true", help="额外跑 K × 补回线 敏感性网格")
    parser.add_argument("--rolling", action="store_true", help="额外跑滚动起点稳健性检验")
    parser.add_argument("--horizon", type=float, default=3.0, help="滚动窗口长度（年，默认 3）")
    parser.add_argument("--plot", action="store_true", help="另存图到 output/")
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()

    res, px = backtest(args.symbol, args.window, args.k, args.bb_k,
                       args.amount, args.years, args.cash_rate, cost_bps=args.cost_bps)
    print_report(res, px)

    if args.grid:
        print("\n敏感性（期末总资产，万；括号内为净贡献）：")
        ks = [1.5, 2.0, 2.5, 3.0]
        bbs = [0.0, -0.5, -1.0]
        print(f"  {'K':>5}" + "".join(f"{f'补回MA{b:+.1f}σ':>22}" for b in bbs))
        for k in ks:
            line = f"  {k:>5.1f}"
            for b in bbs:
                r, _ = backtest(args.symbol, args.window, k, b, args.amount, args.years,
                                args.cash_rate, cost_bps=args.cost_bps)
                line += f"{r.final_total / 1e4:>15,.1f}({r.edge / 1e4:+,.1f})"
            print(line)

    if args.rolling:
        print_rolling(rolling_study(args.symbol, args.window, args.k, args.bb_k,
                                    args.amount, args.horizon, cost_bps=args.cost_bps), args.horizon)

    if args.plot:
        out = Path("output") / f"{args.symbol}_做T.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        _plot(res, px, out)
        print(f"\n图已保存 {out}")

    if args.json:
        payload = {k: v for k, v in vars(res).items() if k != "episodes"}
        payload["episodes"] = [vars(e) | {"ret": e.ret, "filled": e.filled} for e in res.episodes]
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")
        print(f"结果已写入 {args.json}")


if __name__ == "__main__":
    main()
