"""
backtesting.ma_bond_switch
===========================
Event-driven portfolio backtest engine for the "risk assets + bond parking"
switching strategy.

Strategy
--------
* Universe: ``len(config.risk_symbols)`` risk assets (7 by contract) plus one
  bond ETF used as the defensive / cash-parking vehicle.
* The first backtest day equal-weights the initial cash into every risk asset;
  the bond position starts empty.
* On day ``t`` the close of each risk asset is compared with a band around its
  simple moving average (``window``, default 200) computed on the **ffilled
  full history** (so the first sliced day already has a MA):
    - ``close < MA - atr_multiple * ATR`` while held -> sell the whole position
      on ``t + 1`` and park the net proceeds in the bond ETF;
    - ``close > MA + atr_multiple * ATR`` while flat -> re-enter on ``t + 1``
      with ``bond value / number_of_flat_risk_assets`` taken out of the bond leg.
    ``atr_window=None`` collapses the band onto the MA (legacy single-threshold
    behaviour).  ``atr_smoothing`` is ``"wilder"`` (recursive smoothing, default)
    or ``"sma"`` (plain rolling mean of true range).  A NaN MA / ATR never
    produces a signal.
* Same-day event order: **all exits -> monthly rebalance -> all re-entries**.
  Multiple re-entries are handled one by one, and the flat count ``k`` is
  decremented after each buy.
* Monthly rebalance can be disabled or triggered on the first / last trading
  day of each month.  ``slot_equal`` treats the book as ``len(risk_symbols)``
  equal slots (a flat slot's money sits in the bond leg); ``active_only``
  re-equalises only the currently held risk assets and never touches the bond
  balance.  The first (build) day never rebalances.
* No look-ahead: signals only use day ``t`` close and MA; trades execute on
  ``t + 1`` at that day's ``open`` or ``close``.
* Costs: ``commission`` and ``slippage_perc`` are merged into a single
  one-way rate ``cost_rate = commission + slippage_perc`` applied per leg.
  Prices are expected to be already back-adjusted; dividends are not handled.

All accounting is done in a single mutable book (cash + share counts).  The
public entry point is :func:`simulate_ma_bond_switch`.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["MABondSwitchConfig", "MABondSwitchResult", "simulate_ma_bond_switch"]

_EXEC_PRICE_MODES = ("open", "close")
_REBALANCE_MODES = ("slot_equal", "active_only")
_REBALANCE_DAY_MODES = ("first", "last", "none")
_ATR_SMOOTHINGS = ("wilder", "sma")

# Small tolerance used for "is this delta worth trading" decisions.
_EPS = 1e-9

_TRADE_COLUMNS = (
    "date",
    "signal_date",
    "symbol",
    "side",
    "price",
    "shares",
    "notional",
    "cost",
    "reason",
)
_LOG_COLUMNS = ("date", "kind", "detail")


@dataclass(slots=True)
class MABondSwitchConfig:
    """Configuration of the MA + bond switching backtest."""

    risk_symbols: tuple[str, ...]
    bond_symbol: str
    window: int = 200
    atr_window: int | None = None      # None -> plain MA thresholds (no band)
    atr_multiple: float = 1.0          # band half-width in ATR units
    atr_smoothing: str = "wilder"      # "wilder" | "sma"
    initial_cash: float = 1_000_000.0
    commission: float = 0.0
    slippage_perc: float = 0.0
    exec_price: str = "open"            # "open" | "close"
    rebalance_mode: str = "slot_equal"  # "slot_equal" | "active_only"
    rebalance_day: str = "first"        # "first" | "last" | "none"
    start_date: str | None = None       # inclusive
    end_date: str | None = None         # inclusive


@dataclass(slots=True)
class MABondSwitchResult:
    """Backtest artefacts; every frame is indexed/sorted by ascending date."""

    equity_curve: pd.DataFrame    # columns: value, cash, bond_value
    trades: pd.DataFrame          # columns: date, signal_date, symbol, side, ...
    rebalance_log: pd.DataFrame   # columns: date, kind(initial/ma_exit/...), detail
    state_history: pd.DataFrame   # one column per risk symbol, 1=held / 0=flat
    weights: pd.DataFrame         # risk symbols + bond, close-based weights


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _finite(value: float) -> bool:
    return bool(np.isfinite(value))


def _is_valid_price(value: float) -> bool:
    """A tradeable price must be finite and strictly positive."""
    return _finite(value) and value > 0.0


def _price_at(frame: pd.DataFrame, day: pd.Timestamp, mode: str) -> float:
    return float(frame.at[day, mode])


def _close_at(frame: pd.DataFrame, day: pd.Timestamp) -> float:
    """Close used for valuation; a missing close is treated as zero."""
    value = float(frame.at[day, "close"])
    return value if _is_valid_price(value) else 0.0


def _below_band(frame: pd.DataFrame, day: pd.Timestamp) -> bool:
    """True only when close and the lower band are both finite and close < lower."""
    close = float(frame.at[day, "close"])
    lower = float(frame.at[day, "lower"])
    return _finite(close) and _finite(lower) and close < lower


def _above_band(frame: pd.DataFrame, day: pd.Timestamp) -> bool:
    """True only when close and the upper band are both finite and close > upper."""
    close = float(frame.at[day, "close"])
    upper = float(frame.at[day, "upper"])
    return _finite(close) and _finite(upper) and close > upper


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Wilder true range: ``max(high-low, |high-prev_close|, |low-prev_close|)``.

    The first row has no previous close; ``max`` over NaN skips it and falls
    back to ``high - low``.
    """
    prev_close = close.shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    )
    return ranges.max(axis=1)


def _wilder_atr(true_range: pd.Series, window: int) -> pd.Series:
    """Wilder-smoothed ATR.

    Seeds at the first position whose trailing ``window`` true ranges are all
    finite (so late-listed symbols with leading NaN history still get an ATR
    once their data starts), then recurses
    ``ATR_t = (ATR_{t-1} * (window-1) + TR_t) / window``.  Positions before the
    seed (and any position whose recursion input is not finite) stay NaN, which
    the engine treats as "no signal".
    """
    values = true_range.to_numpy(dtype=float)
    out = np.full(len(values), np.nan, dtype=float)
    if len(values) < window:
        return pd.Series(out, index=true_range.index)

    seed_position: int | None = None
    for position in range(window - 1, len(values)):
        if np.all(np.isfinite(values[position - window + 1 : position + 1])):
            seed_position = position
            break
    if seed_position is None:
        return pd.Series(out, index=true_range.index)

    out[seed_position] = float(
        np.mean(values[seed_position - window + 1 : seed_position + 1])
    )
    for position in range(seed_position + 1, len(values)):
        previous = out[position - 1]
        current = values[position]
        if np.isfinite(previous) and np.isfinite(current):
            out[position] = (previous * (window - 1) + current) / window
    return pd.Series(out, index=true_range.index)


def _monthly_rebalance_flags(days: pd.DatetimeIndex, mode: str) -> list[bool]:
    """Flag each sliced trading day as a rebalance day (the first day is never one)."""
    flags = [False] * len(days)
    if mode == "none" or len(days) < 2:
        return flags
    for index in range(1, len(days)):
        current = days[index]
        previous = days[index - 1]
        if mode == "first":
            flags[index] = (current.year, current.month) != (previous.year, previous.month)
        else:  # "last": needs the next trading day inside the sliced series
            if index + 1 < len(days):
                following = days[index + 1]
                flags[index] = (following.year, following.month) != (current.year, current.month)
    return flags


def _validate_config(config: MABondSwitchConfig) -> None:
    symbols = tuple(config.risk_symbols)
    if not symbols:
        raise ValueError("risk_symbols must contain at least one symbol")
    if len(set(symbols)) != len(symbols):
        raise ValueError("risk_symbols must not contain duplicates")
    if not isinstance(config.bond_symbol, str) or not config.bond_symbol:
        raise ValueError("bond_symbol must be a non-empty string")
    if config.bond_symbol in set(symbols):
        raise ValueError("bond_symbol must not appear in risk_symbols")
    try:
        window = int(config.window)
    except (TypeError, ValueError):
        window = 0
    if window < 2 or window != config.window:
        raise ValueError("window must be an integer >= 2")
    if config.atr_window is not None:
        try:
            atr_window = int(config.atr_window)
        except (TypeError, ValueError):
            atr_window = 0
        if atr_window < 1 or atr_window != config.atr_window:
            raise ValueError("atr_window must be an integer >= 1 or None")
        if config.atr_smoothing not in _ATR_SMOOTHINGS:
            raise ValueError(f"atr_smoothing must be one of {_ATR_SMOOTHINGS}")
        if not _finite(float(config.atr_multiple)) or float(config.atr_multiple) < 0.0:
            raise ValueError("atr_multiple must be a non-negative finite number")
    if config.exec_price not in _EXEC_PRICE_MODES:
        raise ValueError(f"exec_price must be one of {_EXEC_PRICE_MODES}")
    if config.rebalance_mode not in _REBALANCE_MODES:
        raise ValueError(f"rebalance_mode must be one of {_REBALANCE_MODES}")
    if config.rebalance_day not in _REBALANCE_DAY_MODES:
        raise ValueError(f"rebalance_day must be one of {_REBALANCE_DAY_MODES}")
    if not _finite(float(config.initial_cash)) or config.initial_cash <= 0.0:
        raise ValueError("initial_cash must be a positive finite number")
    if config.commission < 0.0 or config.slippage_perc < 0.0:
        raise ValueError("commission and slippage_perc must be non-negative")
    total_cost = float(config.commission) + float(config.slippage_perc)
    if total_cost >= 1.0:
        raise ValueError("commission + slippage_perc must be < 1.0")
    if config.start_date is not None and config.end_date is not None:
        if pd.Timestamp(config.start_date) > pd.Timestamp(config.end_date):
            raise ValueError("start_date must be <= end_date")


def _prepare_frames(
    price_df_by_symbol: Mapping[str, pd.DataFrame],
    config: MABondSwitchConfig,
) -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex]:
    """Align all symbols on the date union, ffill, add MA/ATR band, then slice."""
    required = tuple(config.risk_symbols) + (config.bond_symbol,)
    missing = [symbol for symbol in required if symbol not in price_df_by_symbol]
    if missing:
        raise ValueError(f"price_df_by_symbol is missing symbols: {missing}")

    raw_frames: dict[str, pd.DataFrame] = {}
    required_columns = ["open", "close"]
    if config.atr_window is not None:
        required_columns += ["high", "low"]
    for symbol in required:
        frame = price_df_by_symbol[symbol]
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"price data for {symbol} must be a DataFrame")
        absent = [column for column in required_columns if column not in frame.columns]
        if absent:
            raise ValueError(f"price data for {symbol} is missing columns: {absent}")
        frame = frame.loc[:, required_columns].copy()
        frame.index = pd.to_datetime(frame.index)
        # Input is documented as sorted/unique; normalise defensively.
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        for column in required_columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
        if frame.empty:
            raise ValueError(f"price data for {symbol} is empty")
        raw_frames[symbol] = frame

    union: pd.DatetimeIndex = raw_frames[required[0]].index
    for symbol in required[1:]:
        union = union.union(raw_frames[symbol].index)
    union = pd.DatetimeIndex(union).sort_values()

    aligned: dict[str, pd.DataFrame] = {}
    atr_window = None if config.atr_window is None else int(config.atr_window)
    for symbol in required:
        frame = raw_frames[symbol].reindex(union).ffill()
        # MA and ATR are computed on the ffilled *full* history so the first
        # sliced day already carries them whenever enough history exists.
        frame["ma"] = (
            frame["close"]
            .rolling(window=int(config.window), min_periods=int(config.window))
            .mean()
        )
        if atr_window is None:
            frame["atr"] = 0.0
        else:
            true_range = _true_range(frame["high"], frame["low"], frame["close"])
            if config.atr_smoothing == "wilder":
                frame["atr"] = _wilder_atr(true_range, atr_window)
            else:
                frame["atr"] = true_range.rolling(
                    window=atr_window, min_periods=atr_window
                ).mean()
        half_width = float(config.atr_multiple) * frame["atr"]
        frame["lower"] = frame["ma"] - half_width
        frame["upper"] = frame["ma"] + half_width
        aligned[symbol] = frame

    mask = np.ones(len(union), dtype=bool)
    if config.start_date is not None:
        mask &= union >= pd.Timestamp(config.start_date)
    if config.end_date is not None:
        mask &= union <= pd.Timestamp(config.end_date)
    days = union[mask]
    if len(days) == 0:
        raise ValueError("the requested [start_date, end_date] range has no trading days")

    return {symbol: aligned[symbol].loc[days] for symbol in required}, days


# ---------------------------------------------------------------------------
# Mutable book + execution primitives
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Simulator:
    """Single mutable portfolio book driving the daily event loop.

    Cash / share accounting follows two conventions:

    * sell ``notional`` worth: ``shares = notional / price`` and
      ``cash += notional * (1 - cost_rate)``;
    * buy ``notional`` worth: ``shares = notional / price``,
      ``cash -= notional * (1 + cost_rate)`` so a caller that wants to spend a
      cash pot ``C`` passes ``notional = C / (1 + cost_rate)``.
    """

    config: MABondSwitchConfig
    frames: Mapping[str, pd.DataFrame]
    cost_rate: float
    cash: float
    shares: dict[str, float]
    trades: list[dict[str, Any]] = field(default_factory=list)
    logs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def risk_symbols(self) -> tuple[str, ...]:
        return tuple(self.config.risk_symbols)

    @property
    def bond(self) -> str:
        return self.config.bond_symbol

    def price(self, symbol: str, day: pd.Timestamp) -> float:
        return _price_at(self.frames[symbol], day, self.config.exec_price)

    # -- execution ---------------------------------------------------------

    def buy(
        self,
        symbol: str,
        *,
        day: pd.Timestamp,
        signal_date: pd.Timestamp,
        price: float,
        notional: float,
        reason: str,
    ) -> bool:
        """Buy ``notional`` worth at ``price``; never spend more cash than held."""
        if not _is_valid_price(price) or notional <= _EPS:
            return False
        spend = notional * (1.0 + self.cost_rate)
        if spend > self.cash:
            # Float dust or an oversized allocation: scale down to available cash.
            notional = max(0.0, self.cash) / (1.0 + self.cost_rate)
            spend = notional * (1.0 + self.cost_rate)
            if notional <= _EPS:
                return False
        shares = notional / price
        cost = notional * self.cost_rate
        self.shares[symbol] = self.shares.get(symbol, 0.0) + shares
        self.cash -= spend
        self.trades.append(
            {
                "date": day,
                "signal_date": signal_date,
                "symbol": symbol,
                "side": "buy",
                "price": price,
                "shares": shares,
                "notional": notional,
                "cost": cost,
                "reason": reason,
            }
        )
        return True

    def sell(
        self,
        symbol: str,
        *,
        day: pd.Timestamp,
        signal_date: pd.Timestamp,
        price: float,
        notional: float,
        reason: str,
    ) -> float:
        """Sell up to ``notional`` worth; returns the net cash proceeds."""
        held = self.shares.get(symbol, 0.0)
        if held <= 0.0 or not _is_valid_price(price) or notional <= _EPS:
            return 0.0
        shares = min(held, notional / price)
        traded_notional = shares * price
        cost = traded_notional * self.cost_rate
        proceeds = traded_notional - cost
        remaining = held - shares
        # Pin a full exit to exact zero to avoid share dust.
        self.shares[symbol] = 0.0 if remaining <= max(held, 1.0) * 1e-12 else remaining
        self.cash += proceeds
        self.trades.append(
            {
                "date": day,
                "signal_date": signal_date,
                "symbol": symbol,
                "side": "sell",
                "price": price,
                "shares": shares,
                "notional": traded_notional,
                "cost": cost,
                "reason": reason,
            }
        )
        return proceeds

    # -- daily events ------------------------------------------------------

    def initial_build(self, day: pd.Timestamp) -> None:
        """Day 0: equal-weight every risk slot, spending the initial cash."""
        slot_cash = float(self.config.initial_cash) / float(len(self.risk_symbols))
        bought = 0
        for symbol in self.risk_symbols:
            pot = min(slot_cash, self.cash)
            notional = pot / (1.0 + self.cost_rate)
            if self.buy(
                symbol,
                day=day,
                signal_date=day,
                price=self.price(symbol, day),
                notional=notional,
                reason="initial",
            ):
                bought += 1
        if abs(self.cash) < _EPS:
            self.cash = 0.0
        self.logs.append(
            {
                "date": day,
                "kind": "initial",
                "detail": (
                    f"equal-weight build {bought}/{len(self.risk_symbols)} slots, "
                    f"leftover cash={self.cash:.2f}"
                ),
            }
        )

    def process_exits(
        self,
        day: pd.Timestamp,
        signal_date: pd.Timestamp,
        exit_symbols: tuple[str, ...],
    ) -> None:
        """Sell triggered risk positions and park each net proceed in bond."""
        bond_price = self.price(self.bond, day)
        for symbol in exit_symbols:
            price = self.price(symbol, day)
            held = self.shares[symbol]
            net = self.sell(
                symbol,
                day=day,
                signal_date=signal_date,
                price=price,
                notional=held * price,
                reason="ma_exit",
            )
            if net <= _EPS:
                continue
            self.logs.append(
                {
                    "date": day,
                    "kind": "ma_exit",
                    "detail": (
                        f"sell {symbol} @ {price:.6f}, "
                        f"park net {net:.2f} in {self.bond}"
                    ),
                }
            )
            # Proceeds (not the whole cash balance) are parked in bond.
            self.buy(
                self.bond,
                day=day,
                signal_date=signal_date,
                price=bond_price,
                notional=net / (1.0 + self.cost_rate),
                reason="bond_park",
            )

    def process_rebalance(self, day: pd.Timestamp) -> None:
        """Monthly rebalance: sell excess first, then buy deficits (scaled)."""
        risk_symbols = list(self.risk_symbols)
        symbols = risk_symbols + [self.bond]
        prices = {symbol: self.price(symbol, day) for symbol in symbols}
        invalid = [symbol for symbol in symbols if not _is_valid_price(prices[symbol])]
        if invalid:
            self.logs.append(
                {
                    "date": day,
                    "kind": "monthly",
                    "detail": f"skipped: invalid execution price for {invalid}",
                }
            )
            return

        values = {symbol: self.shares[symbol] * prices[symbol] for symbol in symbols}
        total_value = self.cash + sum(values.values())
        targets: dict[str, float]

        if self.config.rebalance_mode == "slot_equal":
            slot_value = total_value / float(len(risk_symbols))
            targets = {
                symbol: (slot_value if self.shares[symbol] > 0.0 else 0.0)
                for symbol in risk_symbols
            }
            # Flat slots' money stays in bond: target = k * V / n_slots.
            targets[self.bond] = max(0.0, total_value - sum(targets.values()))
        else:
            held = [symbol for symbol in risk_symbols if self.shares[symbol] > 0.0]
            if not held:
                self.logs.append(
                    {
                        "date": day,
                        "kind": "monthly",
                        "detail": (
                            "active_only: no risk holdings, "
                            "bond keeps the whole portfolio"
                        ),
                    }
                )
                return
            per_symbol = sum(values[symbol] for symbol in held) / float(len(held))
            targets = {
                symbol: (per_symbol if symbol in held else 0.0)
                for symbol in risk_symbols
            }
            targets[self.bond] = values[self.bond]  # bond balance untouched

        deltas = {symbol: targets[symbol] - values[symbol] for symbol in symbols}

        # 1) sells first, freeing cash for the buy leg
        sold: list[str] = []
        for symbol in symbols:
            if deltas[symbol] < -_EPS:
                net = self.sell(
                    symbol,
                    day=day,
                    signal_date=day,
                    price=prices[symbol],
                    notional=-deltas[symbol],
                    reason="monthly",
                )
                if net > _EPS:
                    sold.append(symbol)

        # 2) buys, proportionally scaled when cash is insufficient
        buy_symbols = [symbol for symbol in symbols if deltas[symbol] > _EPS]
        bought: list[str] = []
        scale = 1.0
        if buy_symbols:
            required_cash = sum(
                deltas[symbol] * (1.0 + self.cost_rate) for symbol in buy_symbols
            )
            available = max(0.0, self.cash)
            if required_cash > available and required_cash > _EPS:
                scale = available / required_cash
            for symbol in buy_symbols:
                pot = deltas[symbol] * (1.0 + self.cost_rate) * scale
                if pot <= _EPS:
                    continue
                if self.buy(
                    symbol,
                    day=day,
                    signal_date=day,
                    price=prices[symbol],
                    notional=pot / (1.0 + self.cost_rate),
                    reason="monthly",
                ):
                    bought.append(symbol)

        detail = (
            f"{self.config.rebalance_mode} V={total_value:.2f} "
            f"sold={sold} bought={bought} scale={scale:.6f}"
        )
        if not sold and not bought:
            detail = f"{self.config.rebalance_mode} V={total_value:.2f} no trades"
        self.logs.append({"date": day, "kind": "monthly", "detail": detail})

    def process_entries(
        self,
        day: pd.Timestamp,
        signal_date: pd.Timestamp,
        entry_symbols: tuple[str, ...],
    ) -> None:
        """Re-enter flat risk assets with ``bond value / flat count`` each."""
        bond_price = self.price(self.bond, day)
        for symbol in entry_symbols:
            if self.shares[symbol] > 0.0:
                continue
            price = self.price(symbol, day)
            if not _is_valid_price(price) or not _is_valid_price(bond_price):
                continue
            flat_count = sum(1 for item in self.risk_symbols if self.shares[item] <= 0.0)
            if flat_count <= 0:
                continue
            bond_value = self.shares[self.bond] * bond_price
            if bond_value <= _EPS:
                continue
            amount = bond_value / float(flat_count)
            # Sell bond so that the *net* proceeds equal ``amount``.
            notional_to_sell = amount / (1.0 - self.cost_rate)
            notional_to_sell = min(
                notional_to_sell, self.shares[self.bond] * bond_price
            )
            proceeds = self.sell(
                self.bond,
                day=day,
                signal_date=signal_date,
                price=bond_price,
                notional=notional_to_sell,
                reason="ma_entry",
            )
            if proceeds <= _EPS:
                continue
            if self.buy(
                symbol,
                day=day,
                signal_date=signal_date,
                price=price,
                notional=proceeds / (1.0 + self.cost_rate),
                reason="ma_entry",
            ):
                self.logs.append(
                    {
                        "date": day,
                        "kind": "ma_entry",
                        "detail": (
                            f"buy {symbol} @ {price:.6f} with {proceeds:.2f} "
                            f"from {self.bond} (flat before entry={flat_count})"
                        ),
                    }
                )

    # -- valuation ---------------------------------------------------------

    def mark(
        self, day: pd.Timestamp
    ) -> tuple[float, float, dict[str, float]]:
        """Close-based mark-to-market: total value, bond value, per-risk value."""
        risk_values = {
            symbol: self.shares[symbol] * _close_at(self.frames[symbol], day)
            for symbol in self.risk_symbols
        }
        bond_value = self.shares[self.bond] * _close_at(self.frames[self.bond], day)
        total_value = self.cash + sum(risk_values.values()) + bond_value
        return total_value, bond_value, risk_values


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def simulate_ma_bond_switch(
    price_df_by_symbol: Mapping[str, pd.DataFrame],
    config: MABondSwitchConfig,
) -> MABondSwitchResult:
    """Run the MA + bond switching backtest and return daily artefacts.

    Parameters
    ----------
    price_df_by_symbol:
        Mapping ``symbol -> DataFrame`` with a ``DatetimeIndex`` (ascending,
        unique) and at least ``open`` / ``close`` float columns.  Prices must
        already be back-adjusted.  Every ``config.risk_symbols`` entry and
        ``config.bond_symbol`` must be present.
    config:
        :class:`MABondSwitchConfig` controlling the MA window, execution
        price, costs, rebalance rules and date range.

    Returns
    -------
    :class:`MABondSwitchResult` with the equity curve, trade blotter,
    rebalance log, daily held/flat state and close-based weights.

    Raises
    ------
    ValueError
        For invalid configuration, missing symbols/columns, or an empty date
        range.
    """
    _validate_config(config)
    frames, days = _prepare_frames(price_df_by_symbol, config)

    cost_rate = float(config.commission) + float(config.slippage_perc)
    risk_symbols = tuple(config.risk_symbols)
    bond = config.bond_symbol
    all_symbols = risk_symbols + (bond,)

    simulator = _Simulator(
        config=config,
        frames=frames,
        cost_rate=cost_rate,
        cash=float(config.initial_cash),
        shares={symbol: 0.0 for symbol in all_symbols},
    )
    rebalance_flags = _monthly_rebalance_flags(days, config.rebalance_day)

    equity_rows: list[dict[str, Any]] = []
    state_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []

    for index, day in enumerate(days):
        if index == 0:
            # Build day: equal-weight entry, never a rebalance day.
            simulator.initial_build(day)
        else:
            previous_day = days[index - 1]
            # Signals are derived from the previous trading day's close and band.
            exit_symbols = tuple(
                symbol
                for symbol in risk_symbols
                if simulator.shares[symbol] > 0.0
                and _below_band(frames[symbol], previous_day)
            )
            entry_symbols = tuple(
                symbol
                for symbol in risk_symbols
                if simulator.shares[symbol] <= 0.0
                and _above_band(frames[symbol], previous_day)
            )
            # Fixed same-day order: exits -> monthly rebalance -> re-entries.
            simulator.process_exits(day, previous_day, exit_symbols)
            if rebalance_flags[index]:
                simulator.process_rebalance(day)
            simulator.process_entries(day, previous_day, entry_symbols)

        total_value, bond_value, risk_values = simulator.mark(day)
        equity_rows.append(
            {
                "date": day,
                "value": total_value,
                "cash": simulator.cash,
                "bond_value": bond_value,
            }
        )
        state_rows.append(
            {
                "date": day,
                **{
                    symbol: 1 if simulator.shares[symbol] > 0.0 else 0
                    for symbol in risk_symbols
                },
            }
        )
        if total_value > 0.0:
            weight_rows.append(
                {
                    "date": day,
                    **{
                        symbol: risk_values[symbol] / total_value
                        for symbol in risk_symbols
                    },
                    bond: bond_value / total_value,
                }
            )
        else:
            weight_rows.append(
                {
                    "date": day,
                    **{symbol: 0.0 for symbol in risk_symbols},
                    bond: 0.0,
                }
            )

    equity_curve = pd.DataFrame(equity_rows, columns=["date", "value", "cash", "bond_value"])
    equity_curve = equity_curve.set_index("date").sort_index()

    state_history = pd.DataFrame(state_rows).set_index("date").sort_index()
    state_history = state_history.loc[:, list(risk_symbols)].astype(int)

    weights = pd.DataFrame(weight_rows).set_index("date").sort_index()
    weights = weights.loc[:, list(risk_symbols) + [bond]].astype(float)

    trades = pd.DataFrame(simulator.trades, columns=list(_TRADE_COLUMNS))
    if not trades.empty:
        trades["date"] = pd.to_datetime(trades["date"])
        trades["signal_date"] = pd.to_datetime(trades["signal_date"])
        trades = trades.sort_values(["date", "symbol"], kind="stable").reset_index(drop=True)

    rebalance_log = pd.DataFrame(simulator.logs, columns=list(_LOG_COLUMNS))
    if not rebalance_log.empty:
        rebalance_log["date"] = pd.to_datetime(rebalance_log["date"])
        rebalance_log = rebalance_log.reset_index(drop=True)

    return MABondSwitchResult(
        equity_curve=equity_curve,
        trades=trades,
        rebalance_log=rebalance_log,
        state_history=state_history,
        weights=weights,
    )
