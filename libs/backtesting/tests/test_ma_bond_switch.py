"""Unit tests for the MA + bond switching backtest engine.

All price series are synthetic and deterministic; no real market data is read.

Run from the project root:
    PYTHONPATH=libs .venv/bin/python -m pytest \
        libs/backtesting/tests/test_ma_bond_switch.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtesting.ma_bond_switch import (
    MABondSwitchConfig,
    MABondSwitchResult,
    _true_range,
    _wilder_atr,
    simulate_ma_bond_switch,
)

RISK = tuple(f"RISK{i}" for i in range(1, 8))
BOND = "BOND"
INITIAL_CASH = 1_000_000.0
SLOT_CASH = INITIAL_CASH / 7.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _frame(
    dates: pd.DatetimeIndex,
    close: np.ndarray,
    open_: np.ndarray | None = None,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
) -> pd.DataFrame:
    close_values = np.asarray(close, dtype=float)
    open_values = close_values.copy() if open_ is None else np.asarray(open_, dtype=float)
    high_values = close_values + 1.0 if high is None else np.asarray(high, dtype=float)
    low_values = close_values - 1.0 if low is None else np.asarray(low, dtype=float)
    assert len(close_values) == len(dates) == len(open_values)
    assert len(high_values) == len(low_values) == len(close_values)
    return pd.DataFrame(
        {
            "open": open_values,
            "high": high_values,
            "low": low_values,
            "close": close_values,
        },
        index=pd.DatetimeIndex(dates),
    )


def _market(
    dates: pd.DatetimeIndex,
    closes: dict[str, np.ndarray],
    bond_close: np.ndarray,
) -> dict[str, pd.DataFrame]:
    frames = {symbol: _frame(dates, values) for symbol, values in closes.items()}
    frames[BOND] = _frame(dates, bond_close)
    return frames


def _run(
    market: dict[str, pd.DataFrame],
    **config_kwargs: object,
) -> MABondSwitchResult:
    config = MABondSwitchConfig(
        risk_symbols=RISK,
        bond_symbol=BOND,
        **config_kwargs,
    )
    return simulate_ma_bond_switch(market, config)


# ---------------------------------------------------------------------------
# 1. Initial equal weight
# ---------------------------------------------------------------------------


def test_initial_equal_weight_and_constant_equity():
    dates = pd.bdate_range("2020-01-01", periods=260)
    market = _market(
        dates,
        {symbol: np.full(260, 100.0) for symbol in RISK},
        np.full(260, 50.0),
    )

    result = _run(market, window=200, rebalance_day="none")

    assert isinstance(result, MABondSwitchResult)
    assert result.equity_curve.index.equals(dates)

    first = result.equity_curve.iloc[0]
    assert first["value"] == pytest.approx(INITIAL_CASH, rel=1e-9)
    assert first["bond_value"] == pytest.approx(0.0, abs=1e-12)

    first_weights = result.weights.iloc[0]
    for symbol in RISK:
        assert first_weights[symbol] == pytest.approx(1.0 / 7.0, abs=1e-12)
    assert first_weights[BOND] == pytest.approx(0.0, abs=1e-12)

    # Constant prices and no MA crossings -> the equity curve never moves.
    assert result.equity_curve["value"].to_numpy() == pytest.approx(
        np.full(260, INITIAL_CASH), abs=1e-6
    )
    assert result.equity_curve["bond_value"].to_numpy() == pytest.approx(
        np.zeros(260), abs=1e-12
    )
    assert (result.state_history.to_numpy() == 1).all()

    assert len(result.trades) == 7
    assert set(result.trades["reason"]) == {"initial"}
    assert set(result.trades["side"]) == {"buy"}
    assert set(result.trades["date"]) == {dates[0]}
    assert (result.trades["shares"] > 0).all()


# ---------------------------------------------------------------------------
# 2. MA exit: signal on t, execution on t+1 at the t+1 execution price
# ---------------------------------------------------------------------------


def test_ma_exit_executes_next_day_and_parks_proceeds_in_bond():
    dates = pd.bdate_range("2020-01-01", periods=260)
    r1_close = np.concatenate([np.full(240, 100.0), np.full(20, 90.0)])
    r1_open = r1_close.copy()
    r1_open[0] = 100.0
    r1_open[240] = 111.0  # would be used if the engine traded on the signal day
    r1_open[241] = 95.0   # actual t+1 execution price

    market = _market(
        dates,
        {symbol: np.full(260, 100.0) for symbol in RISK},
        np.full(260, 50.0),
    )
    market["RISK1"] = _frame(dates, r1_close, r1_open)

    result = _run(market, window=200, exec_price="open", rebalance_day="none")

    # Day t (240) is the signal day: nothing is traded yet.
    assert result.trades[result.trades["date"] == dates[240]].empty
    assert result.state_history.loc[dates[240], "RISK1"] == 1

    r1_trades = result.trades[
        (result.trades["symbol"] == "RISK1")
        & (result.trades["reason"] == "ma_exit")
    ]
    assert len(r1_trades) == 1
    exit_trade = r1_trades.iloc[0]
    assert exit_trade["date"] == dates[241]
    assert exit_trade["signal_date"] == dates[240]
    assert exit_trade["side"] == "sell"
    assert exit_trade["reason"] == "ma_exit"
    assert exit_trade["price"] == pytest.approx(95.0)

    initial_shares = SLOT_CASH / 100.0
    proceeds = initial_shares * 95.0
    assert exit_trade["shares"] == pytest.approx(initial_shares)
    assert exit_trade["notional"] == pytest.approx(proceeds)
    assert exit_trade["cost"] == pytest.approx(0.0, abs=1e-12)

    # The net proceeds are parked in bond at that same day's execution price.
    day_trades = result.trades[result.trades["date"] == dates[241]]
    assert set(day_trades["symbol"]) == {"RISK1", BOND}
    bond_park = day_trades[day_trades["symbol"] == BOND].iloc[0]
    assert bond_park["reason"] == "bond_park"
    assert bond_park["side"] == "buy"
    assert bond_park["price"] == pytest.approx(50.0)
    assert bond_park["notional"] == pytest.approx(proceeds)

    assert result.equity_curve.loc[dates[241], "bond_value"] == pytest.approx(proceeds)
    assert result.state_history.loc[dates[241], "RISK1"] == 0
    # RISK1 stays below its MA afterwards, so it never re-enters.
    assert result.state_history.loc[dates[259], "RISK1"] == 0


# ---------------------------------------------------------------------------
# 3. Re-entry size = bond value / flat count
# ---------------------------------------------------------------------------


def test_reentry_uses_half_the_bond_value_when_two_assets_are_flat():
    n = 40
    dates = pd.bdate_range("2021-01-04", periods=n)
    closes = {symbol: np.full(n, 100.0) for symbol in RISK}
    closes["RISK1"] = np.concatenate(
        [np.full(10, 100.0), np.full(5, 80.0), np.full(n - 15, 120.0)]
    )
    closes["RISK2"] = np.concatenate([np.full(10, 100.0), np.full(n - 10, 80.0)])
    market = _market(dates, closes, np.full(n, 10.0))

    result = _run(market, window=5, exec_price="close", rebalance_day="none")

    # Both assets break their MA on day 10, so both exit on day 11.
    assert result.state_history.loc[dates[10], "RISK1"] == 1
    assert result.state_history.loc[dates[11], "RISK1"] == 0
    assert result.state_history.loc[dates[11], "RISK2"] == 0

    bond_after_exits = 2.0 * SLOT_CASH * 0.8
    assert result.equity_curve.loc[dates[11], "bond_value"] == pytest.approx(
        bond_after_exits, abs=1e-6
    )

    # RISK1 crosses back above its MA on day 15, executes on day 16.
    entries = result.trades[
        (result.trades["symbol"] == "RISK1")
        & (result.trades["reason"] == "ma_entry")
        & (result.trades["side"] == "buy")
    ]
    assert len(entries) == 1
    entry_trade = entries.iloc[0]
    assert entry_trade["date"] == dates[16]
    assert entry_trade["signal_date"] == dates[15]
    assert entry_trade["price"] == pytest.approx(120.0)
    assert entry_trade["notional"] == pytest.approx(bond_after_exits / 2.0, abs=1e-6)

    assert result.equity_curve.loc[dates[15], "bond_value"] == pytest.approx(
        bond_after_exits, abs=1e-6
    )
    assert result.equity_curve.loc[dates[16], "bond_value"] == pytest.approx(
        bond_after_exits / 2.0, abs=1e-6
    )
    # RISK2 never recovers, so its slot stays parked in bond.
    assert result.state_history.loc[dates[16], "RISK2"] == 0
    assert result.weights.loc[dates[16], "RISK2"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Monthly slot_equal rebalance
# ---------------------------------------------------------------------------


def _drifting_market(
    dates: pd.DatetimeIndex,
    flat_symbol: str,
) -> dict[str, pd.DataFrame]:
    """One flat (MA-exited) risk asset plus six slowly rising risk assets."""
    n = len(dates)
    closes: dict[str, np.ndarray] = {
        flat_symbol: np.concatenate([np.full(20, 100.0), np.full(n - 20, 50.0)]),
    }
    for offset, symbol in enumerate(symbol for symbol in RISK if symbol != flat_symbol):
        drift = 0.05 * float(offset + 1)
        closes[symbol] = 100.0 + drift * np.arange(n, dtype=float)
    return _market(dates, closes, np.full(n, 10.0))


def test_monthly_slot_equal_rebalance_targets_equal_slots():
    n = 120
    dates = pd.bdate_range("2020-01-01", periods=n)
    market = _drifting_market(dates, flat_symbol="RISK1")

    result = _run(
        market,
        window=5,
        exec_price="close",
        rebalance_day="first",
        rebalance_mode="slot_equal",
    )

    rebalance_indices = [
        index for index in range(1, n) if dates[index].month != dates[index - 1].month
    ]
    assert len(rebalance_indices) >= 3

    for index in rebalance_indices:
        day = dates[index]
        assert result.state_history.loc[day, "RISK1"] == 0
        total_value = result.equity_curve.loc[day, "value"]
        for symbol in RISK[1:]:
            assert result.weights.loc[day, symbol] * total_value == pytest.approx(
                total_value / 7.0, abs=1e-6
            )
        assert result.weights.loc[day, "RISK1"] == pytest.approx(0.0, abs=1e-12)
        # Flat slot is parked in bond: target = 1 * V / 7.
        assert result.equity_curve.loc[day, "bond_value"] == pytest.approx(
            total_value / 7.0, abs=1e-6
        )

    monthly_days = set(
        result.rebalance_log.loc[result.rebalance_log["kind"] == "monthly", "date"]
    )
    for index in rebalance_indices:
        assert dates[index] in monthly_days
    # The build day is never a rebalance day.
    assert dates[0] not in monthly_days

    build_day_trades = result.trades[result.trades["date"] == dates[0]]
    assert len(build_day_trades) == 7
    assert set(build_day_trades["reason"]) == {"initial"}
    assert "monthly" in set(result.trades["reason"])


# ---------------------------------------------------------------------------
# 5. No look-ahead (and MA uses pre-start history)
# ---------------------------------------------------------------------------


def test_no_lookahead_and_ma_uses_pre_start_history():
    n = 150
    dates = pd.bdate_range("2020-01-01", periods=n)
    start_index = 100
    closes = {symbol: np.full(n, 100.0) for symbol in RISK}
    closes["RISK1"] = np.concatenate([np.full(110, 100.0), np.full(n - 110, 70.0)])
    # RISK2 breaks on the 3rd sliced day; its MA is only valid because it was
    # computed on the ffilled history *before* start_date.
    closes["RISK2"] = np.concatenate([np.full(102, 100.0), np.full(n - 102, 80.0)])
    market = _market(dates, closes, np.full(n, 50.0))

    result = _run(
        market,
        window=5,
        exec_price="close",
        rebalance_day="none",
        start_date=str(dates[start_index].date()),
        end_date=str(dates[-1].date()),
    )

    sliced_days = dates[start_index:]
    assert result.equity_curve.index.equals(sliced_days)
    assert result.equity_curve.iloc[0]["value"] == pytest.approx(
        INITIAL_CASH, rel=1e-9
    )

    # Signal day == t, execution day == t+1, and never the same day.
    r1_trades = result.trades[
        (result.trades["symbol"] == "RISK1")
        & (result.trades["reason"] == "ma_exit")
    ]
    assert len(r1_trades) == 1
    assert r1_trades.iloc[0]["date"] == dates[111]
    assert r1_trades.iloc[0]["signal_date"] == dates[110]
    assert r1_trades.iloc[0]["price"] == pytest.approx(70.0)

    r2_trades = result.trades[
        (result.trades["symbol"] == "RISK2")
        & (result.trades["reason"] == "ma_exit")
    ]
    assert len(r2_trades) == 1
    assert r2_trades.iloc[0]["date"] == dates[103]
    assert r2_trades.iloc[0]["signal_date"] == dates[102]
    assert r2_trades.iloc[0]["price"] == pytest.approx(80.0)

    for signal_day in (dates[102], dates[110]):
        assert result.trades[result.trades["date"] == signal_day].empty
    assert result.state_history.loc[dates[110], "RISK1"] == 1
    assert result.state_history.loc[dates[111], "RISK1"] == 0


# ---------------------------------------------------------------------------
# 6. Costs reduce equity
# ---------------------------------------------------------------------------


def test_costs_reduce_terminal_equity():
    dates = pd.bdate_range("2022-01-03", periods=60)
    market = _market(
        dates,
        {symbol: np.full(60, 100.0) for symbol in RISK},
        np.full(60, 50.0),
    )

    free = _run(market, window=200, commission=0.0, rebalance_day="none")
    with_commission = _run(market, window=200, commission=0.001, rebalance_day="none")
    with_slippage = _run(market, window=200, slippage_perc=0.001, rebalance_day="none")
    with_both = _run(
        market,
        window=200,
        commission=0.001,
        slippage_perc=0.001,
        rebalance_day="none",
    )

    free_final = free.equity_curve["value"].iloc[-1]
    commission_final = with_commission.equity_curve["value"].iloc[-1]
    slippage_final = with_slippage.equity_curve["value"].iloc[-1]
    both_final = with_both.equity_curve["value"].iloc[-1]

    assert free_final == pytest.approx(INITIAL_CASH, rel=1e-9)
    assert commission_final == pytest.approx(INITIAL_CASH / 1.001, rel=1e-12)
    assert slippage_final == pytest.approx(INITIAL_CASH / 1.001, rel=1e-12)
    assert both_final == pytest.approx(INITIAL_CASH / 1.002, rel=1e-12)
    assert commission_final < free_final
    assert both_final < commission_final

    # The commission is paid entirely on the build day: 7 slots x 0.1%.
    total_cost = with_commission.trades["cost"].sum()
    assert total_cost == pytest.approx(INITIAL_CASH - commission_final, rel=1e-12)


# ---------------------------------------------------------------------------
# 7. active_only rebalance leaves the bond balance untouched
# ---------------------------------------------------------------------------


def test_active_only_rebalance_does_not_touch_bond():
    n = 120
    dates = pd.bdate_range("2020-01-01", periods=n)
    market = _drifting_market(dates, flat_symbol="RISK1")

    result = _run(
        market,
        window=5,
        exec_price="close",
        rebalance_day="first",
        rebalance_mode="active_only",
    )

    rebalance_indices = [
        index for index in range(1, n) if dates[index].month != dates[index - 1].month
    ]
    day_index = next(
        index
        for index in rebalance_indices
        if result.state_history.loc[dates[index], "RISK1"] == 0
    )
    day = dates[day_index]
    previous = dates[day_index - 1]

    total_value = result.equity_curve.loc[day, "value"]
    bond_today = result.equity_curve.loc[day, "bond_value"]
    bond_yesterday = result.equity_curve.loc[previous, "bond_value"]

    # Bond shares/value did not change on the rebalance day.
    assert bond_today == pytest.approx(bond_yesterday, abs=1e-9)
    assert result.weights.loc[day, BOND] == pytest.approx(
        bond_today / total_value, abs=1e-12
    )

    held = [symbol for symbol in RISK if result.state_history.loc[day, symbol] == 1]
    assert len(held) == 6
    risk_total = total_value - bond_today
    for symbol in held:
        assert result.weights.loc[day, symbol] * total_value == pytest.approx(
            risk_total / 6.0, abs=1e-6
        )
    # Cost-free rebalance spends the sale proceeds: no cash pile is left behind.
    assert result.equity_curve.loc[day, "cash"] == pytest.approx(0.0, abs=1e-6)

    day_trades = result.trades[result.trades["date"] == day]
    assert not day_trades.empty
    assert set(day_trades["reason"]) == {"monthly"}
    assert set(day_trades["symbol"]).issubset(set(RISK))
    assert BOND not in set(day_trades["symbol"])


# ---------------------------------------------------------------------------
# 8. Several same-day re-entries: each buy uses bond value / current flat count
# ---------------------------------------------------------------------------


def test_multiple_same_day_reentries_use_decreasing_flat_counts():
    n = 40
    dates = pd.bdate_range("2021-01-04", periods=n)
    recovery = np.concatenate(
        [np.full(10, 100.0), np.full(5, 80.0), np.full(n - 15, 120.0)]
    )
    closes = {symbol: np.full(n, 100.0) for symbol in RISK}
    closes["RISK1"] = recovery.copy()
    closes["RISK2"] = np.concatenate([np.full(10, 100.0), np.full(n - 10, 80.0)])
    closes["RISK3"] = recovery.copy()
    market = _market(dates, closes, np.full(n, 10.0))

    result = _run(market, window=5, exec_price="close", rebalance_day="none")

    bond_after_exits = 3.0 * SLOT_CASH * 0.8
    buys = result.trades[
        (result.trades["reason"] == "ma_entry") & (result.trades["side"] == "buy")
    ]
    assert set(buys["symbol"]) == {"RISK1", "RISK3"}
    assert set(buys["date"]) == {dates[16]}
    assert set(buys["signal_date"]) == {dates[15]}
    for row in buys.itertuples(index=False):
        # k = 3 for the first entry, then k = 2: both fill bond_value / k.
        assert row.notional == pytest.approx(bond_after_exits / 3.0, abs=1e-6)

    assert result.equity_curve.loc[dates[16], "bond_value"] == pytest.approx(
        bond_after_exits / 3.0, abs=1e-6
    )
    assert result.state_history.loc[dates[16], "RISK2"] == 0


# ---------------------------------------------------------------------------
# 9. NaN MA -> no signal
# ---------------------------------------------------------------------------


def test_nan_ma_generates_no_signal():
    n = 30
    dates = pd.bdate_range("2020-01-01", periods=n)
    closes = {symbol: np.full(n, 100.0) for symbol in RISK}
    closes["RISK1"] = np.concatenate([np.full(20, 100.0), np.full(n - 20, 50.0)])
    market = _market(dates, closes, np.full(n, 50.0))

    result = _run(market, window=200, rebalance_day="none")

    # Only the build-day trades; the MA is NaN everywhere so nothing triggers.
    assert len(result.trades) == 7
    assert set(result.trades["reason"]) == {"initial"}
    assert (result.state_history.to_numpy() == 1).all()
    assert result.equity_curve["value"].iloc[0] == pytest.approx(
        INITIAL_CASH, rel=1e-9
    )
    # RISK1's drop is felt by the portfolio (no exit allowed without a MA).
    assert result.equity_curve["value"].iloc[-1] < INITIAL_CASH


# ---------------------------------------------------------------------------
# 10. Configuration / input validation
# ---------------------------------------------------------------------------


def test_config_and_input_validation():
    dates = pd.bdate_range("2020-01-06", periods=10)
    market = {
        "A": _frame(dates, np.full(10, 100.0)),
        "B": _frame(dates, np.full(10, 100.0)),
        BOND: _frame(dates, np.full(10, 50.0)),
    }

    def _simulate(config: MABondSwitchConfig) -> MABondSwitchResult:
        return simulate_ma_bond_switch(market, config)

    with pytest.raises(ValueError):
        _simulate(MABondSwitchConfig(risk_symbols=(), bond_symbol=BOND))
    with pytest.raises(ValueError):
        _simulate(MABondSwitchConfig(risk_symbols=("A", "A"), bond_symbol=BOND))
    with pytest.raises(ValueError):
        _simulate(MABondSwitchConfig(risk_symbols=("A", BOND), bond_symbol=BOND))
    with pytest.raises(ValueError):
        _simulate(MABondSwitchConfig(risk_symbols=("A",), bond_symbol=BOND, window=1))
    with pytest.raises(ValueError):
        _simulate(
            MABondSwitchConfig(risk_symbols=("A",), bond_symbol=BOND, exec_price="vwap")
        )
    with pytest.raises(ValueError):
        _simulate(
            MABondSwitchConfig(
                risk_symbols=("A",), bond_symbol=BOND, rebalance_mode="equal"
            )
        )
    with pytest.raises(ValueError):
        _simulate(
            MABondSwitchConfig(
                risk_symbols=("A",), bond_symbol=BOND, rebalance_day="mid"
            )
        )
    with pytest.raises(ValueError):
        _simulate(
            MABondSwitchConfig(
                risk_symbols=("A",),
                bond_symbol=BOND,
                start_date="2020-02-01",
                end_date="2020-01-01",
            )
        )

    missing_symbol_market = {"A": market["A"], BOND: market[BOND]}
    with pytest.raises(ValueError):
        simulate_ma_bond_switch(
            missing_symbol_market,
            MABondSwitchConfig(risk_symbols=("A", "B"), bond_symbol=BOND),
        )


# ---------------------------------------------------------------------------
# 11. Wilder ATR numbers
# ---------------------------------------------------------------------------


def test_true_range_and_wilder_atr_recursion_and_warmup():
    close = pd.Series(
        [100.0] * 15 + [110.0],
        index=pd.bdate_range("2020-01-01", periods=16),
    )
    high = close + 1.0
    low = close - 1.0

    tr = _true_range(high, low, close)
    assert tr.iloc[0] == pytest.approx(2.0)   # first row falls back to high - low
    assert tr.iloc[15] == pytest.approx(11.0)  # |111 - 100|

    atr = _wilder_atr(tr, 14)
    assert atr.iloc[:13].isna().all()          # warmup
    assert atr.iloc[13] == pytest.approx(2.0)  # seed = mean(TR[0:14])
    assert atr.iloc[14] == pytest.approx(2.0)  # (13*2 + 2) / 14
    assert atr.iloc[15] == pytest.approx((13 * 2.0 + 11.0) / 14.0)


def test_wilder_atr_starts_after_leading_nan_history():
    # Late-listed symbol: no true range before position 5.
    tr = pd.Series([np.nan] * 5 + [2.0] * 10)
    atr = _wilder_atr(tr, 5)

    assert atr.iloc[:9].isna().all()  # first all-finite 5-window ends at position 9
    assert atr.iloc[9] == pytest.approx(2.0)
    assert atr.iloc[10] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 12. ATR band: exit only below MA - ATR
# ---------------------------------------------------------------------------


def test_atr_band_prevents_premature_ma_exit_and_exits_below_lower_band():
    n = 60
    dates = pd.bdate_range("2020-01-01", periods=n)
    closes = {symbol: np.full(n, 100.0) for symbol in RISK}
    # RISK1 drops just below its MA5 but stays inside the band.
    closes["RISK1"] = np.concatenate([np.full(20, 100.0), np.full(n - 20, 99.0)])
    # RISK2 drops well below the lower band.
    closes["RISK2"] = np.concatenate([np.full(20, 100.0), np.full(n - 20, 95.0)])
    market = _market(dates, closes, np.full(n, 50.0))

    band = _run(
        market,
        window=5,
        atr_window=5,
        atr_multiple=1.0,
        atr_smoothing="wilder",
        rebalance_day="none",
    )
    plain = _run(market, window=5, rebalance_day="none")

    # Band mode: RISK1 (close 99 > MA5 - ATR5 ~ 97.8) is still held.
    assert band.state_history.loc[dates[21], "RISK1"] == 1
    # Band mode: RISK2 (close 95 < MA5 - ATR5 ~ 96.2) escaped.
    assert band.state_history.loc[dates[21], "RISK2"] == 0
    # Plain single-threshold MA exits both.
    assert plain.state_history.loc[dates[21], "RISK1"] == 0
    assert plain.state_history.loc[dates[21], "RISK2"] == 0


# ---------------------------------------------------------------------------
# 13. ATR band: re-entry only above MA + ATR
# ---------------------------------------------------------------------------


def test_atr_band_entry_requires_upper_band():
    n = 40
    dates = pd.bdate_range("2020-01-01", periods=n)
    closes = {symbol: np.full(n, 100.0) for symbol in RISK}
    closes["RISK1"] = np.concatenate(
        [
            np.full(10, 100.0),   # 0-9: steady
            np.full(5, 80.0),     # 10-14: crash (exit signal on 10, execute 11)
            np.array([85.0]),     # 15: bounce, still inside upper band
            np.full(n - 16, 90.0),  # 16+: above the upper band
        ]
    )
    market = _market(dates, closes, np.full(n, 50.0))

    result = _run(
        market,
        window=5,
        atr_window=5,
        atr_multiple=1.0,
        atr_smoothing="wilder",
        rebalance_day="none",
    )

    assert result.state_history.loc[dates[11], "RISK1"] == 0
    # close 85 at t=15: 85 < MA5 + ATR5 (~85.05), no re-entry on t+1=16.
    assert result.state_history.loc[dates[16], "RISK1"] == 0
    # close 90 at t=16: above upper band, re-entry executes on t+1=17.
    assert result.state_history.loc[dates[17], "RISK1"] == 1

    entries = result.trades[
        (result.trades["symbol"] == "RISK1")
        & (result.trades["reason"] == "ma_entry")
    ]
    assert len(entries) == 1
    assert entries.iloc[0]["signal_date"] == dates[16]
    assert entries.iloc[0]["date"] == dates[17]


# ---------------------------------------------------------------------------
# 14. atr_multiple=0 reproduces the plain MA engine
# ---------------------------------------------------------------------------


def test_zero_atr_multiple_equals_plain_ma():
    n = 60
    dates = pd.bdate_range("2020-01-01", periods=n)
    closes = {symbol: np.full(n, 100.0) for symbol in RISK}
    closes["RISK1"] = np.concatenate([np.full(20, 100.0), np.full(n - 20, 90.0)])
    closes["RISK2"] = np.concatenate([np.full(20, 100.0), np.full(n - 20, 120.0)])
    market = _market(dates, closes, np.full(n, 50.0))

    plain = _run(market, window=5, rebalance_day="none")
    zero = _run(
        market,
        window=5,
        atr_window=5,
        atr_multiple=0.0,
        atr_smoothing="wilder",
        rebalance_day="none",
    )

    pd.testing.assert_series_equal(plain.equity_curve["value"], zero.equity_curve["value"])
    pd.testing.assert_series_equal(plain.state_history["RISK1"], zero.state_history["RISK1"])
    assert len(plain.trades) == len(zero.trades)


# ---------------------------------------------------------------------------
# 15. ATR configuration / input validation
# ---------------------------------------------------------------------------


def test_atr_config_and_input_validation():
    dates = pd.bdate_range("2020-01-06", periods=10)
    market = {
        "A": _frame(dates, np.full(10, 100.0)),
        BOND: _frame(dates, np.full(10, 50.0)),
    }

    def _simulate(config: MABondSwitchConfig) -> MABondSwitchResult:
        return simulate_ma_bond_switch(market, config)

    with pytest.raises(ValueError):
        _simulate(
            MABondSwitchConfig(risk_symbols=("A",), bond_symbol=BOND, atr_window=0)
        )
    with pytest.raises(ValueError):
        _simulate(
            MABondSwitchConfig(
                risk_symbols=("A",),
                bond_symbol=BOND,
                atr_window=5,
                atr_smoothing="ema",
            )
        )
    with pytest.raises(ValueError):
        _simulate(
            MABondSwitchConfig(
                risk_symbols=("A",),
                bond_symbol=BOND,
                atr_window=5,
                atr_multiple=-0.5,
            )
        )

    # ATR mode needs high/low columns.
    no_high_low = {
        "A": pd.DataFrame({"open": [100.0] * 10, "close": [100.0] * 10}, index=dates),
        BOND: _frame(dates, np.full(10, 50.0)),
    }
    with pytest.raises(ValueError):
        simulate_ma_bond_switch(
            no_high_low,
            MABondSwitchConfig(risk_symbols=("A",), bond_symbol=BOND, atr_window=5),
        )
