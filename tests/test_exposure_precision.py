"""Exposure products and grouped rounding agree with independent rational sums."""

from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from math import inf
from numbers import Integral

import numpy as np
import pytest

from quant_pricing.exceptions import InputValidationError
from quant_pricing.market import OptionContract, Portfolio, Position, Underlying
from quant_pricing.risk import (
    Exposure,
    PositionRisk,
    RiskGreeks,
    RiskInputs,
    RiskLimits,
    Trade,
    _exposure_terms,
    _rounded_exposure,
    _sum_exposures,
    attribute_pnl,
    check_limits,
    value_portfolio,
)

NOW = datetime(2026, 1, 2, tzinfo=timezone.utc)
UNDERLYING = Underlying("ABC", "USD")


def _contract(multiplier=0.1):
    return OptionContract(
        "ABC-C100",
        UNDERLYING,
        "call",
        100.0,
        NOW + timedelta(days=365),
        "european",
        "cash",
        multiplier,
        "USD",
        "USD",
        "per_unit",
    )


def _fraction(value):
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, Fraction):
        return value
    return Fraction.from_float(float(value))


def _float(value):
    try:
        return float(value)
    except OverflowError:
        return inf if value > 0 else -inf


def _terms(position, spot, greeks):
    quantity = _fraction(position.contracts)
    units = quantity * _fraction(position.contract.multiplier)
    spot = _fraction(spot)
    powers = {"delta": 1, "gamma": 2, "vanna": 1, "charm": 1, "speed": 3, "color": 2}
    result = []
    for field in fields(Exposure):
        name = field.name
        if name == "gross_contracts":
            result.append(abs(quantity))
        elif name == "gross_notional":
            result.append(abs(units) * spot)
        else:
            greek = getattr(greeks, "price" if name == "value" else name)
            result.append(units * spot ** powers.get(name, 0) * _fraction(greek))
    return tuple(result)


def _expected(rows):
    terms = tuple(_terms(row.position, row.spot, row.greeks) for row in rows)
    return Exposure(
        *(_float(sum(column, Fraction())) for column in zip(*terms, strict=True))
    )


def _assert_exact(actual, expected):
    for field in fields(Exposure):
        value = getattr(actual, field.name)
        assert type(value) is float
        assert value.hex() == getattr(expected, field.name).hex(), field.name


@pytest.mark.parametrize(
    "quantity,multiplier,spot,greek",
    (
        (2**53 + 1, 2.0**-53, 1.0, 1.0),
        (2**53 + 3, 2.0**-53, 1.0, 1.0),
        (1, 0.5, 1.0, 2.0**-1074),
        (-1, 0.5, 1.0, 2.0**-1074),
        (3, 0.5, 1.0, 2.0**-1074),
        (1e308, 1.0, 2.0, 2.0**-1022),
        (1e-300, 0.1, 1e160, -(2.0**-600)),
        (np.int64(2**53 + 1), 0.1, 1.25, -0.3),
        (Fraction(2**55 + 1, 3), Fraction(1, 7), 1.1, -0.3),
        (0.1, np.float32(0.1), np.float32(1.1), -0.3),
    ),
)
def test_exposure_products_round_once_including_ties_and_subnormals(
    quantity, multiplier, spot, greek
):
    position = Position(_contract(multiplier), quantity)
    greeks = RiskGreeks(*(greek for _ in range(11)))
    expected = Exposure(*map(_float, _terms(position, spot, greeks)))
    actual = _rounded_exposure(_exposure_terms(position, spot, greeks))
    _assert_exact(actual, expected)


@pytest.mark.parametrize("quantity", (1e308, -1e308))
@pytest.mark.parametrize("multiplier", (2.0, 10.0))
def test_positions_reject_overflowing_underlying_units(quantity, multiplier):
    with pytest.raises(
        InputValidationError, match=r"^contracts and underlying units must be finite$"
    ):
        Position(_contract(multiplier), quantity)


@pytest.mark.parametrize("greek", (2.0**-1074, -(2.0**-1074)))
def test_signed_subnormal_groups_recover_rounded_away_row_exposures(greek):
    position = Position(_contract(1.0), 0.5)
    greeks = RiskGreeks(*(greek for _ in range(11)))
    terms = _exposure_terms(position, 1.0, greeks)
    exposure = _rounded_exposure(terms)
    row = PositionRisk(position, 1.0, 1.0, 0.2, greeks, exposure, 0)
    _assert_exact(exposure, _expected((row,)))
    grouped = _sum_exposures([(row, terms), (row, terms)])
    _assert_exact(grouped, _expected((row, row)))
    for field in fields(Exposure):
        if field.name not in ("gross_notional", "gross_contracts"):
            assert getattr(exposure, field.name).hex() == (greek * 0.5).hex()
            assert getattr(grouped, field.name).hex() == greek.hex()


@pytest.mark.parametrize("multiplier", (0.1, Fraction(1, 7), np.float32(0.1)))
@pytest.mark.parametrize(
    "quantities",
    (
        (2**55 + 1, -(2**55), 0.1, -0.3, 0.2),
        (2.0**55, 1.0, -(2.0**55), Fraction(1, 10), -0.1),
        (Fraction(2**55 + 1, 3), Fraction(-(2**55), 3), 0.1, -0.3, 0.2),
    ),
)
def test_mixed_exact_rows_preserve_all_group_residuals_and_position_limits(
    multiplier, quantities
):
    contract = _contract(multiplier)
    singleton = replace(contract, symbol="ABC-C105", strike=105.0)
    positions = (
        *(Position(contract, quantity) for quantity in quantities),
        Position(singleton, 0.25),
    )
    report = value_portfolio(
        Portfolio(positions), NOW, {UNDERLYING: RiskInputs(100.1, 0.2)}
    )
    for row in report.positions:
        _assert_exact(row.exposure, _expected((row,)))
    for groups in (
        report.totals,
        report.by_underlying,
        report.by_expiry,
        report.by_vol_bucket,
    ):
        assert len(groups) == 1
        _assert_exact(next(iter(groups.values())), _expected(report.positions))
    assert len(report.by_strike) == 2
    for (_, _, strike), exposure in report.by_strike.items():
        rows = tuple(
            row for row in report.positions if row.position.contract.strike == strike
        )
        _assert_exact(exposure, _expected(rows))
    net = float(sum(map(_fraction, quantities), Fraction()))
    breaches = check_limits(report, RiskLimits(max_position=0.0))
    assert [(breach.metric, breach.actual) for breach in breaches] == [
        ("position", abs(net)),
        ("position", 0.25),
    ]


@pytest.mark.parametrize("multiplier", (0.1, Fraction(1, 7)))
def test_mixed_rational_trade_marks_and_cash_share_the_exposure_rounding(multiplier):
    contract = _contract(multiplier)
    quantities = (2**55 + 1, -(2**55), Fraction(1, 3), 0.1, -0.3, 0.2)
    inputs = {UNDERLYING: RiskInputs(100.1, 0.2)}
    report = value_portfolio(
        Portfolio(tuple(Position(contract, quantity) for quantity in quantities)),
        NOW,
        inputs,
    )
    price = report.positions[0].greeks.price
    trades = tuple(
        Trade(contract, quantity, price, Fraction(1, 11)) for quantity in quantities
    )
    pnl = attribute_pnl(Portfolio(()), NOW, NOW, {}, inputs, trades=trades)["USD"]
    mark = sum(
        (_terms(row.position, row.spot, row.greeks)[0] for row in report.positions),
        Fraction(),
    )
    fees = Fraction(len(trades), 11)
    assert pnl.final_value == report.totals["USD"].value == float(mark)
    assert pnl.trade_cash == float(-mark - fees)
    assert pnl.total_pnl == pnl.trades == float(-fees)
    assert pnl.residual == 0.0
    for trade in trades:
        expected_cash = -_fraction(trade.contracts) * _fraction(multiplier) * _fraction(
            price
        ) - _fraction(trade.fees)
        assert trade.cash == float(expected_cash)


def test_ordered_stateful_volatility_is_resolved_before_exact_netting():
    class OrderedVolatility:
        def __init__(self):
            self.calls = []
            self.values = iter((0.19, 0.2, 0.21))

        def volatility(self, log_moneyness, time_to_expiry):
            self.calls.append((log_moneyness, time_to_expiry))
            return next(self.values)

    source = OrderedVolatility()
    contract = _contract()
    positions = tuple(Position(contract, quantity) for quantity in (2**55, 1, -(2**55)))
    report = value_portfolio(
        Portfolio(positions), NOW, {UNDERLYING: RiskInputs(100.0, source)}
    )
    assert tuple(row.position for row in report.positions) == positions
    assert tuple(row.volatility for row in report.positions) == (0.19, 0.2, 0.21)
    assert source.calls == [(0.0, 1.0)] * 3
    _assert_exact(report.totals["USD"], _expected(report.positions))


@pytest.mark.parametrize(
    "quantities",
    (
        (1e308, -1e308, 1.0),
        (1e308, 1e308, -1e308, -1e308, 1.0),
    ),
)
def test_group_overflow_is_allowed_but_overflowing_rows_fail_before_netting(quantities):
    contract = replace(_contract(1.0), strike=1.0)
    report = value_portfolio(
        Portfolio(tuple(Position(contract, quantity) for quantity in quantities)),
        NOW,
        {UNDERLYING: RiskInputs(1.0, 4.0)},
    )
    for groups in (
        report.totals,
        report.by_underlying,
        report.by_expiry,
        report.by_strike,
        report.by_vol_bucket,
    ):
        assert len(groups) == 1
        _assert_exact(next(iter(groups.values())), _expected(report.positions))
    assert report.totals["USD"].value == report.positions[-1].exposure.value
    assert report.totals["USD"].gross_notional == inf
    breaches = check_limits(report, RiskLimits(max_position=0.0, max_notional=1e308))
    assert [(breach.metric, breach.actual) for breach in breaches] == [
        ("position", 1.0),
        ("gross_notional", inf),
    ]

    class RecordingVolatility:
        def __init__(self):
            self.calls = []

        def volatility(self, log_moneyness, time_to_expiry):
            self.calls.append((log_moneyness, time_to_expiry))
            return 4.0

    source = RecordingVolatility()
    oversized = replace(contract, strike=10.0)
    with pytest.raises(InputValidationError, match=r"^value must be finite$"):
        value_portfolio(
            Portfolio((Position(oversized, 1e308), Position(oversized, -1e308))),
            NOW,
            {UNDERLYING: RiskInputs(10.0, source)},
        )
    assert source.calls == [(0.0, 1.0)]
