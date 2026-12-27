"""Small residual positions must remain actionable after offsetting large books."""

from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations
from math import exp, fsum, inf, isfinite, nextafter, pi, sqrt, ulp
from numbers import Integral

import numpy as np
import pytest

from quant_pricing.exceptions import InputValidationError
from quant_pricing.market import OptionContract, Portfolio, Position, Underlying
from quant_pricing.risk import (
    Exposure,
    RiskInputs,
    RiskLimits,
    RiskScenario,
    Trade,
    advanced_greeks,
    attribute_pnl,
    check_limits,
    scenario_portfolio,
    value_portfolio,
)
from test_conditioned_risk import _reference

NOW = datetime(2026, 1, 2, tzinfo=timezone.utc)
USD = Underlying("ABC", "USD")
EUR = Underlying("DEF", "EUR")
DECIMAL_PI = Decimal(
    "3.141592653589793238462643383279502884197169399375105820974944592307816406286"
)


def _contract() -> OptionContract:
    return OptionContract(
        "ABC-C100",
        USD,
        "call",
        100.0,
        NOW + timedelta(days=365),
        "european",
        "cash",
        10.0,
        "USD",
        "USD",
        "per_unit",
    )


def _decimal_exposure(rows):
    with localcontext() as context:
        context.prec = 2500
        totals = {field.name: Decimal(0) for field in fields(Exposure)}
        powers = {
            "delta": 1,
            "gamma": 2,
            "vanna": 1,
            "charm": 1,
            "speed": 3,
            "color": 2,
        }
        for row in rows:
            contracts = row.position.contracts
            quantity = (
                Decimal(int(contracts))
                if isinstance(contracts, Integral)
                else Decimal.from_float(float(contracts))
            )
            units = quantity * Decimal.from_float(
                float(row.position.contract.multiplier)
            )
            spot = Decimal.from_float(float(row.spot))
            for name in totals:
                if name == "gross_contracts":
                    contribution = abs(quantity)
                elif name == "gross_notional":
                    contribution = abs(units) * spot
                else:
                    greek_name = "price" if name == "value" else name
                    contribution = (
                        units
                        * spot ** powers.get(name, 0)
                        * Decimal.from_float(getattr(row.greeks, greek_name))
                    )
                totals[name] += contribution
        return Exposure(**{name: float(value) for name, value in totals.items()})


@pytest.mark.parametrize("quantities", tuple(permutations((1.0, 2.0, -3.0))))
@pytest.mark.parametrize("spot", (100.0, float(2**53 + 2)))
def test_flat_resolved_rows_cancel_before_exposure_rounding(quantities, spot):
    contract = replace(_contract(), strike=1.0, multiplier=1.0)
    positions = tuple(Position(contract, quantity) for quantity in quantities)
    report = value_portfolio(Portfolio(positions), NOW, {USD: RiskInputs(spot, 0.2)})
    assert tuple(row.position for row in report.positions) == positions
    expected = _decimal_exposure(report.positions)
    assert expected.gross_contracts == 6.0
    assert expected.gross_notional == 6.0 * spot
    for field in fields(Exposure):
        if not field.name.startswith("gross_"):
            assert getattr(expected, field.name) == 0.0
    for groups in (
        report.totals,
        report.by_underlying,
        report.by_expiry,
        report.by_strike,
        report.by_vol_bucket,
    ):
        assert tuple(groups.values()) == (expected,)
    assert (
        check_limits(
            report,
            RiskLimits(max_position=0.0, max_delta=0.0, max_gamma=0.0, max_vega=0.0),
        )
        == ()
    )


@pytest.mark.parametrize(
    "quantities",
    (
        (1e308, 1e308, 1.0, -1e308, -1e308),
        (-1e308, -1e308, 1.0, 1e308, 1e308),
    ),
)
def test_overflowing_partial_sums_retain_a_unit_residual(quantities):
    contract = replace(_contract(), strike=1.0, multiplier=1.0)
    report = value_portfolio(
        Portfolio(tuple(Position(contract, value) for value in quantities)),
        NOW,
        {USD: RiskInputs(1.0, 4.0)},
    )
    expected = _decimal_exposure(report.positions)
    for groups in (
        report.totals,
        report.by_underlying,
        report.by_expiry,
        report.by_strike,
        report.by_vol_bucket,
    ):
        assert tuple(groups.values()) == (expected,)
    assert expected.delta == report.positions[2].greeks.delta
    assert expected.gross_contracts == expected.gross_notional == inf
    breaches = check_limits(
        report, RiskLimits(max_position=0.5, max_delta=expected.delta / 2)
    )
    assert [(breach.metric, breach.actual) for breach in breaches] == [
        ("position", 1.0),
        ("delta", expected.delta),
    ]


@pytest.mark.parametrize("spot", (1e110, 1e160))
def test_position_spot_powers_do_not_overflow_representable_exposures(spot):
    contract = replace(_contract(), strike=spot, multiplier=1.0)
    report = value_portfolio(
        Portfolio((Position(contract, 1.0 / spot),)),
        NOW,
        {USD: RiskInputs(spot, 0.2)},
    )
    expected = _decimal_exposure(report.positions)
    assert report.positions[0].exposure == expected
    assert report.totals["USD"] == expected
    assert expected.gamma > 0.0
    assert expected.color > 0.0
    assert all(isfinite(getattr(expected, field.name)) for field in fields(Exposure))


@pytest.mark.parametrize("fees", (0.0, 0.25))
@pytest.mark.parametrize(
    "quantities,spot,volatility",
    (
        ((2.0**54, 1.0, -(2.0**54)), 100.0, 0.2),
        ((1.0, 2.0, -3.0), 100.0, 0.2),
        ((1e308, 1e308, 1.0, -1e308, -1e308), 1.0, 4.0),
    ),
)
def test_unchanged_mark_executions_cannot_create_trading_profit(
    quantities, spot, volatility, fees
):
    contract = replace(_contract(), strike=spot, multiplier=1.0)
    inputs = {USD: RiskInputs(spot, volatility)}
    mark = advanced_greeks("call", spot, spot, 1.0, 0.0, volatility).price
    trades = tuple(Trade(contract, quantity, mark, fees) for quantity in quantities)
    pnl = attribute_pnl(Portfolio(()), NOW, NOW, {}, inputs, trades=trades)["USD"]
    with localcontext() as context:
        context.prec = 2500
        quantity = sum(map(Decimal.from_float, quantities), Decimal(0))
        cost = quantity * Decimal.from_float(mark)
        total_fees = len(trades) * Decimal.from_float(fees)
        assert pnl.final_value == float(cost)
        assert pnl.trade_cash == float(-cost - total_fees)
        assert pnl.trades == pnl.total_pnl == float(-total_fees)
        for trade in trades:
            execution = -Decimal.from_float(trade.contracts) * Decimal.from_float(
                mark
            ) - Decimal.from_float(fees)
            assert trade.cash == float(execution)
    assert pnl.initial_value == pnl.carry_cash == pnl.residual == 0.0
    assert (pnl.delta, pnl.gamma, pnl.vega, pnl.theta, pnl.carry) == (0.0,) * 5


@pytest.mark.parametrize("scalar", (int, np.int64))
@pytest.mark.parametrize("residual", (-1, 0, 1))
def test_integral_contract_counts_net_without_binary64_conversion(scalar, residual):
    contract = _contract()
    quantities = tuple(scalar(value) for value in (2**53, 1, -(2**53 + 1) + residual))
    inputs = {USD: RiskInputs(100.0, 0.2)}
    portfolio = Portfolio(tuple(Position(contract, value) for value in quantities))
    report = value_portfolio(portfolio, NOW, inputs)
    expected = _decimal_exposure(report.positions)
    for row in report.positions:
        assert row.exposure == _decimal_exposure((row,))
    for groups in (
        report.totals,
        report.by_underlying,
        report.by_expiry,
        report.by_strike,
        report.by_vol_bucket,
    ):
        assert tuple(groups.values()) == (expected,)
    unit = value_portfolio(
        Portfolio((Position(contract, residual),)), NOW, inputs
    ).totals["USD"]
    for field in fields(Exposure):
        if not field.name.startswith("gross_"):
            assert getattr(expected, field.name) == getattr(unit, field.name)
    gross = sum(abs(int(value)) for value in quantities)
    assert expected.gross_contracts == float(gross)
    assert expected.gross_notional == float(gross * 10 * 100)
    breaches = check_limits(report, RiskLimits(max_position=0.0))
    assert [(breach.metric, breach.actual) for breach in breaches] == (
        [("position", 1.0)] if residual else []
    )
    assert check_limits(report, RiskLimits(max_position=abs(residual))) == ()
    if residual == 0:
        assert (
            check_limits(report, RiskLimits(max_delta=0.0, max_gamma=0.0, max_vega=0.0))
            == ()
        )

    mark = report.positions[0].greeks.price
    trades = tuple(Trade(contract, value, mark, 0.25) for value in quantities)
    pnl = attribute_pnl(Portfolio(()), NOW, NOW, {}, inputs, trades=trades)["USD"]
    with localcontext() as context:
        context.prec = 200
        value = Decimal(residual) * 10 * Decimal.from_float(mark)
        assert pnl.final_value == float(value)
        assert pnl.trade_cash == float(-value - Decimal("0.75"))
        for trade in trades:
            cost = Decimal(int(trade.contracts)) * 10 * Decimal.from_float(mark)
            assert trade.cash == float(-cost - Decimal("0.25"))
    assert pnl.trades == pnl.total_pnl == -0.75
    assert pnl.initial_value == pnl.residual == 0.0


def test_fraction_contracts_and_execution_factors_remain_exact():
    contract = replace(_contract(), multiplier=Fraction(1, 3))
    quantities = (Fraction(2**53 + 1, 3), -Fraction(2**53, 3))
    inputs = {USD: RiskInputs(100.0, 0.2)}
    report = value_portfolio(
        Portfolio(tuple(Position(contract, value) for value in quantities)),
        NOW,
        inputs,
    )
    units = Fraction(1, 9)
    mark = Fraction.from_float(report.positions[0].greeks.price)
    assert report.totals["USD"].value == float(units * mark)
    assert report.totals["USD"].gross_contracts == float(sum(map(abs, quantities)))
    assert report.totals["USD"].gross_notional == float(
        sum(map(abs, quantities)) * Fraction(100, 3)
    )
    breaches = check_limits(report, RiskLimits(max_position=0.25))
    assert [(breach.metric, breach.actual) for breach in breaches] == [
        ("position", float(Fraction(1, 3)))
    ]
    trades = tuple(
        Trade(contract, quantity, Fraction(1, 3), Fraction(1, 7))
        for quantity in quantities
    )
    pnl = attribute_pnl(Portfolio(()), NOW, NOW, {}, inputs, trades=trades)["USD"]
    cash = -Fraction(1, 27) - Fraction(2, 7)
    for trade in trades:
        assert trade.cash == float(-trade.contracts / 9 - Fraction(1, 7))
    assert pnl.final_value == float(units * mark)
    assert pnl.trade_cash == float(cash)
    assert pnl.trades == pnl.total_pnl == float(units * mark + cash)
    assert pnl.residual == 0.0


def test_trade_pnl_preserves_distinct_resolved_marks_and_execution_prices():
    class RecordingSmile:
        def __init__(self):
            self.calls = []

        def volatility(self, log_moneyness, time_to_expiry):
            self.calls.append((log_moneyness, time_to_expiry))
            return (0.2, 0.3, 0.25)[len(self.calls) - 1]

    contract = replace(_contract(), multiplier=1.0)
    source = RecordingSmile()
    quantities = (1.0, 2.0, -3.0)
    marks = tuple(
        advanced_greeks("call", 100.0, 100.0, 1.0, 0.0, volatility).price
        for volatility in (0.2, 0.3, 0.25)
    )
    trades = tuple(
        Trade(contract, quantity, mark + index, 0.25)
        for index, (quantity, mark) in enumerate(zip(quantities, marks, strict=True))
    )
    pnl = attribute_pnl(
        Portfolio(()),
        NOW,
        NOW,
        {},
        {USD: RiskInputs(100.0, source)},
        trades=trades,
    )["USD"]
    assert source.calls == [(0.0, 1.0)] * 3
    with localcontext() as context:
        context.prec = 200
        value = sum(
            (
                Decimal.from_float(quantity) * Decimal.from_float(mark)
                for quantity, mark in zip(quantities, marks, strict=True)
            ),
            Decimal(0),
        )
        execution = sum(
            (
                -Decimal.from_float(trade.contracts) * Decimal.from_float(trade.price)
                - Decimal.from_float(trade.fees)
                for trade in trades
            ),
            Decimal(0),
        )
        assert pnl.final_value == float(value)
        assert pnl.trade_cash == float(execution)
        assert pnl.trades == pnl.total_pnl == float(value + execution)
    assert pnl.initial_value == pnl.residual == 0.0


@pytest.mark.parametrize(
    "quantities",
    ((1.0, 2.0, -3.0), (2.0**54, 1.0, -(2.0**54))),
)
def test_pnl_components_net_positions_before_rounding(quantities):
    contract = replace(_contract(), multiplier=1.0)
    start_inputs = {USD: RiskInputs(100.0, 0.2, 0.03)}
    end_inputs = {USD: RiskInputs(103.0, 0.23, 0.03)}
    end = NOW + timedelta(days=7)
    pnl = attribute_pnl(
        Portfolio(tuple(Position(contract, quantity) for quantity in quantities)),
        NOW,
        end,
        start_inputs,
        end_inputs,
        carry_cash={"USD": 0.25},
    )["USD"]
    before = advanced_greeks("call", 100.0, 100.0, 1.0, 0.03, 0.2)
    after = advanced_greeks("call", 103.0, 100.0, 358 / 365, 0.03, 0.23)
    with localcontext() as context:
        context.prec = 2500
        quantity = sum(map(Decimal.from_float, quantities), Decimal(0))
        dt = Decimal.from_float(7 / 365)
        dv = Decimal.from_float(0.23) - Decimal.from_float(0.2)
        initial = quantity * Decimal.from_float(before.price)
        final = quantity * Decimal.from_float(after.price)
        delta = quantity * Decimal.from_float(before.delta) * 3
        gamma = quantity * Decimal.from_float(before.gamma) * 9 / 2
        vega = quantity * Decimal.from_float(before.vega) * dv
        theta = (
            -quantity
            * Decimal.from_float(before.gamma)
            * 100**2
            * Decimal.from_float(0.2) ** 2
            * dt
            / 2
        )
        carry = (
            quantity * Decimal.from_float(before.theta) * dt - theta + Decimal("0.25")
        )
        total = final - initial + Decimal("0.25")
        expected = {
            "initial_value": initial,
            "final_value": final,
            "trade_cash": Decimal(0),
            "carry_cash": Decimal("0.25"),
            "total_pnl": total,
            "delta": delta,
            "gamma": gamma,
            "vega": vega,
            "theta": theta,
            "carry": carry,
            "trades": Decimal(0),
            "residual": total - delta - gamma - vega - theta - carry,
        }
        for name, value in expected.items():
            assert getattr(pnl, name) == float(value)


@pytest.mark.parametrize("quantities", tuple(permutations((2.0**54, 1.0, -(2.0**54)))))
@pytest.mark.parametrize("sign", (-1.0, 1.0))
def test_residual_risks_trigger_limits_in_every_position_order(quantities, sign):
    contract = _contract()
    inputs = {USD: RiskInputs(100.0, 0.25, 0.03, 0.01)}
    report = value_portfolio(
        Portfolio(tuple(Position(contract, sign * value) for value in quantities)),
        NOW,
        inputs,
        vol_buckets=(0.2, 0.3),
    )
    residual = value_portfolio(
        Portfolio((Position(contract, sign),)),
        NOW,
        inputs,
    ).totals["USD"]
    groups = (
        report.totals["USD"],
        report.by_underlying[USD],
        report.by_expiry[("USD", contract.expiry)],
        report.by_strike[("USD", USD, 100.0)],
        report.by_vol_bucket[("USD", 1)],
    )
    for exposure in groups:
        for field in fields(Exposure):
            if not field.name.startswith("gross_"):
                assert getattr(exposure, field.name) == getattr(residual, field.name)
        assert exposure.gross_contracts == fsum(abs(value) for value in quantities)
        assert exposure.gross_notional == fsum(
            abs(value) * contract.multiplier * 100.0 for value in quantities
        )
    breaches = check_limits(
        report,
        RiskLimits(
            max_position=0.5,
            max_delta=abs(residual.delta) / 2,
            max_gamma=abs(residual.gamma) / 2,
            max_vega=abs(residual.vega) / 2,
        ),
    )
    assert [breach.metric for breach in breaches] == [
        "position",
        "delta",
        "gamma",
        "vega",
    ]
    assert [breach.actual for breach in breaches] == [
        1.0,
        abs(residual.delta),
        abs(residual.gamma),
        abs(residual.vega),
    ]
    assert (
        check_limits(
            report,
            RiskLimits(
                max_position=1.0,
                max_delta=abs(residual.delta),
                max_gamma=abs(residual.gamma),
                max_vega=abs(residual.vega),
            ),
        )
        == ()
    )


def test_flat_book_does_not_create_a_phantom_limit_breach():
    contract = _contract()
    report = value_portfolio(
        Portfolio(
            tuple(
                Position(contract, value) for value in (1.0, 2.0**54, -(2.0**54), -1.0)
            )
        ),
        NOW,
        {USD: RiskInputs(100.0, 0.25)},
    )
    assert (
        check_limits(
            report,
            RiskLimits(max_position=0.0, max_delta=0.0, max_gamma=0.0, max_vega=0.0),
        )
        == ()
    )
    assert report.totals["USD"].value == 0.0
    breaches = check_limits(report, RiskLimits(max_notional=0.0))
    assert [breach.metric for breach in breaches] == ["gross_notional"]


def test_currency_and_group_order_survive_large_offsetting_positions():
    dollar = _contract()
    euro = replace(
        dollar,
        symbol="DEF-C100",
        underlying=EUR,
        quote_currency="EUR",
        settlement_currency="EUR",
    )
    positions = tuple(
        position
        for quantity in (2.0**54, 1.0, -(2.0**54))
        for position in (Position(euro, -quantity), Position(dollar, quantity))
    )
    report = value_portfolio(
        Portfolio(positions),
        NOW,
        {USD: RiskInputs(100.0, 0.25), EUR: RiskInputs(100.0, 0.25)},
    )
    assert tuple(report.totals) == ("EUR", "USD")
    assert tuple(report.by_underlying) == (EUR, USD)
    assert tuple(report.by_expiry) == (("EUR", euro.expiry), ("USD", dollar.expiry))
    assert tuple(report.by_strike) == (("EUR", EUR, 100.0), ("USD", USD, 100.0))
    assert tuple(report.by_vol_bucket) == (("EUR", 0), ("USD", 0))
    breaches = check_limits(report, RiskLimits(max_position=0.0, max_delta=0.0))
    assert [(breach.metric, breach.scope) for breach in breaches] == [
        ("position", "DEF-C100 (EUR)"),
        ("position", "ABC-C100 (USD)"),
        ("delta", "EUR"),
        ("delta", "USD"),
    ]
    assert report.totals["EUR"].delta == -report.totals["USD"].delta
    assert report.totals["USD"].delta > 0.0


def test_finite_net_survives_overflowing_partial_sums():
    contract = replace(_contract(), strike=1.0, multiplier=1.0)
    inputs = {USD: RiskInputs(1.0, 4.0)}
    report = value_portfolio(
        Portfolio(tuple(Position(contract, value) for value in (1e308, 1e308, -1e308))),
        NOW,
        inputs,
    )
    residual = value_portfolio(
        Portfolio((Position(contract, 1e308),)),
        NOW,
        inputs,
    ).totals["USD"]
    for field in fields(Exposure):
        if not field.name.startswith("gross_"):
            assert getattr(report.totals["USD"], field.name) == getattr(
                residual, field.name
            )
    assert report.totals["USD"].gross_notional == inf
    assert report.totals["USD"].gross_contracts == inf
    assert (
        check_limits(report, RiskLimits(max_position=1e308, max_delta=residual.delta))
        == ()
    )
    breaches = check_limits(report, RiskLimits(max_position=9e307))
    assert [(breach.metric, breach.actual) for breach in breaches] == [
        ("position", 1e308)
    ]


def test_scenario_uses_resolved_forward_distance_without_netting_source_calls():
    class RecordingSmile:
        def __init__(self):
            self.calls = []

        def volatility(self, log_moneyness, time_to_expiry):
            self.calls.append((log_moneyness, time_to_expiry))
            return 0.2 + 0.01 * len(self.calls)

    contract = replace(_contract(), strike=256.0)
    spot = nextafter(256.0, 0.0)
    source = RecordingSmile()
    report = scenario_portfolio(
        Portfolio((Position(contract, 1.0), Position(contract, -1.0))),
        NOW,
        {USD: RiskInputs(spot, source, 0.03125, 0.03125)},
        RiskScenario(skew_shift=1e14),
    )
    with localcontext() as context:
        context.prec = 200
        expected_k = float((Decimal(256) / Decimal.from_float(spot)).ln())
    assert source.calls == [(expected_k, 1.0), (expected_k, 1.0)]
    for index, row in enumerate(report.positions, start=1):
        expected_volatility = 0.2 + 0.01 * index + 1e14 * expected_k
        assert row.volatility == expected_volatility
        expected = advanced_greeks(
            "call", spot, 256.0, 1.0, 0.03125, expected_volatility, 0.03125
        )
        assert row.greeks == expected
    assert report.totals["USD"].value < 0.0
    assert report.totals["USD"] == _decimal_exposure(report.positions)
    assert check_limits(report, RiskLimits(max_position=0.0)) == ()


@pytest.mark.parametrize("sign", (-1, 1))
def test_opposing_carry_scenario_preserves_tail_value_and_signed_limit(sign):
    class OrderedSmile:
        def __init__(self):
            self.calls = []

        def volatility(self, log_moneyness, time_to_expiry):
            self.calls.append((log_moneyness, time_to_expiry))
            return (2.2e-6, 2.21e-6, 2.2e-6)[len(self.calls) - 1]

    contract = replace(_contract(), multiplier=1e120)
    quantities = tuple(sign * value for value in (2**54, -1, -(2**54)))
    positions = tuple(Position(contract, quantity) for quantity in quantities)
    source = OrderedSmile()
    scenario = RiskScenario(
        spot_return=-0.125,
        rate_shift=0.03125,
        elapsed_years=0.5,
        volatility_shift=1e-8,
        skew_shift=1e-3,
        curvature_shift=0.02,
    )
    market = RiskInputs(80.0, source, 0.7132785457551782, 0.03125)
    spot, time = 70.0, 0.5
    rate = market.rate + scenario.rate_shift
    with localcontext() as context:
        context.prec = 220
        s, t, r, q = map(Decimal.from_float, (spot, time, rate, market.dividend_yield))
        x = (s / 100).ln() + (r - q) * t
        expected_k = float(-x)
        references = []
        for base in (2.2e-6, 2.21e-6, 2.2e-6):
            volatility = base + (
                scenario.volatility_shift
                + scenario.skew_shift * expected_k
                + 0.5 * scenario.curvature_shift * expected_k * expected_k
            )
            reference = _reference(
                "call",
                (spot, 100.0, time, rate, volatility, market.dividend_yield),
            )
            references.append((reference["price"], reference["gamma"]))
        units = Decimal(-sign) * Decimal.from_float(contract.multiplier)
        expected_value = float(units * references[1][0])
        expected_gamma = float(units * s * s * references[1][1])

    report = scenario_portfolio(Portfolio(positions), NOW, {USD: market}, scenario)
    assert tuple(row.position for row in report.positions) == positions
    assert len(source.calls) == 3
    for observed_k, observed_time in source.calls:
        assert abs(observed_k - expected_k) <= 4 * ulp(expected_k)
        assert observed_time == time
    # Full repricing is checked against exact binary-input Decimal prices and
    # density risks at the shocked S, r, T and nonzero q, not a production mark.
    for row, (price, gamma) in zip(report.positions, references, strict=True):
        for actual, reference in ((row.greeks.price, price), (row.greeks.gamma, gamma)):
            target = float(reference)
            assert target > 0.0
            assert abs(actual - target) <= 2e-11 * target + 8 * ulp(target)
    expected = _decimal_exposure(report.positions)
    for groups in (
        report.totals,
        report.by_underlying,
        report.by_expiry,
        report.by_strike,
        report.by_vol_bucket,
    ):
        assert tuple(groups.values()) == (expected,)
    # Equal outer marks cancel exactly despite their huge signed quantities;
    # the middle source observation leaves a genuinely signed economic residual.
    assert report.totals["USD"].value == (
        -sign * contract.multiplier * report.positions[1].greeks.price
    )
    for actual, target in (
        (expected.value, expected_value),
        (expected.gamma, expected_gamma),
    ):
        assert abs(actual - target) <= 2e-11 * abs(target) + 8 * ulp(target)
    breaches = check_limits(
        report,
        RiskLimits(max_position=0.5, max_gamma=abs(expected_gamma) * (1 - 1e-10)),
    )
    assert [(breach.metric, breach.actual) for breach in breaches] == [
        ("position", 1.0),
        ("gamma", abs(expected.gamma)),
    ]
    assert (
        check_limits(
            report,
            RiskLimits(max_position=1.0, max_gamma=abs(expected_gamma) * (1 + 1e-10)),
        )
        == ()
    )


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("carry", (0.0, 0.03))
def test_tiny_at_money_volga_keeps_its_nonzero_volatility_order(kind, carry):
    volatility = 1e-180
    risks = advanced_greeks(kind, 100.0, 100.0, 1.0, carry, volatility, carry)
    expected = -100.0 * exp(-carry) / sqrt(2.0 * pi) / 4.0 * volatility
    assert risks.volga == pytest.approx(expected, rel=1e-13, abs=0.0)
    assert risks.vanna == pytest.approx(exp(-carry) / sqrt(2.0 * pi) / 2.0)
    assert all(isfinite(getattr(risks, field.name)) for field in fields(risks))


@pytest.mark.parametrize("spot", (nextafter(256.0, 0.0), nextafter(256.0, inf)))
@pytest.mark.parametrize("kind", ("call", "put"))
def test_tiny_diffusion_off_money_has_no_phantom_density_risks(spot, kind):
    risks = advanced_greeks(kind, spot, 256.0, 1.0, 0.03, 1e-180, 0.03)
    assert (risks.vanna, risks.volga, risks.speed, risks.color) == (0.0,) * 4
    assert risks.charm == 0.03 * risks.delta


@pytest.mark.parametrize("metric", ("speed", "charm"))
@pytest.mark.parametrize("direction", (0.0, inf))
def test_higher_risk_zero_neighbors_keep_their_summand_scale(metric, direction):
    time, rate, volatility = 0.83, 0.03, 0.2
    exponent = (
        -(rate + 1.5 * volatility * volatility) * time
        if metric == "speed"
        else (rate + 0.5 * volatility * volatility) * time
    )
    spot = nextafter(100.0 * exp(exponent), direction)
    risks = advanced_greeks("call", spot, 100.0, time, rate, volatility)
    with localcontext() as context:
        context.prec = 100
        s, t, r, v = map(Decimal.from_float, (spot, time, rate, volatility))
        width = v * t.sqrt()
        d1 = (s / 100).ln() / width + r * t / width + width / 2
        density = (-d1 * d1 / 2).exp() / (2 * DECIMAL_PI).sqrt()
        if metric == "speed":
            coefficient = -density / (s * s * width)
            expected = coefficient * (1 + d1 / width)
            scale = abs(coefficient) * (1 + abs(d1 / width))
        else:
            drift = r + v * v / 2
            expected = -density * (drift / width - d1 / (2 * t))
            scale = density * (abs(drift / width) + abs(d1 / (2 * t)))
        observed = Decimal.from_float(getattr(risks, metric))
        budget = (
            Decimal("5e-11") * abs(expected)
            + 64 * Decimal.from_float(2.0**-52) * scale
            + 8 * Decimal.from_float(ulp(float(expected)))
        )
        assert abs(observed - expected) <= budget


@pytest.mark.parametrize("scalar", (float, np.float64))
def test_computed_zero_width_is_still_an_explicit_range_failure(scalar):
    with pytest.raises(InputValidationError):
        advanced_greeks(
            "call",
            scalar(100.0),
            scalar(100.0),
            scalar(1e-300),
            scalar(0.0),
            scalar(1e-200),
        )


@pytest.mark.parametrize("scalar", (np.float64, np.float32, np.int64))
def test_supported_numpy_scalars_retain_python_risks(scalar):
    inputs = (100, 100, 1, 0, 1, 0)
    assert advanced_greeks("call", *(scalar(value) for value in inputs)) == (
        advanced_greeks("call", *inputs)
    )


@pytest.mark.parametrize(
    "first,carry,volatility", ((40.0, 0.0, 1e-180), (-40.0, -200.0, 0.2))
)
def test_discounted_tail_risks_survive_density_and_polynomial_scaling(
    first, carry, volatility
):
    if carry == 0.0:
        spot = strike = 1.0
        rate = first * volatility
    else:
        spot = 1.0
        strike = exp(-first * volatility + 0.5 * volatility * volatility)
        rate = carry
    actual = advanced_greeks("call", spot, strike, 1.0, rate, volatility, carry)
    with localcontext() as context:
        context.prec = 100
        s, k, r, v, q = map(Decimal.from_float, (spot, strike, rate, volatility, carry))
        d1 = (s / k).ln() / v + (r - q) / v + v / 2
        d2 = d1 - v
        density = (-q - d1 * d1 / 2).exp() / (2 * DECIMAL_PI).sqrt()
        expected = {
            "vanna": -density * d2 / v,
            "volga": s * density * d1 * d2 / v,
            "speed": -density / (s * s * v) * (1 + d1 / v),
        }
        for name, value in expected.items():
            observed = Decimal.from_float(getattr(actual, name))
            assert abs(observed - value) <= (
                Decimal("1e-11") * abs(value)
                + 8 * Decimal.from_float(ulp(float(value)))
            )
