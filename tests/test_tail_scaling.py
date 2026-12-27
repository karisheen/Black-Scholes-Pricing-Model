"""Scaled first-order tails and their public risk and hedge consumers."""

import math
import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy import special

from quant_pricing.black_scholes import greeks, price, price_bounds, value_and_greeks
from quant_pricing.exceptions import InputValidationError
from quant_pricing.hedging import (
    HedgeContract,
    HedgeCosts,
    HedgePolicy,
    prepare_market,
    simulate_hedge,
)
from quant_pricing.risk import advanced_greeks
from test_conditioned_risk import _assert_reference, _reference

_PI = Decimal(
    "3.141592653589793238462643383279502884197169399375105820974944592307816406286"
)
_FIELDS = ("delta", "gamma", "vega", "theta", "rho")


def _tail_reference(kind, inputs):
    # The positive-tail continued fraction avoids subtracting a CDF from one.
    # All operations, including input conversion and asset scaling, precede
    # the single final rounding to binary64.
    with localcontext() as context:
        context.prec = 100
        spot, strike, time, rate, volatility, dividend = map(Decimal, inputs)
        normalizer = (2 * _PI).sqrt()
        width = volatility * time.sqrt()
        first = ((spot / strike).ln() + (rate - dividend) * time) / width + width / 2
        second = first - width
        sign = Decimal(1 if kind == "call" else -1)

        def tail(argument):
            assert argument < -30
            positive = -argument
            fraction = Decimal(0)
            for index in reversed(range(1, 120)):
                fraction = Decimal(index) / (positive + fraction)
            return (-positive * positive / 2).exp() / normalizer / (positive + fraction)

        first_probability = tail(sign * first)
        second_probability = tail(sign * second)
        asset = spot * (-dividend * time).exp()
        bond = strike * (-rate * time).exp()
        density = (-first * first / 2).exp() / normalizer
        value = sign * (asset * first_probability - bond * second_probability)
        values = {
            "price": value,
            "delta": sign * (-dividend * time).exp() * first_probability,
            "gamma": (-dividend * time).exp() * density / (spot * width),
            "vega": asset * density * time.sqrt(),
            "theta": -asset * density * volatility / (2 * time.sqrt())
            + sign
            * (dividend * asset * first_probability - rate * bond * second_probability),
            "rho": sign * time * bond * second_probability,
        }
        return {name: float(value) for name, value in values.items()}


@pytest.mark.parametrize("kind, direction", [("call", -1), ("put", 1)])
@pytest.mark.parametrize("distance", [37.8, 40.0, 43.75])
@pytest.mark.parametrize("spot, carry", [(1e90, 0.0), (1.0, -200.0)])
def test_scaled_normal_tails_reach_all_first_order_consumers(
    kind, direction, distance, spot, carry
):
    volatility = 0.2
    strike = spot * math.exp(-direction * distance * volatility + volatility**2 / 2)
    inputs = (spot, strike, 1.0, carry, volatility, carry)
    expected = _tail_reference(kind, inputs)
    direct = greeks(kind, *inputs)
    valuation = value_and_greeks(kind, *inputs)
    risk = advanced_greeks(kind, *inputs)
    for result in (direct, valuation.greeks, risk):
        for name in _FIELDS:
            assert getattr(result, name) == pytest.approx(
                expected[name], rel=2e-11, abs=8 * math.ulp(0.0)
            ), name
    for result in (valuation, risk):
        assert result.price == pytest.approx(
            expected["price"], rel=2e-11, abs=8 * math.ulp(0.0)
        )

    # Include an expiry row, exercising the mixed regular/boundary grid used
    # by hedging rather than just scalar valuation dispatch.
    contract = HedgeContract(
        kind,
        strike,
        1.0,
        volatility,
        rate=carry,
        dividend_yield=carry,
        quantity=1.0,
    )
    market = prepare_market(contract, [[spot], [spot]])
    assert market.deltas[0, 0] == pytest.approx(
        expected["delta"], rel=2e-11, abs=8 * math.ulp(0.0)
    )
    assert market.marks[0, 0] == pytest.approx(
        expected["price"], rel=2e-11, abs=8 * math.ulp(0.0)
    )
    hedge = simulate_hedge(
        contract,
        market,
        HedgePolicy("threshold", threshold=abs(expected["delta"]) / 2),
        HedgeCosts(),
        trace_path=0,
    )
    assert hedge.ledger[0].hedge_trade == pytest.approx(
        -expected["delta"], rel=2e-11, abs=8 * math.ulp(0.0)
    )


@pytest.mark.parametrize("volatility", [0.0, 0.2])
@pytest.mark.parametrize(
    "kind, spot, strike, rate, dividend, expected",
    [
        ("call", 1.0, 1e-30, 0.1, 0.0, -0.1e-30 * math.exp(-0.1)),
        ("call", 1e20, 1.0, 2.0, 0.0, -2 * math.exp(-2)),
        ("call", 1e308, 1.0, 2.0, 0.0, -2 * math.exp(-2)),
        ("put", 1.0, 1e308, 0.0, 2.0, -2 * math.exp(-2)),
    ],
)
def test_deep_itm_theta_keeps_the_small_discounted_leg(
    kind, spot, strike, rate, dividend, expected, volatility
):
    inputs = (spot, strike, 1.0, rate, volatility, dividend)
    with np.errstate(over="raise", invalid="raise"):
        direct = greeks(kind, *inputs)
        valuation = value_and_greeks(kind, *inputs)
        mixed = greeks(
            kind, spot, strike, np.array([1.0, 0.0]), rate, volatility, dividend
        )
        contract = HedgeContract(
            kind, strike, 1.0, volatility, rate=rate, dividend_yield=dividend
        )
        market = prepare_market(contract, [[spot], [spot]])
        if volatility:
            assert advanced_greeks(kind, *inputs).theta == pytest.approx(
                expected, rel=2e-13, abs=0.0
            )
    assert direct.theta == pytest.approx(expected, rel=2e-13, abs=0.0)
    assert valuation.greeks.theta == pytest.approx(expected, rel=2e-13, abs=0.0)
    np.testing.assert_allclose(mixed.theta, [expected, 0.0], rtol=2e-13, atol=0.0)
    assert market.deltas[0, 0] == direct.delta


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("volatility", [0.0, 0.2])
def test_theta_scales_assets_before_discount_underflows(kind, volatility):
    if kind == "call":
        inputs = (1e300, 1e-100, 1.0, 0.0, volatility, 800.0)
    else:
        inputs = (1e-100, 1e300, 1.0, 800.0, volatility, 0.0)
    with localcontext() as context:
        context.prec = 100
        bond = Decimal.from_float(1e300) * Decimal(-800).exp()
        expected = float(800 * bond)
    results = [greeks(kind, *inputs), value_and_greeks(kind, *inputs).greeks]
    if volatility:
        results.append(advanced_greeks(kind, *inputs))
    for result in results:
        assert result.theta == pytest.approx(expected, rel=2e-13, abs=0.0)
        if kind == "put":
            assert result.rho == pytest.approx(-float(bond), rel=2e-13, abs=0.0)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("volatility", [0.0, 0.01])
@pytest.mark.parametrize(
    "spot, strike, rate, dividend",
    [
        (1.75e308, 1.56e308, 1.125, 1.0),
        (1.56e308, 1.75e308, 1.0, 1.125),
    ],
)
def test_conditioned_theta_does_not_overflow_the_rescaled_asset(
    kind, volatility, spot, strike, rate, dividend
):
    time = 1 / 32
    # The positive-volatility case is over 60 standard deviations ITM/OTM;
    # its diffusion and tail corrections are below binary64 range.
    with localcontext() as context:
        context.prec = 100
        asset = Decimal(spot) * (-Decimal(dividend) * Decimal(time)).exp()
        bond = Decimal(strike) * (-Decimal(rate) * Decimal(time)).exp()
        sign = 1 if kind == "call" else -1
        expected = (
            float(sign * (Decimal(dividend) * asset - Decimal(rate) * bond))
            if sign * (asset - bond) > 0
            else 0.0
        )
    with np.errstate(over="raise", invalid="raise"):
        direct = greeks(kind, spot, strike, time, rate, volatility, dividend)
        valuation = value_and_greeks(
            kind, spot, strike, time, rate, volatility, dividend
        )
        mixed = greeks(
            kind,
            [spot, 1.0],
            [strike, 1.0],
            [time, 0.0],
            [rate, 0.0],
            volatility,
            [dividend, 0.0],
        )
    assert direct.theta == pytest.approx(expected, rel=2e-13, abs=0.0)
    assert valuation.greeks.theta == pytest.approx(expected, rel=2e-13, abs=0.0)
    np.testing.assert_allclose(mixed.theta, [expected, 0.0], rtol=2e-13, atol=0.0)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("rate, time", [(7.3e22, 1e-20), (4.0, 1e-4), (-4.0, 1e-4)])
def test_conditioned_theta_scales_premium_before_rounding(kind, rate, time):
    with localcontext() as context:
        context.prec = 100
        decimal_rate, decimal_time = Decimal(rate), Decimal(time)
        root_time = decimal_time.sqrt()
        discount = (-decimal_rate * decimal_time).exp()
        # At forward ATM, V = discount * erf(sqrt(T) / (2 * sqrt(2))).
        argument = root_time / (2 * Decimal(2).sqrt())
        term = argument
        integral = term
        for order in range(1, 20):
            term *= -argument * argument / order
            integral += term / (2 * order + 1)
        premium = discount * 2 * integral / _PI.sqrt()
        density = (-decimal_time / 8).exp() / (2 * _PI).sqrt()
        expected = float(decimal_rate * premium - discount * density / (2 * root_time))
    with np.errstate(over="raise", invalid="raise"):
        direct = greeks(kind, 1.0, 1.0, time, rate, 1.0, rate)
        valuation = value_and_greeks(kind, 1.0, 1.0, time, rate, 1.0, rate)
        mixed = greeks(kind, 1.0, 1.0, [time, 0.0], rate, [1.0, 0.0], rate)
    assert direct.theta == pytest.approx(expected, rel=2e-13, abs=0.0)
    assert valuation.greeks.theta == pytest.approx(expected, rel=2e-13, abs=0.0)
    np.testing.assert_allclose(mixed.theta, [expected, 0.0], rtol=2e-13, atol=0.0)
    if rate == 7.3e22:
        assert float(premium) == valuation.price == 0.0
        assert expected > 0.0


@pytest.mark.parametrize(
    "kind, rate, expected_delta",
    [("call", 9.625 * 2**-50, 1.0), ("put", -9.625 * 2**-50, -1.0)],
)
def test_equal_spot_and_strike_with_distinct_rates_opens_threshold_hedge(
    kind, rate, expected_delta
):
    contract = HedgeContract(kind, 128.0, 1.0, 0.0, rate=rate, quantity=1.0)
    inputs = (128.0, 128.0, 1.0, rate, 0.0)
    assert greeks(kind, *inputs).delta == expected_delta
    assert value_and_greeks(kind, *inputs).greeks.delta == expected_delta
    market = prepare_market(contract, [[128.0], [128.0]])
    assert market.deltas[0, 0] == expected_delta
    result = simulate_hedge(
        contract,
        market,
        HedgePolicy("threshold", threshold=0.75),
        HedgeCosts(),
        trace_path=0,
    )
    assert result.ledger[0].hedge_trade == -expected_delta
    assert result.ledger[-1].hedge_inventory == 0.0


@pytest.mark.parametrize("kind", ["call", "put"])
def test_expiry_upper_bound_uses_the_actual_asset(kind):
    largest = np.finfo(float).max
    spot, strike = (largest, 1.0) if kind == "call" else (1.0, largest)
    lower, upper = price_bounds(kind, spot, strike, 0.0, 0.0)
    assert lower == upper == largest
    lower, upper = price_bounds(kind, spot, strike, np.array([0.0, 1.0]), 0.0)
    assert lower[0] == upper[0] == largest


@pytest.mark.parametrize("size", [1, 2])
@pytest.mark.parametrize(
    "kind, spot_value", [("call", 80.0), ("put", 80.0), ("put", 120.0)]
)
def test_each_direct_cdf_underflow_remains_observable(size, kind, spot_value):
    spot = spot_value if size == 1 else np.array([spot_value, spot_value])
    scaled_moneyness = np.log(np.asarray(spot) / 100.0) / 0.001
    first = scaled_moneyness + 0.0005
    second = scaled_moneyness - 0.0005
    first_argument = first if kind == "call" else -first
    second_argument = second if kind == "call" else -second
    # Derive the diagnostic sequence from independent special-function calls:
    # SciPy versions differ in whether a positive log-CDF reports underflow.
    price_calls = (
        (special.log_ndtr, first if kind == "call" else -second),
        (special.log_ndtr, second if kind == "call" else -first),
    )
    greek_calls = (
        (special.ndtr, first),
        (special.ndtr, second_argument),
        (special.ndtr, second_argument),
        (special.ndtr, first_argument),
    )
    for function, calls in (
        (price, price_calls),
        (greeks, greek_calls),
        (value_and_greeks, price_calls + greek_calls),
    ):
        with warnings.catch_warnings(record=True) as expected:
            warnings.simplefilter("always")
            with special.errstate(underflow="warn"):
                for cdf, argument in calls:
                    cdf(argument)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with special.errstate(underflow="warn"):
                function(kind, spot, 100.0, 1.0, 0.0, 0.001)
        assert [(item.category, str(item.message)) for item in caught] == [
            (item.category, str(item.message)) for item in expected
        ]
        with special.errstate(underflow="raise"):
            if expected:
                with pytest.raises(special.SpecialFunctionError, match="underflow"):
                    function(kind, spot, 100.0, 1.0, 0.0, 0.001)
            else:
                function(kind, spot, 100.0, 1.0, 0.0, 0.001)


@pytest.mark.parametrize(
    "parameter, warning_count", [("rate", 4), ("dividend_yield", 2)]
)
@pytest.mark.parametrize("adjacent", [False, True])
def test_discount_boundary_keeps_the_original_overflow_error(
    parameter, warning_count, adjacent
):
    boundary = -math.log(np.finfo(float).max)
    if adjacent:
        boundary = math.nextafter(boundary, 0.0)
    rates = {"rate": 0.0, "dividend_yield": 0.0}
    rates[parameter] = boundary
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with (
            np.errstate(over="warn", invalid="warn", under="ignore", divide="warn"),
            pytest.raises(InputValidationError, match="theta must be finite"),
        ):
            advanced_greeks("call", 0.25, 0.25, 1.0, volatility=0.3, **rates)
    assert len(caught) == warning_count
    assert all(issubclass(item.category, RuntimeWarning) for item in caught)
    with (
        np.errstate(over="raise"),
        pytest.raises(FloatingPointError, match="overflow"),
    ):
        greeks("call", 0.25, 0.25, 1.0, volatility=0.3, **rates)


@pytest.mark.parametrize("consumer", (greeks, value_and_greeks, advanced_greeks))
def test_overflowing_rate_difference_recovers_finite_calendar_risk(consumer):
    inputs = (1.0, math.exp(7), 1e-308, 1e308, 1e154, -1e308)
    # This oracle differentiates Decimal first partials at exact binary inputs;
    # it never forms the overflowing binary64 difference r-q.
    reference = _reference("call", inputs, higher=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(over="warn", invalid="warn", divide="warn", under="ignore"):
            result = consumer("call", *inputs)
    assert caught
    assert all(issubclass(item.category, RuntimeWarning) for item in caught)
    assert any("overflow" in str(item.message) for item in caught)
    risks = result.greeks if consumer is value_and_greeks else result
    fields = ("theta", "charm", "color") if consumer is advanced_greeks else ("theta",)
    for name in fields:
        expected = reference[name]
        assert math.isfinite(float(expected)) and expected != 0
        # Use the strict price budget for each finite calendar derivative.
        _assert_reference(getattr(risks, name), expected, "price")
    with (
        np.errstate(over="raise"),
        pytest.raises(FloatingPointError, match="overflow"),
    ):
        consumer("call", *inputs)
