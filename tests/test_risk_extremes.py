"""Exact-input controls for rescued products and conditioned risk limits."""

import math
import sys
from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from functools import cache
from io import StringIO

import numpy as np
import pytest

from quant_pricing.black_scholes import OptionType, Valuation, greeks, value_and_greeks
from quant_pricing.exceptions import InputValidationError
from quant_pricing.market import OptionContract, Portfolio, Position, Underlying
from quant_pricing.risk import (
    Exposure,
    RiskGreeks,
    RiskInputs,
    advanced_greeks,
    value_portfolio,
)
from test_conditioned_risk import _normal, _normalizer

_TINY = float.fromhex("0x0.0000000000001p-1022")
_TIME = 0.75 * 2.0**-900
_RHO_CASES = (
    (4096.0, 2.0**1021, 16.0, 43.75, 0.25, 0.0),
    (2.0**-170, 2.0**-174, _TIME, -45.0 / _TIME, 2.0**447, -45.0 / _TIME),
)
_CONSUMERS = (greeks, value_and_greeks, advanced_greeks)


def _risks(consumer, kind, inputs):
    result = consumer(kind, *inputs)
    return result.greeks if isinstance(result, Valuation) else result


def _assert_risk(actual, expected, name, scale=None):
    """Use the existing first-risk and summand-aware higher-risk budgets."""
    actual = float(actual)
    assert math.isfinite(actual), (name, actual)
    with localcontext(Context(prec=90)):
        scale = abs(expected) if scale is None else scale
        rounding = 8 * Decimal.from_float(math.ulp(float(expected)))
        if name in ("speed", "color", "charm"):
            budget = (
                Decimal("5e-11") * abs(expected)
                + 64 * Decimal(2) ** -52 * scale
                + rounding
            )
        else:
            budget = Decimal("1e-10") * scale + rounding
        assert abs(Decimal.from_float(actual) - expected) <= budget, (
            name,
            actual,
            expected,
            budget,
        )


@cache
def _rho_reference(kind, inputs):
    # Integrating the normal density in Decimal is independent of the scaled
    # normal product in production. 450 digits also resolve the put tail at d~26.
    with localcontext(Context(prec=450)):
        spot, strike, time, rate, volatility, dividend = map(Decimal.from_float, inputs)
        sign = Decimal(1 if kind == "call" else -1)
        distance = (spot / strike).ln() + (rate - dividend) * time
        if volatility == 0:
            weight = Decimal("0.5") if distance == 0 else Decimal(sign * distance > 0)
        else:
            width = volatility * time.sqrt()
            d2 = distance / width - width / 2
            weight = _normal(sign * d2, 450, cdf=True)
        return sign * time * strike * (-rate * time).exp() * weight


def _rho_boundary_inputs(case, volatility):
    offset = -(2.0**-47) if case == "below" else 2.0**-47
    amount = 2.0**512 * (1.0 + offset)
    spot = amount if case == "weighted" else 1.5 * amount
    return (spot, amount, amount, 0.0, volatility, 0.0)


def _theta_boundary_inputs(kind, volatility, fraction=1.0):
    money = fraction * math.ldexp(1.0 - 640 * 2.0**-53, 1024)
    carry = -576 * 2.0**-53
    if kind == "call":
        return (money, 1.0, 1.0, 0.0, volatility, carry)
    return (1.0, money, 1.0, carry, volatility, 0.0)


@cache
def _theta_boundary_reference(kind, inputs):
    with localcontext(Context(prec=100)):
        spot, strike, time, rate, volatility, dividend = map(Decimal.from_float, inputs)
        money, carry = (spot, dividend) if kind == "call" else (strike, rate)
        discounted = money * (-carry * time).exp()
        assert discounted < Decimal.from_float(float.fromhex("0x1.fffffffffffffp+1023"))
        expected = carry * discounted
        if volatility:
            width = volatility * time.sqrt()
            distance = (spot / strike).ln() + (rate - dividend) * time
            first, second = distance / width + width / 2, distance / width - width / 2
            sign = 1 if kind == "call" else -1
            assert min(sign * first, sign * second) > 100
            # Mills' inequality bounds the omitted exercise tail; phi(d) is
            # below exp(-5000) for both distances. This also bounds diffusion,
            # without pretending that the positive-volatility CDF equals one.
            density_bound = Decimal(-5000).exp()
            error_bound = abs(expected) * density_bound / 100 + spot * (
                -dividend * time
            ).exp() * density_bound * volatility / (2 * time.sqrt())
            assert error_bound < abs(expected) * Decimal("1e-100")
        return expected


def _assert_boundary_result(consumer, kind, inputs, name, expected):
    if expected.is_infinite() and consumer is advanced_greeks:
        with pytest.raises(InputValidationError):
            consumer(kind, *inputs)
        return
    result = consumer(kind, *inputs)
    if isinstance(result, Valuation):
        assert math.isfinite(result.price)
        result = result.greeks
    elif isinstance(result, RiskGreeks):
        assert math.isfinite(result.price)
    actual = getattr(result, name)
    if expected.is_infinite():
        assert actual == math.inf
    else:
        _assert_risk(actual, expected, name)


@pytest.mark.parametrize("volatility", (0.0, 2.0**-262))
@pytest.mark.parametrize("case", ("overflow", "below", "weighted"))
def test_rho_binary64_boundary_uses_exact_product_and_probability(case, volatility):
    inputs = _rho_boundary_inputs(case, volatility)
    expected = _rho_reference("call", inputs)
    with localcontext(Context(prec=450)):
        maximum = Decimal.from_float(float.fromhex("0x1.fffffffffffffp+1023"))
        scale = Decimal.from_float(inputs[1]) * Decimal.from_float(inputs[2])
        if volatility:
            probability = expected / scale
            assert 0 < probability < 1
            if case == "weighted":
                assert Decimal("0.49") < probability < Decimal("0.5")
        if case == "overflow":
            excess_ulps = (expected - maximum) / Decimal.from_float(
                math.ulp(float(maximum))
            )
            assert 129 <= excess_ulps < 130
            expected = Decimal("Infinity")
        else:
            assert 0 < expected < maximum
    with np.errstate(all="ignore"):
        for consumer in _CONSUMERS:
            if volatility == 0.0 and consumer is advanced_greeks:
                continue
            _assert_boundary_result(consumer, "call", inputs, "rho", expected)


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("volatility", (0.0, 0.25))
def test_rho_exact_maximum_retains_sign_and_direct_product_observers(kind, volatility):
    maximum = sys.float_info.max
    if volatility:
        inputs = (maximum / 4, maximum / 4, 8.0, 0.0, volatility, -0.03125)
    else:
        inputs = (maximum, maximum, 2.0, 0.0, volatility, 0.0)
    spot, strike, time, rate, sigma, dividend = map(Fraction, inputs)
    assert spot == strike and rate == 0
    # Both the deterministic exercise weight and Phi(d2=0) are exactly 1/2.
    # Prove the root and limit rationally: a rounded Decimal oracle must not
    # turn equality at the largest binary64 value into apparent overflow.
    assert rate - dividend - sigma * sigma / 2 == 0
    assert time * strike / 2 == Fraction(maximum)
    expected = maximum if kind == "call" else -maximum
    consumers = _CONSUMERS if volatility else _CONSUMERS[:2]
    original_handler, original_policy = np.geterrcall(), np.geterr()
    for consumer in consumers:
        with np.errstate(all="ignore"):
            result = _risks(consumer, kind, inputs)
            assert result.rho == expected
            if consumer is advanced_greeks:
                assert all(
                    math.isfinite(getattr(result, field.name))
                    for field in fields(result)
                )
            else:
                broadcast = tuple(np.array([value, value]) for value in inputs)
                actual = np.asarray(_risks(consumer, kind, broadcast).rho)
                assert actual.shape == (2,)
                assert np.all(actual == expected)
        # K*T still overflows before the exact half-weight rescues Rho.
        with np.errstate(all="ignore", over="raise"), pytest.raises(FloatingPointError):
            consumer(kind, *inputs)
        with (
            np.errstate(all="ignore", over="warn"),
            pytest.warns(RuntimeWarning, match="overflow"),
        ):
            assert _risks(consumer, kind, inputs).rho == expected
        events = []
        try:
            np.seterrcall(
                lambda message, status, events=events: events.append((message, status))
            )
            with np.errstate(all="ignore", over="call"):
                assert _risks(consumer, kind, inputs).rho == expected
            assert any(status & 2 for _, status in events)
        finally:
            np.seterrcall(original_handler)
        assert np.geterr() == original_policy
        assert np.geterrcall() is original_handler


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("rate", (-_TINY, _TINY))
def test_rho_exact_maximum_resolves_minimum_rate_displacement(kind, rate):
    maximum = sys.float_info.max
    inputs = (maximum / 4, maximum / 4, 8.0, rate, 0.0, rate)
    # Equal spot/strike and rates give an exact half exercise weight, so
    # |Rho| = maximum * exp(-8*rate). Positive rates round back to maximum:
    # 0 < 1-exp(-z) < z, and even maximum*z is below half an ULP.
    # Negative rates exceed the true finite range, however tiny the excess.
    displacement_bound = Fraction(maximum) * 8 * Fraction(_TINY)
    assert 0 < displacement_bound < Fraction(math.ulp(maximum)) / 2
    magnitude = maximum if rate > 0 else math.inf
    expected = magnitude if kind == "call" else -magnitude
    with np.errstate(all="ignore"):
        for consumer in _CONSUMERS[:2]:
            assert _risks(consumer, kind, inputs).rho == expected
            broadcast = tuple(np.array([value, value]) for value in inputs)
            actual = np.asarray(_risks(consumer, kind, broadcast).rho)
            assert actual.shape == (2,)
            assert np.all(actual == expected)


def test_rho_boundary_mixed_broadcast_keeps_finite_and_overflow_lanes():
    cases = ("overflow", "below", "weighted")
    columns = tuple(
        np.array([_rho_boundary_inputs(case, 0.0)[index] for case in cases])[None, :]
        for index in range(6)
    )
    inputs = list(columns)
    inputs[4] = np.array([[0.0], [2.0**-262]])
    with np.errstate(all="ignore"):
        for consumer in _CONSUMERS[:2]:
            actual = _risks(consumer, "call", inputs)
            assert actual.rho.shape == (2, 3)
            for row, volatility in enumerate((0.0, 2.0**-262)):
                for column, case in enumerate(cases):
                    lane = _rho_boundary_inputs(case, volatility)
                    if case == "overflow":
                        assert actual.rho[row, column] == math.inf
                    else:
                        _assert_risk(
                            actual.rho[row, column], _rho_reference("call", lane), "rho"
                        )
                    assert actual.rho[row, column] == _risks(consumer, "call", lane).rho


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("volatility", (0.0, 0.25))
def test_theta_near_maximum_discounted_asset_remains_finite(kind, volatility):
    inputs = _theta_boundary_inputs(kind, volatility)
    expected = _theta_boundary_reference(kind, inputs)
    assert Decimal("-1.150e295") < expected < Decimal("-1.149e295")
    with np.errstate(all="ignore"):
        for consumer in _CONSUMERS:
            if volatility == 0.0 and consumer is advanced_greeks:
                with pytest.raises(InputValidationError):
                    consumer(kind, *inputs)
            else:
                _assert_boundary_result(consumer, kind, inputs, "theta", expected)


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("overflow", (False, True))
def test_theta_rate_product_classifies_true_overflow_with_finite_money(kind, overflow):
    money = math.ldexp(1.0 - 640 * 2.0**-53, 1024)
    time = 576 * 2.0**-53 * (1.0 - 2.0**-46)
    carry = -(1.0 + 2.0**-46) if overflow else -1.0
    inputs = (
        (money, 1.0, time, 0.0, 0.25, carry)
        if kind == "call"
        else (1.0, money, time, carry, 0.25, 0.0)
    )
    with localcontext(Context(prec=450)):
        spot, strike, maturity, rate, sigma, dividend = map(Decimal.from_float, inputs)
        asset = spot * (-dividend * maturity).exp()
        bond = strike * (-rate * maturity).exp()
        maximum = Decimal.from_float(sys.float_info.max)
        assert 0 < asset < maximum and 0 < bond < maximum
        magnitude = -(dividend * asset if kind == "call" else rate * bond)
        width = sigma * maturity.sqrt()
        distance = (spot / strike).ln() + (rate - dividend) * maturity
        first, second = distance / width + width / 2, distance / width - width / 2
        sign = 1 if kind == "call" else -1
        assert min(sign * first, sign * second) > 100
        # Mills' inequality bounds the exercise-tail correction and diffusion.
        # Classify the true Theta, not just the dominant saturated carry leg.
        density_bound = Decimal(-5000).exp()
        error_bound = (
            magnitude * density_bound / 100
            + asset * density_bound * sigma / (2 * maturity.sqrt())
        )
        assert error_bound < Decimal("1e-1000")
        if overflow:
            excess_ulps = (magnitude - maximum) / Decimal.from_float(
                math.ulp(sys.float_info.max)
            )
            assert Decimal("64.99") < excess_ulps < 65
            assert magnitude - error_bound > maximum
        else:
            assert magnitude - error_bound > 0
            assert magnitude + error_bound < maximum
        expected = -magnitude
    with np.errstate(all="ignore"):
        for consumer in _CONSUMERS:
            if overflow and consumer is advanced_greeks:
                with pytest.raises(InputValidationError):
                    consumer(kind, *inputs)
                continue
            result = consumer(kind, *inputs)
            if isinstance(result, Valuation):
                assert math.isfinite(result.price)
                result = result.greeks
            elif isinstance(result, RiskGreeks):
                assert all(
                    math.isfinite(getattr(result, field.name))
                    for field in fields(result)
                )
            if overflow:
                assert result.theta == -math.inf
            else:
                _assert_risk(result.theta, expected, "theta")
            if consumer is not advanced_greeks:
                broadcast = tuple(np.array([value, value]) for value in inputs)
                actual = np.asarray(_risks(consumer, kind, broadcast).theta)
                assert actual.shape == (2,)
                assert np.all(actual == result.theta)


@pytest.mark.parametrize("kind", ("call", "put"))
def test_theta_boundary_mixed_broadcast_preserves_finite_control(kind):
    columns = tuple(
        np.array(
            [
                _theta_boundary_inputs(kind, 0.0, fraction)[index]
                for fraction in (1.0, 0.5)
            ]
        )[None, :]
        for index in range(6)
    )
    inputs = list(columns)
    inputs[4] = np.array([[0.0], [0.25]])
    with np.errstate(all="ignore"):
        for consumer in _CONSUMERS[:2]:
            actual = _risks(consumer, kind, inputs)
            assert actual.theta.shape == (2, 2)
            for row, volatility in enumerate((0.0, 0.25)):
                for column, fraction in enumerate((1.0, 0.5)):
                    lane = _theta_boundary_inputs(kind, volatility, fraction)
                    _assert_risk(
                        actual.theta[row, column],
                        _theta_boundary_reference(kind, lane),
                        "theta",
                    )
                    assert (
                        actual.theta[row, column] == _risks(consumer, kind, lane).theta
                    )


@pytest.mark.parametrize(
    "consumer,deterministic",
    (
        (greeks, True),
        (value_and_greeks, True),
        (greeks, False),
        (value_and_greeks, False),
        (advanced_greeks, False),
    ),
)
@pytest.mark.parametrize(
    "case", ("rho-overflow", "rho-below", "rho-weighted", "theta-call", "theta-put")
)
def test_risk_boundary_repairs_keep_caller_overflow_observers(
    consumer, deterministic, case
):
    if case.startswith("rho-"):
        kind, name = "call", "rho"
        inputs = _rho_boundary_inputs(
            case.removeprefix("rho-"), 0.0 if deterministic else 2.0**-262
        )
        expected = (
            Decimal("Infinity")
            if case == "rho-overflow"
            else _rho_reference(kind, inputs)
        )
    else:
        kind, name = case.removeprefix("theta-"), "theta"
        inputs = _theta_boundary_inputs(kind, 0.0 if deterministic else 0.25)
        expected = _theta_boundary_reference(kind, inputs)
    # These finite original-input products must not acquire an overflow from
    # exponentiating their rounded monetary logs. Underflow remains allowed.
    if case == "rho-below" or name == "theta":
        with np.errstate(all="ignore", over="raise"):
            _assert_boundary_result(consumer, kind, inputs, name, expected)
        return
    original_handler, original_policy = np.geterrcall(), np.geterr()
    with np.errstate(all="ignore", over="raise"), pytest.raises(FloatingPointError):
        consumer(kind, *inputs)
    with (
        np.errstate(all="ignore", over="warn"),
        pytest.warns(RuntimeWarning, match="overflow"),
    ):
        _assert_boundary_result(consumer, kind, inputs, name, expected)
    events = []
    try:
        np.seterrcall(lambda message, status: events.append((message, status)))
        with np.errstate(all="ignore", over="call"):
            _assert_boundary_result(consumer, kind, inputs, name, expected)
        assert any(status & 2 for _, status in events)
        log = StringIO()
        np.seterrcall(log)
        with np.errstate(all="ignore", over="log"):
            _assert_boundary_result(consumer, kind, inputs, name, expected)
        assert "overflow" in log.getvalue()
    finally:
        np.seterrcall(original_handler)
    assert np.geterr() == original_policy
    assert np.geterrcall() is original_handler


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("inputs", _RHO_CASES)
@pytest.mark.parametrize("deterministic", (False, True))
def test_rho_preserves_all_factors_before_rounding(kind, inputs, deterministic):
    if deterministic:
        spot, strike, time, rate, _, dividend = inputs
        # Exercise the put as well as the call, rather than checking only zero.
        spot = spot / 32 if kind == "put" else spot
        inputs = (spot, strike, time, rate, 0.0, dividend)
    expected = _rho_reference(kind, inputs)
    consumers = _CONSUMERS[:2] if deterministic else _CONSUMERS
    with np.errstate(all="ignore"):
        for consumer in consumers:
            _assert_risk(_risks(consumer, kind, inputs).rho, expected, "rho")


@pytest.mark.parametrize("kind", ("call", "put"))
def test_rho_mixed_true_broadcast_retains_each_lane(kind):
    cases = (*_RHO_CASES, (100.0, 105.0, 0.75, 0.03, 0.2, 0.01))
    columns = tuple(
        np.array([case[index] for case in cases])[None, :] for index in range(6)
    )
    inputs = list(columns)
    inputs[4] = np.vstack((np.zeros(3), columns[4]))
    with np.errstate(all="ignore"):
        for consumer in _CONSUMERS[:2]:
            actual = _risks(consumer, kind, inputs)
            assert actual.rho.shape == (2, 3)
            for row in range(2):
                for column, case in enumerate(cases):
                    lane = (*case[:4], case[4] if row else 0.0, case[5])
                    expected = _rho_reference(kind, lane)
                    _assert_risk(actual.rho[row, column], expected, "rho")
                    assert actual.rho[row, column] == _risks(consumer, kind, lane).rho


@pytest.mark.parametrize("consumer", _CONSUMERS)
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("index,event,flag", ((0, "over", 2), (1, "under", 4)))
def test_rho_repairs_preserve_raise_callbacks_and_restore(
    consumer, kind, index, event, flag
):
    original_handler = np.geterrcall()
    original_policy = np.geterr()
    inputs = _RHO_CASES[index]
    for volatility in (inputs[4],) if consumer is advanced_greeks else (inputs[4], 0.0):
        lane = (*inputs[:4], volatility, inputs[5])
        with (
            np.errstate(
                all="ignore",
                over="raise" if event == "over" else "ignore",
                under="raise" if event == "under" else "ignore",
            ),
            pytest.raises(FloatingPointError),
        ):
            consumer(kind, *lane)
        events = []
        try:
            np.seterrcall(
                lambda message, status, events=events: events.append((message, status))
            )
            with np.errstate(
                all="ignore",
                over="call" if event == "over" else "ignore",
                under="call" if event == "under" else "ignore",
            ):
                observed = _risks(consumer, kind, lane).rho
            assert any(status & flag for _, status in events)
            _assert_risk(observed, _rho_reference(kind, lane), "rho")
        finally:
            np.seterrcall(original_handler)
        assert np.geterr() == original_policy
        assert np.geterrcall() is original_handler
        with np.errstate(all="ignore"):
            assert _risks(consumer, kind, lane).rho == observed


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("volatility", (0.125, 0.25, 0.5, 1.0))
@pytest.mark.parametrize(
    "spot", (math.nextafter(100.0, 0.0), 100.0, math.nextafter(100.0, math.inf))
)
def test_unequal_spot_charm_at_exact_drift_root(kind, volatility, spot):
    inputs = (spot, 100.0, 1.0, -volatility * volatility / 2, volatility, 0.0)
    with localcontext(Context(prec=100)):
        sigma = Decimal.from_float(volatility)
        distance = (Decimal.from_float(spot) / 100).ln() / sigma
        # The dyadic drift is exactly zero: d1=a/sigma and T*d1_T=-d1/2.
        expected = _normal(distance, 100, cdf=False) * distance / 2
    actual = advanced_greeks(kind, *inputs).charm
    _assert_risk(actual, expected, "charm")
    if spot == 100.0:
        assert actual == 0.0
    else:
        assert math.copysign(1.0, actual) == math.copysign(1.0, spot - 100.0)


@cache
def _minimum_width_reference(kind, time, volatility, rate):
    with localcontext(Context(prec=100)):
        spot = Decimal(2) ** 900
        time, sigma, rate = map(Decimal.from_float, (time, volatility, rate))
        root = time.sqrt()
        density = (-rate * time).exp() * _normalizer(100)
        # At equal spot/strike and carry, w is tiny but positive. Replacing
        # phi(w/2) by phi(0) and the premium by S*phi(0)*w has relative error
        # O(w**2) < 1e-646 here. Ratios never use a rounded binary64 width.
        premium = spot * density * sigma * root
        diffusion = -spot * density * sigma / (2 * root)
        gamma = density / (spot * sigma * root)
        delta = (-rate * time).exp() * Decimal(1 if kind == "call" else -1) / 2
        delta += density * sigma * root / 2
        charm_time = -density * sigma / (4 * root)
        values = dict(
            theta=diffusion + rate * premium,
            gamma=gamma,
            vanna=density * root / 2,
            volga=-spot * density * sigma * time * root / 4,
            speed=-3 * gamma / (2 * spot),
            color=gamma * (rate + 1 / (2 * time) + sigma * sigma / 8),
            charm=rate * delta + charm_time,
        )
        scales = {name: abs(value) for name, value in values.items()}
        scales["theta"] = abs(diffusion) + abs(rate * premium)
        scales["charm"] = abs(rate * delta) + abs(charm_time)
        return values, scales


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("time,rate", ((1.0, 0.0), (0.5, 0.75)))
@pytest.mark.parametrize("direction", (-1, 0, 1))
@pytest.mark.parametrize("volatility", (_TINY, 2 * _TINY))
def test_minimum_positive_width_and_neighbors(kind, time, rate, direction, volatility):
    if direction:
        time = math.nextafter(time, 0.0 if direction < 0 else math.inf)
    inputs = (2.0**900, 2.0**900, time, rate, volatility, rate)
    expected, scales = _minimum_width_reference(kind, time, volatility, rate)
    with np.errstate(all="ignore"):
        for consumer in _CONSUMERS:
            actual = _risks(consumer, kind, inputs)
            names = expected if consumer is advanced_greeks else ("theta", "gamma")
            for name in names:
                _assert_risk(getattr(actual, name), expected[name], name, scales[name])


@pytest.mark.parametrize("kind", ("call", "put"))
def test_minimum_width_mixed_broadcast_first_risks(kind):
    times = np.array([[1.0, 0.5]])
    rates = np.array([[0.0, 0.75]])
    volatilities = np.array([[_TINY], [2 * _TINY], [0.0]])
    inputs = (2.0**900, 2.0**900, times, rates, volatilities, rates)
    with np.errstate(all="ignore"):
        for consumer in _CONSUMERS[:2]:
            actual = _risks(consumer, kind, inputs)
            assert actual.gamma.shape == actual.theta.shape == (3, 2)
            for row, volatility in enumerate((_TINY, 2 * _TINY)):
                for column, (time, rate) in enumerate(((1.0, 0.0), (0.5, 0.75))):
                    expected, scales = _minimum_width_reference(
                        kind, time, volatility, rate
                    )
                    for name in ("theta", "gamma"):
                        _assert_risk(
                            getattr(actual, name)[row, column],
                            expected[name],
                            name,
                            scales[name],
                        )
            assert np.all(actual.gamma[2] == 0.0)
            assert np.all(actual.theta[2] == 0.0)


@pytest.mark.parametrize("kind", ("call", "put"))
def test_computed_zero_width_is_not_revived_as_higher_risk(kind):
    inputs = (2.0**900, 2.0**900, 0.125, 0.75, _TINY, 0.75)
    with np.errstate(all="ignore"):
        for consumer in _CONSUMERS[:2]:
            actual = _risks(consumer, kind, inputs)
            assert actual.gamma == actual.vega == actual.theta == 0.0
        with pytest.raises(InputValidationError):
            advanced_greeks(kind, *inputs)


def test_adjacent_strike_signed_vertical_uses_resolved_factors_in_either_order():
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    underlying = Underlying("XYZ", "USD")
    lower = OptionContract(
        "XYZ-C100",
        underlying,
        OptionType.CALL,
        100.0,
        now + timedelta(days=365),
        "european",
        "cash",
        10.0,
        "USD",
        "USD",
        "per_unit",
    )
    upper = replace(
        lower, symbol="XYZ-C100-next", strike=math.nextafter(100.0, math.inf)
    )
    positions = (Position(lower, 2**40), Position(upper, -(2**40)))
    market = {underlying: RiskInputs(100.0, 0.25, -0.03125)}
    reports = [
        value_portfolio(Portfolio(order), now, market)
        for order in (positions, positions[::-1])
    ]
    powers = {"delta": 1, "gamma": 2, "vanna": 1, "charm": 1, "speed": 3, "color": 2}
    # The contract is exact aggregation of *resolved binary* risks, not exact
    # analytic legs. A vertical with distinct strikes must not be pre-netted.
    expected = {}
    for field in fields(Exposure):
        name = field.name
        total = Fraction(0)
        for row in reports[0].positions:
            quantity = Fraction(row.position.contracts)
            units = quantity * Fraction(row.position.contract.multiplier)
            if name == "gross_contracts":
                term = abs(quantity)
            elif name == "gross_notional":
                term = abs(units) * Fraction(row.spot)
            else:
                risk = getattr(row.greeks, "price" if name == "value" else name)
                term = (
                    units * Fraction(row.spot) ** powers.get(name, 0) * Fraction(risk)
                )
            total += term
        expected[name] = float(total)
    reference = Exposure(**expected)
    assert reference.charm != 0.0
    assert reports[0].totals["USD"] == reports[1].totals["USD"] == reference
