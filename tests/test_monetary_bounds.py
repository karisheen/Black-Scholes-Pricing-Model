"""Monetary bounds and IV admission from exact binary inputs and Decimal geometry."""

from __future__ import annotations

import math
import sys
from decimal import Context, Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import quant_pricing as spot
from quant_pricing import black76
from test_conditioned_risk import _normal

_MODELS = pytest.mark.parametrize("model", ("spot", "forward"))
_KINDS = pytest.mark.parametrize("kind", ("call", "put"))


def _market(model, asset, strike, *, time=4.0, carry=None, dividend=None):
    if model == "forward":
        return asset, strike, time, 1.0 if carry is None else carry
    rate = 0.0 if carry is None else carry
    return asset, strike, time, rate, rate if dividend is None else dividend


def _api(model):
    return spot if model == "spot" else black76


def _price(model, kind, market, sigma):
    if model == "spot":
        return spot.price(kind, *market[:4], sigma, market[4])
    return black76.price(kind, *market, sigma)


def _decimal_legs(model, market):
    asset, strike, time, carry = map(Decimal.from_float, market[:4])
    if model == "spot":
        dividend = Decimal.from_float(market[4])
        return asset * (-dividend * time).exp(), strike * (-carry * time).exp()
    return asset * carry, strike * carry


def _reference_bounds(model, kind, market):
    if model == "forward":
        asset, strike = map(Fraction.from_float, market[:2])
        discount = Fraction.from_float(market[3])
        # Round exact dyadic products only once, including halfway subnormals.
        if kind == "call":
            return float(max(discount * (asset - strike), 0)), float(discount * asset)
        return float(max(discount * (strike - asset), 0)), float(discount * strike)
    with localcontext(Context(prec=110)):
        asset, strike = _decimal_legs(model, market)
        if kind == "call":
            return float(max(asset - strike, Decimal(0))), float(asset)
        return float(max(strike - asset, Decimal(0))), float(strike)


def _reference_price(model, kind, market, sigma):
    # The integral arguments in these tests are bounded by 11. At 160 digits,
    # both the alternating integral and subtraction near the upper bound retain
    # substantially more precision than binary64.
    with localcontext(Context(prec=160)) as context:
        asset, strike = _decimal_legs(model, market)
        width = Decimal.from_float(sigma) * Decimal.from_float(market[2]).sqrt()
        first = (asset / strike).ln() / width + width / 2
        second = first - width
        sign = Decimal(1 if kind == "call" else -1)
        return sign * (
            asset * _normal(sign * first, context.prec, cdf=True)
            - strike * _normal(sign * second, context.prec, cdf=True)
        )


def _assert_money(actual, expected, *, ulps=8):
    assert math.isfinite(actual)
    assert actual >= 0.0
    assert not (actual == 0.0 and math.copysign(1.0, actual) < 0.0)
    assert abs(actual - expected) <= ulps * math.ulp(expected)


def _assert_endpoints(model, kind, market, *, exact=False):
    bounds = _api(model).price_bounds(kind, *market)
    expected = _reference_bounds(model, kind, market)
    for actual, reference in zip(bounds, expected, strict=True):
        _assert_money(actual, reference, ulps=0 if exact else 8)
    lower, upper = bounds
    assert 0.0 <= lower <= upper
    for zero in (0.0, -0.0):
        value = _price(model, kind, market, zero)
        assert value == lower
        _assert_money(value, lower, ulps=0)
    # Width 64 leaves tails far below half an ULP of these upper bounds.
    assert _price(model, kind, market, 64.0 / math.sqrt(market[2])) == upper
    return bounds


def _assert_solution(model, kind, market, target, result, *, relative=1e-12):
    lower, upper = _api(model).price_bounds(kind, *market)
    assert result.converged
    assert math.isfinite(result.volatility)
    assert lower <= result.model_price <= upper
    assert result.model_price == _price(model, kind, market, result.volatility)
    assert result.target_price == target
    assert result.residual == result.model_price - target
    assert result.price_scale == max(upper, abs(target), math.ulp(0.0))
    assert result.normalized_residual == result.residual / result.price_scale
    if result.termination_reason == "lower_bound":
        assert result.volatility == 0.0
        assert result.model_price == lower
    elif result.termination_reason == "price_residual":
        assert abs(result.residual) <= relative * result.price_scale
    else:
        assert result.termination_reason == "volatility_bracket"
        low, high = result.bracket
        assert low <= result.volatility <= high
        assert high - low <= 1e-10
        assert _price(model, kind, market, low) <= target
        assert _price(model, kind, market, high) >= target


@_MODELS
@_KINDS
@pytest.mark.parametrize("exponent", (-1070, -1020, -500, 0, 378, 382, 773, 1022))
@pytest.mark.parametrize("strike_ratio", (0.5, 1.0, 2.0))
def test_unit_discount_preserves_input_bounds_and_price_limits(
    model, kind, exponent, strike_ratio
):
    asset = math.ldexp(1.0, exponent)
    market = _market(model, asset, asset * strike_ratio)
    _assert_endpoints(model, kind, market, exact=True)


@_MODELS
@_KINDS
@pytest.mark.parametrize("exponent", (0, 378, 382, 773))
@pytest.mark.parametrize("carry_case", ("negative", "positive", "unequal"))
def test_nonunit_discount_bounds_keep_monetary_accuracy(
    model, kind, exponent, carry_case
):
    asset = math.ldexp(1.5, exponent)
    strike = math.ldexp(1.0, exponent)
    if kind == "put":
        asset, strike = strike, asset
    if model == "forward":
        discount = {"negative": 1.125, "positive": 0.875, "unequal": 0.97}[carry_case]
        market = _market(model, asset, strike, time=2.311, carry=discount)
    else:
        rate, dividend = {
            "negative": (-0.03125, -0.03125),
            "positive": (219.8123, 219.8123),
            "unequal": (0.09375, -0.03125),
        }[carry_case]
        market = _market(
            model, asset, strike, time=2.311, carry=rate, dividend=dividend
        )
    # Non-dyadic discounts are not required to be universally correctly rounded.
    lower, upper = _assert_endpoints(model, kind, market)
    result = _api(model).implied_volatility(kind, lower, *market)
    _assert_solution(model, kind, market, lower, result)
    assert result.termination_reason == "lower_bound"
    with pytest.raises(spot.ImpliedVolatilityError):
        _api(model).implied_volatility(kind, upper, *market)
    reference_lower, reference_upper = _reference_bounds(model, kind, market)
    step = math.ulp(reference_upper)
    for target in (
        reference_lower - 64 * step,
        reference_upper + 64 * step,
    ):
        with pytest.raises(spot.NoArbitrageError):
            _api(model).implied_volatility(kind, target, *market)


@_MODELS
@_KINDS
@pytest.mark.parametrize("exponent", (-500, 0, 378, 382, 773))
@pytest.mark.parametrize("boundary", ("lower", "upper"))
@pytest.mark.parametrize("distance", (31, 32, 33))
def test_no_arbitrage_margin_remains_32_upper_scale_ulps(
    model, kind, exponent, boundary, distance
):
    larger = math.ldexp(1.0, exponent)
    asset, strike = (larger, larger / 2) if kind == "call" else (larger / 2, larger)
    market = _market(model, asset, strike)
    lower, upper = _reference_bounds(model, kind, market)
    step = math.ulp(upper)
    target = lower - distance * step if boundary == "lower" else upper + distance * step
    if distance > 32:
        with pytest.raises(spot.NoArbitrageError):
            _api(model).implied_volatility(kind, target, *market)
    elif boundary == "upper":
        with pytest.raises(spot.ImpliedVolatilityError):
            _api(model).implied_volatility(kind, target, *market)
    else:
        result = _api(model).implied_volatility(kind, target, *market)
        _assert_solution(model, kind, market, target, result)
        assert result.termination_reason == "lower_bound"


@_MODELS
@_KINDS
@pytest.mark.parametrize("exponent", (0, 378, 382))
def test_upper_interior_neighbors_distinguish_infinite_iv_and_low_vega(
    model, kind, exponent
):
    asset = math.ldexp(1.0, exponent)
    market = _market(model, asset, asset)
    for distance in (0, 31, 32):
        target = asset - distance * math.ulp(asset)
        with pytest.raises(spot.ImpliedVolatilityError):
            _api(model).implied_volatility(kind, target, *market)
    for distance in (33, 64):
        target = asset - distance * math.ulp(asset)
        # A genuine finite root exists below the cap. Low Vega nevertheless
        # allows the cap itself to satisfy the default monetary tolerance.
        assert _reference_price(model, kind, market, 10.0) > Decimal.from_float(target)
        result = _api(model).implied_volatility(kind, target, *market)
        _assert_solution(model, kind, market, target, result)
        assert result.volatility > 0.0
        assert result.termination_reason != "lower_bound"
        independent = float(_reference_price(model, kind, market, result.volatility))
        assert abs(independent - target) <= 1e-12 * asset + 8 * math.ulp(asset)


@_MODELS
@_KINDS
@pytest.mark.parametrize("exponent", (0, 128, 378, 382))
def test_iv_cached_price_and_combined_valuation_use_the_same_bounds(
    model, kind, exponent
):
    asset = math.ldexp(1.25, exponent)
    strike = math.ldexp(1.0, exponent)
    if kind == "put":
        asset, strike = strike, asset
    market = _market(
        model,
        asset,
        strike,
        time=2.311,
        carry=0.875 if model == "forward" else 0.0625,
        dividend=-0.03125,
    )
    target = float(_reference_price(model, kind, market, 0.375))
    result = _api(model).implied_volatility(kind, target, *market)
    _assert_solution(model, kind, market, target, result)
    assert result.volatility == pytest.approx(0.375, abs=2e-10)
    reference = float(_reference_price(model, kind, market, result.volatility))
    assert abs(reference - target) <= 2e-12 * result.price_scale
    if model == "spot":
        for sigma in (0.0, result.volatility, 64.0 / math.sqrt(market[2])):
            value = spot.value_and_greeks(kind, *market[:4], sigma, market[4])
            assert value.price == _price(model, kind, market, sigma)
            lower, upper = spot.price_bounds(kind, *market)
            assert lower <= value.price <= upper


@_MODELS
@_KINDS
@pytest.mark.parametrize("exponent", (0, 378, 773))
def test_adjacent_assets_preserve_discounted_intrinsic(model, kind, exponent):
    base = math.ldexp(1.0, exponent)
    asset, strike = math.nextafter(base, math.inf), base
    if kind == "put":
        asset, strike = strike, asset
    carry = 0.875 if model == "forward" else -0.03125
    market = _market(model, asset, strike, time=2.311, carry=carry)
    lower, _ = _assert_endpoints(model, kind, market)
    assert lower > 0.0


@_KINDS
@pytest.mark.parametrize("exponent", (0, 378))
@pytest.mark.parametrize("direction", (-math.inf, math.inf))
def test_opposing_carry_cancellation_retains_intrinsic_sign(kind, exponent, direction):
    scale = math.ldexp(1.0, exponent)
    rate = math.nextafter(-math.log(1.5), direction)
    market = _market("spot", 1.5 * scale, scale, time=1.0, carry=rate, dividend=0.0)
    _assert_endpoints("spot", kind, market)
    call_lower, _ = spot.price_bounds("call", *market)
    put_lower, _ = spot.price_bounds("put", *market)
    reference_call, _ = _reference_bounds("spot", "call", market)
    reference_put, _ = _reference_bounds("spot", "put", market)
    assert (call_lower > 0.0) == (reference_call > 0.0)
    assert (put_lower > 0.0) == (reference_put > 0.0)
    assert (call_lower == 0.0) != (put_lower == 0.0)


@_MODELS
@_KINDS
def test_mixed_broadcast_lanes_share_accurate_bounds_and_prices(model, kind):
    scales = [math.ldexp(1.0, e) for e in (-500, 0, 378, 382, 773)]
    markets = [
        _market(model, scale, scale * ratio, time=2.311, carry=carry)
        for scale, ratio, carry in zip(
            scales,
            (0.5, 1.0, 2.0, 1.0, 0.5),
            (1.0, 0.875, 0.97, 1.125, 0.875)
            if model == "forward"
            else (0.0, -0.03125, 0.0625, 219.8123, -0.03125),
            strict=True,
        )
    ]
    columns = tuple(np.array(column)[:, None] for column in zip(*markets, strict=True))
    sigmas = np.array([-0.0, 0.375, 64.0 / math.sqrt(2.311)])
    lower, upper = _api(model).price_bounds(kind, *columns)
    values = _price(model, kind, columns, sigmas)
    assert values.shape == (len(markets), len(sigmas))
    assert np.all(np.isfinite(values))
    assert np.all(lower <= values)
    assert np.all(values <= upper)
    assert not np.any(np.signbit(values))
    np.testing.assert_array_equal(values[:, 0], lower[:, 0])
    np.testing.assert_array_equal(values[:, -1], upper[:, 0])
    for row, market in enumerate(markets):
        expected_bounds = _reference_bounds(model, kind, market)
        for actual, expected in zip(
            (lower[row, 0], upper[row, 0]), expected_bounds, strict=True
        ):
            _assert_money(actual, expected)
        assert (lower[row, 0], upper[row, 0]) == _api(model).price_bounds(kind, *market)
        scalar = np.array(
            [_price(model, kind, market, float(sigma)) for sigma in sigmas]
        )
        np.testing.assert_array_equal(values[row], scalar)
        reference = float(_reference_price(model, kind, market, 0.375))
        assert abs(values[row, 1] - reference) <= (
            2e-11 * reference + 8 * math.ulp(reference)
        )
    if model == "spot":
        valuation = spot.value_and_greeks(kind, *columns[:4], sigmas, columns[4])
        np.testing.assert_array_equal(valuation.price, values)


@_MODELS
@_KINDS
def test_representable_amount_survives_underflowed_discount(model, kind):
    asset, strike = math.ldexp(1.0, 1020), math.ldexp(1.0, 1019)
    if kind == "put":
        asset, strike = strike, asset
    carry = math.ulp(0.0) if model == "forward" else 800.0
    market = _market(model, asset, strike, time=1.0, carry=carry)
    lower, upper = _assert_endpoints(model, kind, market, exact=model == "forward")
    assert 0.0 < lower < upper
    value = _price(model, kind, market, 0.375)
    reference = float(_reference_price(model, kind, market, 0.375))
    assert lower <= value <= upper
    assert abs(value - reference) <= 2e-11 * reference


@_KINDS
@pytest.mark.parametrize("exponent", (0, 378, 382))
def test_forward_expiry_keeps_the_supplied_discount(kind, exponent):
    larger = math.ldexp(1.5, exponent)
    smaller = math.ldexp(1.0, exponent)
    asset, strike = (larger, smaller) if kind == "call" else (smaller, larger)
    market = _market("forward", asset, strike, time=0.0, carry=0.875)
    lower, upper = black76.price_bounds(kind, *market)
    assert (lower, upper) == _reference_bounds("forward", kind, market)
    for sigma in (0.0, 0.375, 64.0):
        assert black76.price(kind, *market, sigma) == lower
    assert lower == 0.875 * (larger - smaller)


@_MODELS
@_KINDS
def test_underflowed_final_amount_collapses_to_positive_zero(model, kind):
    # Forward upper bounds are exactly half the smallest subnormal: ties to zero.
    carry = 0.5 if model == "forward" else 1.0
    market = _market(model, math.ulp(0.0), math.ulp(0.0), time=1.0, carry=carry)
    lower, upper = _assert_endpoints(model, kind, market, exact=True)
    assert lower == upper == 0.0
    _assert_money(_price(model, kind, market, 0.375), 0.0, ulps=0)
    result = _api(model).implied_volatility(kind, 0.0, *market)
    _assert_solution(model, kind, market, 0.0, result)
    assert result.termination_reason == "lower_bound"


@_KINDS
@pytest.mark.parametrize("in_the_money", (False, True))
def test_forward_amount_above_half_subnormal_rounds_up(kind, in_the_money):
    smallest = math.ulp(0.0)
    larger = 2.0 * smallest if in_the_money else smallest
    asset, strike = (larger, smallest) if kind == "call" else (smallest, larger)
    # The next discount above 0.5 moves the ATM upper bound (or ITM intrinsic)
    # just above the exact halfway tie, so it must survive as one subnormal.
    market = _market(
        "forward", asset, strike, time=1.0, carry=math.nextafter(0.5, math.inf)
    )
    lower, upper = _assert_endpoints("forward", kind, market, exact=True)
    assert lower == (smallest if in_the_money else 0.0)
    assert upper == smallest


@_MODELS
@_KINDS
@pytest.mark.parametrize("marginal", (False, True))
def test_true_discounted_amount_overflow_is_rejected(model, kind, marginal):
    if model == "forward":
        carry = math.nextafter(1.0, math.inf) if marginal else 2.0
    else:
        carry = -(2.0**-52) if marginal else -1.0
    market = _market(
        model, sys.float_info.max, sys.float_info.max, time=1.0, carry=carry
    )
    with pytest.raises(spot.InputValidationError):
        _api(model).price_bounds(kind, *market)
    for sigma in (0.0, 0.375, 64.0):
        with pytest.raises(spot.InputValidationError):
            _price(model, kind, market, sigma)
    with pytest.raises(spot.InputValidationError):
        _api(model).implied_volatility(kind, 1.0, *market)


@_KINDS
@pytest.mark.parametrize(
    ("asset", "strike", "discount", "sigma"),
    [
        (6361.0, 23.0 * 2.0**-44, sys.float_info.max / 6361.0, sigma)
        for sigma in (12.0, 15.5, 20.0)
    ]
    + [
        (
            1.0 + 2.0**-51,
            11.0 * 2.0**-55,
            math.ldexp(1.0 - 5.0 * 2.0**-53, 1024),
            16.0,
        )
    ],
)
def test_forward_maximum_upper_keeps_finite_complement_prices(
    kind, asset, strike, discount, sigma
):
    if kind == "put":
        asset, strike = strike, asset
    market = _market("forward", asset, strike, time=1.0, carry=discount)
    maximum = Fraction.from_float(sys.float_info.max)
    step = Fraction.from_float(math.ulp(sys.float_info.max))
    asset_leg = Fraction.from_float(asset) * Fraction.from_float(discount)
    strike_leg = Fraction.from_float(strike) * Fraction.from_float(discount)
    assert 0 < asset_leg <= maximum
    assert 0 < strike_leg <= maximum
    expected_bounds = _reference_bounds("forward", kind, market)
    assert expected_bounds[1] == sys.float_info.max

    # Complementary normal tails avoid subtracting nearly equal CDFs.
    # Exact rational legs distinguish a legitimate maximum from true overflow.
    with localcontext(Context(prec=160)) as context:
        a = Decimal(asset_leg.numerator) / Decimal(asset_leg.denominator)
        b = Decimal(strike_leg.numerator) / Decimal(strike_leg.denominator)
        width = Decimal.from_float(sigma)
        first = (a / b).ln() / width + width / 2
        second = first - width
        if kind == "call":
            reference = a - a * _normal(-first, context.prec, cdf=True)
            reference -= b * _normal(second, context.prec, cdf=True)
        else:
            reference = b - b * _normal(second, context.prec, cdf=True)
            reference -= a * _normal(-first, context.prec, cdf=True)
    assert 0 <= maximum - Fraction(reference) <= 4 * step

    columns = (
        np.array([1.0, asset]),
        np.array([1.0, strike]),
        1.0,
        np.array([1.0, discount]),
    )
    with np.errstate(over="raise", invalid="raise"):
        scalar_bounds = black76.price_bounds(kind, *market)
        array_bounds = black76.price_bounds(kind, *columns)
        scalar = black76.price(kind, *market, sigma)
        array = black76.price(kind, *columns, sigma)
    assert scalar_bounds == expected_bounds
    for actual, expected in zip(array_bounds, expected_bounds, strict=True):
        assert isinstance(actual, np.ndarray)
        assert actual[1] == expected
    assert isinstance(array, np.ndarray)
    assert np.all(np.isfinite(array))
    assert np.all(array_bounds[0] <= array)
    assert np.all(array <= array_bounds[1])
    assert scalar_bounds[0] <= scalar <= scalar_bounds[1]
    _assert_money(scalar, float(reference), ulps=4)
    _assert_money(float(array[1]), float(reference), ulps=4)


@_KINDS
@pytest.mark.parametrize("overflow_leg", ("upper", "inactive"))
def test_forward_exact_above_maximum_products_reject_even_when_rounded_finite(
    kind, overflow_leg
):
    a = 2.0**-27 + 300.0 * 2.0**-52
    asset = 1.0 + a
    discount = math.ldexp(2.0 - 2.0 * a, 1023)
    maximum = Fraction.from_float(sys.float_info.max)
    product = Fraction.from_float(asset) * Fraction.from_float(discount)
    assert product > maximum
    assert float(product) == sys.float_info.max

    for larger, factor, invalid in (
        (asset, discount, True),
        (math.nextafter(asset, 0.0), discount, False),
        (asset, math.nextafter(discount, 0.0), False),
    ):
        exact_product = Fraction.from_float(larger) * Fraction.from_float(factor)
        assert (exact_product > maximum) == invalid
        forward, strike = larger, 1.0
        if (kind == "put") == (overflow_leg == "upper"):
            forward, strike = strike, forward
        market = _market("forward", forward, strike, time=1.0, carry=factor)
        columns = (
            np.array([1.0, forward]),
            np.array([1.0, strike]),
            1.0,
            np.array([1.0, factor]),
        )
        with np.errstate(over="raise", invalid="raise"):
            if invalid:
                for inputs in (market, columns):
                    with pytest.raises(spot.InputValidationError):
                        black76.price_bounds(kind, *inputs)
                    for sigma in (0.0, 0.375, 64.0):
                        with pytest.raises(spot.InputValidationError):
                            black76.price(kind, *inputs, sigma)
                with pytest.raises(spot.InputValidationError):
                    black76.implied_volatility(kind, 1.0, *market)
            else:
                expected_bounds = _reference_bounds("forward", kind, market)
                assert black76.price_bounds(kind, *market) == expected_bounds
                lower, upper = black76.price_bounds(kind, *columns)
                assert isinstance(lower, np.ndarray)
                assert isinstance(upper, np.ndarray)
                assert (lower[1], upper[1]) == expected_bounds
                for sigma in (0.0, 0.375, 64.0):
                    scalar = black76.price(kind, *market, sigma)
                    array = black76.price(kind, *columns, sigma)
                    assert expected_bounds[0] <= scalar <= expected_bounds[1]
                    assert np.all(np.isfinite(array))
                    assert np.all(lower <= array)
                    assert np.all(array <= upper)
                result = black76.implied_volatility(kind, expected_bounds[0], *market)
                _assert_solution("forward", kind, market, expected_bounds[0], result)
                assert result.termination_reason == "lower_bound"


@_MODELS
@_KINDS
@pytest.mark.parametrize("distance", (1, 32, 33))
def test_maximum_atm_negative_neighbors_keep_the_lower_bound_margin(
    model, kind, distance
):
    maximum = sys.float_info.max
    market = _market(model, maximum, maximum, time=1.0)
    target = float(-distance * Fraction.from_float(math.ulp(maximum)))
    with np.errstate(over="raise", invalid="raise"):
        assert _api(model).price_bounds(kind, *market) == (0.0, maximum)
        if distance == 33:
            with pytest.raises(spot.NoArbitrageError):
                _api(model).implied_volatility(kind, target, *market)
        else:
            result = _api(model).implied_volatility(kind, target, *market)
            _assert_solution(model, kind, market, target, result)
            assert result.termination_reason == "lower_bound"


@_MODELS
@_KINDS
def test_distinct_upper_bound_precedes_large_relative_lower_tolerance(model, kind):
    market = _market(model, 1.0, 1.0, time=1.0)
    target = math.nextafter(1.0, 0.0)
    with pytest.raises(spot.ImpliedVolatilityError, match="infinite"):
        _api(model).implied_volatility(
            kind, target, *market, relative_price_tolerance=2.0
        )
    result = _api(model).implied_volatility(
        kind, 0.0, *market, relative_price_tolerance=2.0
    )
    _assert_solution(model, kind, market, 0.0, result, relative=2.0)
    assert result.termination_reason == "lower_bound"
