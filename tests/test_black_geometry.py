"""Price geometry, independent tail references, and observable error modes."""

import io
import itertools
import math
import warnings
from decimal import ROUND_DOWN, ROUND_UP, Context, Decimal, localcontext

import numpy as np
import pytest
from scipy import special

from quant_pricing import black76, black_scholes
from quant_pricing.exceptions import InputValidationError
from quant_pricing.implied_volatility import implied_volatility

_MODELS = pytest.mark.parametrize(
    "model", (black_scholes, black76), ids=("spot", "forward")
)
_WIDTHS = np.array(
    [
        0.0,
        1e-9,
        math.nextafter(0.02, 0.0),
        0.02,
        math.nextafter(0.02, math.inf),
        0.04,
        0.2,
        2.0,
        16.0,
    ]
)
_PI = Decimal(
    "3.141592653589793238462643383279502884197169399375105820974944592307816406"
    "28620899862803482534211706798214808651"
)


def _market(model, scale, x):
    if model is black_scholes:
        return scale, scale, 1.0, x
    return scale * np.exp(x), scale, 1.0, math.exp(-0.125)


def _cdf(x):
    """Decimal integral series, with an independent far-tail asymptotic sum."""
    density = (-x * x / 2).exp() / (2 * _PI).sqrt()
    if abs(x) > 16:
        square = x * x
        term = total = Decimal(1)
        # At |x| > 16 all 80 terms decrease; the first omitted term bounds
        # the relative remainder far below the binary64 comparison budget.
        for n in range(1, 80):
            term *= -(2 * n - 1) / square
            total += term
        tail = density * total / abs(x)
        return tail if x < 0 else 1 - tail
    term = total = x
    for n in range(1, 2000):
        term *= -x * x / (2 * n)
        increment = term / (2 * n + 1)
        total += increment
        if abs(increment) < Decimal("1e-100"):
            return Decimal("0.5") + total / (2 * _PI).sqrt()
    raise AssertionError("normal reference did not converge")


def _reference(model, kind, market, volatility):
    with localcontext(Context(prec=110)):
        asset, strike, time, carry = (
            Decimal.from_float(float(value)) for value in market
        )
        width = Decimal.from_float(volatility) * time.sqrt()
        x = (asset / strike).ln()
        if model is black_scholes:
            x += carry * time
            strike *= (-carry * time).exp()
        else:
            asset *= carry
            strike *= carry
        first = x / width + width / 2
        second = x / width - width / 2
        if kind == "call":
            return asset * _cdf(first) - strike * _cdf(second)
        return strike * _cdf(-second) - asset * _cdf(-first)


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize(
    ("scale", "x", "width"),
    [
        (math.exp(512), 0.25 + 2**-46, 0.02),
        (math.exp(512), 0.25 + 2**-46, math.nextafter(0.02, math.inf)),
        (math.exp(-512), -0.25, math.nextafter(0.02, math.inf)),
        (math.exp(512), 0.01, 0.2),
        (math.exp(-512), -0.01, 0.2),
        (math.exp(512), 0.2202, 0.2),
        (math.exp(-512), -0.2202, 0.2),
        (math.exp(512), -0.8, 0.02),
        (math.exp(512), 0.8, math.nextafter(0.02, math.inf)),
    ],
)
def test_prices_match_independent_decimal_geometry(model, kind, scale, x, width):
    market = _market(model, scale, x)
    expected = _reference(model, kind, market, width)
    actual = model.price(kind, *market, width)
    with localcontext(Context(prec=110)):
        budget = Decimal("1e-10") * abs(expected) + 8 * Decimal.from_float(
            math.ulp(float(expected))
        )
        assert abs(Decimal.from_float(actual) - expected) <= budget


@_MODELS
@pytest.mark.parametrize("scale", (math.exp(-512), 1.0, math.exp(512)))
def test_broadcast_bounds_parity_scale_and_width_monotonicity(model, scale):
    x = np.array([-0.25, -0.01, 0.0, 0.01, 0.25])[:, None]
    market = _market(model, scale, x)
    base_market = _market(model, 1.0, x)
    quotes = {}
    bounds = {}
    for kind in ("call", "put"):
        values = model.price(kind, *market, _WIDTHS)
        lower, upper = model.price_bounds(kind, *market)
        assert values.shape == (x.size, _WIDTHS.size)
        assert np.all(np.isfinite(values))
        assert np.all(lower <= values)
        assert np.all(values <= upper)
        # Only final binary64 rounding is allowed at adjacent width samples.
        assert np.all(np.diff(values, axis=1) >= -8 * np.spacing(values[:, 1:]))
        np.testing.assert_allclose(
            values / scale,
            model.price(kind, *base_market, _WIDTHS),
            rtol=1e-10,
            atol=0.0,
        )
        for row, money in enumerate(x[:, 0]):
            scalar_market = _market(model, scale, float(money))
            scalar_values = [
                model.price(kind, *scalar_market, float(width)) for width in _WIDTHS
            ]
            np.testing.assert_allclose(
                values[row], scalar_values, rtol=8 * np.finfo(float).eps, atol=0.0
            )
        quotes[kind], bounds[kind] = values, lower
    np.testing.assert_allclose(
        quotes["call"] - quotes["put"],
        np.broadcast_to(bounds["call"] - bounds["put"], quotes["call"].shape),
        rtol=1e-10,
        atol=0.0,
    )


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("scale", (math.exp(-512), 1.0, math.exp(512)))
@pytest.mark.parametrize(
    ("x", "boundary"),
    [
        (0.0, 1.0),
        (0.5, 1.0),
        (-0.5, 1.0),
        (0.22, 0.2),
        (-0.22, 0.2),
        (0.2202, 0.2),
        (-0.2202, 0.2),
        (2.0, 2.0),
        (0.0, 0.08),
        (0.04, 0.08),
        (-0.04, 0.08),
        (0.44, 0.08),
        (-0.44, 0.08),
        (1.22, 0.2),
        (-1.22, 0.2),
        (0.0, 10.0),
        (0.01, 10.0),
        (-0.01, 10.0),
        (0.0, 12.0),
        (0.01, 12.0),
        (-0.01, 12.0),
        (0.25, 12.0),
        (-0.25, 12.0),
    ],
)
def test_time_value_regime_transitions_match_geometry(model, kind, scale, x, boundary):
    market = _market(model, scale, x)
    # Derive the Mills boundary from the actual binary market, including the
    # forward model's rounded exp(x), rather than assuming an exact log ratio.
    if boundary == 0.2 or boundary in (10.0, 12.0):
        with localcontext(Context(prec=110)):
            asset, strike, time, carry = (
                Decimal.from_float(float(value)) for value in market
            )
            money = (asset / strike).ln()
            if model is black_scholes:
                money += carry * time
            if boundary in (10.0, 12.0):
                distance = Decimal.from_float(boundary / 2)
            else:
                distance = Decimal(6) if abs(x) == 1.22 else Decimal(1)
            root = (distance * distance + 2 * abs(money)).sqrt()
            boundary = float(
                root + distance if boundary in (10.0, 12.0) else root - distance
            )
    widths = np.array(
        [
            boundary * 0.99,
            math.nextafter(boundary, 0.0),
            boundary,
            math.nextafter(boundary, math.inf),
            boundary * 1.01,
        ]
    )
    values = model.price(kind, *market, widths)
    assert np.all(np.diff(values) >= -8 * np.spacing(values[1:]))
    for width, actual in zip(widths, values, strict=True):
        expected = _reference(model, kind, market, float(width))
        with localcontext(Context(prec=110)):
            budget = Decimal("1e-10") * abs(expected) + 8 * Decimal.from_float(
                math.ulp(float(expected))
            )
            assert abs(Decimal.from_float(float(actual)) - expected) <= budget


@_MODELS
@pytest.mark.parametrize("scale", (math.exp(-512), 1.0, math.exp(512), 1e308))
@pytest.mark.parametrize("x", (-0.25, -0.01, 0.0, 0.01, 0.25))
def test_saturated_prices_use_discounted_upper_without_overflow(model, scale, x):
    market = _market(model, scale, x)
    widths = np.array([12.5, 16.0, 24.0, 64.0])
    quotes = {}
    bounds = {}
    with np.errstate(over="raise", invalid="raise"):
        for kind in ("call", "put"):
            values = model.price(kind, *market, widths)
            lower, upper = model.price_bounds(kind, *market)
            assert np.all(np.isfinite(values))
            assert np.all(lower <= values)
            assert np.all(values <= upper)
            assert np.all(np.diff(values) >= -8 * np.spacing(values[1:]))
            assert values[-1] == upper
            for width, actual in zip(widths[:2], values[:2], strict=True):
                expected = _reference(model, kind, market, float(width))
                with localcontext(Context(prec=110)):
                    budget = Decimal("1e-10") * abs(expected) + 8 * Decimal.from_float(
                        math.ulp(float(expected))
                    )
                    assert abs(Decimal.from_float(float(actual)) - expected) <= budget
            quotes[kind], bounds[kind] = values, lower
    np.testing.assert_allclose(
        quotes["call"] - quotes["put"],
        np.full(widths.shape, bounds["call"] - bounds["put"]),
        rtol=1e-10,
        atol=0.0,
    )


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
def test_mixed_price_regimes_preserve_scalar_broadcast_geometry(model, kind):
    distances = np.array([0.2202, -0.2202, 0.44, -0.44, 1.22, -1.22, 0.01])
    widths = np.array([0.2, 0.2, 0.08, 0.08, 0.2, 0.2, 16.0])
    market = _market(model, math.exp(512), distances)
    values = model.price(kind, *market, widths)
    lower, upper = model.price_bounds(kind, *market)
    assert np.all(lower <= values)
    assert np.all(values <= upper)
    for distance, width, value in zip(distances, widths, values, strict=True):
        scalar_market = _market(model, math.exp(512), float(distance))
        scalar = model.price(kind, *scalar_market, float(width))
        assert abs(value - scalar) <= 8 * math.ulp(scalar)
        expected = _reference(model, kind, scalar_market, float(width))
        with localcontext(Context(prec=110)):
            budget = Decimal("1e-10") * abs(expected) + 8 * Decimal.from_float(
                math.ulp(float(expected))
            )
            assert abs(Decimal.from_float(float(value)) - expected) <= budget


def test_large_scale_itm_transition_remains_intrinsic_and_invertible():
    spot = math.exp(512)
    rate = 0.25 + 2**-46
    lower, upper = black_scholes.price_bounds("call", spot, spot, 1.0, rate)
    values = [
        black_scholes.price("call", spot, spot, 1.0, rate, width)
        for width in (0.0, 0.01, 0.02, math.nextafter(0.02, math.inf), 0.021)
    ]
    assert all(lower <= value <= upper for value in values)
    assert all(left <= right for left, right in itertools.pairwise(values))
    for target in values:
        result = implied_volatility("call", target, spot, spot, 1.0, rate)
        assert result.converged
        assert result.termination_reason == "lower_bound"
        assert result.model_price == lower
        assert result.residual == lower - target


@pytest.mark.parametrize("rounding", (ROUND_UP, ROUND_DOWN))
def test_carry_repair_is_independent_of_hostile_decimal_context(rounding):
    rate = -math.log(0.99)
    market = (np.array([99.0, 120.0]), 100.0, 1.0, rate, 0.2)
    expected_terms = black_scholes.d1_d2(*market)
    expected_price = black_scholes.price("call", *market)
    expected_scalar = black_scholes.d1_d2(99.0, 100.0, 1.0, rate, 0.2)
    with localcontext() as context:
        context.prec = 3
        context.rounding = rounding
        context.Emin, context.Emax, context.clamp = -1, 1, 1
        for signal in context.traps:
            context.traps[signal] = True
        context.clear_flags()
        actual_terms = black_scholes.d1_d2(*market)
        actual_price = black_scholes.price("call", *market)
        actual_scalar = black_scholes.d1_d2(99.0, 100.0, 1.0, rate, 0.2)
        assert not any(context.flags.values())
    np.testing.assert_array_equal(actual_terms, expected_terms)
    np.testing.assert_array_equal(actual_price, expected_price)
    assert actual_scalar == expected_scalar


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("scale", (1e-120, 1.0, 1e120))
@pytest.mark.parametrize("width", (0.02, math.nextafter(0.02, math.inf), 0.2))
def test_inverse_diagnostics_reprice_in_original_units(model, kind, scale, width):
    market = _market(model, scale, 0.01)
    target = model.price(kind, *market, width)
    inverse = implied_volatility if model is black_scholes else model.implied_volatility
    result = inverse(kind, target, *market, volatility_tolerance=1e-13)
    _, upper = model.price_bounds(kind, *market)
    assert result.converged
    assert result.volatility == pytest.approx(width, rel=1e-8, abs=0.0)
    assert result.target_price == target
    assert result.model_price == model.price(kind, *market, result.volatility)
    assert result.residual == result.model_price - target
    assert result.price_scale == upper
    assert result.normalized_residual == result.residual / upper
    assert abs(result.normalized_residual) <= 1e-12


def _observe_underflow(action, mode):
    events = []
    output = io.StringIO()
    previous = np.geterrcall()
    try:
        np.seterrcall(
            output
            if mode == "log"
            else lambda message, flag: events.append((message, flag))
        )
        with np.errstate(under=mode), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = action()
        if mode == "warn":
            events = [(warning.category, str(warning.message)) for warning in caught]
        elif mode == "log":
            events = output.getvalue().splitlines()
        return value, events
    finally:
        np.seterrcall(previous)


@pytest.mark.parametrize("mode", ("warn", "call", "log"))
@pytest.mark.parametrize(
    ("rate", "dividend"), ((1e-300, 0.0), (0.0, 1e-300), (1e-300, 1e-300))
)
def test_discount_product_diagnostics_preserve_conditioned_prices(mode, rate, dividend):
    time, volatility = 1e-20, 1e10
    market = (100.0, 100.0, time, rate)
    with np.errstate(under="ignore"):
        expected_price = black_scholes.price("call", *market, volatility, dividend)
        expected_terms = black_scholes.d1_d2(*market, volatility, dividend)

    def bounds():
        return black_scholes.price_bounds("call", *market, dividend)

    def price_diagnostics():
        bounds()
        # A price also standardizes the two nominal discount products. Compare
        # observable operations, rather than pinning a solver iteration count.
        np.multiply(np.float64(rate), np.float64(time))
        np.multiply(np.float64(dividend), np.float64(time))

    _, bounds_events = _observe_underflow(bounds, mode)
    terms, term_events = _observe_underflow(
        lambda: black_scholes.d1_d2(*market, volatility, dividend), mode
    )
    _, expected_events = _observe_underflow(price_diagnostics, mode)
    value, actual_events = _observe_underflow(
        lambda: black_scholes.price("call", *market, volatility, dividend), mode
    )
    assert bounds_events
    assert term_events == bounds_events
    assert actual_events == expected_events
    assert terms == expected_terms
    assert value == expected_price
    with (
        np.errstate(under="raise"),
        pytest.raises(FloatingPointError, match="underflow"),
    ):
        black_scholes.price("call", *market, volatility, dividend)


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
def test_explicit_scipy_underflow_keeps_broadcast_diagnostic_order(model, kind):
    widths = np.array([0.001, 0.2, 0.0005])
    asset = 120.0 if kind == "call" else 80.0
    first, second = black_scholes.d1_d2(asset, 100.0, 1.0, 0.0, widths)
    market = (asset, 100.0, 1.0, 0.0 if model is black_scholes else 1.0)
    with (
        special.errstate(underflow="warn"),
        warnings.catch_warnings(record=True) as expected,
    ):
        warnings.simplefilter("always")
        special.log_ndtr(first if kind == "call" else -second)
        special.log_ndtr(second if kind == "call" else -first)
    with special.errstate(underflow="ignore"):
        reference = model.price(kind, *market, widths)
    with (
        special.errstate(underflow="warn"),
        warnings.catch_warnings(record=True) as actual,
    ):
        warnings.simplefilter("always")
        value = model.price(kind, *market, widths)
    diagnostics = [(item.category, str(item.message)) for item in expected]
    assert [(item.category, str(item.message)) for item in actual] == diagnostics
    np.testing.assert_array_equal(value, reference)
    with special.errstate(underflow="raise"):
        try:
            special.log_ndtr(first if kind == "call" else -second)
            special.log_ndtr(second if kind == "call" else -first)
        except special.SpecialFunctionError:
            with pytest.raises(special.SpecialFunctionError, match="underflow"):
                model.price(kind, *market, widths)
        else:
            np.testing.assert_array_equal(model.price(kind, *market, widths), reference)
        with pytest.raises(InputValidationError, match="strictly positive"):
            model.price(kind, -1.0, *market[1:], widths)
