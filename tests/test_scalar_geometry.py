"""Exact public scalar pricing, inversion, and diagnostic parity."""

import io
import math
import warnings
from decimal import localcontext

import numpy as np
import pytest
from scipy import special

from quant_pricing import _black, black76, black_scholes
from quant_pricing.exceptions import ImpliedVolatilityError, NoArbitrageError
from quant_pricing.implied_volatility import implied_volatility

_MODELS = pytest.mark.parametrize(
    "model", (black_scholes, black76), ids=("spot", "forward")
)
_SCALARS = pytest.mark.parametrize(
    "scalar", (float, np.float64, np.asarray), ids=("python", "numpy", "zero-d")
)


class _FloatWithArrayMetadata(float):
    @property
    def ndim(self):
        raise AssertionError("custom scalar metadata must not be inspected")


@pytest.mark.parametrize(
    "scalar",
    (
        float,
        np.float32,
        np.float64,
        np.asarray,
        lambda value: np.asarray(value, dtype=np.float32),
        _FloatWithArrayMetadata,
    ),
    ids=("python", "float32", "float64", "zero-d", "zero-d-float32", "custom"),
)
@pytest.mark.parametrize(
    ("kernel", "arguments"),
    (
        (_black.log_forward, (3.0, 2.0, 1.0, 0.03, 0.01)),
        (_black.black_price, (True, 0.0, 0.0, 0.0, 0.2, 0.1, -0.1)),
        (_black.black_price, (False, 0.0, 0.0, 0.0, 0.2, 0.1, -0.1)),
    ),
    ids=("log-forward", "call", "put"),
)
def test_scalar_kernel_normalization_matches_array_path(kernel, arguments, scalar):
    values = tuple(
        value if type(value) is bool else scalar(value) for value in arguments
    )
    # Explicit reporting selects the original normalization and array arithmetic.
    with np.errstate(divide="raise", over="warn", under="ignore", invalid="warn"):
        expected = kernel(*values)
    with (
        np.errstate(divide="warn", over="warn", under="ignore", invalid="warn"),
        special.errstate(underflow="ignore"),
    ):
        actual = kernel(*values)
    assert type(actual) is type(expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _market(model, scale, money, width):
    if model is black_scholes:
        return scale, scale, 1.0, money, width
    return scale * np.exp(money), scale, 1.0, 0.97, width


def _assert_quote(model, kind, market, scalar):
    expected = model.price(kind, *(np.array([value]) for value in market))
    actual = model.price(kind, *(scalar(value) for value in market))
    assert type(actual) is float
    assert isinstance(expected, np.ndarray)
    assert expected.shape == (1,)
    assert expected.dtype == np.dtype(np.float64)
    assert np.float64(actual).tobytes() == expected.tobytes()


@_MODELS
@_SCALARS
@pytest.mark.parametrize("kind", ("call", "put"))
def test_randomized_scalar_prices_match_singleton_arrays(model, scalar, kind):
    random = np.random.default_rng(20261227)
    for _ in range(32):
        scale = float(np.exp(random.uniform(-100.0, 100.0)))
        money = float(random.uniform(-2.0, 2.0))
        width = float(np.exp(random.uniform(-5.0, 2.0)))
        _assert_quote(model, kind, _market(model, scale, money, width), scalar)


@_MODELS
@_SCALARS
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize(
    ("money", "width"),
    [
        (0.0, 0.0),
        (0.0, 1e-100),
        (0.0, 0.2),
        (0.0, 0.4),
        (0.22, 0.2),
        (-0.22, 0.2),
        (0.82, 0.2),
        (-0.82, 0.2),
        (1.02, 0.2),
        (-1.02, 0.2),
        (6.4, 0.1),
        (-6.4, 0.1),
        (0.0, 10.0),
        (0.01, 10.0),
        (0.0, 12.0),
    ],
)
def test_scalar_regime_boundaries_match_singleton_arrays(
    model, scalar, kind, money, width
):
    widths = (
        (width,)
        if width == 0.0
        else (math.nextafter(width, 0.0), width, math.nextafter(width, math.inf))
    )
    for value in widths:
        _assert_quote(model, kind, _market(model, 100.0, money, value), scalar)


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("log_scale", (-512.0, -230.0, 230.0, 512.0))
def test_scalar_scale_guard_matches_singleton_arrays(model, kind, log_scale):
    for scale_log in (
        math.nextafter(log_scale, -math.inf),
        log_scale,
        math.nextafter(log_scale, math.inf),
    ):
        market = _market(model, float(np.exp(scale_log)), -0.44, 0.08)
        _assert_quote(model, kind, market, np.float64)


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
def test_mixed_geometry_broadcast_matches_singleton_prices(model, kind):
    money = np.array([0.0, 0.01, -0.22, 0.82, -1.02, 6.4, 0.01, 0.0])
    widths = np.array([0.0, 1e-100, 0.2, 0.2, 0.2, 0.1, 10.0, 16.0])
    market = _market(model, 100.0, money, widths)
    actual = model.price(kind, *market)
    assert isinstance(actual, np.ndarray)
    columns = np.broadcast_arrays(*market)
    expected = np.array(
        [
            model.price(kind, *(float(column[index]) for column in columns))
            for index in range(widths.size)
        ]
    )
    assert actual.tobytes() == expected.tobytes()


@_SCALARS
@pytest.mark.parametrize("spot", (50.0, 99.0, 100.0, 200.0, 201.0))
def test_scalar_standardized_terms_keep_carry_cancellation_repair(scalar, spot):
    rate = -math.log(spot / 100.0)
    for carry in (
        math.nextafter(rate, -math.inf),
        rate,
        math.nextafter(rate, math.inf),
    ):
        market = (spot, 100.0, 1.0, carry, 0.2, 0.0)
        expected = black_scholes.d1_d2(*(np.array([value]) for value in market))
        with localcontext() as context:
            context.prec = 3
            context.Emin, context.Emax = -1, 1
            for signal in context.traps:
                context.traps[signal] = True
            context.clear_flags()
            actual = black_scholes.d1_d2(*(scalar(value) for value in market))
            assert not any(context.flags.values())
        for value, reference in zip(actual, expected, strict=True):
            assert type(value) is float
            assert np.float64(value).tobytes() == reference.tobytes()


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("width", (0.08, 0.2, 0.4, 1.2))
def test_scalar_inverse_matches_public_reporting_path_exactly(model, kind, width):
    market = _market(model, 100.0, 0.01, width)
    target = model.price(kind, *market)
    inverse = implied_volatility if model is black_scholes else model.implied_volatility
    actual = inverse(kind, target, *market[:-1], volatility_tolerance=1e-13)
    # Explicit reporting retains the public, nonspecialized solve path.
    with np.errstate(divide="raise"):
        expected = inverse(kind, target, *market[:-1], volatility_tolerance=1e-13)
    assert actual == expected
    assert actual.converged
    assert actual.volatility == pytest.approx(width, rel=1e-8, abs=0.0)
    assert actual.model_price == model.price(kind, *market[:-1], actual.volatility)
    assert (
        np.float64(actual.residual).tobytes()
        == np.float64(actual.model_price - target).tobytes()
    )


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("bound", ("below", "upper"))
def test_scalar_inverse_errors_match_reporting_path(model, kind, bound):
    market = _market(model, 100.0, 0.01, 0.2)[:-1]
    lower, upper = model.price_bounds(kind, *market)
    target = lower - 1.0 if bound == "below" else upper
    error = NoArbitrageError if bound == "below" else ImpliedVolatilityError
    inverse = implied_volatility if model is black_scholes else model.implied_volatility
    with pytest.raises(error) as actual:
        inverse(kind, target, *market)
    with np.errstate(divide="raise"), pytest.raises(error) as expected:
        inverse(kind, target, *market)
    assert str(actual.value) == str(expected.value)


def _numpy_observation(action, mode):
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
            try:
                value = action()
            except FloatingPointError as error:
                result = type(error), str(error)
            else:
                result = np.asarray(value, dtype=np.float64).tobytes()
        diagnostics = [(warning.category, str(warning.message)) for warning in caught]
        return result, diagnostics, events, output.getvalue()
    finally:
        np.seterrcall(previous)


@_SCALARS
@pytest.mark.parametrize("mode", ("warn", "raise", "call", "print", "log"))
def test_scalar_numpy_underflow_diagnostics_match_singleton_arrays(scalar, mode, capfd):
    market = (100.0, 100.0, 1e-20, 1e-300, 1e10, 1e-300)
    expected = _numpy_observation(
        lambda: black_scholes.price("call", *(np.array([value]) for value in market)),
        mode,
    )
    expected_output = capfd.readouterr()
    actual = _numpy_observation(
        lambda: black_scholes.price("call", *(scalar(value) for value in market)),
        mode,
    )
    assert actual == expected
    assert capfd.readouterr() == expected_output


@_MODELS
@_SCALARS
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("mode", ("ignore", "warn", "raise"))
def test_scalar_scipy_diagnostics_match_singleton_arrays(model, scalar, kind, mode):
    market = _market(model, 100.0, 0.2 if kind == "call" else -0.2, 0.001)
    outcomes = []
    for convert in (lambda value: np.array([value]), scalar):
        with (
            special.errstate(underflow=mode),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            try:
                value = model.price(kind, *(convert(value) for value in market))
            except special.SpecialFunctionError as error:
                result = type(error), str(error)
            else:
                result = np.asarray(value, dtype=np.float64).tobytes()
        outcomes.append(
            (result, [(warning.category, str(warning.message)) for warning in caught])
        )
    assert outcomes[0] == outcomes[1]
