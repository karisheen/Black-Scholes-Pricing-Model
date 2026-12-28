"""Exact-input ATM controls at two tiny-width arithmetic handoffs."""

import math
from decimal import Context, Decimal, localcontext
from itertools import pairwise

import numpy as np
import pytest

from quant_pricing import black76, black_scholes
from test_conditioned_risk import _assert_reference, _normal, _normalizer

_MODELS = pytest.mark.parametrize(
    "model", (black_scholes, black76), ids=("spot", "forward")
)
_TINY = 2.0**-1022
_MARKETS = (
    # Mantissa, exponent, maturity, equal spot rates, direct forward discount.
    (1.125, 866, 1.0, 0.0, 1.125),
    (1.375, 378, 0.7, 0.03125, 0.875),
    (1.75, 773, 2.311, -0.03125, 1.25),
    (1.0625, -40, 1.0, 0.0, 1.0),
)


def _price(model, kind, asset, time, rate, discount, volatility):
    if model is black_scholes:
        return model.price(kind, asset, asset, time, rate, volatility, rate)
    return model.price(kind, asset, asset, time, discount, volatility)


def _atm_reference(model, asset, time, rate, discount, volatility):
    """Integrate at ordinary widths; use a bounded scaled limit only when tiny."""
    with localcontext(Context(prec=110)):
        asset, time, rate, discount, volatility = (
            Decimal.from_float(float(value))
            for value in (asset, time, rate, discount, volatility)
        )
        width = volatility * time.sqrt()
        discounted = asset * (
            (-rate * time).exp() if model is black_scholes else discount
        )
        if width < Decimal("1e-100"):
            # ATM price = A*w*phi(0)*(1 - w**2/24 + ...). In this
            # bounded region the omitted relative correction is < 1e-200,
            # far below the strict price budget. No tiny CDF subtraction.
            return discounted * width * _normalizer(110)
        return discounted * (2 * _normal(width / 2, 110, cdf=True) - 1)


def _threshold_width(seam):
    if seam == "width":
        return _TINY
    # The normalized ATM premium w/sqrt(2*pi) crosses the smallest
    # normal number here. Derive the center independently of kernel constants.
    with localcontext(Context(prec=110)):
        return float(Decimal.from_float(_TINY) / _normalizer(110))


def _neighbors(center):
    return (
        math.nextafter(center, 0.0),
        center,
        math.nextafter(center, math.inf),
    )


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("seam", ("width", "normalized-product"))
@pytest.mark.parametrize("mantissa, exponent, time, rate, discount", _MARKETS)
def test_tiny_atm_handoffs_do_not_reverse_and_match_exact_inputs(
    model, kind, seam, mantissa, exponent, time, rate, discount
):
    asset = math.ldexp(mantissa, exponent)
    center = _threshold_width(seam) / math.sqrt(time)
    # At T=1 these are exactly the width threshold and both binary64
    # neighbors, not decimal approximations. Non-dyadic T exercises the
    # independently rounded volatility and square-root product as well.
    volatilities = _neighbors(center)
    references = [
        _atm_reference(model, asset, time, rate, discount, volatility)
        for volatility in volatilities
    ]
    values = [
        _price(model, kind, asset, time, rate, discount, volatility)
        for volatility in volatilities
    ]
    for actual, expected in zip(values, references, strict=True):
        assert type(actual) is float
        assert actual >= 0.0 and math.copysign(1.0, actual) == 1.0
        _assert_reference(actual, expected, "price")
    assert references[0] < references[1] < references[2]
    # A positive exact increment can round to a tie. Only forbid reversals
    # at adjacent inputs; do not demand strict ordering throughout the domain.
    assert values[0] <= values[1] <= values[2]
    if exponent < 0:
        assert float(references[0]) == float(references[-1])

    # Wider, still tiny controls have clearly resolvable increments. They
    # prevent a constant-price implementation from satisfying monotonicity.
    controls = (center / 2, center * 2)
    control_prices = [
        _price(model, kind, asset, time, rate, discount, volatility)
        for volatility in controls
    ]
    for actual, volatility in zip(control_prices, controls, strict=True):
        _assert_reference(
            actual,
            _atm_reference(model, asset, time, rate, discount, volatility),
            "price",
        )
    assert 0.0 < control_prices[0] < values[0] <= values[-1] < control_prices[1]


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("width_exponent", (-500, -768, -1012))
@pytest.mark.parametrize(
    "mantissa, exponent, time, rate, discount",
    (
        (1.125, 773, 1.0, 0.22, 1.0),
        (1.375, 866, 0.7, 0.03125, 0.875),
        (1.75, 378, 2.311, -0.03125, 1.25),
    ),
)
def test_tiny_atm_width_order_does_not_move_to_larger_widths(
    model, kind, width_exponent, mantissa, exponent, time, rate, discount
):
    asset = math.ldexp(mantissa, exponent)
    # Include 2**-1012 in the original input coordinates: transferring
    # 512 exponent bits maps it to 2**-500. References always use the
    # supplied sigma and maturity, never a rounded or transferred width.
    center = math.ldexp(1.0, width_exponent) / math.sqrt(time)
    volatilities = (center / 2, *_neighbors(center), center * 2)
    references = [
        _atm_reference(model, asset, time, rate, discount, volatility)
        for volatility in volatilities
    ]
    values = [
        _price(model, kind, asset, time, rate, discount, volatility)
        for volatility in volatilities
    ]
    vector = _price(model, kind, asset, time, rate, discount, np.array(volatilities))
    assert isinstance(vector, np.ndarray)
    assert vector.shape == (5,)
    for actual, broadcast, expected in zip(values, vector, references, strict=True):
        assert type(actual) is float
        assert actual > 0.0
        assert actual == broadcast
        _assert_reference(actual, expected, "price")
    assert all(left < right for left, right in pairwise(references))
    # Adjacent exact increments may round to ties, but never reversals.
    # Factor-two controls rule out a flat result without an arbitrary ULP cap.
    assert 0.0 < values[0] < values[1] <= values[2] <= values[3] < values[4]


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
def test_positive_subnormal_atm_width_keeps_underflow_raise_observer(model, kind):
    asset = 2.0**900
    volatilities = (math.ulp(0.0), math.nextafter(_TINY, 0.0))
    # The monetary premiums are normal. Halving either supplied width first
    # would introduce an inexact underflow that these calls must not report.
    with np.errstate(under="raise"):
        values = [
            _price(model, kind, asset, 1.0, 0.0, 1.0, volatility)
            for volatility in volatilities
        ]
        vector = _price(model, kind, asset, 1.0, 0.0, 1.0, np.array(volatilities))
    assert isinstance(vector, np.ndarray)
    assert vector.shape == (2,)
    for actual, broadcast, volatility in zip(values, vector, volatilities, strict=True):
        assert type(actual) is float
        assert math.isfinite(actual) and actual > 0.0
        assert actual == broadcast
        _assert_reference(
            actual,
            _atm_reference(model, asset, 1.0, 0.0, 1.0, volatility),
            "price",
        )


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
def test_tiny_width_true_broadcast_keeps_zero_and_ordinary_lanes_independent(
    model, kind
):
    assets = np.array([math.ldexp(1.125, 866), 2.0**382, 2.0**773, 80.0])[:, None]
    times = np.array([0.7, 0.125, 0.0, 1.25])[:, None]
    rates = np.array([0.03125, -0.03125, 0.0, 0.125])[:, None]
    discounts = np.array([0.875, 1.125, 1.25, 0.95])[:, None]
    volatilities = np.array(
        [
            0.0,
            math.ulp(0.0),
            *_neighbors(_TINY),
            _threshold_width("normalized-product"),
            0.2,
        ]
    )[None, :]
    values = _price(model, kind, assets, times, rates, discounts, volatilities)
    assert isinstance(values, np.ndarray)
    assert values.shape == (4, 7)
    assert values.dtype == np.dtype(np.float64)
    assert np.all(values >= 0.0)
    assert not np.any(np.signbit(values))
    for row, column in np.ndindex(values.shape):
        asset, time, rate, discount = (
            float(array[row, 0]) for array in (assets, times, rates, discounts)
        )
        volatility = float(volatilities[0, column])
        scalar = _price(model, kind, asset, time, rate, discount, volatility)
        assert values[row, column] == scalar
        if volatility * math.sqrt(time) == 0.0:
            assert scalar == 0.0
        else:
            _assert_reference(
                scalar,
                _atm_reference(model, asset, time, rate, discount, volatility),
                "price",
            )
    assert values[0, 1] > 0.0  # Positive computed width, non-dyadic maturity.
    assert values[1, 1] == 0.0  # Positive sigma, but computed width is zero.
    assert np.all(values[2] == 0.0)  # Expiry, including ordinary volatility.
    assert values[3, -1] > 0.0  # The ordinary lane uses the full integral oracle.


@_MODELS
@pytest.mark.parametrize("kind", ("call", "put"))
def test_computed_zero_width_is_not_revived_by_monetary_scaling(model, kind):
    asset, time, rate, discount = math.ldexp(1.375, 900), 0.125, -0.03125, 0.875
    minimum = math.ulp(0.0)
    assert minimum * math.sqrt(time) == 0.0
    assert (2 * minimum) * math.sqrt(time) > 0.0
    # The exact-input premium is representable even in the computed-zero
    # lane, but the documented deterministic convention takes precedence.
    mathematical = _atm_reference(model, asset, time, rate, discount, minimum)
    assert float(mathematical) > _TINY
    zero = _price(model, kind, asset, time, rate, discount, minimum)
    assert zero == 0.0 and math.copysign(1.0, zero) == 1.0
    positive = _price(model, kind, asset, time, rate, discount, 2 * minimum)
    _assert_reference(
        positive,
        _atm_reference(model, asset, time, rate, discount, 2 * minimum),
        "price",
    )
    assert positive > 0.0
