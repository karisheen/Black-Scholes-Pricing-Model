"""Exact-input standardized terms in selected drift-cancellation neighborhoods."""

import math
from decimal import Context, Decimal, localcontext

import numpy as np
import pytest

from quant_pricing import _black, black_scholes

# S/K = 3/5, T = 3/8, q = -1/32. Rates place the carry residual
# near fractions 1/2, 1/4, 2**-12, 2**-13, 2e-4, and 1e-4 of log(S/K).
# Volatilities put the remaining log-forward distance near a variance root.
# These are fixed input coordinates, not expected implementation outputs.
_CARRY_ROOTS = (
    ("0x1.4cb93f8ac1b18p-1", "0x1.2ac94a6c96239p+0"),
    ("0x1.fb15df50228a3p-1", "0x1.a68c313b56737p-1"),
    ("0x1.54a373f6c9056p+0", "0x1.a68c313b56737p-6"),
    ("0x1.54ae59c0c55b7p+0", "0x1.2ac94a6c96239p-6"),
    ("0x1.54a764c0700abp+0", "0x1.7e724ac86e420p-6"),
    ("0x1.54b0522598de1p+0", "0x1.0e6e33fd0420fp-6"),
)


def _reference_terms(inputs):
    # Decimal.from_float preserves the inputs exactly. Separate logarithms
    # avoid borrowing the production log-ratio or rounded carry/width.
    with localcontext(Context(prec=110)):
        spot, strike, time, rate, sigma, dividend = map(Decimal.from_float, inputs)
        log_forward = spot.ln() - strike.ln() + (rate - dividend) * time
        half_variance = sigma * sigma * time / 2
        width = sigma * time.sqrt()
        return (
            (log_forward + half_variance) / width,
            (log_forward - half_variance) / width,
        )


def _assert_term(actual, expected):
    # The existing residual engineering allowance, with no absolute floor.
    with localcontext(Context(prec=110)):
        error = abs(Decimal.from_float(float(actual)) - expected)
        budget = Decimal(2) ** -50 * abs(expected) + 2 * Decimal.from_float(
            math.ulp(float(expected))
        )
        assert error <= budget, (actual, expected, error, budget)
        if expected:
            assert math.copysign(1.0, actual) == math.copysign(1.0, float(expected))


def _check_adjacent_rate_and_volatility(inputs):
    spot, strike, time, rate, sigma, dividend = inputs
    rates = (math.nextafter(rate, -math.inf), rate, math.nextafter(rate, math.inf))
    sigmas = (math.nextafter(sigma, 0.0), sigma, math.nextafter(sigma, math.inf))
    terms = black_scholes.d1_d2(
        spot,
        strike,
        time,
        np.array(rates)[:, None],
        np.array(sigmas)[None, :],
        dividend,
    )
    for values in terms:
        assert isinstance(values, np.ndarray)
        assert values.shape == (3, 3)
        assert values.dtype == np.dtype(np.float64)
    for row, adjacent_rate in enumerate(rates):
        for column, adjacent_sigma in enumerate(sigmas):
            market = (spot, strike, time, adjacent_rate, adjacent_sigma, dividend)
            reference = _reference_terms(market)
            scalar_terms = black_scholes.d1_d2(*market)
            for values, scalar, expected in zip(
                terms, scalar_terms, reference, strict=True
            ):
                assert isinstance(values, np.ndarray)
                assert type(scalar) is float
                _assert_term(scalar, expected)
                _assert_term(values[row, column], expected)
                assert values[row, column] == scalar


@pytest.mark.parametrize("root_sign", (1, -1), ids=("d1", "d2"))
@pytest.mark.parametrize("residual_sign", (-1, 1))
@pytest.mark.parametrize("fraction", (2.0**-13, 2.0**-12, 2.0**-11))
@pytest.mark.parametrize(
    ("time", "sigma"),
    ((1.0, 0.25), (4.0, 2.0**-8), (0.33, 1.5), (0.7, 0.37)),
)
def test_equal_spot_drift_residuals_across_small_fraction(
    root_sign, residual_sign, fraction, time, sigma
):
    # At S=K, d_root/w = (r-q)/sigma**2 +/- 1/2. Exercise both
    # residual signs inside, at, and outside the former 2**-12 cutoff,
    # with dyadic and non-dyadic widths and adjacent original inputs.
    dividend = -0.03125
    with localcontext(Context(prec=110)):
        variance = Decimal.from_float(sigma) ** 2
        rate = float(
            Decimal.from_float(dividend)
            - root_sign * variance / 2
            + residual_sign * variance * Decimal.from_float(fraction)
        )
    _check_adjacent_rate_and_volatility((128.0, 128.0, time, rate, sigma, dividend))


@pytest.mark.parametrize("direction", (1, -1), ids=("d1", "d2"))
def test_non_dyadic_time_drift_witness(direction):
    rate = direction * float.fromhex("-0x1.1fdbffffffffep+0")
    _check_adjacent_rate_and_volatility((128.0, 128.0, 0.33, rate, 1.5, 0.0))


@pytest.mark.parametrize("extended", (True, False), ids=("native", "portable"))
@pytest.mark.parametrize("direction", (1, -1), ids=("d1", "d2"))
@pytest.mark.parametrize(("rate_hex", "sigma_hex"), _CARRY_ROOTS)
def test_carry_handoff_log_and_variance_roots(
    monkeypatch, extended, direction, rate_hex, sigma_hex
):
    if not extended:
        monkeypatch.setattr(_black, "_HAS_EXTENDED", False)
    spot, strike = (3.0, 5.0) if direction == 1 else (5.0, 3.0)
    rate = direction * float.fromhex(rate_hex)
    dividend = direction * -0.03125
    sigma = float.fromhex(sigma_hex)
    _check_adjacent_rate_and_volatility((spot, strike, 0.375, rate, sigma, dividend))


@pytest.mark.parametrize("extended", (True, False), ids=("native", "portable"))
@pytest.mark.parametrize("root_sign", (1, -1), ids=("d1", "d2"))
@pytest.mark.parametrize("residual_sign", (-1, 1))
@pytest.mark.parametrize("fraction", (0.25, 2.0**-8))
@pytest.mark.parametrize(("time", "sigma"), ((1.0, 0.25), (0.7, 0.37)))
def test_equal_spot_moderate_drift_boundaries(
    monkeypatch, extended, root_sign, residual_sign, fraction, time, sigma
):
    if not extended:
        monkeypatch.setattr(_black, "_HAS_EXTENDED", False)
    # Construct the original rate from d_root / width = +/- fraction.
    # Adjacent rates and volatilities straddle both precision handoffs.
    dividend = -0.03125
    with localcontext(Context(prec=110)):
        variance = Decimal.from_float(sigma) ** 2
        rate = float(
            Decimal.from_float(dividend)
            - root_sign * variance / 2
            + residual_sign * variance * Decimal.from_float(fraction)
        )
    _check_adjacent_rate_and_volatility((128.0, 128.0, time, rate, sigma, dividend))


@pytest.mark.parametrize("extended", (True, False), ids=("native", "portable"))
def test_mixed_drift_geometry_is_shape_and_input_independent(monkeypatch, extended):
    if not extended:
        monkeypatch.setattr(_black, "_HAS_EXTENDED", False)
    # Mix ordinary non-root drift, no cancellation, severe roots and unequal
    # assets. Every expectation comes from these original binary64 inputs.
    markets = np.array(
        [
            (128.0, 128.0, 1.0, 0.03, 0.25, 0.01),
            (128.0, 128.0, 1.0, 0.01, 0.25, 0.01),
            (120.0, 128.0, 0.7, 0.03, 0.25, 0.01),
            (128.0, 128.0, 0.7, -0.04, 0.25, -0.01),
            (128.0, 128.0, 1.0, -0.03125 + 2.0**-24, 0.25, 0.0),
            (128.0, 128.0, 1.0, 0.03125 - 2.0**-24, 0.25, 0.0),
            (math.nextafter(128.0, math.inf), 128.0, 1.0, -0.03125, 0.25, 0.0),
            (math.nextafter(128.0, 0.0), 128.0, 1.0, 0.03125, 0.25, 0.0),
        ],
        dtype=np.float64,
    )
    sigmas = np.array(
        [[math.nextafter(0.25, 0.0), 0.25, math.nextafter(0.25, math.inf)]]
    )
    inputs = tuple(
        sigmas if column == 4 else markets[:, column, None] for column in range(6)
    )
    original_inputs = tuple(value.copy() for value in inputs)
    terms = black_scholes.d1_d2(*inputs)
    reversed_terms = black_scholes.d1_d2(
        *(value if column == 4 else value[::-1] for column, value in enumerate(inputs))
    )
    for values, reversed_values in zip(terms, reversed_terms, strict=True):
        assert isinstance(values, np.ndarray)
        assert isinstance(reversed_values, np.ndarray)
        assert values.shape == (len(markets), 3)
        assert values.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(values, reversed_values[::-1])
    for row, market in enumerate(markets):
        spot, strike, time, rate, _, dividend = map(float, market)
        for column, sigma in enumerate(sigmas[0]):
            coordinates = (spot, strike, time, rate, float(sigma), dividend)
            scalar_terms = black_scholes.d1_d2(*coordinates)
            reference = _reference_terms(coordinates)
            for values, scalar, expected in zip(
                terms, scalar_terms, reference, strict=True
            ):
                assert isinstance(values, np.ndarray)
                assert type(scalar) is float
                _assert_term(scalar, expected)
                _assert_term(values[row, column], expected)
                assert values[row, column] == scalar
    for value, original in zip(inputs, original_inputs, strict=True):
        np.testing.assert_array_equal(value, original)
