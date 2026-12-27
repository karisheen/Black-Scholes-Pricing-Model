"""Tests for safeguarded Black-Scholes-Merton implied volatility."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import special

from quant_pricing.black_scholes import OptionType, greeks, price, price_bounds
from quant_pricing.exceptions import (
    ImpliedVolatilityError,
    InputValidationError,
    NoArbitrageError,
)
from quant_pricing.implied_volatility import implied_volatility


@pytest.mark.parametrize("option_type", list(OptionType))
@pytest.mark.parametrize(
    ("spot", "strike", "time", "rate", "volatility", "dividend_yield"),
    [
        (100.0, 100.0, 1.0, 0.05, 0.2, 0.0),
        (50.0, 100.0, 0.05, -0.02, 0.7, 0.01),
        (150.0, 80.0, 5.0, 0.08, 0.12, 0.04),
        (100.0, 130.0, 15.0, -0.01, 1.5, 0.03),
    ],
)
def test_recovers_volatility_across_regimes(
    option_type: OptionType,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    volatility: float,
    dividend_yield: float,
) -> None:
    target = price(option_type, spot, strike, time, rate, volatility, dividend_yield)
    assert isinstance(target, float)

    result = implied_volatility(
        option_type,
        target,
        spot,
        strike,
        time,
        rate,
        dividend_yield,
        initial_guess=0.3,
        price_tolerance=1e-11,
        relative_price_tolerance=0.0,
        volatility_tolerance=1e-12,
    )

    assert result.converged
    # Deep out-of-the-money prices have low vega, so price-space convergence
    # cannot imply the same volatility-space precision as near-the-money cases.
    assert result.volatility == pytest.approx(volatility, rel=5e-8, abs=2e-9)
    assert abs(result.residual) <= 1e-9
    assert result.iterations <= 100
    assert result.method == "safeguarded-newton"
    assert math.isfinite(result.normalized_residual)


def test_intrinsic_bound_maps_to_zero_volatility() -> None:
    lower, _ = price_bounds("call", 120.0, 100.0, 2.0, 0.03, 0.01)
    assert isinstance(lower, float)

    result = implied_volatility("call", lower, 120.0, 100.0, 2.0, 0.03, 0.01)

    assert result.volatility == 0.0
    assert result.iterations == 0
    assert result.residual == 0.0
    assert result.bracket == (0.0, 0.0)
    assert result.termination_reason == "lower_bound"


@pytest.mark.parametrize(
    ("option_type", "target"),
    [
        ("call", -0.01),
        ("call", 100.01),
        ("put", -0.01),
        ("put", 100.01 * math.exp(-0.02)),
    ],
)
def test_rejects_prices_outside_no_arbitrage_bounds(
    option_type: str, target: float
) -> None:
    with pytest.raises(NoArbitrageError, match="no-arbitrage bounds"):
        implied_volatility(
            option_type,
            target,
            100.0,
            100.0,
            1.0,
            0.02,
        )


@pytest.mark.parametrize("option_type", list(OptionType))
def test_upper_bound_requires_infinite_volatility(
    option_type: OptionType,
) -> None:
    _, upper = price_bounds(option_type, 100.0, 90.0, 2.0, 0.03, 0.01)
    assert isinstance(upper, float)

    with pytest.raises(ImpliedVolatilityError, match="infinite volatility"):
        implied_volatility(option_type, upper, 100.0, 90.0, 2.0, 0.03, 0.01)


def test_reports_failure_when_maximum_volatility_cannot_bracket_root() -> None:
    target = price("put", 100.0, 100.0, 1.0, 0.02, 3.0)
    assert isinstance(target, float)

    with pytest.raises(ImpliedVolatilityError, match="could not bracket"):
        implied_volatility(
            "put",
            target,
            100.0,
            100.0,
            1.0,
            0.02,
            max_volatility=1.0,
        )


def test_bisection_safeguard_converges_from_poor_guess() -> None:
    target = price("call", 65.0, 100.0, 0.2, -0.01, 0.9, 0.03)
    assert isinstance(target, float)

    result = implied_volatility(
        "call",
        target,
        65.0,
        100.0,
        0.2,
        -0.01,
        0.03,
        initial_guess=5.0,
    )

    assert result.volatility == pytest.approx(0.9, abs=1e-9)
    assert result.bracket[0] <= result.volatility <= result.bracket[1]


def test_iteration_limit_failure_includes_diagnostics() -> None:
    target = price("call", 65.0, 100.0, 0.2, -0.01, 0.9)
    assert isinstance(target, float)

    with pytest.raises(
        ImpliedVolatilityError,
        match=r"did not converge in 1 iterations.*price residual=.*bracket=",
    ):
        implied_volatility(
            "call",
            target,
            65.0,
            100.0,
            0.2,
            -0.01,
            initial_guess=4.0,
            max_iterations=1,
            price_tolerance=1e-15,
            relative_price_tolerance=0.0,
            volatility_tolerance=1e-15,
        )


def test_candidate_evaluated_on_final_iteration_can_converge() -> None:
    result = implied_volatility(
        "call",
        10.450583572185565,
        100.0,
        100.0,
        1.0,
        0.05,
        initial_guess=0.3,
        max_iterations=29,
        price_tolerance=1e-12,
        relative_price_tolerance=0.0,
        volatility_tolerance=1e-15,
    )

    assert result.volatility == pytest.approx(0.2, abs=1e-14)
    assert abs(result.residual) <= 1e-12
    assert result.iterations == 29


def test_volatility_bracket_tolerance_is_a_valid_stopping_criterion() -> None:
    target = price("call", 100.0, 100.0, 1.0, 0.02, 0.4)
    assert isinstance(target, float)

    result = implied_volatility(
        "call",
        target,
        100.0,
        100.0,
        1.0,
        0.02,
        volatility_tolerance=0.25,
        price_tolerance=1e-15,
        relative_price_tolerance=0.0,
    )

    assert result.converged
    assert result.bracket[1] - result.bracket[0] <= 0.25
    assert result.bracket[0] <= result.volatility <= result.bracket[1]


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12, 1e20])
def test_implied_volatility_is_invariant_to_monetary_units(scale: float) -> None:
    # Independently evaluated with the standard-library erf normal CDF for
    # S=K=1, T=1, r=2%, q=0, and sigma=30%.
    normalized_reference_price = 0.12821581392691417

    result = implied_volatility(
        "call",
        normalized_reference_price * scale,
        scale,
        scale,
        1.0,
        0.02,
    )

    assert result.volatility == pytest.approx(0.3, abs=2e-11)
    assert abs(result.normalized_residual) <= 2e-12
    assert result.price_scale == pytest.approx(scale)


def test_external_reference_price_recovers_known_volatility() -> None:
    result = implied_volatility(
        "call",
        10.450583572185565,
        100.0,
        100.0,
        1.0,
        0.05,
        relative_price_tolerance=1e-13,
        volatility_tolerance=1e-13,
    )

    assert result.volatility == pytest.approx(0.2, abs=1e-12)
    assert result.termination_reason == "price_residual"


@pytest.mark.parametrize("kind", list(OptionType))
@pytest.mark.parametrize(
    ("spot", "strike", "time", "rate", "yield_", "sigma", "guess", "vol_tol"),
    [
        (100.0, 100.0, 1.0, 1e-16, -0.0, 0.37, 0.2, 1e-10),
        (65.0, 100.0, 0.2, -0.01, 0.03, 0.9, 5.0, 1e-10),
        (50.0, 100.0, 0.05, -0.02, 0.01, 0.7, 0.3, 1e-12),
        (1e20, 1.3e20, 15.0, -0.01, 0.03, 1.5, 0.2, 1e-10),
        (1e-300, 1e-300, 1.0, -0.02, 0.01, 0.37, 0.2, 1e-10),
        (100.0, 100.0, 1.0, 0.02, 0.0, 0.4, 0.2, 0.25),
    ],
)
def test_scalar_solve_matches_public_math_and_all_diagnostics(
    kind: OptionType,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    yield_: float,
    sigma: float,
    guess: float,
    vol_tol: float,
) -> None:
    target = price(kind, spot, strike, time, rate, sigma, yield_)
    arguments = (kind, target, spot, strike, time, rate, yield_)
    with np.errstate(divide="warn", over="warn", invalid="warn", under="ignore"):
        actual = implied_volatility(
            *arguments, initial_guess=guess, volatility_tolerance=vol_tol
        )
    # Nondefault error modes retain the public price/full-Greeks path. On these
    # finite cases it provides an independent oracle for the entire trajectory.
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        expected = implied_volatility(
            *arguments, initial_guess=guess, volatility_tolerance=vol_tol
        )
    assert actual == expected
    for value, reference in (
        (actual.volatility, expected.volatility),
        (actual.model_price, expected.model_price),
        (actual.residual, expected.residual),
        (actual.normalized_residual, expected.normalized_residual),
        *zip(actual.bracket, expected.bracket, strict=True),
    ):
        assert type(value) is float
        assert value.hex() == reference.hex()
    model = price(kind, spot, strike, time, rate, actual.volatility, yield_)
    assert actual.model_price.hex() == model.hex()
    assert actual.residual == model - target


def test_scalar_solve_preserves_exact_final_recheck_diagnostics() -> None:
    # The final candidate is the exact midpoint of the updated [0.2, 1.6]
    # bracket, so one iteration must succeed when the target volatility is 0.9.
    target = price("call", 65.0, 100.0, 0.2, -0.01, 0.9)
    results = []
    for mode in ("warn", "raise"):
        with np.errstate(over=mode, under="ignore"):
            result = implied_volatility(
                "call", target, 65.0, 100.0, 0.2, -0.01, max_iterations=1
            )
        assert result.converged
        assert result.iterations == 1
        assert result.termination_reason == "price_residual"
        assert result.volatility.hex() == (0.9).hex()
        assert result.model_price.hex() == target.hex()
        assert result.residual == 0.0
        assert result.normalized_residual == 0.0
        results.append(result)
    actual, expected = results
    assert type(actual) is type(expected)
    assert actual == expected
    for value, reference in (
        (actual.volatility, expected.volatility),
        (actual.model_price, expected.model_price),
        (actual.residual, expected.residual),
        (actual.normalized_residual, expected.normalized_residual),
        (actual.price_scale, expected.price_scale),
        *zip(actual.bracket, expected.bracket, strict=True),
    ):
        assert type(value) is float
        assert value.hex() == reference.hex()


@pytest.mark.parametrize(
    ("sigma", "controls"),
    [
        (0.83, {"max_iterations": 1}),
        (0.9, {"max_volatility": 0.1}),
    ],
)
def test_scalar_solve_preserves_failure_diagnostics(
    sigma: float,
    controls: dict[str, int | float],
) -> None:
    target = price("call", 65.0, 100.0, 0.2, -0.01, sigma)
    messages = []
    for mode in ("warn", "raise"):
        with (
            np.errstate(over=mode, under="ignore"),
            pytest.raises(ImpliedVolatilityError) as error,
        ):
            implied_volatility("call", target, 65.0, 100.0, 0.2, -0.01, **controls)
        assert type(error.value) is ImpliedVolatilityError
        messages.append(str(error.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize("underflow", ["warn", "raise"])
def test_scipy_underflow_reporting_matches_public_solve(underflow: str) -> None:
    expected_error = (
        special.SpecialFunctionError if underflow == "raise" else ImpliedVolatilityError
    )
    outcomes = []
    # Changing only NumPy divide reporting forces the full public kernels
    # without changing the SciPy underflow behavior being compared.
    for divide in ("raise", "warn"):
        with (
            np.errstate(divide=divide, over="warn", under="ignore", invalid="warn"),
            special.errstate(underflow=underflow),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            with pytest.raises(expected_error) as error:
                implied_volatility(
                    "call",
                    5.0,
                    80.0,
                    100.0,
                    1.0,
                    0.0,
                    initial_guess=0.001,
                    max_iterations=1,
                )
        outcomes.append(
            (
                type(error.value),
                str(error.value),
                [(warning.category, str(warning.message)) for warning in caught],
            )
        )
    expected, actual = outcomes
    assert actual == expected
    if underflow == "warn":
        assert any(
            issubclass(category, special.SpecialFunctionWarning)
            and "underflow" in message
            for category, message in expected[2]
        )


def test_unrelated_greek_overflow_remains_observable() -> None:
    with np.errstate(over="raise"):
        with pytest.raises(FloatingPointError, match="overflow"):
            greeks("call", 1e308, 1e308, 2.0, 0.0, 0.1)
        with pytest.raises(FloatingPointError, match="overflow"):
            implied_volatility("call", 1e307, 1e308, 1e308, 2.0, 0.0)
    with (
        np.errstate(over="warn"),
        pytest.warns(RuntimeWarning, match="overflow"),
    ):
        result = implied_volatility("call", 1e307, 1e308, 1e308, 2.0, 0.0)
    assert result.model_price == price(
        "call", 1e308, 1e308, 2.0, 0.0, result.volatility
    )


@pytest.mark.parametrize("bracket_exit", [False, True])
def test_price_and_bracket_exits_do_not_evaluate_greeks(bracket_exit: bool) -> None:
    target = 1e307 if bracket_exit else price("call", 1e308, 1e308, 2.0, 0.0, 0.1)
    with np.errstate(over="raise"):
        result = implied_volatility(
            "call", target, 1e308, 1e308, 2.0, 0.0, volatility_tolerance=1.0
        )
    assert result.iterations == 1
    assert result.termination_reason == (
        "volatility_bracket" if bracket_exit else "price_residual"
    )
    assert result.model_price == price(
        "call", 1e308, 1e308, 2.0, 0.0, result.volatility
    )


def test_underflow_callbacks_follow_public_single_iteration() -> None:
    spot, strike, time, rate = 100.0, 100.0, 1e-20, 1e-300
    target = price("call", spot, strike, time, rate, 7e9)
    events: list[tuple[str, int]] = []
    previous = np.geterrcall()
    try:
        np.seterrcall(lambda message, flag: events.append((message, flag)))
        with np.errstate(under="call"):
            lower, upper = price_bounds("call", spot, strike, time, rate)
            high_price = price("call", spot, strike, time, rate, 1e10)
            model = price("call", spot, strike, time, rate, 5e9)
            risk = greeks("call", spot, strike, time, rate, 5e9)
            residual = model - target
            low, high = (5e9, 1e10) if residual < 0 else (0.0, 5e9)
            candidate = 5e9 - residual / risk.vega
            width = high - low
            sigma = (
                candidate
                if low + 0.1 * width < candidate < high - 0.1 * width
                else 0.5 * (low + high)
            )
            final_price = price("call", spot, strike, time, rate, sigma)
        expected_events = events.copy()
        events.clear()
        with (
            np.errstate(under="call"),
            pytest.raises(ImpliedVolatilityError) as error,
        ):
            implied_volatility(
                "call",
                target,
                spot,
                strike,
                time,
                rate,
                initial_guess=1e10,
                max_volatility=1e11,
                relative_price_tolerance=1e-20,
                volatility_tolerance=1e-30,
                max_iterations=1,
            )
        assert lower < target < high_price < upper
        assert expected_events
        assert events == expected_events
        final_residual = final_price - target
        if final_residual < 0:
            low = max(low, sigma)
        else:
            high = min(high, sigma)
        assert str(error.value) == (
            "implied volatility did not converge in 1 iterations; "
            f"last volatility={sigma:.16g}, price residual={final_residual:.6g}, "
            f"normalized residual={final_residual / upper:.6g}, "
            f"bracket=[{low:.16g}, {high:.16g}]"
        )
    finally:
        np.seterrcall(previous)


@pytest.mark.parametrize("kind", list(OptionType))
def test_bound_neighbors_preserve_spot_bound_decisions(kind: OptionType) -> None:
    lower, upper = price_bounds(kind, 110.0, 100.0, 1.0, -0.03)
    tolerance = 32.0 * math.ulp(upper)
    result = implied_volatility(kind, lower - tolerance, 110.0, 100.0, 1.0, -0.03)
    assert result.model_price == lower
    assert result.volatility == 0.0
    assert result.termination_reason == "lower_bound"
    with pytest.raises(NoArbitrageError):
        implied_volatility(
            kind,
            math.nextafter(lower - tolerance, -math.inf),
            110.0,
            100.0,
            1.0,
            -0.03,
        )
    with pytest.raises(ImpliedVolatilityError, match="infinite"):
        implied_volatility(kind, upper - tolerance, 110.0, 100.0, 1.0, -0.03)


@pytest.mark.parametrize("kind", list(OptionType))
def test_tiny_sigma_and_large_time_retain_public_prices(kind: OptionType) -> None:
    target = price(kind, 100.0, 100.0, 1e240, 0.0, 3.7e-121)
    result = implied_volatility(
        kind,
        target,
        100.0,
        100.0,
        1e240,
        0.0,
        max_volatility=1e-120,
        volatility_tolerance=1e-135,
    )
    assert result.volatility == pytest.approx(3.7e-121, rel=1e-9, abs=0.0)
    assert result.model_price == price(
        kind, 100.0, 100.0, 1e240, 0.0, result.volatility
    )


def test_at_least_one_price_tolerance_must_be_positive() -> None:
    with pytest.raises(InputValidationError, match="at least one"):
        implied_volatility(
            "call",
            10.0,
            100.0,
            100.0,
            1.0,
            0.02,
            price_tolerance=0.0,
            relative_price_tolerance=0.0,
        )


@pytest.mark.parametrize(
    ("keyword", "value", "message"),
    [
        ("target_price", "invalid", "target_price must be a real scalar"),
        ("target_price", math.nan, "target_price must be finite"),
        ("time_to_expiry", 0.0, "volatility is undefined at expiry"),
        ("initial_guess", 0.0, "initial_guess must be strictly positive"),
        ("max_volatility", -1.0, "max_volatility must be strictly positive"),
        ("price_tolerance", -1.0, "price_tolerance cannot be negative"),
        (
            "relative_price_tolerance",
            -1.0,
            "relative_price_tolerance cannot be negative",
        ),
        (
            "volatility_tolerance",
            math.inf,
            "volatility_tolerance must be finite",
        ),
        (
            "volatility_tolerance",
            -1.0,
            "volatility_tolerance must be strictly positive",
        ),
        ("max_iterations", True, "max_iterations must be an integer"),
        ("max_iterations", 0, "max_iterations must be strictly positive"),
    ],
)
def test_rejects_invalid_solver_inputs(
    keyword: str, value: object, message: str
) -> None:
    arguments: dict[str, object] = {
        "option_type": "call",
        "target_price": 10.0,
        "spot": 100.0,
        "strike": 100.0,
        "time_to_expiry": 1.0,
        "rate": 0.02,
    }
    arguments[keyword] = value

    with pytest.raises(InputValidationError, match=message):
        implied_volatility(**arguments)  # type: ignore[arg-type]
