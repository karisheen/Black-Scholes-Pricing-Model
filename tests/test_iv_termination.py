"""Public IV termination certificates, independently anchored in Decimal prices."""

from __future__ import annotations

import math
import sys
from decimal import Decimal, localcontext

import pytest

import quant_pricing as spot
from quant_pricing import black76
from test_conditioned_risk import _normal


@pytest.fixture(params=["spot", "forward"])
def model(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(params=["call", "put"])
def kind(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _market(model: str, asset: float = 100.0, time: float = 1.0) -> tuple[float, ...]:
    return (
        (asset, asset, time, 0.0, 0.0) if model == "spot" else (asset, asset, time, 1.0)
    )


def _price(model: str, kind: str, market: tuple[float, ...], sigma: float) -> float:
    if model == "spot":
        return float(spot.price(kind, *market[:4], sigma, market[4]))
    return float(black76.price(kind, *market, sigma))


def _bounds(model: str, kind: str, market: tuple[float, ...]) -> tuple[float, float]:
    api = spot if model == "spot" else black76
    lower, upper = api.price_bounds(kind, *market)
    return float(lower), float(upper)


def _solve(
    model: str, kind: str, market: tuple[float, ...], target: float, **controls: float
) -> spot.ImpliedVolatilityResult:
    api = spot if model == "spot" else black76
    max_iterations = controls.pop("max_iterations", 100 if model == "spot" else 120)
    assert isinstance(max_iterations, int)
    return api.implied_volatility(
        kind, target, *market, max_iterations=max_iterations, **controls
    )


def _assert_result(
    model: str,
    kind: str,
    market: tuple[float, ...],
    target: float,
    result: spot.ImpliedVolatilityResult,
    **controls: float,
) -> None:
    lower, upper = _bounds(model, kind, market)
    scale = max(abs(lower), abs(upper), abs(target), math.ulp(0.0))
    tolerance = (
        controls.get("price_tolerance", 0.0)
        + controls.get("relative_price_tolerance", 1e-12) * scale
    )
    assert result.converged is True
    assert result.method == ("safeguarded-newton" if model == "spot" else "bisection")
    assert type(result.iterations) is int
    assert (
        0
        <= result.iterations
        <= controls.get("max_iterations", 100 if model == "spot" else 120)
    )
    for value in (
        result.volatility,
        result.model_price,
        result.target_price,
        result.residual,
        result.price_scale,
        result.normalized_residual,
        *result.bracket,
    ):
        assert type(value) is float and math.isfinite(value)
    assert result.target_price == target
    assert result.model_price == _price(model, kind, market, result.volatility)
    assert result.residual == result.model_price - target
    assert result.price_scale == scale
    assert result.normalized_residual == result.residual / scale
    low, high = result.bracket
    assert (
        0.0 <= low <= result.volatility <= high <= controls.get("max_volatility", 10.0)
    )
    if result.termination_reason == "lower_bound":
        assert result.volatility == 0.0
        assert result.iterations == 0
        assert result.bracket == (0.0, 0.0)
        assert result.model_price == lower
        assert abs(result.residual) <= max(tolerance, 32.0 * math.ulp(scale))
    else:
        assert result.iterations >= 1
        if result.termination_reason == "price_residual":
            # An acceptable endpoint need not bracket an exact root.
            assert abs(result.residual) <= tolerance
        else:
            assert result.termination_reason == "volatility_bracket"
            assert high - low <= controls.get("volatility_tolerance", 1e-10)
            assert _price(model, kind, market, low) - target <= 0.0
            assert _price(model, kind, market, high) - target >= 0.0


def _check_cap(
    model: str, kind: str, market: tuple[float, ...], target: float, **controls: float
) -> None:
    cap = controls.get("max_volatility", 10.0)
    endpoint = _price(model, kind, market, cap)
    lower, upper = _bounds(model, kind, market)
    scale = max(abs(lower), abs(upper), abs(target), math.ulp(0.0))
    tolerance = (
        controls.get("price_tolerance", 0.0)
        + controls.get("relative_price_tolerance", 1e-12) * scale
    )
    # Subtract public prices; target - tolerance can round onto the endpoint
    # even when the exact binary64 residual is outside the requested tolerance.
    gap = endpoint - target
    if gap < -tolerance:
        with pytest.raises(
            spot.ImpliedVolatilityError, match=r"bracket.*max_volatility"
        ):
            _solve(model, kind, market, target, **controls)
    else:
        result = _solve(model, kind, market, target, **controls)
        _assert_result(model, kind, market, target, result, **controls)
        if abs(gap) <= tolerance:
            assert result.termination_reason == "price_residual"
            assert result.volatility == cap
            assert result.model_price == endpoint
            assert result.residual == gap
            assert result.iterations == 1


def _decimal_price(
    model: str, kind: str, market: tuple[float, ...], sigma: float
) -> Decimal:
    # Shared independent normal integral, with exact binary inputs.
    # At 90 digits these bounded arguments leave ample room for cancellation.
    with localcontext() as context:
        context.prec = 90
        values = [Decimal.from_float(value) for value in market]
        asset, strike, time, carry = values[:4]
        if model == "spot":
            asset *= (-values[4] * time).exp()
            strike *= (-carry * time).exp()
        else:
            asset *= carry
            strike *= carry
        width = Decimal.from_float(sigma) * time.sqrt()
        d1 = (asset / strike).ln() / width + width / 2
        d2 = d1 - width
        if kind == "call":
            return asset * _normal(d1, context.prec, cdf=True) - strike * _normal(
                d2, context.prec, cdf=True
            )
        return strike * _normal(-d2, context.prec, cdf=True) - asset * _normal(
            -d1, context.prec, cdf=True
        )


@pytest.mark.parametrize(
    "asset,time,target,cap",
    [
        pytest.param(
            100.0, 2.033, float.fromhex("0x1.8ffffffffffbep+6"), 10.0, id="default"
        ),
        pytest.param(
            100.0,
            2.0,
            float.fromhex("0x1.8fffffffff13dp+6"),
            10.0,
            id="second-maturity",
        ),
        pytest.param(
            100.0,
            0.0625,
            float.fromhex("0x1.3b7aed257a8ffp+6"),
            10.0,
            id="short-expiry",
        ),
        pytest.param(
            13.0, float.fromhex("0x1.dd5dd8c28b3f2p-1"), 1.0, 0.2, id="whole-dollar"
        ),
        pytest.param(
            100.0, 1.0, float.fromhex("0x1.fdcbdb70d0ef4p+2"), 0.2, id="qualifying-cap"
        ),
    ],
)
@pytest.mark.parametrize("tight", [False, True])
def test_fixed_cap_quotes(
    model: str,
    kind: str,
    asset: float,
    time: float,
    target: float,
    cap: float,
    tight: bool,
) -> None:
    market = _market(model, asset, time)
    # The exact financial price puts every quote above the cap. Native endpoint
    # tolerance, not the true unconstrained IV, determines admission.
    anchor = _decimal_price(model, kind, market, cap)
    assert anchor < Decimal.from_float(target)
    assert _price(model, kind, market, cap) == pytest.approx(
        float(anchor), rel=2e-14, abs=0.0
    )
    controls = {} if cap == 10.0 else {"max_volatility": cap}
    if tight:
        controls["volatility_tolerance"] = 1e-14
    _check_cap(model, kind, market, target, **controls)


@pytest.mark.parametrize("steps", [-2, -1, 0, 1, 2])
@pytest.mark.parametrize("ulp_fraction", [0.25, 0.75, 1.25, 2.25])
def test_native_cap_neighbors(
    model: str, kind: str, steps: int, ulp_fraction: float
) -> None:
    market = _market(model)
    endpoint = _price(model, kind, market, 0.2)
    target = endpoint
    for _ in range(abs(steps)):
        target = math.nextafter(target, math.inf if steps > 0 else -math.inf)
    _, upper = _bounds(model, kind, market)
    _check_cap(
        model,
        kind,
        market,
        target,
        max_volatility=0.2,
        relative_price_tolerance=ulp_fraction * math.ulp(endpoint) / upper,
        volatility_tolerance=1e-14,
    )


@pytest.mark.parametrize("sigma,cap", [(0.2, 0.2), (0.4, 2.0), (0.73, 0.73)])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_expansion_stops_at_qualifying_endpoint(
    model: str, kind: str, sigma: float, cap: float, direction: int
) -> None:
    market = _market(model)
    endpoint = _price(model, kind, market, sigma)
    _, upper = _bounds(model, kind, market)
    target = endpoint + direction * (0.5e-12 * upper)
    controls = {"max_volatility": cap}
    result = _solve(model, kind, market, target, **controls)
    _assert_result(model, kind, market, target, result, **controls)
    assert result.termination_reason == "price_residual"
    assert result.volatility == sigma
    assert result.model_price == endpoint
    assert result.iterations == 1


@pytest.mark.parametrize("scale", [2.0**-20, 1.0, 2.0**24])
@pytest.mark.parametrize("direction", [-1, 1, 4])
def test_discounted_non_atm_scaled_caps(
    model: str, kind: str, scale: float, direction: int
) -> None:
    market = (
        (95.0 * scale, 112.0 * scale, 0.625, 0.04, 0.015)
        if model == "spot"
        else (95.0 * scale, 112.0 * scale, 0.625, 0.91)
    )
    anchor = _decimal_price(model, kind, market, 0.73)
    endpoint = _price(model, kind, market, 0.73)
    assert endpoint == pytest.approx(float(anchor), rel=2e-14, abs=0.0)
    _, upper = _bounds(model, kind, market)
    target = endpoint + direction * (0.5e-12 * upper)
    _check_cap(model, kind, market, target, max_volatility=0.73)


@pytest.mark.parametrize("direction", [-1, 1, 4])
def test_spot_absolute_endpoint_tolerance(kind: str, direction: int) -> None:
    market = _market("spot")
    target = _price("spot", kind, market, 0.2) + direction * 0.0025
    _check_cap(
        "spot",
        kind,
        market,
        target,
        max_volatility=0.2,
        price_tolerance=0.005,
        relative_price_tolerance=0.0,
        volatility_tolerance=1e-14,
    )


@pytest.mark.parametrize("iterations", [1, 20])
def test_genuine_width_can_leave_large_price_residual(
    model: str, kind: str, iterations: int
) -> None:
    market = _market(model)
    target = _price(model, kind, market, 0.075)
    controls = {
        "max_volatility": 0.2,
        "max_iterations": iterations,
        "relative_price_tolerance": 1e-16,
        "volatility_tolerance": 0.1,
    }
    result = _solve(model, kind, market, target, **controls)
    _assert_result(model, kind, market, target, result, **controls)
    assert result.termination_reason == "volatility_bracket"
    if iterations == 1:
        assert result.iterations == 1
    assert (
        abs(result.residual)
        > 1e6 * controls["relative_price_tolerance"] * result.price_scale
    )


def test_last_candidate_price_success(model: str, kind: str) -> None:
    market = _market(model)
    # Spot's first Newton candidate is priced after its last loop iteration.
    # Forward's final allowed bisection evaluation is already at the root.
    sigma = 0.075 if model == "spot" else 0.1
    target = _price(model, kind, market, sigma)
    controls = {
        "max_volatility": 0.2,
        "max_iterations": 1,
        "relative_price_tolerance": 1e-5,
        "volatility_tolerance": 1e-14,
    }
    result = _solve(model, kind, market, target, **controls)
    _assert_result(model, kind, market, target, result, **controls)
    assert result.termination_reason == "price_residual"
    assert result.iterations == 1


def test_spot_final_candidate_can_complete_a_signed_width(kind: str) -> None:
    market = _market("spot")
    target = _price("spot", kind, market, 0.075)
    controls = {
        "max_volatility": 0.2,
        "max_iterations": 1,
        "relative_price_tolerance": 1e-16,
        "volatility_tolerance": 0.03,
    }
    result = _solve("spot", kind, market, target, **controls)
    _assert_result("spot", kind, market, target, result, **controls)
    assert result.termination_reason == "volatility_bracket"
    assert result.iterations == 1
    # The initial [0, .1] update is too wide; only the final Newton candidate
    # supplies the lower endpoint that makes this a width certificate.
    assert result.bracket[0] > 0.0
    assert result.bracket[1] == 0.1
    assert abs(result.residual) > 1e-10 * result.price_scale


def test_iteration_exhaustion_has_price_and_interval_diagnostics(
    model: str, kind: str
) -> None:
    market = _market(model)
    target = _price(model, kind, market, 0.075)
    with pytest.raises(
        spot.ImpliedVolatilityError,
        match=r"did not converge in 1 iterations;.*residual=.*bracket=\[",
    ):
        _solve(
            model,
            kind,
            market,
            target,
            max_volatility=0.2,
            max_iterations=1,
            relative_price_tolerance=1e-16,
            volatility_tolerance=1e-14,
        )


@pytest.mark.parametrize("target", [0.0, 0.5e-12, -8.0 * math.ulp(1.0)])
def test_lower_bound_is_not_a_signed_root_certificate(
    model: str, kind: str, target: float
) -> None:
    market = _market(model, asset=1.0)
    result = _solve(model, kind, market, target)
    _assert_result(model, kind, market, target, result)
    assert result.termination_reason == "lower_bound"


@pytest.mark.parametrize("relative_tolerance", [1e-12, 2.0])
def test_distinct_exact_upper_requires_infinite_volatility(
    model: str, kind: str, relative_tolerance: float
) -> None:
    market = _market(model, asset=1.0)
    assert _bounds(model, kind, market) == (0.0, 1.0)
    with pytest.raises(spot.ImpliedVolatilityError, match="infinite volatility"):
        _solve(model, kind, market, 1.0, relative_price_tolerance=relative_tolerance)


@pytest.mark.parametrize("target", [-0.01, 1.01])
def test_arbitrage_errors_precede_loose_convergence_tolerance(
    model: str, kind: str, target: float
) -> None:
    with pytest.raises(spot.NoArbitrageError, match="outside"):
        _solve(
            model, kind, _market(model, asset=1.0), target, relative_price_tolerance=2.0
        )


@pytest.mark.parametrize("relative_tolerance", [1e-12, 2.0])
def test_extreme_negative_quote_is_arbitrage_before_residual_overflow(
    model: str, kind: str, relative_tolerance: float
) -> None:
    asset, strike = (1e308, 1e307) if kind == "call" else (1e307, 1e308)
    market = (
        (asset, strike, 1.0, 0.0, 0.0) if model == "spot" else (asset, strike, 1.0, 1.0)
    )
    lower, upper = _bounds(model, kind, market)
    assert 0.0 < lower < upper < math.inf
    # Both bound-minus-quote differences overflow, but the finite quote is
    # unambiguously outside the finite bounds, irrespective of solve tolerance.
    with pytest.raises(spot.NoArbitrageError, match="outside"):
        _solve(
            model,
            kind,
            market,
            -sys.float_info.max,
            relative_price_tolerance=relative_tolerance,
        )


@pytest.mark.parametrize("target", [0.0, 50.0])
def test_nonfinite_effective_price_tolerance_cannot_certify_a_result(
    model: str, kind: str, target: float
) -> None:
    # Each input is finite; only relative tolerance times monetary scale
    # overflows. Neither a lower-bound nor an interior quote may succeed.
    with pytest.raises(
        spot.ImpliedVolatilityError, match=r"nonfinite.*price tolerance"
    ):
        _solve(
            model,
            kind,
            _market(model),
            target,
            relative_price_tolerance=sys.float_info.max,
        )


@pytest.mark.parametrize(
    "controls",
    [
        {"max_volatility": math.nan},
        {"max_volatility": 0.0},
        {"relative_price_tolerance": -1.0},
        {"volatility_tolerance": 0.0},
        {"max_iterations": 0},
        {"max_iterations": True},
    ],
)
def test_invalid_controls_cannot_be_hidden_by_an_endpoint(
    model: str, kind: str, controls: dict[str, float]
) -> None:
    with pytest.raises(spot.InputValidationError):
        _solve(model, kind, _market(model, asset=1.0), 0.0, **controls)
