"""Independent Decimal prices probe IV accuracy, conditioning and quote precision."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext

import pytest

from quant_pricing import black76
from quant_pricing.black_scholes import OptionType
from quant_pricing.exceptions import NoArbitrageError
from quant_pricing.implied_volatility import ImpliedVolatilityResult, implied_volatility

_PI = Decimal(
    "3.141592653589793238462643383279502884197169399375105820974944592307816406286"
)


@dataclass(frozen=True)
class _Reference:
    call: Decimal
    put: Decimal
    vega: Decimal
    asset: Decimal
    strike: Decimal


def _normal_cdf(x: Decimal) -> Decimal:
    # Integrating the normal density gives
    # Phi(x) = 1/2 + phi(x) * (x + x**3/3 + x**5/(3*5) + ...).
    # All terms have the same sign. Beyond the peak their ratios decrease;
    # the geometric remainder bound below controls truncation, not agreement
    # with a production CDF. The bounded domain keeps tail cancellation modest
    # at the caller's 70-digit precision (these fixtures have |d| < 6).
    assert abs(x) <= 8
    square = x * x
    term = total = x
    for index in range(1, 1000):
        term *= square / Decimal(2 * index + 1)
        total += term
        next_ratio = square / Decimal(2 * index + 3)
        if next_ratio < 1:
            remainder = abs(term) * next_ratio / (1 - next_ratio)
            if remainder < Decimal("1e-65"):
                density = (-square / 2).exp() / (2 * _PI).sqrt()
                return Decimal("0.5") + density * total
    raise AssertionError("Decimal normal integral did not converge")


def _reference(model: str, market: tuple[float, ...], sigma: float) -> _Reference:
    # Exact binary input conversion separates pricing error from decimal input
    # rounding. No production price, bounds, Greeks or SciPy CDF enters here.
    with localcontext() as context:
        context.prec = 70
        values = tuple(Decimal.from_float(value) for value in market)
        underlying, strike, time, carry = values[:4]
        if model == "spot":
            asset = underlying * (-values[4] * time).exp()
            discounted_strike = strike * (-carry * time).exp()
        else:
            asset = underlying * carry
            discounted_strike = strike * carry
        root_time = time.sqrt()
        total_vol = Decimal.from_float(sigma) * root_time
        d1 = (asset / discounted_strike).ln() / total_vol + total_vol / 2
        d2 = d1 - total_vol
        call = asset * _normal_cdf(d1) - discounted_strike * _normal_cdf(d2)
        put = discounted_strike * _normal_cdf(-d2) - asset * _normal_cdf(-d1)
        vega = asset * root_time * (-d1 * d1 / 2).exp() / (2 * _PI).sqrt()
        return _Reference(call, put, vega, asset, discounted_strike)


def _solve(
    model: str,
    kind: OptionType | str,
    target: float | Decimal,
    market: tuple[float | Decimal, ...],
    **controls: float,
) -> ImpliedVolatilityResult:
    solver = implied_volatility if model == "spot" else black76.implied_volatility
    return solver(kind, target, *market, **controls)


@pytest.mark.parametrize("scalar_type", [float, Decimal], ids=["float", "decimal"])
@pytest.mark.parametrize(
    "model,market,sigma",
    [
        pytest.param(
            "spot", (83.0, 100.0, 0.375, -0.035, 0.06), 0.63, id="negative-carry"
        ),
        pytest.param(
            "forward", (83.0, 100.0, 0.375, 1.08), 0.63, id="discount-above-one"
        ),
        pytest.param(
            "spot", (1.3e-5, 1.1e-5, 2.75, 0.015, -0.02), 0.31, id="small-spot"
        ),
        pytest.param("forward", (1.3e-5, 1.1e-5, 2.75, 0.91), 0.31, id="small-forward"),
        pytest.param("spot", (7.5e7, 8e7, 0.04, -0.02, 0.025), 0.47, id="large-spot"),
        pytest.param("forward", (7.5e7, 8e7, 0.04, 1.005), 0.47, id="large-forward"),
    ],
)
def test_independent_call_put_iv_and_arbitrage(
    model: str,
    market: tuple[float, ...],
    sigma: float,
    scalar_type: type[float] | type[Decimal],
) -> None:
    reference = _reference(model, market, sigma)
    inputs = tuple(scalar_type(value) for value in market)
    model_prices = []
    relative_tolerance = 1e-13
    for kind, target_value, upper in (
        (OptionType.CALL, reference.call, reference.asset),
        ("put", reference.put, reference.strike),
    ):
        target = float(target_value)
        lower = max(
            float(reference.asset - reference.strike)
            if kind == OptionType.CALL
            else float(reference.strike - reference.asset),
            0.0,
        )
        assert lower < target < float(upper)
        result = _solve(
            model,
            kind,
            scalar_type(target),
            inputs,
            relative_price_tolerance=relative_tolerance,
            volatility_tolerance=1e-13,
        )
        assert result.converged
        assert isinstance(result.volatility, float)
        assert isinstance(result.model_price, float)
        assert result.volatility == pytest.approx(sigma, rel=0.0, abs=2e-9)
        assert result.bracket[0] <= result.volatility <= result.bracket[1]
        if result.termination_reason == "price_residual":
            assert abs(result.residual) <= relative_tolerance * result.price_scale
        else:
            assert result.termination_reason == "volatility_bracket"
            assert result.bracket[1] - result.bracket[0] <= 1e-13
        independent = _reference(model, market, result.volatility)
        repriced = independent.call if kind == OptionType.CALL else independent.put
        # Include a small binary pricing allowance in addition to the requested
        # residual tolerance; this is a PV error budget, not an IV guarantee.
        budget = (relative_tolerance + 3e-14) * float(upper)
        assert abs(float(repriced) - target) <= budget
        assert result.model_price == pytest.approx(float(repriced), rel=0.0, abs=budget)
        model_prices.append(result.model_price)
        margin = 1e-7 * float(upper)
        for invalid in (lower - margin, float(upper) + margin):
            with pytest.raises(NoArbitrageError):
                _solve(model, kind, invalid, inputs)
    parity = float(reference.asset - reference.strike)
    parity_budget = 3e-13 * float(reference.asset + reference.strike)
    assert model_prices[0] - model_prices[1] == pytest.approx(
        parity, rel=0.0, abs=parity_budget
    )


@pytest.mark.parametrize("model", ["spot", "forward"])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_low_vega_price_tolerance_does_not_certify_volatility(
    model: str, kind: str
) -> None:
    underlying, strike = (50.0, 100.0) if kind == "call" else (100.0, 50.0)
    market = (
        (underlying, strike, 0.25, 0.0, 0.0)
        if model == "spot"
        else (underlying, strike, 0.25, 1.07)
    )
    sigma = 0.251337
    reference = _reference(model, market, sigma)
    target = float(reference.call if kind == "call" else reference.put)
    upper = float(reference.asset if kind == "call" else reference.strike)
    price_budget = 1e-10 * upper
    assert 0.0 < float(reference.vega) < 1e-4
    assert target > price_budget  # Do not accidentally test the lower-bound exit.
    # Distinct volatilities are observationally indistinguishable at this
    # price tolerance: independently demonstrate the inverse's poor conditioning.
    for alternative_sigma in (sigma - 1e-4, sigma + 1e-4):
        alternative = _reference(model, market, alternative_sigma)
        alternative_price = alternative.call if kind == "call" else alternative.put
        assert abs(float(alternative_price) - target) < price_budget
    loose = _solve(model, kind, target, market, relative_price_tolerance=1e-10)
    assert loose.converged
    assert loose.termination_reason == "price_residual"
    assert abs(loose.residual) <= price_budget * (1 + 1e-13)
    tight = _solve(
        model,
        kind,
        target,
        market,
        relative_price_tolerance=1e-28,
        volatility_tolerance=1e-10,
    )
    assert tight.converged
    assert tight.bracket[0] <= tight.volatility <= tight.bracket[1]
    if tight.termination_reason == "volatility_bracket":
        assert tight.bracket[1] - tight.bracket[0] <= 1e-10
    else:
        assert tight.termination_reason == "price_residual"
        assert abs(tight.residual) <= 1e-28 * tight.price_scale
    assert tight.volatility == pytest.approx(sigma, rel=0.0, abs=2e-9)
    independent = _reference(model, market, tight.volatility)
    repriced = independent.call if kind == "call" else independent.put
    assert abs(float(repriced) - target) < float(reference.vega) * 2e-9


@pytest.mark.parametrize("model", ["spot", "forward"])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_near_expiry_cent_rounding_erases_resolvable_time_value(
    model: str, kind: str
) -> None:
    market = (
        (100.0, 100.0, 1e-8, 0.0, 0.0)
        if model == "spot"
        else (100.0, 100.0, 1e-8, 1.03)
    )
    sigma = 0.73
    reference = _reference(model, market, sigma)
    exact_price = reference.call if kind == "call" else reference.put
    with localcontext() as context:
        context.prec = 70
        rounded = exact_price.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
    assert 0 < exact_price < Decimal("0.005")
    assert rounded == 0
    unrounded = _solve(
        model,
        kind,
        float(exact_price),
        market,
        relative_price_tolerance=1e-13,
        volatility_tolerance=1e-13,
    )
    assert unrounded.converged
    assert unrounded.volatility == pytest.approx(sigma, rel=0.0, abs=2e-7)
    independent = _reference(model, market, unrounded.volatility)
    repriced = independent.call if kind == "call" else independent.put
    assert abs(float(repriced - exact_price)) <= 2e-13 * float(reference.asset)
    rounded_result = _solve(model, kind, float(rounded), market)
    assert rounded_result.converged
    assert rounded_result.termination_reason == "lower_bound"
    assert rounded_result.volatility == 0.0
    assert rounded_result.model_price == float(rounded)
