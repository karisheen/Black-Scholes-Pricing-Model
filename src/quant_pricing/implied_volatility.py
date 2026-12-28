"""Safeguarded implied-volatility inversion for Black-Scholes-Merton."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from sys import float_info
from typing import Literal, TypeAlias

import numpy as np

from quant_pricing._black import log_forward
from quant_pricing.black_scholes import (
    OptionType,
    _scalar_lognormal_domain,
    _ScalarLognormal,
    greeks,
    price,
    price_bounds,
)
from quant_pricing.exceptions import (
    ImpliedVolatilityError,
    InputValidationError,
    NoArbitrageError,
)

TerminationReason: TypeAlias = Literal[
    "lower_bound",
    "price_residual",
    "volatility_bracket",
]


@dataclass(frozen=True, slots=True)
class ImpliedVolatilityResult:
    """Diagnostics for a converged implied-volatility solve."""

    volatility: float
    converged: bool
    iterations: int
    model_price: float
    target_price: float
    residual: float
    bracket: tuple[float, float]
    price_scale: float
    termination_reason: TerminationReason
    method: str = "safeguarded-newton"

    @property
    def normalized_residual(self) -> float:
        """Return the signed pricing error divided by the monetary scale."""

        return self.residual / self.price_scale


def _require_finite(value: float, name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as error:
        raise InputValidationError(f"{name} must be a real scalar") from error
    if not math.isfinite(converted):
        raise InputValidationError(f"{name} must be finite")
    return converted


def _scalar_price(
    option_type: OptionType,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    dividend_yield: float,
) -> float:
    value = price(
        option_type,
        spot,
        strike,
        time_to_expiry,
        rate,
        volatility,
        dividend_yield,
    )
    if not isinstance(value, float):  # pragma: no cover - internal contract guard
        raise TypeError("scalar implied-volatility inputs produced an array price")
    return value


def _price_gap(model_price: float, target: float) -> float:
    gap = model_price - target
    if not math.isfinite(model_price) or not math.isfinite(gap):
        raise ImpliedVolatilityError("nonfinite implied-volatility price or residual")
    return gap


def _expand_bracket(
    solve_price: Callable[[float], float],
    high: float,
    target: float,
    tolerance: float,
    maximum: float,
) -> tuple[float, float, float]:
    """Stop at a qualifying endpoint, a positive residual, or the search cap."""
    while True:
        value = solve_price(high)
        residual = _price_gap(value, target)
        if residual >= -tolerance or high == maximum:
            return high, value, residual
        high = maximum if high >= maximum - high else 2.0 * high


def _midpoint(low: float, high: float) -> float:
    if low <= float_info.max - high:
        return 0.5 * (low + high)
    return low + 0.5 * (high - low)


def _certify_bracket(
    low: float,
    high: float,
    low_residual: float,
    high_residual: float,
    volatility: float,
    maximum: float,
    volatility_tolerance: float,
) -> None:
    """Require a finite, signed root enclosure, not merely a narrow interval."""
    width = high - low
    if not (
        math.isfinite(low)
        and math.isfinite(high)
        and math.isfinite(low_residual)
        and math.isfinite(high_residual)
        and math.isfinite(volatility)
        and math.isfinite(maximum)
        and math.isfinite(volatility_tolerance)
        and math.isfinite(width)
        and 0.0 <= low <= volatility <= high <= maximum
        and low_residual <= 0.0 <= high_residual
        and 0.0 <= width <= volatility_tolerance
    ):
        raise ImpliedVolatilityError(
            "could not certify signed implied-volatility bracket"
        )


def _result(
    *,
    volatility: float,
    iterations: int,
    model_price: float,
    target_price: float,
    bracket: tuple[float, float],
    price_scale: float,
    termination_reason: TerminationReason,
    method: str = "safeguarded-newton",
) -> ImpliedVolatilityResult:
    return ImpliedVolatilityResult(
        volatility=volatility,
        converged=True,
        iterations=iterations,
        model_price=model_price,
        target_price=target_price,
        residual=_price_gap(model_price, target_price),
        bracket=bracket,
        price_scale=price_scale,
        termination_reason=termination_reason,
        method=method,
    )


def implied_volatility(
    option_type: OptionType | str,
    target_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    dividend_yield: float = 0.0,
    *,
    initial_guess: float = 0.2,
    max_volatility: float = 10.0,
    price_tolerance: float = 0.0,
    relative_price_tolerance: float = 1e-12,
    volatility_tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> ImpliedVolatilityResult:
    """Recover volatility from an observed European option price.

    A Newton step is accepted only when it remains safely inside a valid
    volatility bracket; otherwise the method bisects the bracket. This retains
    Newton's local speed while preserving bisection's global convergence.
    Price convergence uses ``price_tolerance + relative_price_tolerance * scale``,
    where ``scale`` is derived from the option's no-arbitrage bounds. This makes
    the solve invariant to a change in monetary units.

    Raises:
        NoArbitrageError: If ``target_price`` violates model-independent bounds.
        ImpliedVolatilityError: If no finite root can be bracketed or convergence
            is not reached.
        InputValidationError: If inputs or solver controls are invalid.
    """

    kind = OptionType.parse(option_type)
    target = _require_finite(target_price, "target_price")
    spot_value = _require_finite(spot, "spot")
    strike_value = _require_finite(strike, "strike")
    time_value = _require_finite(time_to_expiry, "time_to_expiry")
    rate_value = _require_finite(rate, "rate")
    yield_value = _require_finite(dividend_yield, "dividend_yield")
    guess = _require_finite(initial_guess, "initial_guess")
    maximum = _require_finite(max_volatility, "max_volatility")
    price_tol = _require_finite(price_tolerance, "price_tolerance")
    relative_price_tol = _require_finite(
        relative_price_tolerance, "relative_price_tolerance"
    )
    volatility_tol = _require_finite(volatility_tolerance, "volatility_tolerance")

    if time_value <= 0.0:
        raise InputValidationError(
            "time_to_expiry must be positive because volatility is undefined at expiry"
        )
    if guess <= 0.0:
        raise InputValidationError("initial_guess must be strictly positive")
    if maximum <= 0.0:
        raise InputValidationError("max_volatility must be strictly positive")
    if price_tol < 0.0:
        raise InputValidationError("price_tolerance cannot be negative")
    if relative_price_tol < 0.0:
        raise InputValidationError("relative_price_tolerance cannot be negative")
    if price_tol == 0.0 and relative_price_tol == 0.0:
        raise InputValidationError(
            "at least one price convergence tolerance must be positive"
        )
    if volatility_tol <= 0.0:
        raise InputValidationError("volatility_tolerance must be strictly positive")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise InputValidationError("max_iterations must be an integer")
    if max_iterations <= 0:
        raise InputValidationError("max_iterations must be strictly positive")

    lower_result, upper_result = price_bounds(
        kind,
        spot_value,
        strike_value,
        time_value,
        rate_value,
        yield_value,
    )
    if not isinstance(lower_result, float) or not isinstance(upper_result, float):
        raise TypeError("scalar implied-volatility inputs produced array bounds")
    lower_bound = lower_result
    upper_bound = upper_result
    price_scale = max(
        abs(lower_bound),
        abs(upper_bound),
        abs(target),
        math.ulp(0.0),
    )
    effective_price_tolerance = price_tol + relative_price_tol * price_scale
    bound_tolerance = 32.0 * math.ulp(price_scale)

    if not math.isfinite(lower_bound) or not math.isfinite(upper_bound):
        raise ImpliedVolatilityError("nonfinite implied-volatility price or residual")
    # A finite quote can overflow a bound subtraction. Its signed gap still
    # establishes arbitrage before residual finiteness becomes a solver concern.
    lower_gap = lower_bound - target
    upper_gap = upper_bound - target
    if lower_gap > bound_tolerance or upper_gap < -bound_tolerance:
        raise NoArbitrageError(
            f"{kind.value} price {target:.16g} is outside no-arbitrage bounds "
            f"[{lower_bound:.16g}, {upper_bound:.16g}]"
        )
    # Only the lower gap becomes a solver residual. An overflowing positive
    # upper gap is harmless when the finite target qualifies at the lower bound.
    if not math.isfinite(lower_gap):
        raise ImpliedVolatilityError("nonfinite implied-volatility price or residual")

    low = high = 0.0
    low_residual = high_residual = lower_gap

    def result(
        volatility: float,
        model_price: float,
        iterations: int,
        reason: TerminationReason,
    ) -> ImpliedVolatilityResult:
        if reason == "volatility_bracket":
            _certify_bracket(
                low,
                high,
                low_residual,
                high_residual,
                volatility,
                maximum,
                volatility_tol,
            )
        return _result(
            volatility=volatility,
            iterations=iterations,
            model_price=model_price,
            target_price=target,
            bracket=(low, high),
            price_scale=price_scale,
            termination_reason=reason,
        )

    if upper_bound == lower_bound:
        return result(0.0, lower_bound, 0, "lower_bound")
    if upper_gap <= 0.0:
        raise ImpliedVolatilityError(
            f"{kind.value} price at its upper bound requires infinite volatility"
        )
    if not math.isfinite(effective_price_tolerance):
        raise ImpliedVolatilityError("nonfinite implied-volatility price tolerance")
    # Upper proximity takes precedence over a loose solve tolerance, except
    # where the financial bound allowances also identify the lower endpoint.
    if upper_gap <= bound_tolerance and -lower_gap > bound_tolerance:
        raise ImpliedVolatilityError(
            f"{kind.value} price at its upper bound requires infinite volatility"
        )
    if -lower_gap <= max(bound_tolerance, effective_price_tolerance):
        return result(0.0, lower_bound, 0, "lower_bound")

    kernel = None
    if (
        _scalar_lognormal_domain(spot_value, strike_value, time_value)
        and abs(rate_value) <= 1e100
        and abs(yield_value) <= 1e100
        and abs(rate_value * time_value) <= 100.0
        and abs(yield_value * time_value) <= 100.0
    ):
        log_spot = np.log(np.float64(spot_value))
        log_strike = np.log(np.float64(strike_value))
        rate_time = np.float64(rate_value) * np.float64(time_value)
        yield_time = np.float64(yield_value) * np.float64(time_value)
        kernel = _ScalarLognormal(
            kind,
            log_spot - yield_time,
            log_strike - rate_time,
            log_forward(
                np.float64(spot_value),
                np.float64(strike_value),
                np.float64(time_value),
                np.float64(rate_value),
                np.float64(yield_value),
            ),
            np.sqrt(np.float64(time_value)),
            bounds=(lower_bound, upper_bound),
        )

    def solve_price(sigma: float) -> float:
        if kernel is not None and 1e-100 <= sigma <= 1e100:
            return kernel.price(sigma)
        return _scalar_price(
            kind,
            spot_value,
            strike_value,
            time_value,
            rate_value,
            sigma,
            yield_value,
        )

    high, high_price, high_residual = _expand_bracket(
        solve_price,
        min(max(guess, 0.2), maximum),
        target,
        effective_price_tolerance,
        maximum,
    )
    if abs(high_residual) <= effective_price_tolerance:
        if high_residual == 0.0:
            low = high
            low_residual = high_residual
        return result(high, high_price, 1, "price_residual")
    if high_residual < 0.0:
        raise ImpliedVolatilityError(
            "could not bracket implied volatility below "
            f"max_volatility={maximum:g}; price residual is {high_residual:.6g}"
        )

    volatility = min(max(guess, low), high)
    if volatility in (low, high):
        volatility = _midpoint(low, high)
    model_price = solve_price(volatility)

    for iteration in range(1, max_iterations + 1):
        residual = _price_gap(model_price, target)
        if abs(residual) <= effective_price_tolerance:
            return result(volatility, model_price, iteration, "price_residual")

        if residual < 0.0:
            low = volatility
            low_residual = residual
        else:
            high = volatility
            high_residual = residual

        if high - low <= volatility_tol:
            midpoint = _midpoint(low, high)
            midpoint_price = solve_price(midpoint)
            return result(midpoint, midpoint_price, iteration, "volatility_bracket")

        if kernel is not None and 1e-100 <= volatility <= 1e100:
            vega = kernel.vega()
        else:
            risk = greeks(
                kind,
                spot_value,
                strike_value,
                time_value,
                rate_value,
                volatility,
                yield_value,
            )
            if not isinstance(risk.vega, float):
                raise TypeError("scalar implied-volatility inputs produced array vega")
            vega = risk.vega

        width = high - low
        candidate = (
            volatility - residual / vega
            if math.isfinite(vega) and vega > 1e-14
            else math.nan
        )
        safe_low = low + 0.1 * width
        safe_high = high - 0.1 * width
        volatility = (
            candidate
            if math.isfinite(candidate) and safe_low < candidate < safe_high
            else _midpoint(low, high)
        )
        model_price = solve_price(volatility)

    final_residual = _price_gap(model_price, target)
    if final_residual < 0.0:
        low = volatility
        low_residual = final_residual
    else:
        high = volatility
        high_residual = final_residual
    if abs(final_residual) <= effective_price_tolerance:
        return result(volatility, model_price, max_iterations, "price_residual")
    if high - low <= volatility_tol:
        return result(volatility, model_price, max_iterations, "volatility_bracket")
    raise ImpliedVolatilityError(
        f"implied volatility did not converge in {max_iterations} iterations; "
        f"last volatility={volatility:.16g}, price residual={final_residual:.6g}, "
        f"normalized residual={final_residual / price_scale:.6g}, "
        f"bracket=[{low:.16g}, {high:.16g}]"
    )
