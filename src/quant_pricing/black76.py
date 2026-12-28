"""Paid-upfront Black-76 for single-currency linear European options.

``price(kind, F, K, T, D, sigma)`` and ``price_bounds(kind, F, K, T, D)``
broadcast NumPy inputs. Prices and IV monetary diagnostics are present values per
underlying unit. D is supplied directly, including at T=0: the deterministic
limit is D times intrinsic, not a rate reconstructed from -log(D)/T.
"""

from __future__ import annotations

import math
from sys import float_info

import numpy as np
from numpy.typing import ArrayLike

from quant_pricing._black import black_price, log_forward
from quant_pricing.black_scholes import (
    _TINY_GEOMETRY_LIMIT,
    _TINY_GEOMETRY_SCALE_EXPONENT,
    FloatArray,
    NumericResult,
    OptionType,
    _as_float_array,
    _scalar_lognormal_domain,
    _ScalarLognormal,
    _scale_tiny_atm_width,
    _standardized_log_terms,
    _to_public,
)
from quant_pricing.exceptions import (
    ImpliedVolatilityError,
    InputValidationError,
    NoArbitrageError,
)
from quant_pricing.implied_volatility import (
    ImpliedVolatilityResult,
    TerminationReason,
    _certify_bracket,
    _expand_bracket,
    _midpoint,
    _price_gap,
    _require_finite,
    _result,
)


def _inputs(
    forward: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    discount_factor: ArrayLike,
    volatility: ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    names = ("forward", "strike", "time_to_expiry", "discount_factor", "volatility")
    arrays = tuple(
        _as_float_array(value, name)
        for value, name in zip(
            (forward, strike, time_to_expiry, discount_factor, volatility),
            names,
            strict=True,
        )
    )
    try:
        f, k, t, d, sigma = np.broadcast_arrays(*arrays)
    except ValueError as error:
        raise InputValidationError("inputs cannot be broadcast together") from error
    for name, value in (("forward", f), ("strike", k), ("discount_factor", d)):
        if np.any(value <= 0.0):
            raise InputValidationError(f"{name} must be strictly positive")
    if np.any(t < 0.0) or np.any(sigma < 0.0):
        raise InputValidationError("time_to_expiry and volatility cannot be negative")
    return f, k, t, d, sigma


def _bounds(
    call: bool, f: FloatArray, k: FloatArray, d: FloatArray
) -> tuple[FloatArray, FloatArray]:
    # Both discounted legs must be representable, including the leg that is
    # not this option's upper bound. Logs cannot distinguish overflow here.
    with np.errstate(over="ignore", under="ignore"):
        discounted_forward = d * f
        discounted_strike = d * k
    at_maximum = False
    for discounted in (discounted_forward, discounted_strike):
        largest = np.max(discounted, initial=0.0)
        if not math.isfinite(largest):
            raise InputValidationError(
                "discounted forward or strike exceeds float range"
            )
        if largest == float_info.max:
            at_maximum = True
    with np.errstate(under="ignore"):
        lower = np.asarray(d * np.maximum(f - k if call else k - f, 0.0))
    if at_maximum:
        from fractions import Fraction

        # A product above the largest float can round down to it. On these
        # lanes, also avoid rounding the asset difference before discounting.
        boundary_indices = np.flatnonzero(
            (discounted_forward == float_info.max)
            | (discounted_strike == float_info.max)
        )
        maximum = Fraction.from_float(float_info.max)
        for index in boundary_indices:
            discount = Fraction.from_float(float(d.flat[index]))
            exact_forward = Fraction.from_float(float(f.flat[index])) * discount
            exact_strike = Fraction.from_float(float(k.flat[index])) * discount
            if exact_forward > maximum or exact_strike > maximum:
                raise InputValidationError(
                    "discounted forward or strike exceeds float range"
                )
            intrinsic = (
                exact_forward - exact_strike if call else exact_strike - exact_forward
            )
            lower.flat[index] = float(intrinsic) if intrinsic > 0 else 0.0
    upper = discounted_forward if call else discounted_strike
    return lower, np.asarray(upper)


def price_bounds(
    option_type: OptionType | str,
    forward: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    discount_factor: ArrayLike,
) -> tuple[NumericResult, NumericResult]:
    """Return discounted intrinsic and the infinite-volatility price bound."""
    kind = OptionType.parse(option_type)
    f, k, _, d, _ = _inputs(forward, strike, time_to_expiry, discount_factor, 0.0)
    lower, upper = _bounds(kind is OptionType.CALL, f, k, d)
    if (
        np.geterr()["under"] != "ignore"
        and np.min(upper, initial=np.inf) < 2.0 * np.finfo(np.float64).tiny
    ):
        # Preserve the original exponential's underflow report even when the
        # direct product is exact. The products above must not report it again.
        with np.errstate(over="ignore"):
            np.exp(np.log(d) + np.log(f if kind is OptionType.CALL else k))
    return _to_public(lower), _to_public(upper)


def price(
    option_type: OptionType | str,
    forward: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    discount_factor: ArrayLike,
    volatility: ArrayLike,
) -> NumericResult:
    """Price using stable discounted log-assets, with NumPy broadcasting.

    Zero time or volatility returns discounted intrinsic. A factor above one
    is valid (negative rates); neither FX conversion nor inverse payoffs apply.
    """
    kind = OptionType.parse(option_type)
    f, k, t, d, sigma = _inputs(
        forward, strike, time_to_expiry, discount_factor, volatility
    )
    bounds = _bounds(kind is OptionType.CALL, f, k, d)
    log_d = np.log(d)
    log_f, log_k = np.asarray(log_d + np.log(f)), np.asarray(log_d + np.log(k))
    with np.errstate(over="ignore", under="ignore"):
        width = np.asarray(sigma * np.sqrt(t))
    zeros = np.zeros_like(t)
    x = log_forward(f, k, t, zeros, zeros)
    tiny_atm = None
    if np.min(width, initial=np.inf) < _TINY_GEOMETRY_LIMIT:
        tiny_atm = _scale_tiny_atm_width(f == k, sigma, t, width)
    first, second = _standardized_log_terms(x, width)
    value = black_price(
        kind is OptionType.CALL,
        log_f,
        log_k,
        x,
        width,
        first,
        second,
        bounds=bounds,
    )
    if tiny_atm is not None:
        with np.errstate(under="ignore"):
            np.ldexp(value, -_TINY_GEOMETRY_SCALE_EXPONENT, out=value, where=tiny_atm)
    return _to_public(value)


def implied_volatility(
    option_type: OptionType | str,
    target_price: float,
    forward: float,
    strike: float,
    time_to_expiry: float,
    discount_factor: float,
    *,
    max_volatility: float = 10.0,
    relative_price_tolerance: float = 1e-12,
    volatility_tolerance: float = 1e-10,
    max_iterations: int = 120,
) -> ImpliedVolatilityResult:
    """Invert a scalar PV price by bracketed bisection, never by an implied rate.

    All price diagnostics, including scale and residual, retain the original PV
    units. At expiry IV is undefined. At the lower bound IV is zero; the upper
    bound requires infinite volatility. Controls and errors follow the spot IV
    convention; ``method`` explicitly identifies the bisection solver.
    """
    kind = OptionType.parse(option_type)
    target = _require_finite(target_price, "target_price")
    f = _require_finite(forward, "forward")
    k = _require_finite(strike, "strike")
    t = _require_finite(time_to_expiry, "time_to_expiry")
    d = _require_finite(discount_factor, "discount_factor")
    maximum = _require_finite(max_volatility, "max_volatility")
    relative_tol = _require_finite(relative_price_tolerance, "relative_price_tolerance")
    vol_tol = _require_finite(volatility_tolerance, "volatility_tolerance")
    if t <= 0.0:
        raise InputValidationError(
            "time_to_expiry must be positive for implied volatility"
        )
    if maximum <= 0.0 or relative_tol <= 0.0 or vol_tol <= 0.0:
        raise InputValidationError(
            "solver tolerances and max_volatility must be positive"
        )
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise InputValidationError("max_iterations must be an integer")
    if max_iterations <= 0:
        raise InputValidationError("max_iterations must be positive")
    lower_value, upper_value = price_bounds(kind, f, k, t, d)
    lower, upper = float(lower_value), float(upper_value)
    scale = max(upper, abs(target), math.ulp(0.0))
    tolerance = relative_tol * scale
    bound_tolerance = 32.0 * math.ulp(scale)
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ImpliedVolatilityError("nonfinite implied-volatility price or residual")
    lower_gap = lower - target
    upper_gap = upper - target
    if lower_gap > bound_tolerance or upper_gap < -bound_tolerance:
        raise NoArbitrageError(
            f"price {target:g} is outside bounds [{lower:g}, {upper:g}]"
        )
    # Only the lower gap becomes a solver residual. An overflowing positive
    # upper gap is harmless when the finite target qualifies at the lower bound.
    if not math.isfinite(lower_gap):
        raise ImpliedVolatilityError("nonfinite implied-volatility price or residual")

    low = high = 0.0
    low_residual = high_residual = lower_gap

    def result(
        vol: float, value: float, iterations: int, reason: TerminationReason
    ) -> ImpliedVolatilityResult:
        if reason == "volatility_bracket":
            _certify_bracket(
                low,
                high,
                low_residual,
                high_residual,
                vol,
                maximum,
                vol_tol,
            )
        return _result(
            volatility=vol,
            iterations=iterations,
            model_price=value,
            target_price=target,
            bracket=(low, high),
            price_scale=scale,
            termination_reason=reason,
            method="bisection",
        )

    if upper == lower:
        return result(0.0, lower, 0, "lower_bound")
    if upper_gap <= 0.0:
        raise ImpliedVolatilityError(
            "price at upper bound requires infinite volatility"
        )
    if not math.isfinite(tolerance):
        raise ImpliedVolatilityError("nonfinite implied-volatility price tolerance")
    # Upper proximity takes precedence over a loose solve tolerance, except
    # where the financial bound allowances also identify the lower endpoint.
    if upper_gap <= bound_tolerance and -lower_gap > bound_tolerance:
        raise ImpliedVolatilityError(
            "price at upper bound requires infinite volatility"
        )
    if -lower_gap <= max(tolerance, bound_tolerance):
        return result(0.0, lower, 0, "lower_bound")
    kernel = None
    if _scalar_lognormal_domain(f, k, t) and 1e-100 <= d <= 1e100:
        log_f = np.log(np.float64(f))
        log_k = np.log(np.float64(k))
        log_d = np.log(np.float64(d))
        kernel = _ScalarLognormal(
            kind,
            log_d + log_f,
            log_d + log_k,
            log_forward(
                np.float64(f),
                np.float64(k),
                np.float64(t),
                np.float64(0.0),
                np.float64(0.0),
            ),
            np.sqrt(np.float64(t)),
            bounds=(lower, upper),
        )

    def solve_price(sigma: float) -> float:
        if kernel is not None and 1e-100 <= sigma <= 1e100:
            return kernel.price(sigma)
        return float(price(kind, f, k, t, d, sigma))

    high, high_price, high_residual = _expand_bracket(
        solve_price, min(0.2, maximum), target, tolerance, maximum
    )
    if abs(high_residual) <= tolerance:
        if high_residual == 0.0:
            low = high
            low_residual = high_residual
        return result(high, high_price, 1, "price_residual")
    if high_residual < 0.0:
        raise ImpliedVolatilityError("could not bracket IV below max_volatility")
    for iteration in range(1, max_iterations + 1):
        midpoint = _midpoint(low, high)
        value = solve_price(midpoint)
        residual = _price_gap(value, target)
        if abs(residual) <= tolerance:
            return result(midpoint, value, iteration, "price_residual")
        if high - low <= vol_tol:
            return result(midpoint, value, iteration, "volatility_bracket")
        if residual < 0.0:
            low = midpoint
            low_residual = residual
        else:
            high = midpoint
            high_residual = residual
    if high - low <= vol_tol:
        return result(midpoint, value, max_iterations, "volatility_bracket")
    raise ImpliedVolatilityError(
        f"implied volatility did not converge in {max_iterations} iterations; "
        f"PV residual={value - target:g}, bracket=[{low:g}, {high:g}]"
    )
