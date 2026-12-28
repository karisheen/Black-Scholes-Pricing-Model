"""Black-Scholes-Merton pricing and analytic risk measures.

The implementation uses continuous compounding, a continuous dividend yield,
and calendar theta (the change in value as calendar time advances). Inputs may
be scalars or NumPy-broadcastable arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from enum import Enum
from fractions import Fraction
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special
from scipy.special import ndtr

from quant_pricing._black import (
    _ATM_ROOT_FRACTION,
    _wide_atm_terms,
    black_price,
    log_forward,
    precise_standardized,
)
from quant_pricing.exceptions import InputValidationError

FloatArray: TypeAlias = NDArray[np.float64]
NumericResult: TypeAlias = float | FloatArray
_LOG_SQRT_TWO_PI = 0.5 * np.log(2.0 * np.pi)
_LOG_FLOAT_MAX = np.log(np.finfo(np.float64).max)
_LOG_TWO = np.log(2.0)
_TINY_GEOMETRY_LIMIT = 2.0**-768
_TINY_GEOMETRY_SCALE_EXPONENT = 512


class OptionType(str, Enum):
    """Supported European option payoff types."""

    CALL = "call"
    PUT = "put"

    @classmethod
    def parse(cls, value: OptionType | str) -> OptionType:
        """Normalize a string or enum value to an :class:`OptionType`."""

        if isinstance(value, cls):
            return value
        try:
            return cls(value.lower())
        except (AttributeError, ValueError) as error:
            choices = ", ".join(member.value for member in cls)
            raise InputValidationError(
                f"option_type must be one of: {choices}; received {value!r}"
            ) from error


@dataclass(frozen=True, slots=True)
class Greeks:
    """Analytic Black-Scholes-Merton risk measures.

    Vega and rho are derivatives for a unit change in volatility and rate,
    respectively. Divide them by 100 for a one-percentage-point sensitivity.
    Theta is calendar theta per year.
    """

    delta: NumericResult
    gamma: NumericResult
    vega: NumericResult
    theta: NumericResult
    rho: NumericResult


@dataclass(frozen=True, slots=True)
class Valuation:
    """Option value and its analytic Greeks."""

    price: NumericResult
    greeks: Greeks


@dataclass(frozen=True, slots=True)
class _Inputs:
    spot: FloatArray
    strike: FloatArray
    time_to_expiry: FloatArray
    rate: FloatArray
    volatility: FloatArray
    dividend_yield: FloatArray


def _as_float_array(value: ArrayLike, name: str) -> FloatArray:
    if np.iscomplexobj(value):
        raise InputValidationError(f"{name} must contain real numbers")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise InputValidationError(f"{name} must contain real numbers") from error
    if not np.all(np.isfinite(array)):
        raise InputValidationError(f"{name} must contain only finite values")
    return array


def _validate_and_broadcast(
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    volatility: ArrayLike,
    dividend_yield: ArrayLike,
) -> _Inputs:
    names = (
        "spot",
        "strike",
        "time_to_expiry",
        "rate",
        "volatility",
        "dividend_yield",
    )
    arrays = tuple(
        _as_float_array(value, name)
        for value, name in zip(
            (spot, strike, time_to_expiry, rate, volatility, dividend_yield),
            names,
            strict=True,
        )
    )
    try:
        broadcast = np.broadcast_arrays(*arrays)
    except ValueError as error:
        shapes = ", ".join(
            f"{name}={array.shape}" for name, array in zip(names, arrays, strict=True)
        )
        raise InputValidationError(
            f"inputs cannot be broadcast together: {shapes}"
        ) from error

    result = _Inputs(*(np.asarray(item, dtype=np.float64) for item in broadcast))
    if np.any(result.spot <= 0.0):
        raise InputValidationError("spot must be strictly positive")
    if np.any(result.strike <= 0.0):
        raise InputValidationError("strike must be strictly positive")
    if np.any(result.time_to_expiry < 0.0):
        raise InputValidationError("time_to_expiry cannot be negative")
    if np.any(result.volatility < 0.0):
        raise InputValidationError("volatility cannot be negative")

    with np.errstate(invalid="ignore", over="ignore"):
        rate_time = result.rate * result.time_to_expiry
        yield_time = result.dividend_yield * result.time_to_expiry
    if not np.all(np.isfinite(rate_time)) or not np.all(np.isfinite(yield_time)):
        raise InputValidationError(
            "rate or dividend discount exponent exceeds float range"
        )
    if np.any(rate_time < -np.log(np.finfo(np.float64).max)):
        raise InputValidationError("rate produces a non-finite discount factor")
    if np.any(yield_time < -np.log(np.finfo(np.float64).max)):
        raise InputValidationError(
            "dividend_yield produces a non-finite discount factor"
        )
    return result


def _to_public(array: FloatArray) -> NumericResult:
    return float(array) if array.ndim == 0 else array


def _log_discounted_assets(
    inputs: _Inputs,
    *,
    validated: list[tuple[bool, NDArray[np.bool_], FloatArray]] | None = None,
) -> tuple[FloatArray, FloatArray]:
    log_spot = np.asarray(
        np.log(inputs.spot) - inputs.dividend_yield * inputs.time_to_expiry
    )
    log_strike = np.asarray(np.log(inputs.strike) - inputs.rate * inputs.time_to_expiry)
    for name, value, rate, logarithm in (
        ("spot", inputs.spot, inputs.dividend_yield, log_spot),
        ("strike", inputs.strike, inputs.rate, log_strike),
    ):
        near_limit = logarithm >= _LOG_FLOAT_MAX - 1e-12
        if np.any(near_limit):
            try:
                money = _discounted_value(
                    value[near_limit],
                    rate[near_limit],
                    inputs.time_to_expiry[near_limit],
                    precise=True,
                )
            except InputValidationError as error:
                raise InputValidationError(
                    f"discounted {name} exceeds float range"
                ) from error
            if validated is not None:
                validated.append((name == "spot", near_limit, money))
            # Original-input validation above distinguishes genuine overflow
            # from a rounded log one step above the limit. Do not let that
            # rounding create an overflow in Greeks or observer replay.
            np.minimum(logarithm, _LOG_FLOAT_MAX, out=logarithm)
    return log_spot, log_strike


def _range_decimal_context() -> Context:
    """Create an isolated range-refinement context with fresh flags and traps."""
    return Context(
        prec=80,
        rounding=ROUND_HALF_EVEN,
        Emin=-999999,
        Emax=999999,
        capitals=1,
        clamp=0,
        flags=[],
        traps=[],
    )


def _discounted_value(
    value: FloatArray,
    rate: FloatArray,
    time: FloatArray,
    *,
    precise: bool = False,
) -> FloatArray:
    """Discount original money, refining only exponent-sensitive lanes."""
    # These are additional limiting operations, not new observer events.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        exponent = rate * time
        result = np.asarray(value * np.exp(-exponent))
        repair = (np.abs(exponent) > 16.0) | ~np.isfinite(result) | precise
    if np.any(repair):
        with localcontext(_range_decimal_context()):
            maximum = Decimal.from_float(float(np.finfo(np.float64).max))
            for index in np.flatnonzero(repair):
                money = Decimal.from_float(float(value.flat[index]))
                power = Decimal.from_float(
                    float(rate.flat[index])
                ) * Decimal.from_float(float(time.flat[index]))
                if power == 0:
                    result.flat[index] = float(money)
                    continue
                if money == maximum and power < 0:
                    raise InputValidationError("discounted asset exceeds float range")
                # Even the largest asset is rounded to zero beyond this point.
                discounted = Decimal(0) if power > 2200 else money * (-power).exp()
                if discounted > maximum:
                    raise InputValidationError("discounted asset exceeds float range")
                result.flat[index] = float(discounted)
    return result


def _scalar_spot_bounds(
    call: bool,
    spot: np.float64,
    strike: np.float64,
    time: np.float64,
    rate: np.float64,
    dividend_yield: np.float64,
    x: np.float64,
) -> tuple[np.float64, np.float64] | None:
    """Share ordinary scalar bounds without aggregate masks or error modes."""
    asset, discount_rate = (spot, dividend_yield) if call else (strike, rate)
    exponent = float(discount_rate) * float(time)
    if not (
        1e-280 <= asset <= 1e280
        and abs(exponent) <= 16.0
        and (
            abs(exponent) >= np.finfo(np.float64).tiny
            or discount_rate == 0.0
            or time == 0.0
        )
    ):
        return None
    equal = rate == dividend_yield or time == 0.0
    if equal:
        distance = max(
            float(spot) - float(strike) if call else float(strike) - float(spot),
            0.0,
        )
        if 0.0 < distance < 1e-280:
            return None
    else:
        if spot == strike and abs(x) < np.finfo(np.float64).tiny:
            return None
        distance = max(float(x) if call else -float(x), 0.0)
        if distance > 16.0:
            return None
        # Guard the lower product as well as expm1 itself before using NumPy
        # without the limiting arithmetic's suppressed underflow mode.
        if distance > 0.0 and (
            distance < np.finfo(np.float64).tiny
            or float(asset) * min(distance, 1.0) < 1e-280
        ):
            return None
    discount = np.exp(-discount_rate * time)
    upper = asset * discount
    if equal:
        lower = np.maximum(spot - strike if call else strike - spot, 0.0) * discount
    else:
        lower = np.maximum(upper * -np.expm1(-np.maximum(x if call else -x, 0.0)), 0.0)
    return lower, upper


def _spot_bounds(
    call: bool, inputs: _Inputs, x: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Use one original-input monetary geometry for every pricing path."""
    if inputs.spot.ndim == 0:
        scalar = _scalar_spot_bounds(
            call,
            np.float64(inputs.spot),
            np.float64(inputs.strike),
            np.float64(inputs.time_to_expiry),
            np.float64(inputs.rate),
            np.float64(inputs.dividend_yield),
            np.float64(x),
        )
        if scalar is not None:
            return np.asarray(scalar[0]), np.asarray(scalar[1])
    asset = inputs.spot if call else inputs.strike
    discount_rate = inputs.dividend_yield if call else inputs.rate
    upper = _discounted_value(asset, discount_rate, inputs.time_to_expiry)
    equal = (inputs.rate == inputs.dividend_yield) | (inputs.time_to_expiry == 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if np.all(equal):
            difference = np.maximum(
                inputs.spot - inputs.strike if call else inputs.strike - inputs.spot,
                0.0,
            )
            return (
                _discounted_value(difference, discount_rate, inputs.time_to_expiry),
                upper,
            )
        lower = np.asarray(upper * -np.expm1(-np.maximum(x if call else -x, 0.0)))
        if np.any(equal):
            difference = np.maximum(
                inputs.spot[equal] - inputs.strike[equal]
                if call
                else inputs.strike[equal] - inputs.spot[equal],
                0.0,
            )
            lower[equal] = _discounted_value(
                difference, discount_rate[equal], inputs.time_to_expiry[equal]
            )
        if np.min(np.abs(x), initial=np.inf) < np.finfo(np.float64).tiny:
            tiny_carry = (
                (inputs.spot == inputs.strike)
                & ~equal
                & (np.abs(x) < np.finfo(np.float64).tiny)
            )
            for index in np.flatnonzero(tiny_carry):
                carry = float(inputs.rate.flat[index]) - float(
                    inputs.dividend_yield.flat[index]
                )
                if (carry > 0.0) == call:
                    # Unlike transferred x, these original factors retain the
                    # true scale even when carry*time rounded all the way to zero.
                    a, ae = math.frexp(float(upper.flat[index]))
                    c, ce = math.frexp(abs(carry))
                    t, te = math.frexp(float(inputs.time_to_expiry.flat[index]))
                    lower.flat[index] = math.ldexp(a * c * t, ae + ce + te)
    return np.asarray(np.maximum(lower, 0.0)), upper


def _scale_tiny_atm_width(
    atm: NDArray[np.bool_],
    sigma: FloatArray,
    time: FloatArray,
    width: FloatArray,
) -> NDArray[np.bool_] | None:
    """Transfer an exact power into owned widths, keeping monetary logs intact."""
    selected = atm & (width > 0.0) & (width < _TINY_GEOMETRY_LIMIT)
    if not np.any(selected):
        return None
    for index in np.flatnonzero(selected):
        width.flat[index] = _scaled_tiny_product(
            float(sigma.flat[index]), math.sqrt(float(time.flat[index]))
        )
    return selected


def _total_volatility(inputs: _Inputs) -> FloatArray:
    with np.errstate(over="ignore", under="ignore"):
        return np.asarray(
            inputs.volatility * np.sqrt(inputs.time_to_expiry),
            dtype=np.float64,
        )


def _standardized_terms(inputs: _Inputs) -> tuple[FloatArray, FloatArray]:
    x = log_forward(
        inputs.spot,
        inputs.strike,
        inputs.time_to_expiry,
        inputs.rate,
        inputs.dividend_yield,
        report_underflow=True,
    )
    width = _total_volatility(inputs)
    first, second = _standardized_log_terms(x, width)
    return _repair_standardized(inputs, width, first, second)


def _repair_standardized(
    inputs: _Inputs, width: FloatArray, first: FloatArray, second: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Recover drift zeros and tiny geometry from the original inputs."""
    with np.errstate(under="ignore", invalid="ignore"):
        root_distance = np.minimum(np.abs(first), np.abs(second))
        repair = (
            (inputs.time_to_expiry > 0.0)
            & (width > 0.0)
            & np.isfinite(width)
            & (
                (root_distance <= width * 2.0**-12)
                # Equal assets leave only carry versus variance. Use their
                # common width scale to select ill-conditioned subtraction.
                # Equal-rate ATM terms are +/-width/2 and avoid this repair.
                | (
                    (inputs.spot == inputs.strike)
                    & (inputs.rate != inputs.dividend_yield)
                    & (root_distance <= width * _ATM_ROOT_FRACTION)
                )
                | (width < np.finfo(np.float64).tiny)
                | (
                    (inputs.spot == inputs.strike)
                    & (inputs.rate != inputs.dividend_yield)
                    & (width < _TINY_GEOMETRY_LIMIT)
                )
            )
        )
    if np.any(repair):
        first, second = first.copy(), second.copy()
        if width.size > 1:
            with np.errstate(under="ignore", invalid="ignore"):
                moderate = (
                    repair
                    & (inputs.spot == inputs.strike)
                    & (inputs.rate != inputs.dividend_yield)
                    & (width >= 1e-100)
                    & (width <= 1e100)
                    & (root_distance > width * 2.0**-8)
                    & (root_distance <= width * _ATM_ROOT_FRACTION)
                )
            if np.any(moderate):
                wide_terms = _wide_atm_terms(
                    inputs.rate[moderate],
                    inputs.dividend_yield[moderate],
                    inputs.time_to_expiry[moderate],
                    inputs.volatility[moderate],
                )
                if wide_terms is not None:
                    first[moderate], second[moderate] = wide_terms
                    repair &= ~moderate
        # Singletons retain the scalar precision helper. Severe/tiny lanes and
        # platforms without extended arithmetic retain original-input dyadics.
        for index in np.flatnonzero(repair):
            first.flat[index], second.flat[index] = precise_standardized(
                float(inputs.spot.flat[index]),
                float(inputs.strike.flat[index]),
                float(inputs.time_to_expiry.flat[index]),
                float(inputs.rate.flat[index]),
                float(inputs.volatility.flat[index]),
                float(inputs.dividend_yield.flat[index]),
            )
    return first, second


def _scaled_tiny_product(left: float, right: float) -> float:
    """Multiply after an exact exponent transfer, retaining tiny operands."""
    left_fraction, left_exponent = math.frexp(left)
    right_fraction, right_exponent = math.frexp(right)
    return math.ldexp(
        left_fraction * right_fraction,
        left_exponent + right_exponent + _TINY_GEOMETRY_SCALE_EXPONENT,
    )


def _tiny_spot_geometry(
    inputs: _Inputs,
    log_spot: FloatArray,
    log_strike: FloatArray,
    x: FloatArray,
    width: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Transfer selected tiny equal-asset geometry into the monetary log scale."""
    tiny = np.finfo(np.float64).tiny
    repair = (
        (inputs.spot == inputs.strike)
        & (inputs.time_to_expiry > 0.0)
        & (np.abs(x) < _TINY_GEOMETRY_LIMIT)
    )
    repair &= (width < _TINY_GEOMETRY_LIMIT) & (
        ((width > 0.0) & (width < tiny))
        | ((inputs.rate != inputs.dividend_yield) & (np.abs(x) < tiny))
    )
    if np.any(repair):
        log_spot, log_strike, x = log_spot.copy(), log_strike.copy(), x.copy()
        width = width.copy()
        for index in np.flatnonzero(repair):
            time = float(inputs.time_to_expiry.flat[index])
            carry = float(inputs.rate.flat[index]) - float(
                inputs.dividend_yield.flat[index]
            )
            shift = _TINY_GEOMETRY_SCALE_EXPONENT
            # A computed zero width stays deterministic, even if the original
            # positive volatility would survive an exponent transfer.
            if width.flat[index] == 0.0:
                carry_fraction, carry_exponent = math.frexp(carry)
                time_fraction, time_exponent = math.frexp(time)
                exponent = carry_exponent + time_exponent
                # The original product can lie far below the subnormal range.
                # Keep its scaled magnitude near 2**-512 or larger without
                # making nonlinear corrections significant.
                shift = max(shift, -_TINY_GEOMETRY_SCALE_EXPONENT - exponent)
                x.flat[index] = math.ldexp(
                    carry_fraction * time_fraction, exponent + shift
                )
            else:
                x.flat[index] = _scaled_tiny_product(carry, time)
                width.flat[index] = _scaled_tiny_product(
                    float(inputs.volatility.flat[index]), math.sqrt(time)
                )
            # Both x and width remain tiny after transfer. Nonlinear corrections
            # are negligible, while monetary products retain the original scale.
            monetary_shift = shift * _LOG_TWO
            log_spot.flat[index] -= monetary_shift
            log_strike.flat[index] -= monetary_shift
    return log_spot, log_strike, x, width


def _standardized_log_terms(
    log_forward_moneyness: FloatArray, sigma_root_time: FloatArray
) -> tuple[FloatArray, FloatArray]:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scaled_moneyness = log_forward_moneyness / sigma_root_time
    zero_scale_limit = np.where(
        log_forward_moneyness > 0.0,
        np.inf,
        np.where(log_forward_moneyness < 0.0, -np.inf, 0.0),
    )
    scaled_moneyness = np.where(
        sigma_root_time == 0.0, zero_scale_limit, scaled_moneyness
    )
    with np.errstate(invalid="ignore"):
        d1_value = scaled_moneyness + 0.5 * sigma_root_time
        d2_value = scaled_moneyness - 0.5 * sigma_root_time
    return np.asarray(d1_value), np.asarray(d2_value)


def _lognormal_vega(
    log_asset: FloatArray, first: FloatArray, root_time: FloatArray
) -> FloatArray:
    """Scale the density before exponentiating, including subnormal tails."""
    with np.errstate(over="ignore", under="ignore"):
        return np.asarray(
            np.exp(
                log_asset
                - 0.5 * np.square(first)
                - _LOG_SQRT_TWO_PI
                + np.log(root_time)
            ),
            dtype=np.float64,
        )


def _scaled_normal(
    value: FloatArray,
    log_scale: FloatArray,
    argument: FloatArray | None,
    multiplier: FloatArray | None = None,
    *,
    tail_cutoff: float = -35.0,
    probability: FloatArray | None = None,
) -> FloatArray:
    """Recover scaled tails without changing ordinary arithmetic or its errors."""
    if multiplier is not None and probability is not None and np.any(np.isinf(value)):
        overflowed = (
            np.isinf(value)
            & np.isfinite(log_scale)
            & np.isfinite(multiplier)
            & (multiplier != 0.0)
            & (probability > 0.0)
            & (probability < 1.0)
        )
        if np.any(overflowed):
            # The direct multiplication has already reported its overflow.
            # Only interior probabilities can rescue that intermediate: retain
            # saturated infinities and inf*0 diagnostics at discount boundaries.
            with np.errstate(over="ignore", under="ignore"):
                replacement = np.exp(
                    log_scale[overflowed]
                    + np.log(np.abs(multiplier[overflowed]))
                    + np.log(np.asarray(probability)[overflowed])
                )
                value[overflowed] = np.copysign(replacement, multiplier[overflowed])
    repair = np.abs(value) < np.finfo(np.float64).tiny
    if argument is not None:
        repair |= argument < tail_cutoff
    repair &= np.isfinite(value)
    if multiplier is not None:
        repair &= multiplier != 0.0
    if np.any(repair):
        # Keep the direct ndtr diagnostics without changing SciPy's error state.
        # Above 35 the log-CDF correction is negligible, even for a tiny scale;
        # evaluating it could nevertheless introduce an erfc underflow event.
        with np.errstate(under="ignore"):
            exponent = log_scale[repair]
            if argument is not None:
                selected = argument[repair]
                nonnegligible = selected <= 35.0
                if np.any(nonnegligible):
                    exponent[nonnegligible] += special.log_ndtr(selected[nonnegligible])
            if multiplier is not None:
                exponent += np.log(np.abs(multiplier[repair]))
            replacement = np.exp(exponent)
            if multiplier is not None:
                replacement = np.copysign(replacement, multiplier[repair])
            value[repair] = replacement
    return value


def _discounted_ratio_exceeds_one(ratio: Fraction, power: Fraction) -> bool:
    """Compare a positive rational ratio times exp(-nonzero dyadic power) to 1."""
    if ratio == 1:
        # exp(-rT) can round to one even in Decimal. Its direction still
        # decides a true range failure.
        return power < 0
    # Bound log(ratio) from exact integers, refining only ambiguous comparisons.
    # For rational ratio != 1, log(ratio) is transcendental and cannot equal
    # the nonzero dyadic power. The shrinking enclosure therefore separates
    # them at finite precision, even for tiny original rate/time products.
    with localcontext() as comparison:
        while True:
            numerator_log = Decimal(ratio.numerator).ln()
            denominator_log = Decimal(ratio.denominator).ln()
            lower = (
                numerator_log.next_minus() - denominator_log.next_plus()
            ).next_minus()
            upper = (
                numerator_log.next_plus() - denominator_log.next_minus()
            ).next_plus()
            if Fraction(lower) > power:
                return True
            if Fraction(upper) < power:
                return False
            comparison.prec *= 2


def _repair_rho(
    value: FloatArray,
    log_strike: FloatArray,
    time: FloatArray,
    strike_time: FloatArray,
    discount: FloatArray,
    discounted_time: FloatArray,
    probability: FloatArray,
    active: NDArray[np.bool_],
    argument: FloatArray | None = None,
    *,
    strike: FloatArray,
    rate: FloatArray,
) -> FloatArray:
    """Recover only Rho scales lost by its already-observed direct products."""
    tiny = np.finfo(np.float64).tiny
    lost_scale = (
        (strike_time < tiny)
        | np.isinf(strike_time)
        | (discount < tiny)
        | np.isinf(discount)
        | (discounted_time < tiny)
        | np.isinf(discounted_time)
    )
    if argument is None:
        # Preserve the deterministic path's final-subnormal repair as well.
        lost_scale |= np.isfinite(value) & (np.abs(value) < tiny) & (probability != 0.0)
    else:
        # _scaled_normal has already reconstructed finite tails from the full
        # log scale. Only unresolved nonfinite tails need another recovery;
        # repeating log_ndtr would also repeat its observable diagnostics.
        lost_scale &= ~((argument < -35.0) & np.isfinite(value))
    repair = (
        active
        & lost_scale
        & (time > 0.0)
        & np.isfinite(time)
        & np.isfinite(log_strike)
        & np.isfinite(probability)
    )
    if np.any(repair):
        # Direct overflow/underflow and inf*0 have already been reported.
        # Reconstruct from original monetary/time scales, not rounded K*T or
        # discount factors; a subnormal intermediate can lose significand bits
        # even when the final Rho is normal. Do not hide a true range failure.
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            log_probability = np.log(np.abs(probability[repair]))
            if argument is not None:
                selected = argument[repair]
                tail = selected < -35.0
                if np.any(tail):
                    log_probability[tail] = special.log_ndtr(selected[tail])
            exponent = log_strike[repair] + np.log(time[repair]) + log_probability
            replacement = np.copysign(np.exp(exponent), probability[repair])
            near_limit = np.abs(exponent - _LOG_FLOAT_MAX) <= 1e-12
        if np.any(near_limit):
            # A rounded log can conceal a truly out-of-range product or reject
            # a recoverable neighbor. Resolve only this thin band from the
            # original factors, after all direct products and CDF diagnostics.
            repaired_indices = np.flatnonzero(repair)
            with localcontext(_range_decimal_context()):
                maximum = Decimal.from_float(float(np.finfo(np.float64).max))
                for offset in np.flatnonzero(near_limit):
                    index = repaired_indices[offset]
                    expiry = Decimal.from_float(float(time.flat[index]))
                    money = Decimal.from_float(float(strike.flat[index]))
                    power = Decimal.from_float(float(rate.flat[index])) * expiry
                    weight = Decimal.from_float(abs(float(probability.flat[index])))
                    if weight == 0:
                        weight = Decimal.from_float(
                            float(log_probability[offset])
                        ).exp()
                        amount = money * expiry * (-power).exp() * weight
                        exceeds = amount > maximum
                    else:
                        # All three original factors are dyadic. In particular,
                        # an exact maximum must not be compared with its rounded
                        # 80-digit Decimal product.
                        product = Fraction(money) * Fraction(expiry) * Fraction(weight)
                        limit = Fraction(maximum)
                        if power == 0:
                            replacement[offset] = math.copysign(
                                math.inf if product > limit else float(product),
                                float(probability.flat[index]),
                            )
                            continue
                        exact_power = Fraction(float(rate.flat[index])) * Fraction(
                            expiry
                        )
                        exceeds = _discounted_ratio_exceeds_one(
                            product / limit, exact_power
                        )
                        amount = money * expiry * (-power).exp() * weight
                    replacement[offset] = math.copysign(
                        math.inf if exceeds else float(amount),
                        float(probability.flat[index]),
                    )
        value = np.asarray(value)
        value[repair] = np.where(
            np.isfinite(replacement) | near_limit, replacement, value[repair]
        )
    return value


def _cancelling_carry(
    asset_leg: FloatArray,
    strike_leg: FloatArray,
    rate: FloatArray,
    dividend_yield: FloatArray,
) -> NDArray[np.bool_]:
    """Select finite, same-sign carry legs that need a price decomposition."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scale = np.maximum(np.abs(asset_leg), np.abs(strike_leg))
        return np.asarray(
            np.isfinite(scale)
            & (scale > 0.0)
            & (rate != 0.0)
            & (dividend_yield != 0.0)
            & ((rate > 0.0) == (dividend_yield > 0.0))
            & (
                np.abs(rate - dividend_yield)
                <= 0.125 * np.maximum(np.abs(rate), np.abs(dividend_yield))
            )
            & (np.abs(asset_leg - strike_leg) <= 0.01 * scale),
            dtype=np.bool_,
        )


def _scalar_lognormal_domain(asset: float, strike: float, time: float) -> bool:
    # Outside this domain, retain the public kernels' full warning/error
    # behavior, including NumPy and SciPy operations in Greeks other than vega.
    return (
        1e-100 <= asset <= 1e100
        and 1e-100 <= strike <= 1e100
        and 1e-100 <= time <= 1e100
        and np.geterr()
        == {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
        # scipy-stubs types this action as "ignored"; runtime returns "ignore".
        and str(special.geterr()["underflow"]) == "ignore"
    )


class _ScalarLognormal:
    """Solve-local state using the same pricing and vega kernels as public APIs.

    Callers retain the public path outside the conservative finite domain or
    with nondefault error reporting, so unused Greek errors remain observable.
    """

    __slots__ = (
        "bounds",
        "first",
        "kind",
        "log_asset",
        "log_moneyness",
        "log_strike",
        "root_time",
    )

    def __init__(
        self,
        kind: OptionType,
        log_asset: np.float64,
        log_strike: np.float64,
        log_moneyness: np.float64,
        root_time: np.float64,
        *,
        bounds: tuple[float, float],
    ) -> None:
        self.bounds = (np.float64(bounds[0]), np.float64(bounds[1]))
        self.kind = kind
        self.log_asset = log_asset
        self.log_strike = log_strike
        self.log_moneyness = log_moneyness
        self.root_time = root_time
        self.first = np.float64(0.0)

    def price(self, volatility: float) -> float:
        total = np.float64(volatility) * self.root_time
        scaled = self.log_moneyness / total
        self.first = scaled + 0.5 * total
        second = scaled - 0.5 * total
        value = black_price(
            self.kind is OptionType.CALL,
            self.log_asset,
            self.log_strike,
            self.log_moneyness,
            total,
            self.first,
            second,
            bounds=self.bounds,
        )
        return float(value)

    def vega(self) -> float:
        return float(
            _lognormal_vega(
                np.asarray(self.log_asset),
                np.asarray(self.first),
                np.asarray(self.root_time),
            )
        )


def d1_d2(
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    volatility: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
) -> tuple[NumericResult, NumericResult]:
    """Return the standardized Black-Scholes-Merton terms ``d1`` and ``d2``.

    These terms are undefined at expiry or zero volatility; use :func:`price`
    and :func:`greeks` for those explicitly supported boundary cases.
    """

    inputs = _validate_and_broadcast(
        spot, strike, time_to_expiry, rate, volatility, dividend_yield
    )
    if np.any(inputs.time_to_expiry == 0.0):
        raise InputValidationError("d1 and d2 are undefined at expiry")
    if np.any(inputs.volatility == 0.0):
        raise InputValidationError("d1 and d2 are undefined at zero volatility")
    first, second = _standardized_terms(inputs)
    return _to_public(first), _to_public(second)


def price_bounds(
    option_type: OptionType | str,
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
) -> tuple[NumericResult, NumericResult]:
    """Return model-independent lower and upper European option-price bounds."""

    kind = OptionType.parse(option_type)
    inputs = _validate_and_broadcast(
        spot, strike, time_to_expiry, rate, 0.0, dividend_yield
    )
    log_spot, log_strike = _log_discounted_assets(inputs)
    x = log_forward(
        inputs.spot,
        inputs.strike,
        inputs.time_to_expiry,
        inputs.rate,
        inputs.dividend_yield,
    )
    lower, upper = _spot_bounds(kind is OptionType.CALL, inputs, x)
    if np.geterr()["under"] != "ignore":
        # Retain the original upper-bound exponential's observable underflow.
        np.exp(log_spot if kind is OptionType.CALL else log_strike)
    return _to_public(lower), _to_public(upper)


def price(
    option_type: OptionType | str,
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    volatility: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
) -> NumericResult:
    """Price a European call or put under Black-Scholes-Merton.

    At expiry the exact intrinsic payoff is returned. At zero volatility the
    discounted deterministic payoff is returned. All other inputs combine
    intrinsic value with normalized time value to reduce cancellation error.
    """

    kind = OptionType.parse(option_type)
    inputs = _validate_and_broadcast(
        spot, strike, time_to_expiry, rate, volatility, dividend_yield
    )
    return _price_from_inputs(kind, inputs)


def _price_from_inputs(kind: OptionType, inputs: _Inputs) -> NumericResult:
    log_spot, log_strike = _log_discounted_assets(inputs)

    x = log_forward(
        inputs.spot,
        inputs.strike,
        inputs.time_to_expiry,
        inputs.rate,
        inputs.dividend_yield,
        report_underflow=True,
    )
    bounds = _spot_bounds(kind is OptionType.CALL, inputs, x)
    width = _total_volatility(inputs)
    tiny_atm = None
    if np.min(width, initial=np.inf) < _TINY_GEOMETRY_LIMIT:
        tiny_atm = _scale_tiny_atm_width(
            (inputs.spot == inputs.strike) & (inputs.rate == inputs.dividend_yield),
            inputs.volatility,
            inputs.time_to_expiry,
            width,
        )
        log_spot, log_strike, x, width = _tiny_spot_geometry(
            inputs, log_spot, log_strike, x, width
        )
    first, second = _standardized_log_terms(x, width)
    result = black_price(
        kind is OptionType.CALL,
        log_spot,
        log_strike,
        x,
        width,
        first,
        second,
        bounds=bounds,
    )
    if tiny_atm is not None:
        with np.errstate(under="ignore"):
            np.ldexp(result, -_TINY_GEOMETRY_SCALE_EXPONENT, out=result, where=tiny_atm)
    return _to_public(result)


def greeks(
    option_type: OptionType | str,
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    volatility: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
) -> Greeks:
    """Calculate Delta, Gamma, Vega, calendar Theta, and Rho analytically.

    At expiry this function uses an operational payoff convention: midpoint
    Delta at the kink and zero Gamma, Vega, Theta, and Rho. At positive maturity
    and zero effective volatility, first-order risk uses one-sided limits and
    midpoint values at the deterministic exercise boundary. Gamma and Vega are
    zero because their distributional limits are not finite point values.
    """

    kind = OptionType.parse(option_type)
    inputs = _validate_and_broadcast(
        spot, strike, time_to_expiry, rate, volatility, dividend_yield
    )
    return _greeks_from_inputs(kind, inputs)


def _greeks_from_inputs(kind: OptionType, inputs: _Inputs) -> Greeks:
    validated: list[tuple[bool, NDArray[np.bool_], FloatArray]] = []
    log_spot, log_strike = _log_discounted_assets(inputs, validated=validated)
    discounted_spot = np.exp(log_spot)
    discounted_strike = np.exp(log_strike)
    # Keep safe log exponentials and their diagnostics, but do not discard
    # precisely validated money at the upper boundary. Carry multiplication
    # must see that money before reporting or repairing its own overflow.
    for is_spot, selected, money in validated:
        if is_spot:
            discounted_spot = np.asarray(discounted_spot)
            discounted_spot[selected] = money
        else:
            discounted_strike = np.asarray(discounted_strike)
            discounted_strike[selected] = money
    discount_yield = np.exp(-inputs.dividend_yield * inputs.time_to_expiry)

    expiry = inputs.time_to_expiry == 0.0
    total_volatility = _total_volatility(inputs)
    deterministic = (~expiry) & (total_volatility == 0.0)
    regular = (~expiry) & (total_volatility > 0.0)
    has_regular = bool(np.any(regular))

    spot_greater = inputs.spot > inputs.strike
    spot_equal = inputs.spot == inputs.strike
    equality_tolerance = (
        8.0
        * np.finfo(np.float64).eps
        * np.maximum(np.maximum(np.abs(log_spot), np.abs(log_strike)), 1.0)
    )
    x = log_forward(
        inputs.spot,
        inputs.strike,
        inputs.time_to_expiry,
        inputs.rate,
        inputs.dividend_yield,
        report_underflow=has_regular,
    )
    equal_rates = inputs.rate == inputs.dividend_yield
    forward_equal = np.where(
        equal_rates,
        spot_equal,
        (~spot_equal) & (np.abs(x) <= equality_tolerance),
    )
    forward_greater = (
        np.where(spot_equal, inputs.rate > inputs.dividend_yield, x > 0.0)
        & ~forward_equal
    )

    if kind is OptionType.CALL:
        expiry_weight = np.where(spot_greater, 1.0, np.where(spot_equal, 0.5, 0.0))
        deterministic_weight = np.where(
            forward_greater, 1.0, np.where(forward_equal, 0.5, 0.0)
        )
        delta_value = expiry_weight
    else:
        expiry_weight = np.where(spot_greater, 0.0, np.where(spot_equal, -0.5, -1.0))
        deterministic_weight = np.where(
            forward_greater, 0.0, np.where(forward_equal, -0.5, -1.0)
        )
        delta_value = expiry_weight
    rho_strike_time = inputs.strike * inputs.time_to_expiry
    rho_discount = np.exp(-inputs.rate * inputs.time_to_expiry)
    rho_scale = rho_strike_time * rho_discount
    rho_value = deterministic_weight * rho_scale

    asset_carry = np.asarray(inputs.dividend_yield * discounted_spot)
    strike_carry = np.asarray(inputs.rate * discounted_strike)
    if np.any(deterministic):
        asset_carry = _scaled_normal(asset_carry, log_spot, None, inputs.dividend_yield)
        strike_carry = _scaled_normal(strike_carry, log_strike, None, inputs.rate)
        rho_value = _repair_rho(
            rho_value,
            log_strike,
            inputs.time_to_expiry,
            rho_strike_time,
            rho_discount,
            rho_scale,
            deterministic_weight,
            deterministic,
            strike=inputs.strike,
            rate=inputs.rate,
        )
    theta_value = np.asarray(deterministic_weight * (asset_carry - strike_carry))
    conditioned = (
        deterministic
        & (deterministic_weight != 0.0)
        & _cancelling_carry(
            asset_carry, strike_carry, inputs.rate, inputs.dividend_yield
        )
    )
    if np.any(conditioned):
        # Unlike a rounded difference of assets, expm1 retains narrow carry.
        # Apply the small difference before the rate: rA itself may overflow
        # even though both original carry legs and their difference are finite.
        asset = discounted_spot[conditioned]
        theta_value[conditioned] = deterministic_weight[conditioned] * (
            (asset * -np.expm1(-x[conditioned])) * inputs.rate[conditioned]
            - (inputs.rate[conditioned] - inputs.dividend_yield[conditioned]) * asset
        )
    delta_value = np.where(
        deterministic, discount_yield * deterministic_weight, delta_value
    )
    rho_value = np.where(expiry, 0.0, rho_value)
    theta_value = np.where(expiry, 0.0, theta_value)
    gamma_value = np.zeros_like(inputs.spot)
    vega_value = np.zeros_like(inputs.spot)

    if has_regular:
        first, second = _standardized_log_terms(x, total_volatility)
        first, second = _repair_standardized(inputs, total_volatility, first, second)
        first = np.where(regular, first, 0.0)
        second = np.where(regular, second, 0.0)
        safe_time = np.where(regular, inputs.time_to_expiry, 1.0)
        safe_volatility = np.where(regular, inputs.volatility, 1.0)
        root_time = np.sqrt(safe_time)
        with np.errstate(over="ignore", under="ignore"):
            log_density = -0.5 * np.square(first) - _LOG_SQRT_TWO_PI
            common_theta = -np.exp(
                log_spot
                + log_density
                + np.log(safe_volatility)
                - np.log(2.0)
                - np.log(root_time)
            )
            regular_gamma = np.exp(
                -inputs.dividend_yield * inputs.time_to_expiry
                + log_density
                - np.log(inputs.spot)
                - np.log(safe_volatility)
                - np.log(root_time)
            )
            regular_vega = _lognormal_vega(log_spot, first, root_time)
        sign = 1.0 if kind is OptionType.CALL else -1.0
        first_argument = first if kind is OptionType.CALL else -first
        second_argument = second if kind is OptionType.CALL else -second
        delta_tail_cutoff = -35.0
        if kind is OptionType.CALL:
            delta_probability = ndtr(first)
        elif str(special.geterr()["underflow"]) == "ignore":
            delta_probability = ndtr(first_argument)
        else:
            # Retain the original CDF diagnostics when explicitly requested,
            # then repair survival probabilities lost to subtraction.
            delta_probability = 1.0 - ndtr(first)
            delta_tail_cutoff = 0.0
        regular_delta = sign * _scaled_normal(
            np.asarray(discount_yield * delta_probability),
            -inputs.dividend_yield * inputs.time_to_expiry,
            first_argument,
            tail_cutoff=delta_tail_cutoff,
        )
        # Re-evaluate both products here: earlier diagnostics can mutate inputs.
        rho_strike_time = inputs.strike * inputs.time_to_expiry
        rho_discount = np.exp(-inputs.rate * inputs.time_to_expiry)
        rho_scale = rho_strike_time * rho_discount
        rho_probability = ndtr(second_argument)
        regular_rho = _scaled_normal(
            np.asarray(rho_scale * rho_probability),
            log_strike,
            second_argument,
            inputs.time_to_expiry,
        )
        regular_rho = sign * _repair_rho(
            regular_rho,
            log_strike,
            inputs.time_to_expiry,
            rho_strike_time,
            rho_discount,
            rho_scale,
            rho_probability,
            regular,
            second_argument,
            strike=inputs.strike,
            rate=inputs.rate,
        )
        # Retain the two theta CDF evaluations: SciPy error reporting is part
        # of the public arithmetic, including when a carry coefficient is zero.
        rate_leg = _scaled_normal(
            np.asarray(
                inputs.rate
                * discounted_strike
                * (rate_probability := ndtr(second_argument))
            ),
            log_strike,
            second_argument,
            inputs.rate,
            probability=rate_probability,
        )
        yield_leg = _scaled_normal(
            np.asarray(
                inputs.dividend_yield
                * discounted_spot
                * (yield_probability := ndtr(first_argument))
            ),
            log_spot,
            first_argument,
            inputs.dividend_yield,
            probability=yield_probability,
        )
        regular_theta = np.asarray(
            common_theta - rate_leg + yield_leg
            if kind is OptionType.CALL
            else common_theta + rate_leg - yield_leg
        )
        conditioned = regular & _cancelling_carry(
            yield_leg, rate_leg, inputs.rate, inputs.dividend_yield
        )
        saturated = conditioned & (rate_probability == 1.0) & (yield_probability == 1.0)
        if np.any(saturated):
            # Use one asset scale when both CDFs have reached unity; separately
            # rounded asset scales would amplify error in the small carry.
            # Normalize by q to retain tiny rates before applying the asset leg.
            carry_rate = inputs.rate[saturated]
            carry_yield = inputs.dividend_yield[saturated]
            carry_factor = (carry_yield - carry_rate) / carry_yield + (
                carry_rate / carry_yield
            ) * -np.expm1(-x[saturated])
            regular_theta[saturated] = (
                common_theta[saturated] + sign * yield_leg[saturated] * carry_factor
            )
        conditioned &= ~saturated
        if np.any(conditioned):
            # Use the price identity only where the direct carry legs cancel.
            # Deep ITM options instead retain the small discounted strike leg.
            carry_rate = inputs.rate[conditioned]
            price_log_spot, price_log_strike, price_x, price_width = (
                log_spot,
                log_strike,
                x,
                total_volatility,
            )
            if np.min(total_volatility, initial=np.inf) < _TINY_GEOMETRY_LIMIT:
                price_log_spot, price_log_strike, price_x, price_width = (
                    _tiny_spot_geometry(
                        inputs, log_spot, log_strike, x, total_volatility
                    )
                )
            shifted = price_width is not total_volatility
            price_log_spot = price_log_spot[conditioned]
            price_log_strike = price_log_strike[conditioned]
            price_x = price_x[conditioned]
            price_width = price_width[conditioned]
            price_first, price_second = first[conditioned], second[conditioned]
            if shifted:
                # Reuse the premium's exponent transfer before multiplying by
                # carry. Recompute only changed geometry, retaining precise
                # drift roots in other broadcast lanes and computed-zero policy.
                changed = price_width != total_volatility[conditioned]
                price_first[changed], price_second[changed] = _standardized_log_terms(
                    price_x[changed], price_width[changed]
                )
            log_scale = np.log(np.abs(carry_rate))
            # Scale before pricing when the multiplier can rescue a rounded
            # premium. Keep both shifted assets finite, including the inactive
            # intrinsic leg evaluated by the pricing kernel.
            scaled_price = (log_scale > 0.0) & (
                np.maximum(price_log_spot, price_log_strike) + log_scale
                <= _LOG_FLOAT_MAX
            )
            log_scale = np.where(scaled_price, log_scale, 0.0)
            regular_price = black_price(
                kind is OptionType.CALL,
                price_log_spot + log_scale,
                price_log_strike + log_scale,
                price_x,
                price_width,
                price_first,
                price_second,
            )
            price_carry = np.copysign(regular_price, carry_rate)
            price_carry[~scaled_price] = (
                carry_rate[~scaled_price] * regular_price[~scaled_price]
            )
            carry_difference = carry_rate - inputs.dividend_yield[conditioned]
            # Rescale the already conditioned asset leg, not a rounded delta.
            # The selector guarantees a nonzero yield close to the rate.
            regular_theta[conditioned] = (
                common_theta[conditioned]
                + price_carry
                - sign
                * (carry_difference / inputs.dividend_yield[conditioned])
                * yield_leg[conditioned]
            )

        delta_value = np.where(regular, regular_delta, delta_value)
        gamma_value = np.where(regular, regular_gamma, gamma_value)
        vega_value = np.where(regular, regular_vega, vega_value)
        theta_value = np.where(regular, regular_theta, theta_value)
        rho_value = np.where(regular, regular_rho, rho_value)

    return Greeks(
        delta=_to_public(delta_value),
        gamma=_to_public(gamma_value),
        vega=_to_public(vega_value),
        theta=_to_public(theta_value),
        rho=_to_public(rho_value),
    )


def _default_special_errors() -> bool:
    return all(
        str(action) == ("raise" if name == "memory" else "ignore")
        for name, action in special.geterr().items()
    )


def _stable_valuation_input(value: object) -> bool:
    return type(value) in (float, int, np.float64) or (
        type(value) is np.ndarray and value.dtype == np.float64
    )


def _scalar_valuation(
    kind: OptionType,
    spot: object,
    strike: object,
    time: object,
    rate: object,
    volatility: object,
    dividend_yield: object,
) -> Valuation | None:
    if not (
        type(spot) is float
        and type(strike) is float
        and type(time) is float
        and type(rate) is float
        and type(volatility) is float
        and type(dividend_yield) is float
    ):
        return None
    # Keep extreme scales, boundaries and observable diagnostics on the full
    # kernels. These bounds also exclude scaled-normal tail repairs.
    if not (
        1e-10 <= spot <= 1e10
        and 1e-10 <= strike <= 1e10
        and 1e-10 <= time <= 1e10
        and 1e-10 <= volatility <= 1e10
        and (rate == 0.0 or 1e-10 <= abs(rate) <= 1e10)
        and (dividend_yield == 0.0 or 1e-10 <= abs(dividend_yield) <= 1e10)
        and abs(rate * time) <= 50.0
        and abs(dividend_yield * time) <= 50.0
        and np.geterr()
        == {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
        and _default_special_errors()
    ):
        return None
    # The full Greek kernel conditions close same-sign carry legs. Reject its
    # rate selector before doing any work, even if the legs would not cancel.
    if (
        rate != 0.0
        and dividend_yield != 0.0
        and (rate > 0.0) == (dividend_yield > 0.0)
        and abs(rate - dividend_yield) <= 0.125 * max(abs(rate), abs(dividend_yield))
    ):
        return None

    s, k, t, r, v, q = (
        np.float64(spot),
        np.float64(strike),
        np.float64(time),
        np.float64(rate),
        np.float64(volatility),
        np.float64(dividend_yield),
    )
    root_time = np.sqrt(t)
    width = v * root_time
    x = log_forward(s, k, t, r, q, report_underflow=True)
    scaled = x / width
    first = scaled + 0.5 * width
    second = scaled - 0.5 * width
    if abs(first) > 20.0 or abs(second) > 20.0:
        return None
    # Match the full kernel's common-scale equal-asset drift selector.
    root_fraction = _ATM_ROOT_FRACTION if spot == strike else 2.0**-12
    if min(abs(first), abs(second)) <= width * root_fraction:
        precise_first, precise_second = precise_standardized(
            spot, strike, time, rate, volatility, dividend_yield
        )
        first, second = np.float64(precise_first), np.float64(precise_second)

    log_s = np.log(s)
    log_spot = log_s - q * t
    log_strike = np.log(k) - r * t
    call = kind is OptionType.CALL
    scalar_bounds = _scalar_spot_bounds(call, s, k, t, r, q, np.float64(x))
    if scalar_bounds is None:
        lower_array, upper_array = _spot_bounds(
            call,
            _Inputs(
                np.asarray(s),
                np.asarray(k),
                np.asarray(t),
                np.asarray(r),
                np.asarray(v),
                np.asarray(q),
            ),
            np.asarray(x),
        )
        lower, upper = np.float64(lower_array), np.float64(upper_array)
    else:
        lower, upper = scalar_bounds
    result = black_price(
        call,
        log_spot,
        log_strike,
        x,
        width,
        first,
        second,
        bounds=(lower, upper),
    )
    log_root = np.log(root_time)
    log_volatility = np.log(v)
    log_density = -0.5 * np.square(first) - _LOG_SQRT_TWO_PI
    common_theta = -np.exp(
        log_spot + log_density + log_volatility - np.log(2.0) - log_root
    )
    gamma = np.exp(-q * t + log_density - log_s - log_volatility - log_root)
    vega = np.exp(log_spot - 0.5 * np.square(first) - _LOG_SQRT_TWO_PI + log_root)
    call = kind is OptionType.CALL
    sign = 1.0 if call else -1.0
    first_probability = ndtr(first if call else -first)
    second_probability = ndtr(second if call else -second)
    delta = sign * (np.exp(-q * t) * first_probability)
    rho = sign * (k * t * np.exp(-r * t) * second_probability)
    rate_leg = r * np.exp(log_strike) * second_probability
    yield_leg = q * np.exp(log_spot) * first_probability
    theta = (
        common_theta - rate_leg + yield_leg
        if call
        else common_theta + rate_leg - yield_leg
    )
    return Valuation(
        float(result),
        Greeks(float(delta), float(gamma), float(vega), float(theta), float(rho)),
    )


def value_and_greeks(
    option_type: OptionType | str,
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    volatility: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
) -> Valuation:
    """Return an option price and all supported analytic Greeks."""

    if type(option_type) in (OptionType, str):
        kind = OptionType.parse(option_type)
        scalar = _scalar_valuation(
            kind,
            spot,
            strike,
            time_to_expiry,
            rate,
            volatility,
            dividend_yield,
        )
        if scalar is not None:
            return scalar
        # Warning and error callbacks can mutate arrays or diagnostic modes
        # during pricing. Raising instead exits before Greeks are reached.
        error_modes = np.geterr()
        if (
            error_modes["under"] == "ignore"
            and all(action in ("ignore", "raise") for action in error_modes.values())
            and _default_special_errors()
            and all(
                _stable_valuation_input(value)
                for value in (
                    spot,
                    strike,
                    time_to_expiry,
                    rate,
                    volatility,
                    dividend_yield,
                )
            )
        ):
            inputs = _validate_and_broadcast(
                spot, strike, time_to_expiry, rate, volatility, dividend_yield
            )
            return Valuation(
                _price_from_inputs(kind, inputs), _greeks_from_inputs(kind, inputs)
            )

    return Valuation(
        price=price(
            option_type,
            spot,
            strike,
            time_to_expiry,
            rate,
            volatility,
            dividend_yield,
        ),
        greeks=greeks(
            option_type,
            spot,
            strike,
            time_to_expiry,
            rate,
            volatility,
            dividend_yield,
        ),
    )
