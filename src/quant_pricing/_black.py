"""Conditioned arithmetic shared by the spot and forward Black models."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction
from math import isfinite, sqrt
from typing import Any, TypeAlias, overload

import numpy as np
from numpy.typing import NDArray
from scipy import special
from scipy.special import erfcx, log_ndtr

FloatArray: TypeAlias = NDArray[np.float64]
_Float: TypeAlias = FloatArray | np.float64
_SQRT_HALF_PI = np.sqrt(np.pi / 2.0)
_SQRT_TWO = np.sqrt(2.0)
_INV_SQRT_TWO_PI = 1.0 / np.sqrt(2.0 * np.pi)
_FLOAT_INFO = np.finfo(np.float64)
_FLOAT_TINY = _FLOAT_INFO.tiny
_EXTENDED_INFO = np.finfo(np.longdouble)
_EXTENDED_BITS = _EXTENDED_INFO.nmant + 1
# Original binary64 ratios and carry products must fit without range loss.
# max / minsub approaches 2**2098, beyond the carry-product bound 2**2049.
_HAS_EXTENDED = (
    _EXTENDED_BITS >= 64
    and _EXTENDED_INFO.maxexp
    >= _FLOAT_INFO.maxexp - (_FLOAT_INFO.minexp - _FLOAT_INFO.nmant)
    and _EXTENDED_INFO.minexp - _EXTENDED_INFO.nmant
    <= 2 * (_FLOAT_INFO.minexp - _FLOAT_INFO.nmant)
)
# For f = abs(log-ratio + carry) / max(abs(log-ratio), abs(carry)),
# the operand-error estimate 4 * 2**(-p) / f targets relative x error 2**-50.
_BINARY64_CUTOFF = 0.5
# Keep the former f <= 1e-4 repair fully Decimal even on wider platforms.
_EXTENDED_CUTOFF = max(2.0 ** (52 - _EXTENDED_BITS), 2e-4)
# At S=K, min(|d1|, |d2|) <= width/4 selects cancellation between
# carry and half-variance magnitudes within a factor of two. Sterbenz makes
# subtraction of the rounded operands exact, not their accumulated errors;
# recover the original dyadic drift instead. Equal carry has |d1|=|d2|=width/2
# and stays on the ordinary path.
_ATM_ROOT_FRACTION = 0.25
_DEFAULT_NUMPY_ERRORS = {
    "divide": "warn",
    "over": "warn",
    "under": "ignore",
    "invalid": "warn",
}


def _finish(value: FloatArray, like: _Float) -> _Float:
    return value if isinstance(like, np.ndarray) else np.float64(value.item())


def _wide_atm_terms(
    rate: FloatArray,
    dividend_yield: FloatArray,
    time: FloatArray,
    volatility: FloatArray,
) -> tuple[FloatArray, FloatArray] | None:
    """Recompute moderately cancelling equal-asset terms from original inputs.

    Callers select widths in [1e-100, 1e100] and root fractions above 2**-8.
    Severe cancellation still needs the exact dyadic precision path.
    """
    if not _HAS_EXTENDED:
        return None
    carry = rate.astype(np.longdouble) - dividend_yield.astype(np.longdouble)
    sigma = volatility.astype(np.longdouble)
    half_variance = sigma * sigma * 0.5
    root_time = np.sqrt(time.astype(np.longdouble))
    return (
        np.asarray((carry + half_variance) * root_time / sigma, dtype=np.float64),
        np.asarray((carry - half_variance) * root_time / sigma, dtype=np.float64),
    )


def precise_standardized(
    spot: float,
    strike: float,
    time: float,
    rate: float,
    volatility: float,
    dividend_yield: float,
) -> tuple[float, float]:
    """Recover near-root or tiny-width geometry from finite original inputs."""
    if _HAS_EXTENDED and spot == strike:
        # Python arithmetic selects the tier without reporting a second set of
        # NumPy width/carry events. Match the ordinary equal-asset geometry.
        scalar_time = float(time)
        scalar_sigma = float(volatility)
        scalar_width = scalar_sigma * sqrt(scalar_time)
        if 1e-100 <= scalar_width <= 1e100:
            scalar_rate = float(rate)
            scalar_yield = float(dividend_yield)
            scalar_carry = (scalar_rate - scalar_yield) * scalar_time
            if not isfinite(scalar_carry):
                scalar_carry = scalar_rate * scalar_time - scalar_yield * scalar_time
            scaled = scalar_carry / scalar_width
            half_width = 0.5 * scalar_width
            distance = min(abs(scaled + half_width), abs(scaled - half_width))
            if scalar_width * 2.0**-8 < distance <= scalar_width * _ATM_ROOT_FRACTION:
                wide = _wide_atm_terms(
                    np.asarray(rate),
                    np.asarray(dividend_yield),
                    np.asarray(time),
                    np.asarray(volatility),
                )
                if wide is not None:
                    return float(wide[0]), float(wide[1])
    # Combine the original dyadics exactly before rounding: drift and variance
    # can cancel while a dividend survives far below either term's precision.
    carry = Fraction.from_float(rate) - Fraction.from_float(dividend_yield)
    half_variance = Fraction.from_float(volatility) ** 2 / 2
    exact_expiry = Fraction.from_float(time)
    upper_drift = (carry + half_variance) * exact_expiry
    lower_drift = (carry - half_variance) * exact_expiry
    with localcontext(
        Context(
            prec=100,
            rounding=ROUND_HALF_EVEN,
            Emin=-999999,
            Emax=999999,
            capitals=1,
            clamp=0,
            flags=[],
            traps=[],
        )
    ):
        expiry = Decimal.from_float(float(time))
        sigma = Decimal.from_float(float(volatility))
        if spot == strike:
            # The log-ratio is exactly zero; only the exact dyadic drift and
            # high-precision width are needed, not an arbitrary-precision log.
            money = Decimal(0)
        else:
            asset = Decimal.from_float(float(spot))
            exercise = Decimal.from_float(float(strike))
            money = (asset / exercise).ln()
        width = sigma * expiry.sqrt()
        upper = money + (
            Decimal(upper_drift.numerator) / Decimal(upper_drift.denominator)
        )
        lower = money + (
            Decimal(lower_drift.numerator) / Decimal(lower_drift.denominator)
        )
        return float(upper / width), float(lower / width)


def _decimal_log_forward(
    a: FloatArray,
    k: FloatArray,
    expiry: FloatArray,
    r: FloatArray,
    q: FloatArray,
    residual: NDArray[np.floating[Any]],
    scale: NDArray[np.floating[Any]],
) -> FloatArray:
    """Recompute selected lanes from exact binary inputs in an isolated context."""
    result = np.empty_like(a)
    # Division before ln can introduce absolute error even for ratios near one;
    # subtracting exact rate inputs and multiplying adds error on the carry scale.
    # Relative to max(1, abs(log-ratio), abs(carry)), cancellation bounded by
    # 2**40 loses about 12 decimal digits. Decimal128's 34 digits retain about 22,
    # comfortably beyond the 2**-50 relative-x target, including rounding errors.
    # Severe or unknown residuals retain 100 digits; estimates only choose work
    # precision, and every intermediate below still uses the original inputs.
    moderate = np.isfinite(residual) & (
        np.abs(residual) > 2.0**-40 * np.maximum(1.0, scale)
    )
    with localcontext(
        Context(
            prec=100,
            rounding=ROUND_HALF_EVEN,
            Emin=-999999,
            Emax=999999,
            capitals=1,
            clamp=0,
            flags=[],
            traps=[],
        )
    ) as context:
        for index in range(a.size):
            context.prec = 34 if moderate[index] else 100
            da = Decimal.from_float(float(a[index]))
            dk = Decimal.from_float(float(k[index]))
            dt = Decimal.from_float(float(expiry[index]))
            dr = Decimal.from_float(float(r[index]))
            dq = Decimal.from_float(float(q[index]))
            result[index] = float((da / dk).ln() + (dr - dq) * dt)
    return result


def _refine_log_forward(
    a: FloatArray,
    k: FloatArray,
    expiry: FloatArray,
    r: FloatArray,
    q: FloatArray,
    coarse: FloatArray,
    scale: FloatArray,
) -> FloatArray:
    """Refine only opposing-carry lanes, independently of volatility and shape."""
    with np.errstate(over="ignore", under="ignore"):
        fraction = np.abs(coarse) / scale
        if _HAS_EXTENDED:
            wa = a.astype(np.longdouble)
            wk = k.astype(np.longdouble)
            ratio = wa / wk
            close = (ratio >= 0.5) & (ratio <= 2.0)
            money = np.empty_like(wa)
            if np.any(close):
                # Sterbenz subtraction preserves the original close difference.
                money[close] = np.log1p((wa[close] - wk[close]) / wk[close])
            far = ~close
            if np.any(far):
                money[far] = np.log(ratio[far])
            carry = (r.astype(np.longdouble) - q.astype(np.longdouble)) * (
                expiry.astype(np.longdouble)
            )
            fine = money + carry
            wide_scale = np.maximum(np.abs(money), np.abs(carry))
            wide_fraction = np.abs(fine) / wide_scale
            decimal = wide_fraction <= _EXTENDED_CUTOFF
            if np.any(decimal):
                selected = slice(None) if np.all(decimal) else decimal
                exact = _decimal_log_forward(
                    a[selected],
                    k[selected],
                    expiry[selected],
                    r[selected],
                    q[selected],
                    fine[selected],
                    wide_scale[selected],
                )
                decimal_fraction = wide_fraction[selected]
                overlap = decimal_fraction > 0.5 * _EXTENDED_CUTOFF
                if np.any(overlap):
                    exact = exact.astype(np.longdouble)
                    weight = 2.0 * decimal_fraction[overlap] / _EXTENDED_CUTOFF - 1.0
                    exact[overlap] += weight * (
                        fine[selected][overlap] - exact[overlap]
                    )
                fine[selected] = exact
        else:
            fine = _decimal_log_forward(a, k, expiry, r, q, coarse, scale)
        # Across [cutoff/2, cutoff], coarse influence rises continuously from
        # zero to one and never exceeds f/cutoff. Below it use only the finer
        # result, including at exact cancellation; no rounded operands are reused.
        overlap = fraction > 0.5 * _BINARY64_CUTOFF
        if np.any(overlap):
            weight = 2.0 * fraction[overlap] / _BINARY64_CUTOFF - 1.0
            fine[overlap] += weight * (coarse[overlap] - fine[overlap])
        return np.asarray(fine, dtype=np.float64)


@overload
def log_forward(
    asset: FloatArray,
    strike: FloatArray,
    time: FloatArray,
    rate: FloatArray,
    dividend_yield: FloatArray,
    *,
    report_underflow: bool = False,
) -> FloatArray: ...


@overload
def log_forward(
    asset: np.float64,
    strike: np.float64,
    time: np.float64,
    rate: np.float64,
    dividend_yield: np.float64,
    *,
    report_underflow: bool = False,
) -> np.float64: ...


def log_forward(
    asset: _Float,
    strike: _Float,
    time: _Float,
    rate: _Float,
    dividend_yield: _Float,
    *,
    report_underflow: bool = False,
) -> _Float:
    """Return log(asset / strike) + (rate - dividend_yield) * time.

    Close ratios retain the exact subtraction of adjacent binary inputs.
    Opposing carry cancellation uses extended arithmetic, then isolated Decimal
    for severe cancellation or when extended arithmetic lacks precision/range.
    Ordinary at-the-money and equal-carry arrays stay in binary64 arithmetic.
    """
    if (
        (
            type(asset) is np.float64
            and type(strike) is np.float64
            and type(time) is np.float64
            and type(rate) is np.float64
            and type(dividend_yield) is np.float64
        )
        or all(
            type(value) is np.float64
            or (
                type(value) is np.ndarray
                and value.ndim == 0
                and value.dtype == np.float64
            )
            for value in (asset, strike, time, rate, dividend_yield)
        )
    ) and np.geterr() == _DEFAULT_NUMPY_ERRORS:
        scalar_asset = float(asset)
        scalar_strike = float(strike)
        scalar_time = float(time)
        scalar_rate = float(rate)
        scalar_yield = float(dividend_yield)
        if (
            1e-100 <= scalar_asset <= 1e100
            and 1e-100 <= scalar_strike <= 1e100
            and 0.0 <= scalar_time <= 1e100
            and -1e100 <= scalar_rate <= 1e100
            and -1e100 <= scalar_yield <= 1e100
        ):
            scalar_ratio = scalar_asset / scalar_strike
            scalar_money = float(
                np.log1p((scalar_asset - scalar_strike) / scalar_strike)
                if 0.5 <= scalar_ratio <= 2.0
                else np.log(scalar_ratio)
            )
            scalar_carry = (scalar_rate - scalar_yield) * scalar_time
            scalar_result = scalar_money + scalar_carry
            opposing_scalar = (scalar_money < 0.0 < scalar_carry) or (
                scalar_carry < 0.0 < scalar_money
            )
            if opposing_scalar:
                scalar_scale = max(abs(scalar_money), abs(scalar_carry))
                if abs(scalar_result) <= _BINARY64_CUTOFF * scalar_scale:
                    scalar_result = _refine_log_forward(
                        np.asarray([scalar_asset]),
                        np.asarray([scalar_strike]),
                        np.asarray([scalar_time]),
                        np.asarray([scalar_rate]),
                        np.asarray([scalar_yield]),
                        np.asarray([scalar_result]),
                        np.asarray([scalar_scale]),
                    )[0]
            return (
                np.asarray(scalar_result)
                if isinstance(asset, np.ndarray)
                else np.float64(scalar_result)
            )
    a, k, expiry, r, q = np.broadcast_arrays(asset, strike, time, rate, dividend_yield)
    if report_underflow and np.geterr()["under"] != "ignore":
        # Standardized spot terms historically exposed both discount-product
        # underflows. Reporting them must not change the conditioned carry.
        with np.errstate(over="ignore", invalid="ignore"):
            np.multiply(r, expiry)
            np.multiply(q, expiry)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        ratio = a / k
    close = (ratio >= 0.5) & (ratio <= 2.0)
    money = np.empty_like(a)
    if np.any(close):
        money[close] = np.log1p((a[close] - k[close]) / k[close])
    wide = ~close
    finite_ratio = wide & np.isfinite(ratio) & (ratio >= _FLOAT_TINY)
    if np.any(finite_ratio):
        money[finite_ratio] = np.log(ratio[finite_ratio])
    extreme_ratio = wide & ~finite_ratio
    if np.any(extreme_ratio):
        money[extreme_ratio] = np.log(a[extreme_ratio]) - np.log(k[extreme_ratio])
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        carry = np.asarray((r - q) * expiry)
    overflow = ~np.isfinite(carry)
    if np.any(overflow):
        carry[overflow] = (
            r[overflow] * expiry[overflow] - q[overflow] * expiry[overflow]
        )
    with np.errstate(over="ignore", under="ignore"):
        result = np.asarray(money + carry)
        opposing = ((money < 0.0) & (carry > 0.0)) | ((money > 0.0) & (carry < 0.0))
        scale = np.maximum(np.abs(money), np.abs(carry))
        repair = (
            opposing
            & np.isfinite(result)
            & (np.abs(result) <= _BINARY64_CUTOFF * scale)
        )
    if np.any(repair):
        result[repair] = _refine_log_forward(
            a[repair],
            k[repair],
            expiry[repair],
            r[repair],
            q[repair],
            result[repair],
            scale[repair],
        )
    return _finish(result, asset)


def _intrinsic(
    call: bool, log_asset: FloatArray, log_strike: FloatArray, x: FloatArray
) -> FloatArray:
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        if call:
            return np.asarray(np.exp(log_asset) * -np.expm1(-np.maximum(x, 0.0)))
        return np.asarray(np.exp(log_strike) * -np.expm1(np.minimum(x, 0.0)))


def _time_value(
    log_asset: FloatArray,
    log_strike: FloatArray,
    x: FloatArray,
    width: FloatArray,
) -> FloatArray:
    """Evaluate normalized OTM time value without subtracting close CDFs.

    With m = |x|/width and t = width/2, the Mills difference is
    width * D_1, where D_k = R_k(m-t) R_k(m+t) (1-k*D_{k+1})
    and R_k(z) = 1/(z+k*R_{k+1}(z)). Small widths use the odd
    Taylor series; well-separated tails use the bounded continued
    fraction. Overlapping representations blend into scaled normal
    differences without a hard small-width or tail handoff.
    """
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        m = np.abs(x) / width
        t = 0.5 * width
        geometric_log = 0.5 * log_asset + 0.5 * log_strike
        exponent = np.asarray(-0.5 * m * m - 0.5 * t * t)
        factor = np.zeros_like(width)
        prefactor = np.ones_like(width)
        distance = m - t
        tail = distance >= 5.0
        series = ~tail & (t <= 0.2)
        if np.any(series):
            hs = -m[series]
            ts = t[series]
            previous = _SQRT_HALF_PI * erfcx(-hs / _SQRT_TWO)
            derivative = 1.0 + hs * previous
            bracket = derivative.copy()
            square_t = ts * ts
            power = np.ones_like(ts)
            factorial = 1.0
            # Here |h| < 5.2 and t <= .2. Terms through t**16 retain
            # the small-width accuracy throughout the overlap; a fixed
            # degree also keeps scalar and broadcast evaluation identical.
            for order in range(2, 18):
                previous, derivative = (
                    derivative,
                    hs * derivative + (order - 1) * previous,
                )
                factorial *= order
                if order % 2:
                    power *= square_t
                    increment = power * derivative / factorial
                    bracket += increment
            factor[series] = _INV_SQRT_TWO_PI * bracket
            prefactor[series] = width[series]
        remaining = ~tail & (t > 0.1)
        mills = remaining & (m >= t)
        if np.any(mills):
            # Only use subtraction once width exceeds .2; over .1 < t < .2
            # blend it with the series rather than exposing its rounding
            # error at a single switch.
            middle = 0.5 * (
                erfcx(distance[mills] / _SQRT_TWO)
                - erfcx((m[mills] + t[mills]) / _SQRT_TWO)
            )
            overlap = series[mills]
            if np.any(overlap):
                previous = factor[mills][overlap] * prefactor[mills][overlap]
                weight = (t[mills][overlap] - 0.1) * 10.0
                middle[overlap] = previous + weight * (middle[overlap] - previous)
            factor[mills] = middle
            prefactor[mills] = 1.0
        ordinary = remaining & ~mills
        if np.any(ordinary):
            positive_distance = -distance[ordinary]
            density = np.exp(-0.5 * positive_distance * positive_distance)
            # t > .1 and t > m keep these terms separated.
            middle = 0.5 * (
                1.0 + special.erf(positive_distance / _SQRT_TWO)
            ) - 0.5 * density * erfcx((m[ordinary] + t[ordinary]) / _SQRT_TWO)
            overlap = series[ordinary]
            if np.any(overlap):
                # Express the series in the same density scale before
                # interpolating the two equivalent normal representations.
                previous = (
                    factor[ordinary][overlap]
                    * prefactor[ordinary][overlap]
                    * density[overlap]
                )
                weight = (t[ordinary][overlap] - 0.1) * 10.0
                middle[overlap] = previous + weight * (middle[overlap] - previous)
            factor[ordinary] = middle
            prefactor[ordinary] = 1.0
            exponent[ordinary] = -0.5 * np.abs(x[ordinary])
        # Beyond 64 the density cannot be rescued by any finite binary64
        # discounted asset, even before multiplying by the Mills difference.
        fraction = (distance >= 4.0) & (m <= 64.0)
        if np.any(fraction):
            left = distance[fraction]
            right = m[fraction] + t[fraction]
            lower = np.zeros_like(left)
            upper = np.zeros_like(right)
            difference = np.zeros_like(left)
            # At z >= 4 this fixed depth resolves the divided difference
            # without either erfcx subtraction or cancellation in 1-m*R(m).
            for order in range(48, 0, -1):
                lower = 1.0 / (left + order * lower)
                upper = 1.0 / (right + order * upper)
                difference = lower * upper * (1.0 - order * difference)
            conditioned = _INV_SQRT_TWO_PI * difference
            overlap = ~tail[fraction]
            if np.any(overlap):
                previous = factor[fraction][overlap] * (
                    prefactor[fraction][overlap] / width[fraction][overlap]
                )
                weight = left[overlap] - 4.0
                conditioned[overlap] = previous + weight * (
                    conditioned[overlap] - previous
                )
            factor[fraction] = conditioned
            prefactor[fraction] = width[fraction]
        normalized = np.exp(exponent) * factor * prefactor
        geometric = np.exp(geometric_log)
        split = (
            (normalized >= _FLOAT_TINY)
            & (geometric >= _FLOAT_TINY)
            & np.isfinite(geometric)
        )
        result = np.empty_like(width)
        result[split] = geometric[split] * normalized[split]
        logarithmic = ~split
        if np.any(logarithmic):
            # Only combine exponents when a separately rounded factor would
            # underflow/overflow. Large monetary logs otherwise erase ULPs
            # of width dependence and can create artificial downward jumps.
            result[logarithmic] = np.exp(
                geometric_log[logarithmic]
                + exponent[logarithmic]
                + np.log(factor[logarithmic])
                + np.log(prefactor[logarithmic])
            )
    return result


def _scalar_time_value(
    log_asset: float, log_strike: float, x: float, width: float
) -> np.float64:
    """Evaluate the same normalized arithmetic without scalar array masks.

    The caller excludes extreme scales and explicit error reporting. Keep
    recurrence and blend operations in the same order as the array kernel;
    Python floats avoid allocating arrays for every recurrence step.
    """
    m = abs(x) / width
    t = 0.5 * width
    geometric_log = 0.5 * log_asset + 0.5 * log_strike
    exponent = -0.5 * m * m - 0.5 * t * t
    distance = m - t
    tail = distance >= 5.0
    series = not tail and t <= 0.2
    factor = 0.0
    prefactor = 1.0
    if series:
        h = -m
        previous = float(_SQRT_HALF_PI * erfcx(-h / _SQRT_TWO))
        derivative = 1.0 + h * previous
        bracket = derivative
        square_t = t * t
        power = 1.0
        factorial = 1.0
        for order in range(2, 18):
            previous, derivative = (
                derivative,
                h * derivative + (order - 1) * previous,
            )
            factorial *= order
            if order % 2:
                power *= square_t
                increment = power * derivative / factorial
                bracket += increment
        factor = float(_INV_SQRT_TWO_PI) * bracket
        prefactor = width
    if not tail and t > 0.1:
        if m >= t:
            middle = float(
                0.5 * (erfcx(distance / _SQRT_TWO) - erfcx((m + t) / _SQRT_TWO))
            )
            if series:
                previous = factor * prefactor
                weight = (t - 0.1) * 10.0
                middle = previous + weight * (middle - previous)
        else:
            positive_distance = -distance
            density = float(np.exp(-0.5 * positive_distance * positive_distance))
            middle = float(
                0.5 * (1.0 + special.erf(positive_distance / _SQRT_TWO))
                - 0.5 * density * erfcx((m + t) / _SQRT_TWO)
            )
            if series:
                previous = factor * prefactor * density
                weight = (t - 0.1) * 10.0
                middle = previous + weight * (middle - previous)
            exponent = -0.5 * abs(x)
        factor = middle
        prefactor = 1.0
    if distance >= 4.0:
        left = distance
        right = m + t
        lower = upper = difference = 0.0
        for order in range(48, 0, -1):
            lower = 1.0 / (left + order * lower)
            upper = 1.0 / (right + order * upper)
            difference = lower * upper * (1.0 - order * difference)
        conditioned = float(_INV_SQRT_TWO_PI) * difference
        if not tail:
            previous = factor * (prefactor / width)
            weight = left - 4.0
            conditioned = previous + weight * (conditioned - previous)
        factor = conditioned
        prefactor = width
    normalized = np.exp(exponent) * factor * prefactor
    geometric = np.exp(geometric_log)
    if normalized >= _FLOAT_TINY:
        return np.float64(geometric * normalized)
    return np.float64(
        np.exp(geometric_log + exponent + np.log(factor) + np.log(prefactor))
    )


def _bounded_add(
    lower: FloatArray, time_value: FloatArray, upper: FloatArray
) -> FloatArray:
    """Add time value without crossing finite monetary headroom."""
    risky = upper > 0.5 * _FLOAT_INFO.max
    if np.any(risky):
        high = upper[risky]
        low = lower[risky]
        headroom = high - low
        # FastTwoSum for high + (-low), where high >= low >= 0. Its
        # residual identifies upward rounding of the available headroom.
        # Round that difference down before adding, not after an overflow.
        residual = (high - headroom) - low
        rounded_up = residual < 0.0
        if np.any(rounded_up):
            headroom[rounded_up] = np.nextafter(headroom[rounded_up], 0.0)
        time_value[risky] = np.minimum(time_value[risky], headroom)
    return np.asarray(lower + time_value)


def _regular_price(
    call: bool,
    log_asset: FloatArray,
    log_strike: FloatArray,
    x: FloatArray,
    width: FloatArray,
    first: FloatArray,
    second: FloatArray,
    bounds: tuple[FloatArray, FloatArray] | None,
) -> FloatArray:
    if str(special.geterr()["underflow"]) != "ignore":
        # Preserve first-then-second diagnostics across the entire broadcast.
        # The conditioned arithmetic itself does not need log-CDF evaluations.
        if call:
            log_ndtr(first)
            log_ndtr(second)
        else:
            log_ndtr(-second)
            log_ndtr(-first)
    complements = (first >= 5.0) & (second <= -5.0)
    if not np.any(complements):
        lower = (
            _intrinsic(call, log_asset, log_strike, x) if bounds is None else bounds[0]
        )
        time_value = _time_value(log_asset, log_strike, x, width)
        return (
            np.asarray(lower + time_value)
            if bounds is None
            else _bounded_add(lower, time_value, bounds[1])
        )
    saturated = (first >= 6.0) & (second <= -6.0)
    result = np.empty_like(width)
    remaining = ~saturated
    if np.any(remaining):
        lower = (
            _intrinsic(call, log_asset[remaining], log_strike[remaining], x[remaining])
            if bounds is None
            else bounds[0][remaining]
        )
        time_value = _time_value(
            log_asset[remaining], log_strike[remaining], x[remaining], width[remaining]
        )
        result[remaining] = (
            lower + time_value
            if bounds is None
            else _bounded_add(lower, time_value, bounds[1][remaining])
        )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # Both complements are small. Scale each density before multiplying
        # by erfcx, so neither a discounted asset nor a normal tail needs an
        # overflowing intermediate. Use the same upper as price_bounds:
        # the geometric scale can round above it when time value saturates.
        left = first[complements]
        right = -second[complements]
        asset_tail = np.exp(log_asset[complements] - 0.5 * left * left) * (
            0.5 * erfcx(left / _SQRT_TWO)
        )
        strike_tail = np.exp(log_strike[complements] - 0.5 * right * right) * (
            0.5 * erfcx(right / _SQRT_TWO)
        )
        upper = (
            np.exp((log_asset if call else log_strike)[complements])
            if bounds is None
            else bounds[1][complements]
        )
        direct = upper - (asset_tail + strike_tail)
        fully_saturated = saturated[complements]
        result[saturated] = direct[fully_saturated]
        transition = complements & ~saturated
        if np.any(transition):
            # Blend equivalent formulas while both tails are still resolved.
            # A hard switch could expose rounding in the geometric monetary
            # scale as a downward jump between adjacent volatility inputs.
            weight = (np.minimum(left, right) - 5.0)[~fully_saturated]
            previous = result[transition]
            result[transition] = previous + weight * (
                direct[~fully_saturated] - previous
            )
    return result


@overload
def black_price(
    call: bool,
    log_asset: FloatArray,
    log_strike: FloatArray,
    x: FloatArray,
    width: FloatArray,
    first: FloatArray,
    second: FloatArray,
    *,
    bounds: tuple[FloatArray, FloatArray] | None = None,
) -> FloatArray: ...


@overload
def black_price(
    call: bool,
    log_asset: np.float64,
    log_strike: np.float64,
    x: np.float64,
    width: np.float64,
    first: np.float64,
    second: np.float64,
    *,
    bounds: tuple[np.float64, np.float64] | None = None,
) -> np.float64: ...


def black_price(
    call: bool,
    log_asset: _Float,
    log_strike: _Float,
    x: _Float,
    width: _Float,
    first: _Float,
    second: _Float,
    *,
    bounds: tuple[FloatArray, FloatArray] | tuple[np.float64, np.float64] | None = None,
) -> _Float:
    """Price from discounted asset logs and consistently standardized terms.

    All numeric arguments are either float64 arrays (including 0d arrays) or
    float64 scalars. The result retains that distinction. Zero widths are
    deterministic; positive widths use the same arithmetic for scalars and arrays.
    Supplied bounds retain the caller's discounted monetary geometry, with the
    same shape as the pricing inputs. Omitted bounds retain log-scaled arithmetic
    for normalized kernels and internally rescaled repricing.
    """
    if (
        (
            (
                type(log_asset) is np.float64
                and type(log_strike) is np.float64
                and type(x) is np.float64
                and type(width) is np.float64
                and type(first) is np.float64
                and type(second) is np.float64
            )
            or all(
                type(value) is np.float64
                or (
                    type(value) is np.ndarray
                    and value.ndim == 0
                    and value.dtype == np.float64
                )
                for value in (log_asset, log_strike, x, width, first, second)
            )
        )
        and np.geterr() == _DEFAULT_NUMPY_ERRORS
        and str(special.geterr()["underflow"]) == "ignore"
    ):
        scalar_asset = float(log_asset)
        scalar_strike = float(log_strike)
        scalar_x = float(x)
        scalar_width = float(width)
        if (
            -230.0 <= scalar_asset <= 230.0
            and -230.0 <= scalar_strike <= 230.0
            and 1e-100 <= scalar_width <= 10.0
            and abs(scalar_x) / scalar_width <= 64.0
            and not (first >= 5.0 and second <= -5.0)
        ):
            # Keep the raw normalized kernel on NumPy's exp/expm1 arithmetic;
            # public callers instead supply their direct discounted intrinsic.
            if bounds is not None:
                scalar_intrinsic = bounds[0]
            elif call:
                scalar_intrinsic = np.exp(scalar_asset) * -np.expm1(
                    -(scalar_x if scalar_x > 0.0 else 0.0)
                )
            else:
                scalar_intrinsic = np.exp(scalar_strike) * -np.expm1(
                    scalar_x if scalar_x < 0.0 else 0.0
                )
            scalar_price = scalar_intrinsic + _scalar_time_value(
                scalar_asset, scalar_strike, scalar_x, scalar_width
            )
            if bounds is not None:
                # This scale cannot overflow. Avoid two scalar ufunc calls;
                # comparisons leave NaN prices alone and ties take bound zeros.
                if scalar_price <= bounds[0]:
                    scalar_price = bounds[0]
                if scalar_price >= bounds[1] or bounds[1] != bounds[1]:
                    scalar_price = bounds[1]
            return (
                np.asarray(scalar_price)
                if isinstance(log_asset, np.ndarray)
                else np.float64(scalar_price)
            )
    la = np.asarray(log_asset)
    lk = np.asarray(log_strike)
    money = np.asarray(x)
    total = np.asarray(width)
    d1 = np.asarray(first)
    d2 = np.asarray(second)
    array_bounds = (
        None if bounds is None else (np.asarray(bounds[0]), np.asarray(bounds[1]))
    )
    regular = total > 0.0
    if np.all(regular):
        result = _regular_price(call, la, lk, money, total, d1, d2, array_bounds)
    else:
        result = (
            _intrinsic(call, la, lk, money)
            if array_bounds is None
            else array_bounds[0].copy()
        )
        if np.any(regular):
            result[regular] = _regular_price(
                call,
                la[regular],
                lk[regular],
                money[regular],
                total[regular],
                d1[regular],
                d2[regular],
                None
                if array_bounds is None
                else (array_bounds[0][regular], array_bounds[1][regular]),
            )
    if array_bounds is not None:
        np.clip(result, array_bounds[0], array_bounds[1], out=result)
    return _finish(result, log_asset)
