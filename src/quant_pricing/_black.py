"""Conditioned arithmetic shared by the spot and forward Black models."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import TypeAlias, overload

import numpy as np
from numpy.typing import NDArray
from scipy import special
from scipy.special import erfcx, log_ndtr

FloatArray: TypeAlias = NDArray[np.float64]
_Float: TypeAlias = FloatArray | np.float64
_SQRT_HALF_PI = np.sqrt(np.pi / 2.0)
_SQRT_TWO = np.sqrt(2.0)
_INV_SQRT_TWO_PI = 1.0 / np.sqrt(2.0 * np.pi)
_FLOAT_TINY = np.finfo(np.float64).tiny


def _finish(value: FloatArray, like: _Float) -> _Float:
    return value if isinstance(like, np.ndarray) else np.float64(value.item())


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
    Decimal is restricted to opposing carry and log-ratio cancellation;
    ordinary at-the-money and equal-carry arrays stay in binary arithmetic.
    """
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
        repair = opposing & (
            np.abs(result) <= 1e-4 * np.maximum(np.abs(money), np.abs(carry))
        )
    if np.any(repair):
        # The caller's Decimal precision, traps and exponent limits must not
        # affect a binary64 pricing operation.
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
            for index in np.flatnonzero(repair):
                da = Decimal.from_float(float(a.flat[index]))
                dk = Decimal.from_float(float(k.flat[index]))
                dt = Decimal.from_float(float(expiry.flat[index]))
                dr = Decimal.from_float(float(r.flat[index]))
                dq = Decimal.from_float(float(q.flat[index]))
                result.flat[index] = float((da / dk).ln() + (dr - dq) * dt)
    return _finish(result, asset)


def _intrinsic(
    call: bool, log_asset: FloatArray, log_strike: FloatArray, x: FloatArray
) -> FloatArray:
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        if call:
            return np.asarray(np.exp(log_asset) * -np.expm1(-np.maximum(x, 0.0)))
        return np.asarray(np.exp(log_strike) * -np.expm1(np.minimum(x, 0.0)))


@overload
def intrinsic(
    call: bool, log_asset: FloatArray, log_strike: FloatArray, x: FloatArray
) -> FloatArray: ...


@overload
def intrinsic(
    call: bool, log_asset: np.float64, log_strike: np.float64, x: np.float64
) -> np.float64: ...


def intrinsic(call: bool, log_asset: _Float, log_strike: _Float, x: _Float) -> _Float:
    """Return discounted intrinsic value without subtracting rounded logs."""
    return _finish(
        _intrinsic(call, np.asarray(log_asset), np.asarray(log_strike), np.asarray(x)),
        log_asset,
    )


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


def _regular_price(
    call: bool,
    log_asset: FloatArray,
    log_strike: FloatArray,
    x: FloatArray,
    width: FloatArray,
    first: FloatArray,
    second: FloatArray,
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
        return np.asarray(
            _intrinsic(call, log_asset, log_strike, x)
            + _time_value(log_asset, log_strike, x, width)
        )
    saturated = (first >= 6.0) & (second <= -6.0)
    result = np.empty_like(width)
    remaining = ~saturated
    if np.any(remaining):
        result[remaining] = _intrinsic(
            call, log_asset[remaining], log_strike[remaining], x[remaining]
        ) + _time_value(
            log_asset[remaining], log_strike[remaining], x[remaining], width[remaining]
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
        upper = np.exp((log_asset if call else log_strike)[complements])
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
) -> np.float64: ...


def black_price(
    call: bool,
    log_asset: _Float,
    log_strike: _Float,
    x: _Float,
    width: _Float,
    first: _Float,
    second: _Float,
) -> _Float:
    """Price from discounted asset logs and consistently standardized terms.

    All numeric arguments are either float64 arrays (including 0d arrays) or
    float64 scalars. The result retains that distinction. Zero widths are
    deterministic; positive widths use the same kernel for scalars and arrays.
    """
    la = np.asarray(log_asset)
    lk = np.asarray(log_strike)
    money = np.asarray(x)
    total = np.asarray(width)
    d1 = np.asarray(first)
    d2 = np.asarray(second)
    regular = total > 0.0
    if np.all(regular):
        result = _regular_price(call, la, lk, money, total, d1, d2)
    else:
        result = _intrinsic(call, la, lk, money)
        if np.any(regular):
            result[regular] = _regular_price(
                call,
                la[regular],
                lk[regular],
                money[regular],
                total[regular],
                d1[regular],
                d2[regular],
            )
    return _finish(result, log_asset)
