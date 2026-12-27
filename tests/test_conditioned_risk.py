"""Independent Decimal oracles for narrow-diffusion prices and risk derivatives.

Only first-order BSM identities are analytic here. Higher risks are eighth-order
finite differences of those identities, including the calendar-time minus sign.
Inputs are the exact binary floats, not their shortened decimal representations.
"""

import math
from decimal import Context, Decimal, localcontext
from functools import cache, lru_cache

import pytest

from quant_pricing.black_scholes import d1_d2, greeks, price
from quant_pricing.risk import advanced_greeks

_FIRST = ("delta", "gamma", "vega", "theta", "rho")
_HIGHER = ("vanna", "volga", "charm", "speed", "color")
_RELATIVE_BUDGET = Decimal("1e-10")
_PRICE_BUDGET = Decimal("2e-11")
_ZERO = Decimal(0)
_ONE = Decimal(1)
_HALF = Decimal("0.5")


@lru_cache(maxsize=2)
def _normalizer(precision):
    """Compute 1/sqrt(2*pi) by quadratically convergent arithmetic-geometric mean."""
    with localcontext(Context(prec=precision + 12)):
        a, b, t, p = _ONE, _ONE / Decimal(2).sqrt(), Decimal("0.25"), _ONE
        for _ in range(precision.bit_length() + 1):
            next_a = (a + b) / 2
            b = (a * b).sqrt()
            t -= p * (a - next_a) ** 2
            a = next_a
            p *= 2
        pi = (a + b) ** 2 / (4 * t)
        return _ONE / (2 * pi).sqrt()


def _normal(x, precision, *, cdf):
    # The tiny-volatility off-money fixtures have |d| > 1e160. Even their
    # largest polynomial risk factors cannot lift exp(-d*d/2) into binary64.
    # Saturate only this far-tail domain, not the finite +/-12 density cases.
    if abs(x) > Decimal("1e100"):
        return Decimal(x > 0) if cdf else _ZERO
    factor = _normalizer(precision)
    if not cdf:
        return (-x * x / 2).exp() * factor
    assert abs(x) < 40, "normal integral reference requires a bounded argument"
    # Integrate exp(-u*u/2) term by term. The reference chooses precision
    # for both alternating-series cancellation and the small tail itself.
    term = total = x
    cutoff = Decimal(10) ** (-precision + 8)
    for n in range(1, 6 * precision):
        term *= -x * x / (2 * n)
        increment = term / (2 * n + 1)
        total += increment
        if abs(increment) < cutoff:
            return _HALF + factor * total
    raise AssertionError("normal integral reference did not converge")


def _geometry(inputs):
    spot, strike, time, rate, volatility, dividend = inputs
    width = volatility * time.sqrt()
    log_ratio = (spot / strike).ln()
    carry = (rate - dividend) * time
    first = (log_ratio + carry) / width + width / 2
    return width, first, first - width


def _first(kind, inputs, precision, fields=_FIRST):
    """First-order identities only; omit unused CDFs during differentiation."""
    spot, strike, time, rate, volatility, dividend = inputs
    width, first, second = _geometry(inputs)
    root_time = time.sqrt()
    discount = (-dividend * time).exp()
    density = _normal(first, precision, cdf=False)
    values = {}
    if "gamma" in fields:
        values["gamma"] = discount * density / (spot * width)
    if "vega" in fields:
        values["vega"] = spot * discount * density * root_time
    sign = _ONE if kind == "call" else -_ONE
    if any(name in fields for name in ("delta", "price", "theta", "rho")):
        probability = _normal(sign * first, precision, cdf=True)
        values["delta"] = sign * discount * probability
    if any(name in fields for name in ("price", "theta", "rho")):
        second_probability = _normal(sign * second, precision, cdf=True)
        asset = spot * discount
        bond = strike * (-rate * time).exp()
        values["price"] = sign * (asset * probability - bond * second_probability)
        values["rho"] = sign * time * bond * second_probability
        diffusion_theta = -asset * density * volatility / (2 * root_time)
        values["theta"] = diffusion_theta + sign * (
            dividend * asset * probability - rate * bond * second_probability
        )
        # Combine equal carry before budgeting. Two O(S*r) summands must not
        # conceal an O(S*sigma/sqrt(T)) theta when r == q != 0.
        values["theta_scale"] = (
            abs(diffusion_theta)
            + abs(rate * values["price"])
            + abs((dividend - rate) * asset * probability)
        )
    return values


def _differentiate(kind, inputs, precision, index, fields, step):
    """Refine an eighth-order centered stencil, checking its own convergence."""
    weights = (_ONE * 4 / 5, -_ONE / 5, _ONE * 4 / 105, -_ONE / 280)

    def estimate(h):
        totals = dict.fromkeys(fields, _ZERO)
        for offset, weight in enumerate(weights, 1):
            left, right = list(inputs), list(inputs)
            left[index] -= offset * h
            right[index] += offset * h
            lower = _first(kind, left, precision, fields)
            upper = _first(kind, right, precision, fields)
            for name in fields:
                totals[name] += weight * (upper[name] - lower[name])
        return {name: value / h for name, value in totals.items()}

    previous = estimate(step)
    for _ in range(4):
        step /= 2
        current = estimate(step)
        if all(
            abs(current[name] - previous[name])
            <= Decimal("1e-22") * max(abs(current[name]), abs(previous[name]))
            for name in fields
        ):
            return current
        previous = current
    raise AssertionError(f"reference derivative failed to converge: {index}, {fields}")


@cache
def _reference(kind, binary_inputs, *, higher=False):
    # Resolving the tiny ATM volga requires preserving O(sigma**2) changes
    # in vega before differentiating with respect to sigma.
    precision = 460 if binary_inputs[4] < 1e-100 else 110
    with localcontext(Context(prec=precision)) as context:
        inputs = tuple(Decimal.from_float(value) for value in binary_inputs)
        width, first, second = _geometry(inputs)
        distance = max(abs(first), abs(second))
        if distance < 40:
            # The integral series loses about d**2/(2*ln(10)) digits,
            # and the complementary tail is equally small.
            precision = max(
                precision, math.ceil(float(distance**2) / math.log(10)) + 80
            )
            context.prec = precision
            width, first, second = _geometry(inputs)
        values = _first(kind, inputs, precision, ("price", *_FIRST))
        values.update(d1=first, d2=second)
        if higher:
            spot, _, time, rate, volatility, dividend = inputs
            fraction = Decimal("1e-4")
            # A fixed relative spot perturbation can span many whole normal
            # distributions. Bound each step in diffusion coordinates instead.
            spot_step = spot * min(_ONE, width) * fraction
            vol_step = volatility * fraction / max(_ONE, abs(first))
            time_step = (
                time
                * fraction
                / max(_ONE, abs(first), abs((rate - dividend) * time / width))
            )
            by_vol = _differentiate(
                kind, inputs, precision, 4, ("delta", "vega"), vol_step
            )
            by_spot = _differentiate(kind, inputs, precision, 0, ("gamma",), spot_step)
            by_time = _differentiate(
                kind, inputs, precision, 2, ("delta", "gamma"), time_step
            )
            values.update(
                vanna=by_vol["delta"],
                volga=by_vol["vega"],
                charm=-by_time["delta"],
                speed=by_spot["gamma"],
                color=-by_time["gamma"],
            )
        return values


def _assert_reference(actual, expected, name, scale=None):
    actual = float(actual)
    assert math.isfinite(actual), f"{name}: nonfinite result {actual}"
    if expected == 0 and (scale is None or scale == 0):
        assert actual == 0.0, f"{name}: expected exact binary64 zero, got {actual}"
        return
    scale = abs(expected) if scale is None else max(abs(expected), scale)
    # No unit-sized absolute floor and no inverse-width allowance. ULPs only
    # account for final binary64 rounding, including a subnormal reference.
    relative_budget = _PRICE_BUDGET if name == "price" else _RELATIVE_BUDGET
    budget = relative_budget * scale + 8 * Decimal.from_float(math.ulp(float(expected)))
    error = abs(Decimal.from_float(actual) - expected)
    assert error <= budget, (
        f"{name}: actual={actual!r}, reference={expected}, "
        f"error={error}, budget={budget}"
    )


def _carry_case(spot, strike, time, dividend, fraction, distance):
    """Choose a carry residual, then round each market input independently."""
    with localcontext(Context(prec=110)):
        asset, exercise, expiry, yield_ = (
            Decimal.from_float(float(value)) for value in (spot, strike, time, dividend)
        )
        money = (asset / exercise).ln()
        rate = float(yield_ - (1 - Decimal.from_float(fraction)) * money / expiry)
        residual = money + (Decimal.from_float(rate) - yield_) * expiry
        volatility = float(abs(residual) / Decimal.from_float(distance) / expiry.sqrt())
    return spot, strike, time, rate, volatility, dividend


_CARRY_CASES = [
    pytest.param(
        (70.0, 100.0, 1.0, 0.3566392728775891, 1.550915701883158e-06, 0.0),
        id="carry-tail-witness",
    ),
    pytest.param(
        _carry_case(70.0, 100.0, 0.7, 0.025, 2.0**-13, 8.0),
        id="carry-wide-handoff",
    ),
    pytest.param(
        _carry_case(140.0, 100.0, 1.3, -0.015, 0.25, 10.0),
        id="carry-negative-rate",
    ),
    pytest.param(
        _carry_case(70.0, 100.0, 0.7, 0.025, 2.0**-40, 6.0),
        id="carry-narrow-decimal",
    ),
    *[
        pytest.param(
            _carry_case(
                math.ldexp(70.0, exponent),
                math.ldexp(100.0, exponent),
                0.7,
                0.025,
                2.0**-13,
                12.0,
            ),
            id=f"carry-scale-{exponent}",
        )
        for exponent in (-300, 300)
    ],
]


_STRIKE = 256.0
_BELOW = math.nextafter(_STRIKE, 0.0)
_ABOVE = math.nextafter(_STRIKE, math.inf)
_TIME = 2.0**-32
_VOL = 2.0**-37 / 6
_CASES = [
    pytest.param((_BELOW, _STRIKE, _TIME, 0.0, _VOL, 0.0), id="density-minus-six"),
    pytest.param((_STRIKE, _BELOW, _TIME, 0.0, _VOL, 0.0), id="reflected-plus-six"),
    pytest.param((_ABOVE, _STRIKE, _TIME, 0.0, 2 * _VOL, 0.0), id="density-plus-six"),
    pytest.param(
        (_STRIKE, _ABOVE, _TIME, 0.0, 2 * _VOL, 0.0), id="reflected-minus-six"
    ),
    pytest.param((_ABOVE, _STRIKE, _TIME, 0.0, _VOL, 0.0), id="density-plus-twelve"),
    pytest.param((_STRIKE, _ABOVE, _TIME, 0.0, _VOL, 0.0), id="density-minus-twelve"),
    pytest.param((_STRIKE, _STRIKE, _TIME, 0.0, _VOL, 0.0), id="narrow-at-money"),
    pytest.param((_BELOW, _STRIKE, _TIME, 0.03, _VOL, 0.03), id="equal-carry-density"),
    pytest.param((100.0, 100.0, 1e-12, 0.03, 1e-8, 0.03), id="near-100-equal-carry"),
    pytest.param(
        (100.0 * (1 - 1e-12), 100.0, 1e-12, 0.0, 1e-6, 0.0),
        id="near-100-below",
    ),
    pytest.param(
        (100.0 * (1 + 1e-12), 100.0, 1e-12, 0.0, 1e-6, 0.0),
        id="near-100-above",
    ),
    pytest.param(
        (math.nextafter(100.0, 0.0), 100.0, 1e-12, 0.03, 1e-10, 0.03),
        id="adjacent-100-below",
    ),
    pytest.param(
        (math.nextafter(100.0, math.inf), 100.0, 1e-12, 0.03, 1e-10, 0.03),
        id="adjacent-100-above",
    ),
    pytest.param((75.0, 100.0, 0.7, 0.04, 0.27, 0.025), id="regular-below"),
    pytest.param((103.0, 100.0, 0.7, -0.01, 0.27, 0.025), id="regular-negative-rate"),
    pytest.param((140.0, 100.0, 0.7, 0.04, 0.27, 0.025), id="regular-above"),
    pytest.param((100.0, 100.0, 1.0, 0.0, 0.2, 0.0), id="regular-calendar-signs"),
]
_TINY_CASES = [
    pytest.param(
        (spot, _STRIKE, 1.0, carry, 1e-180, carry),
        id=f"tiny-{label}-{'zero' if carry == 0 else 'equal'}-carry",
    )
    for label, spot in (("below", _BELOW), ("at", _STRIKE), ("above", _ABOVE))
    for carry in (0.0, 0.03)
]


@pytest.mark.parametrize("inputs", [*_CASES, *_TINY_CASES, *_CARRY_CASES])
def test_conditioned_standardized_terms(inputs):
    reference = _reference("call", inputs)
    first, second = d1_d2(*inputs)
    _assert_reference(first, reference["d1"], "d1")
    _assert_reference(second, reference["d2"], "d2")


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("inputs", [*_CASES, *_TINY_CASES, *_CARRY_CASES])
def test_conditioned_price(kind, inputs):
    reference = _reference(kind, inputs)
    _assert_reference(price(kind, *inputs), reference["price"], "price")


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("inputs", [*_CASES, *_TINY_CASES, *_CARRY_CASES])
def test_conditioned_first_greeks(kind, inputs):
    reference = _reference(kind, inputs)
    actual = greeks(kind, *inputs)
    for name in _FIRST:
        scale = reference["theta_scale"] if name == "theta" else None
        _assert_reference(getattr(actual, name), reference[name], name, scale)


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("inputs", [*_CASES, *_TINY_CASES, *_CARRY_CASES])
def test_conditioned_higher_greeks_from_first_partials(kind, inputs):
    reference = _reference(kind, inputs, higher=True)
    actual = advanced_greeks(kind, *inputs)
    for name in ("price", *_FIRST, *_HIGHER):
        scale = reference["theta_scale"] if name == "theta" else None
        _assert_reference(getattr(actual, name), reference[name], name, scale)
    assert actual.vomma == actual.volga
