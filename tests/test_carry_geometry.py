"""Exact-input carry cancellation, precision handoffs, and tail economics."""

import math
from decimal import ROUND_UP, Context, Decimal, localcontext

import numpy as np
import pytest

from quant_pricing import _black, black76, black_scholes
from quant_pricing.risk import advanced_greeks
from test_conditioned_risk import _assert_reference, _carry_case, _normal, _reference

_WITNESS = (70.0, 100.0, 1.0, 0.3566392728775891, 1.550915701883158e-06, 0.0)
_FRACTIONS = (0.5, 0.25, 2.0**-12, 2.0**-13, 1e-4, 2.0**-40)


def _assert_geometry(actual, expected):
    with localcontext(Context(prec=110)):
        error = abs(Decimal.from_float(float(actual)) - expected)
        budget = Decimal(2) ** -50 * abs(expected) + 2 * Decimal.from_float(
            math.ulp(float(expected))
        )
        assert error <= budget, (actual, expected, error, budget)


def _check_market(kind, inputs):
    reference = _reference(kind, inputs)
    value = black_scholes.price(kind, *inputs)
    assert type(value) is float
    _assert_reference(value, reference["price"], "price")
    for name, actual in zip(("d1", "d2"), black_scholes.d1_d2(*inputs), strict=True):
        _assert_geometry(actual, reference[name])
    return value


def _seeded_markets():
    random = np.random.default_rng(391827)
    for index in range(12):
        strike = math.ldexp(float(random.uniform(0.8, 1.2)), 40 * (index - 6))
        spot = strike * float(random.uniform(0.55, 0.85))
        if index % 2:
            spot, strike = strike, spot
        yield_ = float(random.uniform(-0.08, 0.08))
        time = float(random.uniform(0.25, 3.0))
        fraction = float(2.0 ** random.uniform(-45.0, -2.0))
        yield _carry_case(
            spot, strike, time, yield_, fraction, float((6, 12, 23)[index % 3])
        )


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("inputs", [_WITNESS, *_seeded_markets()])
def test_tail_price_and_standardized_terms_from_exact_binary_inputs(kind, inputs):
    expected = _check_market(kind, inputs)
    reference = _reference(kind, inputs)
    for convert in (np.float64, np.asarray, lambda value: np.array([value])):
        arguments = tuple(convert(value) for value in inputs)
        actual = black_scholes.price(kind, *arguments)
        if isinstance(arguments[0], np.ndarray) and arguments[0].ndim:
            assert isinstance(actual, np.ndarray)
            assert actual.shape == (1,)
            assert actual.dtype == np.dtype(np.float64)
            actual = actual.item()
        else:
            assert type(actual) is float
        _assert_reference(actual, reference["price"], "price")
        assert actual == expected


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("fraction", _FRACTIONS)
@pytest.mark.parametrize("exponent", (-700, 0, 700))
def test_adjacent_rates_across_carry_handoffs(kind, fraction, exponent):
    inputs = _carry_case(
        math.ldexp(70.0, exponent),
        math.ldexp(100.0, exponent),
        0.7,
        0.025,
        fraction,
        12.0,
    )
    rate = inputs[3]
    rates = (math.nextafter(rate, -math.inf), rate, math.nextafter(rate, math.inf))
    values, references = [], []
    for adjacent in rates:
        market = (*inputs[:3], adjacent, *inputs[4:])
        values.append(_check_market(kind, market))
        references.append(_reference(kind, market)["price"])
    # Adjacent input rounding must not introduce a branch-sized jump. Measure
    # the increment against the mathematical increment, not just each level.
    with localcontext(Context(prec=110)):
        for index in (0, 1):
            actual_step = Decimal.from_float(values[index + 1]) - Decimal.from_float(
                values[index]
            )
            exact_step = references[index + 1] - references[index]
            rounding = 16 * Decimal.from_float(math.ulp(values[index + 1]))
            budget = Decimal("2e-11") * abs(references[index + 1]) + rounding
            assert abs(actual_step - exact_step) <= budget


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("extended", (True, False), ids=("native", "portable"))
def test_true_broadcast_keeps_narrow_and_wide_lanes_independent(
    monkeypatch, kind, extended
):
    if not extended:
        monkeypatch.setattr(_black, "_HAS_EXTENDED", False)
    markets = [
        _carry_case(70.0, 100.0, 0.7, 0.025, fraction, 8.0) for fraction in _FRACTIONS
    ]
    columns = [np.array(values)[:, None] for values in zip(*markets, strict=True)]
    columns[4] = columns[4] * np.array([0.5, 1.0, 4.0, 64.0])
    actual = black_scholes.price(kind, *columns)
    first, second = black_scholes.d1_d2(*columns)
    assert isinstance(actual, np.ndarray)
    assert isinstance(first, np.ndarray)
    assert isinstance(second, np.ndarray)
    assert actual.shape == first.shape == second.shape == (len(markets), 4)
    assert actual.dtype == first.dtype == second.dtype == np.dtype(np.float64)
    broadcast = np.broadcast_arrays(*columns)
    for index in np.ndindex(actual.shape):
        inputs = tuple(float(column[index]) for column in broadcast)
        reference = _reference(kind, inputs)
        _assert_reference(actual[index], reference["price"], "price")
        _assert_geometry(first[index], reference["d1"])
        _assert_geometry(second[index], reference["d2"])
        assert actual[index] == black_scholes.price(kind, *inputs)
        isolated_first, isolated_second = black_scholes.d1_d2(*inputs)
        assert type(isolated_first) is float
        assert type(isolated_second) is float
        assert first[index] == isolated_first
        assert second[index] == isolated_second


def test_adjacent_rate_put_prices_strictly_decrease():
    time = 0.46501021176745205
    rate = -0.3363292796632889
    rates = (math.nextafter(rate, -math.inf), rate)
    values, references = [], []
    for adjacent in rates:
        inputs = (
            3.105769685580055e-19,
            2.6735298982876173e-19,
            time,
            adjacent,
            1.4986191197691179e-05 / (23 * math.sqrt(time)),
            -0.014084903101881669,
        )
        values.append(_check_market("put", inputs))
        references.append(_reference("put", inputs)["price"])
    assert references[0] > references[1] > 0
    assert values[0] > values[1] > 0.0


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("extended", (True, False), ids=("native", "portable"))
def test_carry_precision_ignores_hostile_decimal_context(monkeypatch, kind, extended):
    if not extended:
        monkeypatch.setattr(_black, "_HAS_EXTENDED", False)
    markets = [_WITNESS] + [
        _carry_case(140.0, 100.0, 1.3, -0.015, fraction, 12.0)
        for fraction in _FRACTIONS
    ]
    columns = tuple(np.array(values) for values in zip(*markets, strict=True))
    references = [_reference(kind, inputs) for inputs in markets]
    with localcontext() as context:
        context.prec = 2
        context.rounding = ROUND_UP
        context.Emin, context.Emax = -1, 1
        context.clamp = 1
        for signal in context.traps:
            context.traps[signal] = True
        context.clear_flags()
        actual = black_scholes.price(kind, *columns)
        first, second = black_scholes.d1_d2(*columns)
        scalars = [black_scholes.price(kind, *inputs) for inputs in markets]
        scalar_terms = [black_scholes.d1_d2(*inputs) for inputs in markets]
        assert not any(context.flags.values())
        assert context.prec == 2 and context.rounding == ROUND_UP
        assert (context.Emin, context.Emax, context.clamp) == (-1, 1, 1)
        assert all(context.traps.values())
    assert isinstance(actual, np.ndarray)
    assert isinstance(first, np.ndarray)
    assert isinstance(second, np.ndarray)
    assert actual.shape == first.shape == second.shape == (len(markets),)
    assert actual.dtype == first.dtype == second.dtype == np.dtype(np.float64)
    for index, reference in enumerate(references):
        scalar = scalars[index]
        isolated_first, isolated_second = scalar_terms[index]
        assert type(scalar) is float
        assert type(isolated_first) is float
        assert type(isolated_second) is float
        _assert_reference(actual[index], reference["price"], "price")
        _assert_reference(scalar, reference["price"], "price")
        _assert_geometry(first[index], reference["d1"])
        _assert_geometry(second[index], reference["d2"])
        assert actual[index] == scalar
        assert first[index] == isolated_first
        assert second[index] == isolated_second


@pytest.mark.parametrize("kind", ("call", "put"))
def test_black76_and_discounted_parity_are_physical_controls(kind):
    # Zero carry is also an exact-input Black-76 market; no rounded synthetic
    # forward is allowed to stand in for an almost cancelling spot market.
    inputs = (70.0, 100.0, 0.7, 0.025, 0.08, 0.025)
    discount = math.exp(-inputs[3] * inputs[2])
    expected = _reference(kind, inputs)["price"]
    actual = black76.price(kind, inputs[0], inputs[1], inputs[2], discount, inputs[4])
    _assert_reference(actual, expected, "price")
    markets = (_WITNESS, _carry_case(140.0, 100.0, 1.3, -0.015, 2.0**-13, 8.0))
    for market in markets:
        call = black_scholes.price("call", *market)
        put = black_scholes.price("put", *market)
        assert type(call) is float
        assert type(put) is float
        with localcontext(Context(prec=110)):
            spot, strike, time, rate, _, dividend = map(Decimal.from_float, market)
            parity = spot * (-dividend * time).exp() - strike * (-rate * time).exp()
            actual_parity = Decimal.from_float(call) - Decimal.from_float(put)
            budget = Decimal("2e-11") * abs(parity) + 8 * Decimal.from_float(
                max(math.ulp(call), math.ulp(put))
            )
            assert abs(actual_parity - parity) <= budget


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("direction", (-1, 1))
def test_subnormal_carry_retains_normal_premium_and_exercise(kind, direction):
    smallest = math.ulp(0.0)
    spot = 2.0**900
    rate = direction * smallest
    inputs = (spot, spot, 0.25, rate, 2 * smallest, 0.0)
    sign = 1 if kind == "call" else -1
    with localcontext(Context(prec=110)):
        # x/w = +/-1/4 exactly. Terms beyond the small-width limit have
        # relative size O(2**-1074), far below the final rounding budget.
        distance = Decimal(direction) / 4
        scale = Decimal.from_float(spot) * Decimal.from_float(smallest)
        probability = _normal(sign * distance, 110, cdf=True)
        premium = scale * (
            _normal(distance, 110, cdf=False) + sign * distance * probability
        )
        intrinsic = scale * max(sign * distance, Decimal(0))
        delta = sign * probability
    assert float(premium) > np.finfo(float).tiny
    _assert_reference(black_scholes.price(kind, *inputs), premium, "price")
    lower, upper = black_scholes.price_bounds(kind, *inputs[:4], inputs[5])
    _assert_reference(lower, intrinsic, "price")
    _assert_reference(upper, Decimal.from_float(spot), "price")
    for term in black_scholes.d1_d2(*inputs):
        _assert_geometry(term, distance)
    _assert_reference(black_scholes.greeks(kind, *inputs).delta, delta, "price")
    valuation = black_scholes.value_and_greeks(kind, *inputs)
    _assert_reference(valuation.price, premium, "price")
    _assert_reference(valuation.greeks.delta, delta, "price")

    # The half-minsub computed width rounds to zero: it must retain the
    # deterministic exercise rule, not a recovered positive-width premium.
    zero_width = (*inputs[:4], smallest, inputs[5])
    ordinary = (100.0, 100.0, 1.0, 0.03, 0.2, 0.01)
    expiry = (spot, spot, 0.0, rate, 2 * smallest, 0.0)
    ordinary_reference = _reference(kind, ordinary)
    markets = (inputs, ordinary, zero_width, expiry)
    columns = tuple(np.array(values) for values in zip(*markets, strict=True))
    prices = black_scholes.price(kind, *columns)
    risks = black_scholes.greeks(kind, *columns)
    expected_prices = (premium, ordinary_reference["price"], intrinsic, Decimal(0))
    weight = Decimal(sign if sign * direction > 0 else 0)
    expected_deltas = (delta, ordinary_reference["delta"], weight, Decimal(sign) / 2)
    assert isinstance(prices, np.ndarray)
    assert isinstance(risks.delta, np.ndarray)
    assert isinstance(risks.gamma, np.ndarray)
    assert isinstance(risks.vega, np.ndarray)
    assert prices.shape == risks.delta.shape == (4,)
    assert prices.dtype == risks.delta.dtype == np.dtype(np.float64)
    for index, (value, hedge) in enumerate(
        zip(expected_prices, expected_deltas, strict=True)
    ):
        _assert_reference(prices[index], value, "price")
        _assert_reference(risks.delta[index], hedge, "price")
    assert risks.gamma[2] == risks.vega[2] == 0.0
    _assert_reference(black_scholes.price(kind, *zero_width), intrinsic, "price")
    deterministic = black_scholes.greeks(kind, *zero_width)
    assert deterministic.delta == float(weight)
    assert deterministic.gamma == deterministic.vega == 0.0
    first, second = black_scholes.d1_d2(*(column[:2] for column in columns))
    for terms, name in ((first, "d1"), (second, "d2")):
        assert isinstance(terms, np.ndarray)
        _assert_geometry(terms[0], distance)
        _assert_geometry(terms[1], ordinary_reference[name])


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("extended", (True, False), ids=("native", "portable"))
def test_deterministic_carry_below_binary64_retains_exercised_value(
    monkeypatch, kind, extended
):
    if not extended:
        monkeypatch.setattr(_black, "_HAS_EXTENDED", False)
    spot, time = 2.0**1000, 2.0**-900
    rates = np.array([2.0**-900, -(2.0**-900)])
    # S * abs(r * T) is exactly 2**-800. The relative expm1 correction
    # is O(2**-1800), far below the price allowance.
    exercised = Decimal.from_float(2.0**-800)
    expected = (exercised, Decimal(0)) if kind == "call" else (Decimal(0), exercised)
    prices = black_scholes.price(kind, spot, spot, time, rates, 0.0, 0.0)
    lower, _ = black_scholes.price_bounds(kind, spot, spot, time, rates, 0.0)
    assert isinstance(prices, np.ndarray)
    assert isinstance(lower, np.ndarray)
    assert prices.shape == lower.shape == (2,)
    assert prices.dtype == lower.dtype == np.dtype(np.float64)
    for index, reference in enumerate(expected):
        _assert_reference(prices[index], reference, "price")
        _assert_reference(lower[index], reference, "price")
        rate = float(rates[index])
        scalar_price = black_scholes.price(kind, spot, spot, time, rate, 0.0, 0.0)
        scalar_lower, _ = black_scholes.price_bounds(kind, spot, spot, time, rate, 0.0)
        assert type(scalar_price) is float
        assert type(scalar_lower) is float
        _assert_reference(scalar_price, reference, "price")
        _assert_reference(scalar_lower, reference, "price")


def test_d1_d2_underflow_observer_mutates_volatility_before_standardization():
    volatility = np.array([0.1])
    events = []

    def observer(error, flag):
        events.append((error, flag))
        if len(events) == 3:
            volatility[0] = 0.8

    previous = np.geterrcall()
    try:
        np.seterrcall(observer)
        with np.errstate(divide="warn", over="warn", under="call", invalid="warn"):
            first, second = black_scholes.d1_d2(
                100.0, 100.0, 1e-20, 1e-310, volatility, 1e-310
            )
    finally:
        np.seterrcall(previous)
    assert events == [("underflow", 4)] * 4
    assert volatility[0] == 0.8
    assert isinstance(first, np.ndarray)
    assert isinstance(second, np.ndarray)
    assert first.shape == second.shape == (1,)
    assert first.dtype == second.dtype == np.dtype(np.float64)
    expected = 0.5 * 0.8 * math.sqrt(1e-20)
    assert first[0] == expected
    assert second[0] == -expected


@pytest.mark.parametrize("kind", ("call", "put"))
def test_black76_nonintegral_subnormal_width_keeps_direct_discount(kind):
    smallest = math.ulp(0.0)
    forward, time, discount, volatility = 2.0**900, 0.5, 1.25, 3 * smallest
    with localcontext(Context(prec=110)):
        width = Decimal.from_float(volatility) * Decimal.from_float(time).sqrt()
        expected = (
            Decimal.from_float(discount)
            * Decimal.from_float(forward)
            * width
            * _normal(Decimal(0), 110, cdf=False)
        )
    assert float(expected) > np.finfo(float).tiny
    value = black76.price(kind, forward, forward, time, discount, volatility)
    assert type(value) is float
    _assert_reference(value, expected, "price")
    lower, upper = black76.price_bounds(kind, forward, forward, time, discount)
    assert lower == 0.0
    _assert_reference(upper, Decimal.from_float(discount * forward), "price")
    mixed = black76.price(
        kind,
        forward,
        forward,
        [time, 0.25, 0.0],
        discount,
        [volatility, smallest, volatility],
    )
    assert isinstance(mixed, np.ndarray)
    assert mixed.shape == (3,)
    assert mixed.dtype == np.dtype(np.float64)
    _assert_reference(mixed[0], expected, "price")
    assert mixed[1] == mixed[2] == 0.0


@pytest.mark.parametrize("extended", (True, False), ids=("native", "portable"))
@pytest.mark.parametrize("fraction", (0.5, 2.0**-12))
@pytest.mark.parametrize("root", ("d1", "d2"))
def test_opposing_carry_adjacent_volatilities_resolve_nonzero_risk_roots(
    monkeypatch, extended, fraction, root
):
    if not extended:
        monkeypatch.setattr(_black, "_HAS_EXTENDED", False)
    spot, strike = (1.0, 2.0) if root == "d1" else (2.0, 1.0)
    rate = (1 - fraction) * math.log(2) * (1 if root == "d1" else -1)
    with localcontext(Context(prec=110)):
        money = (Decimal.from_float(spot) / Decimal.from_float(strike)).ln()
        residual = money + Decimal.from_float(rate)
        center = float((2 * abs(residual)).sqrt())
    volatilities = (
        math.nextafter(center, 0.0),
        center,
        math.nextafter(center, math.inf),
    )
    root_values = []
    for volatility in volatilities:
        inputs = (spot, strike, 1.0, rate, volatility, 0.0)
        reference = _reference("call", inputs)
        root_values.append(reference[root])
        assert (
            0 < abs(reference[root]) < Decimal.from_float(volatility) * Decimal("1e-12")
        )
        for name, actual in zip(
            ("d1", "d2"), black_scholes.d1_d2(*inputs), strict=True
        ):
            _assert_geometry(actual, reference[name])
            assert math.copysign(1, actual) == math.copysign(1, float(reference[name]))
        with localcontext(Context(prec=110)):
            density = _normal(reference["d1"], 110, cdf=False)
            sigma = Decimal.from_float(volatility)
            expected = {
                "vanna": -density * reference["d2"] / sigma,
                "volga": Decimal.from_float(spot)
                * density
                * reference["d1"]
                * reference["d2"]
                / sigma,
            }
            risk = advanced_greeks("call", *inputs)
            for name, value in expected.items():
                assert abs(float(value)) > np.finfo(float).tiny
                # Apply the price-sized 2e-11 relative budget to these
                # nonzero risks, without a summand-scale or absolute floor.
                _assert_reference(getattr(risk, name), value, "price")
    assert root_values[0] * root_values[-1] < 0


@pytest.mark.parametrize("extended", (True, False), ids=("native", "portable"))
@pytest.mark.parametrize("direction", (-1, 1))
def test_dyadic_carry_roots_retain_subnormal_dividend_volga(
    monkeypatch, extended, direction
):
    if not extended:
        monkeypatch.setattr(_black, "_HAS_EXTENDED", False)
    spot, volatility = 2.0**500, 2.0**-300
    rate = direction * 2.0**-601
    dividends = np.array([0.0, math.ulp(0.0), -math.ulp(0.0)])
    inputs = (spot, spot, 1.0, rate, volatility)
    terms = black_scholes.d1_d2(*inputs, dividends)

    with localcontext(Context(prec=110)):
        density = _normal(Decimal(0), 110, cdf=False)
        for index, dividend in enumerate(dividends):
            dividend = float(dividend)
            # r = +/-sigma**2/2 exactly: cancel those dyadics before
            # incorporating q, rather than subtracting rounded carry terms.
            expected_root = -dividend / volatility
            expected_terms = (
                (expected_root, -volatility)
                if direction < 0
                else (volatility, expected_root)
            )
            scalar_terms = black_scholes.d1_d2(*inputs, dividend)
            risk = advanced_greeks("call", *inputs, dividend)
            assert type(risk.volga) is float
            for values, scalar, expected in zip(
                terms, scalar_terms, expected_terms, strict=True
            ):
                assert isinstance(values, np.ndarray)
                assert values.shape == dividends.shape
                assert values.dtype == np.dtype(np.float64)
                assert type(scalar) is float
                for actual in (values[index], scalar):
                    assert actual == expected
                    if expected:
                        assert math.copysign(1, actual) == math.copysign(1, expected)
            # Volga = S*exp(-q)*phi(d1)*d1*d2/sigma. Its leading
            # term is -direction*q*2**800*phi(0); the omitted relative
            # correction is O(2**-474), far below the price-sized budget.
            # Scaling q first avoids both cancellation and underflow.
            expected_volga = (
                Decimal.from_float(math.ldexp(-direction * dividend, 800)) * density
            )
            if dividend == 0.0:
                assert risk.volga == 0.0
            else:
                assert abs(risk.volga) > np.finfo(float).tiny
                assert math.copysign(1, risk.volga) == math.copysign(
                    1, float(expected_volga)
                )
                _assert_reference(risk.volga, expected_volga, "price")
                if direction < 0:
                    # Pure carry gives H=d1/2, so Charm=q*Delta-phi(d1)*d1/2.
                    # q*Delta is negligible relative to q*2**299*phi(0);
                    # scale q independently instead of cancelling carry terms.
                    expected_charm = (
                        Decimal.from_float(math.ldexp(dividend, 299)) * density
                    )
                    assert type(risk.charm) is float
                    assert abs(risk.charm) > np.finfo(float).tiny
                    assert math.copysign(1, risk.charm) == math.copysign(
                        1, float(expected_charm)
                    )
                    _assert_reference(risk.charm, expected_charm, "price")
