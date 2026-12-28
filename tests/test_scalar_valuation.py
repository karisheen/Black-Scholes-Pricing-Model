"""Exact combined valuations and caller-visible numerical diagnostics."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import fields
from io import StringIO

import numpy as np
import pytest
from scipy import special

import quant_pricing.hedging as hedging
from quant_pricing.black_scholes import (
    OptionType,
    Valuation,
    greeks,
    price,
    value_and_greeks,
)
from quant_pricing.exceptions import InputValidationError
from quant_pricing.hedging import (
    HedgeContract,
    HedgeCosts,
    HedgePolicy,
    prepare_market,
    simulate_hedge,
)
from quant_pricing.risk import advanced_greeks


def _separate(*args: object) -> Valuation:
    return Valuation(price(*args), greeks(*args))


def _bits(value: object) -> object:
    if isinstance(value, np.ndarray):
        return type(value), value.shape, value.dtype.str, value.tobytes()
    if isinstance(value, float):
        return type(value), value.hex()
    return type(value), value


def _valuation_bits(value: Valuation) -> tuple[object, ...]:
    return (
        _bits(value.price),
        *(_bits(getattr(value.greeks, field.name)) for field in fields(value.greeks)),
    )


@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT, "CALL", "put"])
@pytest.mark.parametrize("representation", [float, np.float64, np.asarray])
def test_randomized_combined_matches_separate_exactly(kind, representation):
    rng = np.random.default_rng(61923)
    for _ in range(48):
        args = tuple(
            representation(value)
            for value in (
                float(np.exp(rng.uniform(-12.0, 12.0))),
                float(np.exp(rng.uniform(-12.0, 12.0))),
                float(np.exp(rng.uniform(-8.0, 2.0))),
                float(rng.uniform(-0.1, 0.1)),
                float(np.exp(rng.uniform(-3.0, 0.5))),
                float(rng.uniform(-0.1, 0.1)),
            )
        )
        with (
            np.errstate(divide="warn", over="warn", under="ignore", invalid="warn"),
            special.errstate(all="ignore", memory="raise"),
        ):
            assert _valuation_bits(value_and_greeks(kind, *args)) == _valuation_bits(
                _separate(kind, *args)
            )


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize(
    "args",
    [
        (100.0, 100.0, 1.0, 0.03, 0.2, 0.03),
        (100.0, 100.0, 1.0, 0.03, 1e-12, 0.03),
        (100.0, float(np.nextafter(100.0, np.inf)), 1.0, 0.03, 1e-12, 0.03),
        (1e100, 1.0, 1.0, 0.03, 0.2, 0.03),
        (1e-300, 1e-300, 1.0, 0.0, 0.2, 0.0),
        (1e300, 1e300, 1.0, 0.03, 0.2, 0.0),
        (1.0, 100.0, 1.0, 0.0, 0.05, 0.0),
        (100.0, 1.0, 1.0, 0.0, 0.05, 0.0),
        (100.0, 100.0, 0.0, 0.03, 0.2, 0.01),
        (100.0, 100.0, 1.0, 0.03, 0.0, 0.01),
        (100.0, 100.0, 1.0, -0.0, 0.2, -0.0),
        (100.0, 100.0, 1e-300, 0.03, 1e-300, 0.01),
    ],
)
def test_boundaries_conditioning_and_scaled_tails_match_exactly(kind, args):
    assert _valuation_bits(value_and_greeks(kind, *args)) == _valuation_bits(
        _separate(kind, *args)
    )


@pytest.mark.parametrize("kind", ["call", "put"])
def test_randomized_advanced_greeks_retains_exact_first_order_risk(kind):
    rng = np.random.default_rng(993)
    for _ in range(32):
        args = (
            float(rng.uniform(60.0, 150.0)),
            float(rng.uniform(60.0, 150.0)),
            float(rng.uniform(0.05, 3.0)),
            float(rng.uniform(-0.1, 0.1)),
            float(rng.uniform(0.05, 0.8)),
            float(rng.uniform(-0.1, 0.1)),
        )
        actual = advanced_greeks(kind, *args)
        expected = _separate(kind, *args)
        assert _bits(actual.price) == _bits(expected.price)
        for field in fields(expected.greeks):
            assert _bits(getattr(actual, field.name)) == _bits(
                getattr(expected.greeks, field.name)
            )


def _observe(operation: Callable[[], Valuation]) -> tuple[object, ...]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            outcome = _valuation_bits(operation())
        except (
            InputValidationError,
            FloatingPointError,
            special.SpecialFunctionError,
        ) as error:
            outcome = (
                type(error),
                str(error),
                type(error.__cause__),
                str(error.__cause__),
            )
    return outcome, tuple((item.category, str(item.message)) for item in caught)


@pytest.mark.parametrize("mode", ["warn", "raise", "call", "log", "print"])
def test_numpy_underflow_diagnostics_match_separate_calls(mode, capfd):
    args = ("call", 100.0, 100.0, 1e-10, 1e-310, 0.2, 0.0)

    def observe(function):
        callbacks = []
        output = StringIO()
        previous = np.geterrcall()
        np.seterrcall(
            output if mode == "log" else lambda *event: callbacks.append(event)
        )
        try:
            with np.errstate(under=mode):
                result = _observe(lambda: function(*args))
            printed = capfd.readouterr()
            return result, callbacks, output.getvalue(), printed.out, printed.err
        finally:
            np.seterrcall(previous)

    assert observe(value_and_greeks) == observe(_separate)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("mode", ["warn", "raise"])
def test_scipy_underflow_diagnostics_match_separate_calls(kind, mode):
    args = (kind, 1.0, 100.0, 1.0, 0.0, 0.05, 0.0)
    with special.errstate(underflow=mode):
        assert _observe(lambda: value_and_greeks(*args)) == _observe(
            lambda: _separate(*args)
        )


@pytest.mark.parametrize("shape", [(), (1,)])
def test_scipy_warning_observer_revalidates_mutated_spot(shape):
    def observe(function=None):
        args = [np.full(shape, value) for value in (100.0, 100.0, 1.0, 0.2, 0.001, 0.0)]
        diagnostics = []
        price_warned = False

        def observer(message, category, filename, lineno, file=None, line=None):
            diagnostics.append((category, str(message)))
            if issubclass(category, special.SpecialFunctionWarning):
                args[0][...] = -1.0

        with (
            warnings.catch_warnings(),
            np.errstate(divide="warn", over="warn", under="ignore", invalid="warn"),
            special.errstate(all="ignore", memory="raise", underflow="warn"),
        ):
            warnings.simplefilter("always")
            warnings.showwarning = observer
            try:
                if function is None:
                    premium = price("call", *args)
                    price_warned = any(
                        issubclass(category, special.SpecialFunctionWarning)
                        for category, _ in diagnostics
                    )
                    if price_warned:
                        assert np.all(args[0] == -1.0)
                    result = Valuation(premium, greeks("call", *args))
                else:
                    result = function("call", *args)
                outcome = _valuation_bits(result)
            except InputValidationError as error:
                outcome = (
                    type(error),
                    str(error),
                    type(error.__cause__),
                    str(error.__cause__),
                )
        assert any(
            issubclass(category, special.SpecialFunctionWarning)
            for category, _ in diagnostics
        )
        assert np.all(args[0] == -1.0)
        return (outcome, diagnostics, _bits(args[0])), price_warned

    expected, price_warned = observe()
    actual, _ = observe(value_and_greeks)
    assert actual == expected
    # Older SciPy may first warn in greeks, after its input validation.
    if price_warned:
        assert expected[0] == (
            InputValidationError,
            "spot must be strictly positive",
            type(None),
            "None",
        )


@pytest.mark.parametrize("shape", [(), (1,)])
def test_numpy_underflow_callback_revalidates_mutated_spot(shape):
    def observe(function=None):
        args = [
            np.full(shape, value) for value in (100.0, 100.0, 1e-20, 1e-300, 0.2, 0.0)
        ]
        diagnostics = []

        def observer(error, flag):
            diagnostics.append(("callback", error, flag))
            args[0][...] = -1.0

        def warning_observer(message, category, filename, lineno, file=None, line=None):
            diagnostics.append(("warning", category, str(message)))

        previous = np.geterrcall()
        np.seterrcall(observer)
        try:
            with (
                warnings.catch_warnings(),
                np.errstate(divide="warn", over="warn", under="call", invalid="warn"),
                special.errstate(all="ignore", memory="raise"),
            ):
                warnings.simplefilter("always")
                warnings.showwarning = warning_observer
                if function is None:
                    price("call", *args)
                    assert any(
                        channel == "callback" and error == "underflow"
                        for channel, error, _ in diagnostics
                    )
                    assert np.all(args[0] == -1.0)
                with pytest.raises(
                    InputValidationError, match=r"^spot must be strictly positive$"
                ) as caught:
                    if function is None:
                        greeks("call", *args)
                    else:
                        function("call", *args)
        finally:
            np.seterrcall(previous)
        warning_count = 0
        for channel, category, message in diagnostics:
            if channel == "warning":
                assert (category, message) == (
                    RuntimeWarning,
                    "invalid value encountered in log",
                )
                warning_count += 1
        assert warning_count == 2
        assert any(
            channel == "callback" and error == "underflow"
            for channel, error, _ in diagnostics
        )
        assert np.all(args[0] == -1.0)
        return (
            type(caught.value),
            str(caught.value),
            type(caught.value.__cause__),
            str(caught.value.__cause__),
            diagnostics,
            _bits(args[0]),
        )

    expected = observe()
    assert observe(value_and_greeks) == expected


@pytest.mark.parametrize("kind", ["call", "put"])
def test_ordinary_inputs_match_with_nondefault_error_modes(kind):
    args = (kind, 103.0, 97.0, 0.8, 0.03, 0.24, 0.01)
    with np.errstate(all="raise"), special.errstate(all="raise"):
        assert _valuation_bits(value_and_greeks(*args)) == _valuation_bits(
            _separate(*args)
        )


@pytest.mark.parametrize(
    ("index", "replacement"),
    [
        (0, "invalid"),
        (0, None),
        (1, -1.0),
        (1, complex(100.0, 1.0)),
        (2, 0.0),
        (3, -1.0),
        (4, float("nan")),
        (4, float("inf")),
        (4, -1000.0),
        (5, -0.2),
        (6, "not numeric"),
    ],
)
def test_malformed_inputs_retain_validation_errors(index, replacement):
    args = ["call", 100.0, 100.0, 1.0, 0.03, 0.2, 0.01]
    args[index] = replacement
    actual = _observe(lambda: value_and_greeks(*args))
    assert actual == _observe(lambda: _separate(*args))
    assert actual[0][0] is InputValidationError


@pytest.mark.parametrize("kind", ["call", "put"])
def test_prepared_marks_and_threshold_ledgers_match_separate_calls(monkeypatch, kind):
    rng = np.random.default_rng(719)
    contract = HedgeContract(kind, 100.0, 1.0, 0.2, rate=0.03, dividend_yield=0.01)
    spots = rng.uniform(70.0, 140.0, (13, 7))
    actual = prepare_market(contract, spots)
    with monkeypatch.context() as separate:
        separate.setattr(hedging, "value_and_greeks", _separate)
        expected = prepare_market(contract, spots)
    for name in ("spots", "marks", "deltas", "times"):
        array = getattr(actual, name)
        assert _bits(array) == _bits(getattr(expected, name))
        with pytest.raises(ValueError):
            array.setflags(write=True)
    threshold = float(abs(expected.deltas[0, 0]))
    for boundary in (
        float(np.nextafter(threshold, 0.0)),
        threshold,
        float(np.nextafter(threshold, np.inf)),
    ):
        policy = HedgePolicy("threshold", threshold=boundary)
        costs = HedgeCosts(1.0, 2.0, 3.0)
        result = simulate_hedge(contract, actual, policy, costs, trace_path=0)
        reference = simulate_hedge(contract, expected, policy, costs, trace_path=0)
        for field in fields(result):
            if field.name != "ledger":
                assert _bits(getattr(result, field.name)) == _bits(
                    getattr(reference, field.name)
                )
        for row, expected_row in zip(result.ledger, reference.ledger, strict=True):
            for field in fields(row):
                assert _bits(getattr(row, field.name)) == _bits(
                    getattr(expected_row, field.name)
                )
        assert (result.ledger[0].hedge_trade != 0.0) == (threshold > boundary)


def test_preparation_retains_unused_greek_overflow(monkeypatch):
    contract = HedgeContract("call", 1e308, 10.0, 0.2)
    spots = np.full((3, 2), 1e308)
    with pytest.raises(InputValidationError) as actual:
        prepare_market(contract, spots)
    with monkeypatch.context() as separate:
        separate.setattr(hedging, "value_and_greeks", _separate)
        with pytest.raises(InputValidationError) as expected:
            prepare_market(contract, spots)
    assert str(actual.value) == str(expected.value)
    assert type(actual.value.__cause__) is type(expected.value.__cause__)
    assert str(actual.value.__cause__) == str(expected.value.__cause__)
    assert isinstance(actual.value.__cause__, FloatingPointError)
