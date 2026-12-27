"""Synthetic scenarios: PYTHONPATH=src python benchmarks/scenarios.py.

Fixtures and checks stay outside wall/CPU timings. First-call measurements mean
first invocation of each workload, not a fresh interpreter. No files, network,
tracing, or timing thresholds are used; results are printed as JSON.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from fractions import Fraction
from functools import partial
from hashlib import sha256
from time import perf_counter_ns, process_time_ns
from types import MappingProxyType

import numpy as np

from quant_pricing.black_scholes import OptionType
from quant_pricing.conventions import year_fraction
from quant_pricing.exceptions import InputValidationError
from quant_pricing.market import OptionContract, Portfolio, Position, Underlying
from quant_pricing.risk import (
    RiskInputs,
    RiskScenario,
    advanced_greeks,
    scenario_portfolio,
)


def _canonical(value):
    """Include every field and preserve sequence, mapping and exact float order."""
    if isinstance(value, Enum):
        return [type(value).__qualname__, _canonical(value.value)]
    if is_dataclass(value) and not isinstance(value, type):
        return [
            type(value).__qualname__,
            [
                [field.name, _canonical(getattr(value, field.name))]
                for field in fields(value)
            ],
        ]
    if isinstance(value, Mapping):
        return [
            "mapping",
            [[_canonical(key), _canonical(item)] for key, item in value.items()],
        ]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_canonical(item) for item in value]]
    if isinstance(value, datetime):
        return ["datetime", value.isoformat()]
    if isinstance(value, float):
        return ["float", value.hex()]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"unsupported digest value: {type(value).__qualname__}")


def _digest(value):
    encoded = json.dumps(_canonical(value), separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _immutable(value):
    if is_dataclass(value) and not isinstance(value, type):
        _require(value.__dataclass_params__.frozen, "mutable dataclass")
        for field in fields(value):
            _immutable(getattr(value, field.name))
    elif isinstance(value, Mapping):
        _require(isinstance(value, MappingProxyType), "mutable mapping")
        for key, item in value.items():
            _immutable(key)
            _immutable(item)
    elif isinstance(value, tuple):
        for item in value:
            _immutable(item)
    else:
        _require(
            value is None or isinstance(value, (str, int, float, Enum, datetime)),
            "unexpected mutable input or output",
        )


def _fixture(count, *, distinct=False):
    as_of = datetime(2026, 1, 5, 12, tzinfo=timezone.utc)
    prefix = "SYN-EXTRA" if distinct else "SYN"
    underlyings = tuple(
        Underlying(f"{prefix}-{suffix}", currency)
        for suffix, currency in (("A", "USD"), ("B", "USD"), ("C", "EUR"))
    )
    markets = MappingProxyType(
        {
            underlying: RiskInputs(
                85.0 + 20.0 * index, 0.20 + 0.04 * index, 0.025, 0.007
            )
            for index, underlying in enumerate(underlyings)
        }
    )
    width = 3 if distinct else 2
    portfolio = Portfolio(
        tuple(
            Position(
                OptionContract(
                    symbol=f"{prefix}-OPTION-{index:0{width}d}",
                    underlying=underlyings[index % 3],
                    option_type=OptionType.CALL if index % 2 == 0 else OptionType.PUT,
                    strike=markets[underlyings[index % 3]].spot
                    * (0.82 + 0.006 * index if distinct else 0.86 + 0.04 * (index % 8)),
                    expiry=as_of
                    + timedelta(
                        days=45 + (7 * (index % 12) if distinct else 30 * (index % 4))
                    ),
                    exercise_style="european",
                    settlement_style="cash",
                    multiplier=10.0 if index % 2 == 0 else 100.0,
                    quote_currency=underlyings[index % 3].currency,
                    settlement_currency=underlyings[index % 3].currency,
                    premium_basis="per_unit" if index % 2 == 0 else "per_contract",
                ),
                contracts=float((1 + index % 5) * (-1 if index % 4 < 2 else 1)),
            )
            for index in range(count)
        )
    )
    shocks = (
        RiskScenario(
            spot_return=-0.08,
            volatility_shift=0.06,
            elapsed_years=1.0 / 365.0,
            rate_shift=-0.004,
            skew_shift=-0.03,
            curvature_shift=0.04,
        ),
        RiskScenario(
            spot_return=0.07,
            volatility_shift=-0.025,
            elapsed_years=2.0 / 365.0,
            rate_shift=0.006,
            skew_shift=0.02,
            curvature_shift=0.01,
        ),
    )
    scenarios = shocks if distinct else (RiskScenario(), *shocks)
    if distinct:
        keys = {
            (
                row.contract.underlying,
                row.contract.option_type,
                row.contract.strike,
                row.contract.expiry,
            )
            for row in portfolio.positions
        }
        _require(len(keys) == count, "economic contracts must be distinct")
    return portfolio, as_of, markets, scenarios, (0.20, 0.25, 0.30)


def _reports(portfolio, as_of, markets, scenarios, buckets):
    return tuple(
        scenario_portfolio(portfolio, as_of, markets, scenario, vol_buckets=buckets)
        for scenario in scenarios
    )


def _coordinates(position, as_of, market, scenario):
    maturity = year_fraction(as_of, position.contract.expiry) - scenario.elapsed_years
    spot = market.spot * (1.0 + scenario.spot_return)
    rate = market.rate + scenario.rate_shift
    strike = position.contract.strike
    # These fixtures have finite ratios and no carry/log-ratio cancellation.
    # Condition nearby ratios before taking logs, including smile coordinates.
    ratio = spot / strike
    money = np.log1p((spot - strike) / strike) if 0.5 <= ratio <= 2.0 else np.log(ratio)
    k = -float(money + (rate - market.dividend_yield) * maturity)
    return spot, maturity, rate, k


def _exposures(position, spot, greek):
    """Exact products of binary inputs, before any reporting-level rounding."""
    quantity = Fraction(position.contracts)
    units = quantity * Fraction(position.contract.multiplier)
    s = Fraction(spot)
    return {
        "value": units * Fraction(greek.price),
        "delta": units * s * Fraction(greek.delta),
        "gamma": units * s**2 * Fraction(greek.gamma),
        "vega": units * Fraction(greek.vega),
        "theta": units * Fraction(greek.theta),
        "rho": units * Fraction(greek.rho),
        "vanna": units * s * Fraction(greek.vanna),
        "volga": units * Fraction(greek.volga),
        "charm": units * s * Fraction(greek.charm),
        "speed": units * s**3 * Fraction(greek.speed),
        "color": units * s**2 * Fraction(greek.color),
        "gross_notional": abs(units) * s,
        "gross_contracts": abs(quantity),
    }


def _check_report(fixture, scenario, report, source_vols=None):
    portfolio, as_of, markets, _, buckets = fixture
    _immutable(report)
    _require(report.as_of == as_of, "valuation timestamp changed")
    _require(report.scenario == scenario, "scenario changed")
    _require(report.vol_buckets == buckets, "volatility buckets changed")
    _require(
        tuple(row.position for row in report.positions) == portfolio.positions,
        "position order or signed quantities changed",
    )
    groups = {
        name: {}
        for name in (
            "totals",
            "by_underlying",
            "by_expiry",
            "by_strike",
            "by_vol_bucket",
        )
    }
    for index, row in enumerate(report.positions):
        position = portfolio.positions[index]
        contract = position.contract
        market = markets[contract.underlying]
        spot, maturity, rate, k = _coordinates(position, as_of, market, scenario)
        source_vol = (
            float(market.volatility) if source_vols is None else source_vols[index]
        )
        volatility = source_vol + (
            scenario.volatility_shift
            + scenario.skew_shift * k
            + 0.5 * scenario.curvature_shift * k * k
        )
        greek = advanced_greeks(
            contract.option_type,
            spot,
            contract.strike,
            maturity,
            rate,
            volatility,
            market.dividend_yield,
        )
        _require(
            _canonical((row.spot, row.time_to_expiry, row.volatility, row.greeks))
            == _canonical((spot, maturity, volatility, greek)),
            "scalar repricing or exact Greeks changed",
        )
        terms = _exposures(position, spot, greek)
        expected = {name: float(value) for name, value in terms.items()}
        actual = {
            field.name: getattr(row.exposure, field.name)
            for field in fields(row.exposure)
        }
        _require(_canonical(actual) == _canonical(expected), "signed exposure changed")
        bucket = bisect_right(buckets, volatility)
        _require(row.vol_bucket == bucket, "volatility bucket assignment changed")
        currency = contract.quote_currency
        keys = (
            currency,
            contract.underlying,
            (currency, contract.expiry),
            (currency, contract.underlying, contract.strike),
            (currency, bucket),
        )
        for group, key in zip(groups.values(), keys, strict=True):
            if key not in group:
                group[key] = terms.copy()
            else:
                for name, value in terms.items():
                    group[key][name] += value
    for name, group in groups.items():
        # Net unrounded exact products independently at every reporting level.
        expected_group = {
            key: {field: float(value) for field, value in totals.items()}
            for key, totals in group.items()
        }
        actual_group = {
            key: {
                field.name: getattr(exposure, field.name) for field in fields(exposure)
            }
            for key, exposure in getattr(report, name).items()
        }
        _require(
            _canonical(actual_group) == _canonical(expected_group),
            f"ordered signed currency-safe {name} changed",
        )


def _check(fixture, reports):
    scenarios = fixture[3]
    _require(len(reports) == len(scenarios), "scenario count changed")
    for scenario, report in zip(scenarios, reports, strict=True):
        _check_report(fixture, scenario, report)
    return _digest(reports)


def _timed(workload):
    wall_start = perf_counter_ns()
    cpu_start = process_time_ns()
    result = workload()
    cpu_ns = process_time_ns() - cpu_start
    wall_ns = perf_counter_ns() - wall_start
    return result, {"wall_ns": wall_ns, "cpu_ns": cpu_ns}


def _measure(fixture):
    _immutable(fixture)
    input_digest = _digest(fixture)
    workload = partial(_reports, *fixture)
    result, first = _timed(workload)
    expected = _check(fixture, result)
    _require(_digest(fixture) == input_digest, "first call mutated its inputs")
    del result
    samples = []
    for _ in range(5):
        result, elapsed = _timed(workload)
        _immutable(fixture)
        _immutable(result)
        _require(_digest(fixture) == input_digest, "warm call mutated its inputs")
        _require(_digest(result) == expected, "ordered complete output changed")
        samples.append(elapsed)
        del result
    return {
        "positions": len(fixture[0].positions),
        "scenarios": len(fixture[3]),
        "position_scenarios": len(fixture[0].positions) * len(fixture[3]),
        "first_call": first,
        "warm_samples": samples,
        "checks": {
            "signed_currency_totals_and_groups": True,
            "scalar_greeks_exact": True,
            "immutable_inputs_and_outputs": True,
            "input_sha256": input_digest,
            "ordered_float_hex_output_sha256": expected,
        },
    }


class _StatefulSmile:
    def __init__(self):
        self.calls = []

    @staticmethod
    def value(index, k, maturity):
        return 0.23 + 0.001 * index + 0.02 * k + 0.01 * maturity

    def volatility(self, log_moneyness, time_to_expiry):
        self.calls.append((log_moneyness, time_to_expiry))
        return self.value(len(self.calls), log_moneyness, time_to_expiry)


def _source_controls(fixture):
    portfolio, as_of, markets, scenarios, buckets = fixture
    position = portfolio.positions[0]
    repeated = Portfolio(
        tuple(replace(position, contracts=quantity) for quantity in (1.0, -2.0, 3.0))
    )
    source = _StatefulSmile()
    underlying = position.contract.underlying
    market = replace(markets[underlying], volatility=source)
    source_markets = MappingProxyType({underlying: market})
    source_fixture = repeated, as_of, source_markets, scenarios, buckets
    static_inputs = repeated, as_of, scenarios, buckets
    original = _digest(static_inputs)
    expected_calls = []
    output = []
    # Repeated economic contracts must still query a stateful source in order,
    # once per position on each call, without prefetching or cross-call reuse.
    for scenario in (scenarios[1], scenarios[1], scenarios[2]):
        vols = []
        for row in repeated.positions:
            _, maturity, _, k = _coordinates(row, as_of, market, scenario)
            expected_calls.append((k, maturity))
            vols.append(source.value(len(expected_calls), k, maturity))
        report = scenario_portfolio(
            repeated, as_of, source_markets, scenario, vol_buckets=buckets
        )
        _require(
            _canonical(source.calls) == _canonical(expected_calls),
            "stateful source query count, order or coordinates changed",
        )
        _check_report(source_fixture, scenario, report, vols)
        _require(source_markets[underlying] is market, "market source was replaced")
        _require(market.volatility is source, "volatility source was replaced")
        _require(_digest(static_inputs) == original, "source call mutated inputs")
        output.append(report)
    _require(
        _digest(output[0]) != _digest(output[1]),
        "stateful source results were reused across calls",
    )

    # Exact netting must retain small quantities between large opposing lots,
    # while gross quantities and notionals remain positive.
    flat = Portfolio(
        tuple(
            replace(position, contracts=quantity)
            for quantity in (float(2**53), 1.0, -float(2**53), -1.0)
        )
    )
    flat_fixture = flat, as_of, markets, scenarios, buckets
    flat_before = _digest(flat_fixture)
    flat_digest = _check(flat_fixture, _reports(*flat_fixture))
    _require(_digest(flat_fixture) == flat_before, "netting call mutated inputs")

    # Deep-wing scalar behavior is checked through the same public API.
    deep = replace(position, contract=replace(position.contract, strike=1e-100))
    deep_fixture = Portfolio((deep,)), as_of, markets, scenarios, buckets
    deep_before = _digest(deep_fixture)
    deep_digest = _check(deep_fixture, _reports(*deep_fixture))
    _require(_digest(deep_fixture) == deep_before, "deep-wing call mutated inputs")

    # Preserve validation with a valid position before an invalid second one.
    expired = replace(position, contract=replace(position.contract, expiry=as_of))
    failures = (
        (
            Portfolio((position, expired)),
            markets,
            RiskScenario(),
            "remaining maturity",
        ),
        (repeated, markets, RiskScenario(volatility_shift=-1.0), "volatility"),
        (repeated, MappingProxyType({}), RiskScenario(), "missing risk inputs"),
    )
    for positions, inputs, scenario, message in failures:
        before = _digest((positions, inputs, scenario))
        try:
            scenario_portfolio(positions, as_of, inputs, scenario, vol_buckets=buckets)
        except InputValidationError as error:
            _require(message in str(error), "validation reason changed")
        else:
            raise ValueError("invalid input did not raise InputValidationError")
        _require(
            _digest((positions, inputs, scenario)) == before, "failure mutated input"
        )
    return {
        "stateful_smile_queries": len(expected_calls),
        "stateful_smile_ordered_float_hex_sha256": _digest(tuple(output)),
        "exact_netting_ordered_float_hex_sha256": flat_digest,
        "deep_wing_ordered_float_hex_sha256": deep_digest,
        "validation_failures": len(failures),
    }


def main():
    fixtures = {
        "portfolio_48_three_shocks": _fixture(48),
        "portfolio_96_distinct_two_shocks": _fixture(96, distinct=True),
        "small_portfolio_3_three_shocks": _fixture(3),
    }
    workloads = {name: _measure(fixture) for name, fixture in fixtures.items()}
    output = {
        "fixture": "synthetic-in-memory",
        "first_call_scope": "first invocation per workload, shared interpreter",
        "warm_samples": 5,
        "digest": "SHA-256 of ordered complete fields with float.hex values",
        "workloads": workloads,
        "source_and_validation_controls": _source_controls(
            fixtures["small_portfolio_3_three_shocks"]
        ),
    }
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
