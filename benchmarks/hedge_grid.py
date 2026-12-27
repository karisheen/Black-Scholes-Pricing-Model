"""Synthetic preparation and prepared-policy control.

Run from the project root: PYTHONPATH=src python benchmarks/hedge_grid.py
The first invocation is excluded; three wall samples and a separate traced
allocation peak exclude generation, correctness checks, and reference pricing.
"""

from __future__ import annotations

import json
import platform
import tracemalloc
from dataclasses import fields, is_dataclass
from functools import partial
from statistics import median
from time import perf_counter

import numpy as np
import scipy

from quant_pricing.black_scholes import value_and_greeks
from quant_pricing.hedge_paths import GBM_VERSION, GBMConfig, generate_gbm
from quant_pricing.hedging import (
    HedgeContract,
    HedgeCosts,
    HedgePolicy,
    prepare_market,
    simulate_hedge,
)


def same(actual, expected):
    """Compare every array, result field, and traced ledger observation."""
    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif is_dataclass(expected):
        for field in fields(expected):
            same(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(expected, tuple):
        for left, right in zip(actual, expected, strict=True):
            same(left, right)
    elif actual != expected:
        raise AssertionError("Result changed between invocations")


def measure(run, validate):
    if tracemalloc.is_tracing():
        raise RuntimeError(
            "Benchmark requires tracemalloc to be disabled before warmup; "
            "unset PYTHONTRACEMALLOC and omit -X tracemalloc."
        )
    reference = run()  # First invocation is deliberately outside all measurements.
    validate(reference)
    samples = []
    for _ in range(3):
        start = perf_counter()
        result = run()
        samples.append(perf_counter() - start)
        same(result, reference)
        del result
    tracemalloc.start()
    try:
        result = run()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    same(result, reference)
    return {
        "wall_seconds": samples,
        "median_seconds": median(samples),
        "peak_traced_bytes": peak,
        "correct": True,
    }


def check_market(contract, spots, market):
    same(market.contract, contract)
    np.testing.assert_array_equal(market.spots, spots)
    times = np.linspace(0.0, contract.maturity, spots.shape[0], dtype=np.float64)
    np.testing.assert_array_equal(market.times, times)
    expected = value_and_greeks(
        contract.kind,
        spots,
        contract.strike,
        (contract.maturity - times)[:, None],
        contract.rate,
        contract.model_volatility,
        contract.dividend_yield,
    )
    np.testing.assert_array_equal(market.marks, expected.price)
    np.testing.assert_array_equal(market.deltas, expected.greeks.delta)
    np.testing.assert_array_equal(
        market.marks[-1], np.maximum(spots[-1] - contract.strike, 0.0)
    )
    np.testing.assert_array_equal(
        market.deltas[-1],
        np.where(
            spots[-1] > contract.strike,
            1.0,
            np.where(spots[-1] == contract.strike, 0.5, 0.0),
        ),
    )
    for array in (market.spots, market.times, market.marks, market.deltas):
        if not np.all(np.isfinite(array)):
            raise AssertionError("Nonfinite prepared market")
        backing = array
        while isinstance(backing, np.ndarray):
            if backing.flags.writeable:
                raise AssertionError("Prepared market is writable")
            backing = backing.base
        if not isinstance(backing, bytes):
            raise AssertionError("Prepared market storage is not immutable")


def check_grid(results):
    for result in results:
        for field in fields(result):
            value = getattr(result, field.name)
            if isinstance(value, np.ndarray) and not np.all(np.isfinite(value)):
                raise AssertionError("Nonfinite policy result")
        np.testing.assert_allclose(
            result.final_pnl,
            (
                result.option_pnl
                + result.hedge_pnl
                + result.financing
                + result.dividends
                - result.fees
                - result.spread_cost
                - result.slippage_cost
            ),
            rtol=1e-11,
            atol=1e-9,
        )
        last = result.ledger[-1]
        if last.hedge_inventory != 0.0 or last.option_units != 0.0:
            raise AssertionError("Terminal positions were not liquidated")
        np.testing.assert_allclose(
            last.realized_pnl + last.unrealized_pnl,
            result.final_pnl[0],
            rtol=1e-11,
            atol=1e-9,
        )


def main():
    contract = HedgeContract(
        "call",
        103.0,
        0.25,
        0.24,
        rate=0.03,
        dividend_yield=0.008,
        quantity=-2.0,
        multiplier=10.0,
        initial_cash=250.0,
        initial_inventory=0.5,
    )
    reports = {}
    for rows, paths, seed in (
        (129, 2048, 73101),
        (67, 1003, 73102),
        (65, 1024, 73031),
    ):
        config = GBMConfig(100.0, 0.022, 0.27, 0.25, rows - 1, paths, seed)
        generated = generate_gbm(config)
        spots = np.frombuffer(generated.tobytes(), dtype=generated.dtype).reshape(
            generated.shape
        )
        del generated
        reports[f"prepare_{rows}x{paths}"] = {
            "shape": [rows, paths],
            "seed": seed,
            **measure(
                partial(prepare_market, contract, spots),
                partial(check_market, contract, spots),
            ),
        }

    # Control: all six simulations reuse one prepared market, without repricing.
    config = GBMConfig(100.0, 0.022, 0.27, 0.25, 24, 128, 73032)
    market = prepare_market(contract, generate_gbm(config))
    policies = (
        HedgePolicy("none"),
        HedgePolicy("periodic", every=3),
        HedgePolicy("threshold", threshold=0.75),
    )
    costs = (HedgeCosts(), HedgeCosts(2.0, 0.75, 0.5))

    def policy_grid():
        return tuple(
            simulate_hedge(contract, market, policy, cost, trace_path=0)
            for policy in policies
            for cost in costs
        )

    reports["prepared_policy_control"] = {
        "shape": [25, 128],
        "seed": config.seed,
        "policies": 3,
        "cost_models": 2,
        **measure(policy_grid, check_grid),
    }
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "generator": GBM_VERSION,
                "results": reports,
            },
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
