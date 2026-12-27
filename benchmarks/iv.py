"""Synthetic IV benchmarks: PYTHONPATH=src python /path/to/benchmarks/iv.py."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from math import isclose
from time import perf_counter_ns

from quant_pricing.black76 import price as forward_price
from quant_pricing.black_scholes import price
from quant_pricing.deribit_chain import replay_chain
from quant_pricing.implied_volatility import implied_volatility


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _markets():
    return tuple(
        (
            "call" if index % 2 == 0 else "put",
            90.0 + 2.5 * index,
            95.0 + 1.5 * index,
            0.12 + 0.07 * index,
            -0.005 + 0.004 * index,
            0.14 + 0.035 * index,
            0.008,
        )
        for index in range(10)
    )


def _solve(rows):
    return tuple(implied_volatility(*row) for row in rows)


def _check_iv(results, expected):
    if len(results) != 10 or not all(result.converged for result in results):
        raise ValueError("expected ten converged mixed call/put solves")
    if not all(
        isclose(result.volatility, volatility, rel_tol=0.0, abs_tol=1e-7)
        for result, volatility in zip(results, expected, strict=True)
    ):
        raise ValueError("recovered volatility differs from synthetic input")
    return {
        "successes": 10,
        "calls": 5,
        "puts": 5,
        "input_volatilities_recovered": True,
        "sha256": _digest([asdict(result) for result in results]),
    }


def _chain_lines():
    base = datetime(2026, 10, 1, tzinfo=timezone.utc)
    expiry = datetime(2026, 10, 30, 8, tzinfo=timezone.utc)
    maturity = (expiry - base).total_seconds() / (365.0 * 86400.0)
    exchange_ms = int(base.timestamp() * 1000)

    def snapshot(symbol, bid, ask):
        message = {
            "method": "subscription",
            "params": {
                "channel": f"book.{symbol}.raw",
                "data": {
                    "instrument_name": symbol,
                    "type": "snapshot",
                    "timestamp": exchange_ms,
                    "change_id": 1,
                    "bids": [["new", bid, 2.0]],
                    "asks": [["new", ask, 3.0]],
                },
            },
        }
        return (
            "2026-10-01T00:00:00Z " + json.dumps(message, separators=(",", ":")) + "\n"
        )

    lines = [snapshot("BTC_USDC-30OCT26", 99.99, 100.01)]
    for strike in (95, 105):
        for suffix, kind in (("C", "call"), ("P", "put")):
            premium = float(forward_price(kind, 100.0, strike, maturity, 1.0, 0.32))
            intrinsic = max(100.0 - strike if kind == "call" else strike - 100.0, 0.0)
            half_spread = min(0.01 * premium, 0.25 * (premium - intrinsic))
            bid, ask = premium - half_spread, premium + half_spread
            if strike == 105 and kind == "call":
                # Only this ask exceeds its no-arbitrage upper bound.
                ask = 101.0
            lines.append(snapshot(f"BTC_USDC-30OCT26-{strike}-{suffix}", bid, ask))
    lines.append('2026-10-01T00:00:02Z {"id":1,"result":[]}\n')
    return tuple(lines)


def _check_chain(report):
    checkpoints = report["checkpoints"]
    if len(checkpoints) != 1 or len(checkpoints[0]["expiries"]) != 1:
        raise ValueError("unexpected chain report dimensions")
    expiry = checkpoints[0]["expiries"][0]
    coverage = expiry["coverage"]["iv_successes"]
    if len(expiry["options"]) != 4 or coverage != {"bid": 4, "midpoint": 4, "ask": 3}:
        raise ValueError("unexpected four-quote three-side inversion coverage")
    failed = next(row for row in expiry["options"] if row["symbol"].endswith("-105-C"))
    if not failed["sides"]["ask"]["error"].startswith("NoArbitrageError:"):
        raise ValueError("expected an independently reported ask failure")
    if len(expiry["parity"]) != 2 or not all(
        pair["implied_forward"] is not None for pair in expiry["parity"]
    ):
        raise ValueError("expected two evaluated call/put parity pairs")
    if expiry["fit"] is not None or not expiry["fit_error"]:
        raise ValueError("expected an explicit sparse-chain fit diagnostic")
    return {
        "quotes": 4,
        "iv_successes": coverage,
        "ask_error": "NoArbitrageError",
        "parity_pairs": 2,
        "sparse_fit_error": expiry["fit_error"],
        "sha256": _digest(report),
    }


def _measure(workload, check):
    expected = check(workload())  # One warmup, including untimed validation.
    samples = []
    for _ in range(5):
        start = perf_counter_ns()
        result = workload()
        elapsed = perf_counter_ns() - start
        if check(result) != expected:
            raise ValueError("workload results changed between samples")
        samples.append(elapsed)
        del result
    return {"times_ns": samples, "checks": expected}


def main():
    markets = _markets()
    rows = tuple(
        (
            kind,
            float(price(kind, spot, strike, maturity, rate, volatility, dividend)),
            spot,
            strike,
            maturity,
            rate,
            dividend,
        )
        for kind, spot, strike, maturity, rate, volatility, dividend in markets
    )
    expected = tuple(market[5] for market in markets)
    chain = partial(
        replay_chain,
        _chain_lines(),
        ("30OCT26",),
        (95, 105),
        ("2026-10-01T00:00:00Z",),
        rate=0.0,
    )
    output = {
        "fixture": "synthetic-in-memory",
        "warmups": 1,
        "samples": 5,
        "workloads": {
            "scalar_iv_mixed_10": _measure(
                partial(_solve, rows), partial(_check_iv, expected=expected)
            ),
            "full_chain_three_side_report": _measure(chain, _check_chain),
        },
    }
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
