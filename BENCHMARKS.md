# Pricing Performance

## Method

The benchmark prices the same 10,000 heterogeneous European calls in two ways:

1. a Python loop calling the validated scalar API once per contract; and
2. one NumPy-broadcasted call to the batch API.

Both paths include input validation and use identical spots, strikes, maturities,
rates, dividend yields, and volatilities. A correctness test compares every
batch result with its scalar counterpart before timing. Timings use
`pytest-benchmark`; they are evidence, not a hardware-independent performance
contract.

Reproduce the run with:

```bash
uv run pytest benchmarks/test_pricing_benchmarks.py --benchmark-only
```

## Reference run

On the development machine with CPython 3.13.5 and NumPy 2.5.1:

- Scalar loop mean: **2.072 seconds per 10,000 options**, approximately 4,825
  options/second.
- Vectorized mean: **1.644 milliseconds per 10,000 options**, approximately
  6.08 million options/second.
- Observed mean speedup: **about 1,261×**.

The large difference is expected: the scalar loop repeatedly pays Python call,
conversion, broadcasting, and validation overhead. The vectorized path
amortizes that overhead and moves the distribution calculations into compiled
NumPy/SciPy kernels. Results will vary by hardware and dependency version, so CI
does not enforce a fragile wall-clock threshold.
+
+## Scalar inversion
+
+From each locked checkout, run `PYTHONPATH=src .venv/bin/python /absolute/path/to/benchmarks/iv.py`
+using the same script from the newer tree. Compare the `checks` objects before
+timings. The synthetic report includes bid, midpoint and ask IVs, an invalid
+ask, two parity pairs and a sparse-fit refusal, not a completed calibration.
+
+| Workload | Base `87d2b71` p50 / p95 (ms) | Solve-local p50 / p95 (ms) |
+| --- | ---: | ---: |
+| Ten mixed spot solves | 123.217 / 169.865 | 3.825 / 5.132 |
+| Four-quote report | 57.268 / 63.630 | 5.081 / 13.743 |
+
+Intel i5-7360U, Python 3.13.5, NumPy 2.5.1, SciPy 1.18.0, one math thread.
+Two ABBA blocks of fresh processes; one untimed warmup then five warm samples
+per process. Nearest-rank quantiles pool 20 samples per arm. Inputs, imports
+and result checks are outside timing. The unchanged 10k vector-price control
+moved from 1.538 to 1.561 ms p50; these gains concern inversion, not batch
+pricing, provider latency or peak memory. A tight price residual alone does
+not establish accurate volatility when Vega is small.
+
+## Hedge market preparation
+
+`prepare_market` can evaluate whole rows in slabs on large grids. It keeps all
+Greek calculations and immutable outputs. The target is 32,768 cells per slab,
+not a memory ceiling: a single row can be wider. Below 262,144 cells, for
+fewer than four full row blocks, or outside the safe numerical/error-mode
+domain, the entire grid is priced together.
+
+Run `PYTHONPATH=src .venv/bin/python /absolute/path/to/benchmarks/hedge_grid.py`
+against both the changed checkout and `821d1db`, using the same driver and
+locked packages. Keep external tracing off. The script reports three warm
+samples and a separate allocation measurement. Repeat in ABBA order; compare
+only like workloads. Generation, correctness checks and tracing are outside
+timing. The policy control reuses one already prepared market.
+
+| Preparation (observations × paths) | Traced peak MB, base → adaptive | Warm p50 ms, base → adaptive |
+| --- | ---: | ---: |
+| 129 × 2,048 | 65.27 → 14.19 | 129.29 → 121.58 |
+| 67 × 1,003 | 16.61 → 16.61 | 28.61 → 30.46 |
+| 65 × 1,024 | 16.45 → 16.45 | 29.47 → 29.98 |
+
+Intel i5-7360U, Python 3.13.5, NumPy 2.5.1, SciPy 1.18.0, one math thread.
+The table uses five warm timings per process across two ABBA blocks, with
+the same inputs as the script. MB is decimal; traced allocations are not
+process RSS. Large-grid p95 worsened from 135 to 178 ms in that comparison.
+Repeating with seven warm calls gave 129.35 → 118.06 ms p50 and 184 → 128 ms
+p95, with the odd-width grid at 30.64 → 29.61 ms. The already prepared
+policy control also varied (16.21 → 18.13 ms, then 17.13 → 16.66 ms).
+Use this for the large-grid working-set reduction, not a latency guarantee
+or an end-to-end simulation speedup.
