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
uv run --group benchmark pytest benchmarks/test_pricing_benchmarks.py --benchmark-only
```

## Historical scalar/broadcast reference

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

## Corrected-reference scenario comparison

This comparison uses the merged, numerically corrected reference
`20acaace90e75614e5c7218f1a95969cf437b49a` (A) and optimized revision
`529d68594811dc3ecc06f6802763744d21f9f6ea` (B). It measures signed portfolio
scenarios, not a universal pricing speedup.
The public driver is [`benchmarks/scenarios.py`](benchmarks/scenarios.py);
its inputs are synthetic and in memory.

| Workload | A warm p50 / p95 (ms) | B warm p50 / p95 (ms) | A → B CPU median (ms) |
| --- | ---: | ---: | ---: |
| 48 positions, three scenarios | 170.559 / 241.561 | 22.698 / 23.587 | 170.227 → 22.620 |
| 96 distinct contracts, two shocks | 231.811 / 250.834 | 28.884 / 38.751 | 232.676 → 28.819 |
| Three positions, three scenarios | 11.151 / 11.360 | 1.346 / 1.511 | 11.102 → 1.343 |

The three-scenario workloads include an unchanged-market scenario and two
shocks. The measurements used an Intel i5-7360U, Python 3.13.5, NumPy 2.5.1,
SciPy 1.18.0, one math thread, and enabled garbage collection. Two ABBA blocks
give four fresh processes per side. Each process records a first invocation
per workload, excludes it from warm statistics, then records five warm calls.
The first invocation is not interpreter startup: the workloads share that
process. Wall p50/p95 are nearest-rank quantiles of the pooled 20 warm samples
per side; CPU figures are medians of the pooled process-CPU samples.

Input and complete ordered-output proofs matched exactly between sides,
including binary float values, signed currency-separated groups, and scalar
Greeks. Untimed controls cover stateful volatility-source call order, exact
netting, deep wings, validation, and immutable inputs/outputs. Fixtures, imports,
and correctness checks are outside timing. This is equality evidence for these
fixtures, not an all-input precision proof.

No host swapout-counter change was recorded across these measurement intervals.
That does not establish an otherwise idle host or eliminate scheduling, thermal,
or frequency effects. Twenty warm observations from four processes are a small,
clustered sample: nearest-rank p99 would be the maximum, not a dependable tail
latency estimate. Hardware and dependency changes can materially alter results.

### Reproduce with one public driver

Install each revision named above from its locked environment. Put the corrected
reference at `../corrected-reference`, then run this from revision B's checkout. Both
sides execute the same absolute driver path, while `PYTHONPATH=src` selects the
library in the working checkout. Keep tracing off and GC enabled.

```bash
OPTIMIZED="$PWD"
REFERENCE="$(cd ../corrected-reference && pwd)"
DRIVER="$OPTIMIZED/benchmarks/scenarios.py"
OUTPUT="$OPTIMIZED/scenario-samples"
mkdir -p "$OUTPUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run=0
for side in A B B A A B B A; do
  run=$((run + 1))
  checkout="$OPTIMIZED"
  if [ "$side" = A ]; then checkout="$REFERENCE"; fi
  (cd "$checkout" && PYTHONPATH=src .venv/bin/python "$DRIVER") \
    > "$OUTPUT/$run-$side.json"
done
```

Compare every workload's `checks` object and `source_and_validation_controls`
across all eight outputs before comparing timings. Pool only `warm_samples`
for each side; convert nanoseconds to milliseconds. For 20 sorted wall samples,
nearest-rank p50 and p95 are entries 10 and 19; the CPU median averages entries
10 and 11. Keep `first_call` separate.

### Separate corrected-reference controls

Separate measurements against the same corrected reference, not samples pooled
with the scenario table above, gave these warm wall p50 controls:

| Workload | Corrected reference → optimized (ms) |
| --- | ---: |
| Ten mixed spot IV solves | 57.989 → 8.597 |
| Four-quote bid/mid/ask report | 63.340 → 6.954 |
| 65 × 1,024 market preparation | 53.226 → 53.169 |
| Already-prepared hedge policy/cost grid | 14.713 → 14.966 |
| 129 × 2,048 market preparation, separate extra run | 180.174 → 178.334 |
| 67 × 1,003 market preparation, separate extra run | 51.217 → 49.868 |

The prepared policy/cost-grid control had a paired median gain of **−10.9% wall**
and **−1.4% CPU** (positive would favor the optimized side). Paired process-median
gains are not the percentage change between pooled p50s. Thus the inversion and
scenario improvements do not establish an array-kernel or end-to-end hedge
speedup. The quote report includes an invalid ask and sparse-fit refusal, not a
successful full calibration.

An isolated follow-up used nine warm calls per process over two ABBA blocks,
again excluding first invocations, with no pooling into either table above.
Warm p50 was **52.999 → 52.153 ms** for 65 × 1,024 preparation,
**14.787 → 14.785 ms** for the already-prepared policy/cost grid, and
**48.519 → 22.190 ms** for 128 scalar prices. The policy control's paired median
gain was **+0.4% wall** and **+0.8% CPU**, with individual pairs moving in both
directions. Together these controls do not support a reliable prepared-policy
acceleration claim.

In a separate correction-cost comparison, the pre-correction A arm was revision
`1f3d3e4`, not the corrected reference A above. Two ABBA blocks provided four
processes per side, with three warm repeats per process. Its warm p50 values
were **3.419 ms** for ten IV solves, **4.480 ms** for the four-quote report,
**31.343 ms** for 65 × 1,024 market preparation, and **89.344 ms** for the signed
48-position, three-scenario workload. Market preparation and portfolio scenarios
are distinct workloads. The pre-correction revision produced numerically
different outputs; these timings are historical context, not directly comparable
speed evidence for the corrected-reference comparison.

## Historical scalar inversion

From each locked checkout, run `PYTHONPATH=src .venv/bin/python /absolute/path/to/benchmarks/iv.py`
using the same script from the newer tree. Compare the `checks` objects before
timings. The synthetic report includes bid, midpoint and ask IVs, an invalid
ask, two parity pairs and a sparse-fit refusal, not a completed calibration.

| Workload | Base `87d2b71` p50 / p95 (ms) | Solve-local p50 / p95 (ms) |
| --- | ---: | ---: |
| Ten mixed spot solves | 123.217 / 169.865 | 3.825 / 5.132 |
| Four-quote report | 57.268 / 63.630 | 5.081 / 13.743 |

Intel i5-7360U, Python 3.13.5, NumPy 2.5.1, SciPy 1.18.0, one math thread.
Two ABBA blocks of fresh processes; one untimed warmup then five warm samples
per process. Nearest-rank quantiles pool 20 samples per arm. Inputs, imports
and result checks are outside timing. The unchanged 10k vector-price control
moved from 1.538 to 1.561 ms p50; these gains concern inversion, not batch
pricing, provider latency or peak memory. A tight price residual alone does
not establish accurate volatility when Vega is small.

## Hedge market preparation

The following is a historical slab-preparation comparison, separate from the
corrected-reference measurements above.

`prepare_market` can evaluate whole rows in slabs on large grids. It keeps all
Greek calculations and immutable outputs. The target is 32,768 cells per slab,
not a memory ceiling: a single row can be wider. Below 262,144 cells, for
fewer than four full row blocks, or outside the safe numerical/error-mode
domain, the entire grid is priced together.

Run `PYTHONPATH=src .venv/bin/python /absolute/path/to/benchmarks/hedge_grid.py`
against both the changed checkout and `821d1db`, using the same driver and
locked packages. Keep external tracing off. The script reports three warm
samples and a separate allocation measurement. Repeat in ABBA order; compare
only like workloads. Generation, correctness checks and tracing are outside
timing. The policy control reuses one already prepared market.

| Preparation (observations × paths) | Traced peak MB, base → adaptive | Warm p50 ms, base → adaptive |
| --- | ---: | ---: |
| 129 × 2,048 | 65.27 → 14.19 | 129.29 → 121.58 |
| 67 × 1,003 | 16.61 → 16.61 | 28.61 → 30.46 |
| 65 × 1,024 | 16.45 → 16.45 | 29.47 → 29.98 |

Intel i5-7360U, Python 3.13.5, NumPy 2.5.1, SciPy 1.18.0, one math thread.
The table uses five warm timings per process across two ABBA blocks, with
the same inputs as the script. MB is decimal; traced allocations are not
process RSS. Large-grid p95 worsened from 135 to 178 ms in that comparison.
Repeating with seven warm calls gave 129.35 → 118.06 ms p50 and 184 → 128 ms
p95, with the odd-width grid at 30.64 → 29.61 ms. The already prepared
policy control also varied (16.21 → 18.13 ms, then 17.13 → 16.66 ms).
Use this for the large-grid working-set reduction, not a latency guarantee
or an end-to-end simulation speedup.
