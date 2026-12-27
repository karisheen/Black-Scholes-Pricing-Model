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

## Carry precision comparison

This numerical-correction cost comparison uses published main
`f5fc3164979ed80e8e910fc9f82fe1bb3a3c9ec1` (A) and carry-precision revision
`5bdfe3dc494fafa2b5ce6cb4d24c16fb11a9c9f6` (B). It is separate from the historical
comparisons below, not an identical-output acceleration claim.

Both revisions ran the same public [`benchmarks/scenarios.py`](benchmarks/scenarios.py)
driver. From either locked checkout, one invocation is:

```bash
PYTHONPATH=src .venv/bin/python /absolute/path/to/B/benchmarks/scenarios.py
```

Reuse the ABBA shell loop under **Reproduce with one public driver** below,
setting `REFERENCE` to A, `OPTIMIZED` to B, and using a separate output directory.
Keep its one-thread environment, tracing off, and GC enabled. These measurements
used an Intel i5-7360U, Python 3.13.5, NumPy 2.5.1 and SciPy 1.18.0.
Two ABBA blocks give four fresh processes per arm, each excluding its first
invocation per workload and recording five warm calls. First invocations share
an interpreter; they are not process-startup measurements. Pool the 20 warm
samples per arm separately for each workload: nearest-rank wall p50/p95 use
sorted entries 10/19, while process-CPU medians average entries 10/11.
Fixture construction, imports and checks are outside timing.

| Public scenario workload | A warm p50 / p95 (ms) | B warm p50 / p95 (ms) | A → B CPU median (ms) |
| --- | ---: | ---: | ---: |
| 48 positions, three scenarios | 22.768 / 24.212 | 23.193 / 37.408 | 22.668 → 23.161 |
| 96 distinct contracts, two shocks | 28.265 / 28.722 | 29.371 / 30.436 | 28.204 → 29.290 |
| Three positions, three scenarios | 1.314 / 1.394 | 1.327 / 1.358 | 1.312 → 1.325 |

All three ordered input proofs match. Complete ordered-output proofs, including
binary float values, match for the 48-position and small portfolios, **not** the
96-contract portfolio. In its up-shock scenario, position index 43 (zero-based)
has 1–2 ULP changes in Rho, Vanna and Speed that propagate through exposure
groups. Each revision's scalar-Greek and aggregation checks still pass; matching
source/validation controls and two matching fixtures are not an all-input or
cross-platform exact-output proof. Compare the driver's `checks` and
`source_and_validation_controls` before interpreting timings; do not require or
claim equality for the known changed 96-contract output.

The initial adverse tails above remain part of the result. A **separate BAAB**
repeat used two fresh processes per arm and five warm samples per process,
again excluding first invocations. With ten observations per arm, nearest-rank
p95 is the maximum:

| Separate repeat | A warm p50 / p95 (ms) | B warm p50 / p95 (ms) |
| --- | ---: | ---: |
| 48 positions, three scenarios | 22.746 / 25.356 | 22.880 / 31.046 |
| 96 distinct contracts, two shocks | 28.620 / 41.049 | 29.658 / 37.779 |

These repeat samples are not pooled with the initial results. All recorded
swapout-counter deltas were zero; that is not an idle-host claim. Small,
process-clustered samples and variable tails do not establish a latency guarantee.

### Broadcast correction cost and portable path

Separate synthetic call-price microbenchmarks used the same initial ABBA
sampling protocol, not the scenario driver or the historical `pytest-benchmark`
protocol. Ordinary 10,000-lane inputs linearly span spot 60–140, strike 80–120,
maturity 1/365–2 and volatility 0.1–0.6, with rate 0.03 and yield 0.01.
The dense 512-lane fixture deliberately opposes log-moneyness and carry:
strike spans 70–150, alternating-sign log-moneyness magnitudes 0.015–0.18,
maturity 0.25–2, yield 0.005–0.025 and volatility 0.12–0.55. After rounding
spot to binary64, recompute `a = log1p((spot-strike)/strike)` and set
`rate = yield - a*(1-f)/maturity`, with `f` geometrically spanning
`1e-4`–`1e-2`. This cancellation density is synthetic, not a market-frequency
estimate.

| Call-price workload | A warm p50 / p95 (ms) | B warm p50 / p95 (ms) | A → B CPU median (ms) |
| --- | ---: | ---: | ---: |
| Ordinary 10,000-lane broadcast | 4.290 / 4.452 | 4.406 / 4.631 | 4.278 → 4.409 |
| Dense 512-lane cancellation | 0.636 / 0.693 | 4.081 / 4.217 | 0.636 → 4.085 |

Ordinary p50 increased **2.715%**; dense cancellation increased **541.857%**
(about 6.42×). An additional untimed profiling invocation observed Decimal
repair lanes increasing **1 → 100 of 512** in the dense case, versus **0 → 0**
for ordinary broadcast. These are observed Decimal calls mapped to repaired
lanes, not merely binary64 cancellation-mask estimates. Neither workload has
identical ordered outputs across A and B. The separate BAAB dense repeat
retained the cost: p50 **0.640 → 4.033 ms**, p95 **0.740 → 4.158 ms**.

Both arms used their native settings; only B used extended arithmetic.
A separate, unpaired, single-process B-only control forced the portable direct-Decimal
path instead: after one excluded invocation, 12 warm calls per workload gave
native → portable p50 **3.985 → 21.293 ms** for ordinary broadcast and
**4.059 → 23.175 ms** for dense cancellation. This isolates path cost on the
same host; it is neither another A/B comparison nor a measurement on different
hardware, and is not pooled into either table. Platforms lacking suitable
`longdouble` precision/range use that portable path; see
[carry precision policy](docs/numerics.md#carry-precision-and-drift-roots).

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
