# Numerical policy

The public spot and Black-76 kernels use binary64 arithmetic. Accuracy budgets
below belong to specified public test cases, not every finite input. Decimal
inputs are converted to binary64; a longer decimal quote does not make the API
an arbitrary-precision solver. Mathematical prices, quote precision, numerical
error, and model risk are separate concerns.

## Price geometry and intentional corrections

Write $A=Se^{-qT}$, $B=Ke^{-rT}$, $x=\log(S/K)+(r-q)T$, and
$w=\sigma\sqrt{T}$ for spot BSM. Black-76 instead uses $A=DF$, $B=DK$,
$x=\log(F/K)$, with the supplied positive discount factor $D$ unchanged.
In either case $d_1=x/w+w/2$ and $d_2=x/w-w/2$ when $w>0$.
Call bounds are $\max(A-B,0)\le C\le A$; put bounds are
$\max(B-A,0)\le P\le B$. At positive maturity the upper bound is the
infinite-volatility limit, not a finite IV quote.

Bounds use stable forms of these exact identities, not subtraction of rounded
asset logs. Unit discounts preserve original monetary inputs; equal spot carry
discounts the original intrinsic difference, and unequal carry uses
`expm1` with the conditioned $x$. Black-76 multiplies the supplied $D$ directly.
Prices, combined valuation, and solve-local IV use the same monetary bounds.
Exponent-sensitive spot discounts receive isolated higher-precision
re-evaluation from original inputs. Rare Black-76 products rounded to the
largest float are checked as exact binary products, including the inactive
discounted leg, so an above-range product cannot hide behind rounding.
These are stable binary64 bounds, not generally exact real-valued outputs.
See [`test_monetary_bounds.py`](../tests/test_monetary_bounds.py).

- Close ratios use `log1p` on the original asset/strike difference, not the
  difference of rounded asset logs. Opposing log-ratio and carry cancellation
  receives a width-independent precision repair described below. Equal and
  adjacent rates must not erase narrow forward distance or turn a nonzero
  density into an ATM one.
- Prices use discounted intrinsic plus normalized OTM time value. With
  $m=|x|/w$ and $t=w/2$, well-separated tails use a Mills-ratio
  continued-fraction divided difference with 48 iterations, independent of
  the other lanes in a broadcast. It blends with the central representation
  over $4\le m-t\le5$ and is used alone beyond five, avoiding cancellation
  in either a Mills-ratio subtraction or $1-mR(m)$. Small widths use an odd
  expansion through degree 17, blended into separated scaled normal terms
  over $0.1\le t\le0.2$. These overlapping handoffs reduce discrete rounding
  jumps between equivalent formulas. The geometric monetary scale is multiplied
  separately when representable, with log scaling only when an intermediate would underflow
  or overflow. Complementary normal distances between five and six blend
  into a direct-upper-bound formula to reduce rounding jumps at the handoff.
  When both distances are at least six, prices only subtract the two scaled
  normal tails from the direct discounted upper bound. This avoids
  geometric-scale rounding above that bound and overflowing intermediate
  asset products. Adjacent widths and transitions between these formulas
  have dedicated regressions.
- Density-based Greeks combine scales before rounding. Tail probabilities
  receive scaled log-CDF repairs, including small put Delta without subtracting
  a rounded CDF from one. Theta preserves a small discounted carry leg in deep
  ITM cases and conditions close opposing carry legs separately. Higher risks
  retain polynomial factors before a tiny density is rounded away.
- At equal original asset and strike, tiny carry and positive subnormal widths
  are scaled before multiplication, transferring an offset into the monetary
  log scale. Thus underflowed $(r-q)T$ or a coarsely rounded width need not erase
  a representable spot premium or deterministic intrinsic. For positive ATM
  widths below $2^{-768}$, an exact power-of-two transfer precedes the small
  product, with the inverse transfer after monetary scaling. Black-76 retains
  the supplied $D$. This covers normal and subnormal widths on both sides of
  the tiny-product handoffs without moving the discontinuity to larger widths
  in the tested cases. A computed zero width stays deterministic: scaling never
  revives its positive-volatility premium, and higher risks still reject it.
  See [`test_width_seam.py`](../tests/test_width_seam.py) and
  [`test_risk_extremes.py`](../tests/test_risk_extremes.py).

### Carry precision and drift roots

For opposing $a=\log(S/K)$ and $c=(r-q)T$, define
$f=|a+c|/\max(|a|,|c|)$. The observed engineering model $4u/f$, with
$u=2^{-p}$ for $p$ significand bits, targets estimated relative forward-distance
error $2^{-50}$. It is not a rigorous bound: ratio conditioning, logarithm/libm
accuracy, and rounding affect the operand errors. Selection is independent of
volatility and other broadcast lanes, not an allowance proportional to $1/w$.

Binary64 uses cutoff $f=0.5$. Below it, original inputs are recomputed with
extended logarithms only when `longdouble` supplies at least 64 significand
bits and enough exponent range for binary64 input ratios and carry products;
otherwise they go directly to Decimal. The extended-to-Decimal cutoff is
$\max(2^{52-p},2\cdot10^{-4})$. At each cutoff $b$, an overlap
$b/2<f<b$ blends finer and coarser results with coarse weight $2f/b-1$;
at or below $b/2$ only the finer result remains. This preserves the former
$f\le10^{-4}$ fully Decimal region and avoids abrupt precision handoffs.

Decimal recomputes from exact binary inputs, not rounded logs or carry.
A residual exceeding $2^{-40}\max(1,|a|,|c|)$ selects 34 digits; severe or
unknown residuals use 100. This guard accounts for ratio/log conditioning as
well as carry cancellation. Precision, rounding, exponent limits, traps, and
flags are isolated from the caller's Decimal context.

A separately ill-conditioned subtraction occurs near $d_1=0$ or $d_2=0$,
even after $x$ is accurate. Selected near-root and tiny-width cases recompute
both terms from the original inputs: the dyadic drift
$(r-q\pm\sigma^2/2)T$ is combined exactly before a 100-digit log-ratio and
width calculation. This retains a subnormal dividend surviving an exact drift
cancellation, including its sign in Vanna and Volga. Equal-asset repairs extend
through $\min(|d_1|,|d_2|)\le w/4$: moderate cancellation above $w2^{-8}$
uses eligible extended arithmetic for $10^{-100}\le w\le10^{100}$; severe
cancellation or unavailable extended precision retains the exact-dyadic path.
At $S=K$, higher risks use $H=d_1/2$ rather than cancelling drift again in
Charm and Color. Unequal-asset Charm also conditions the drift-root
subtraction instead of losing the adjacent-asset contribution.
See [`test_drift_precision.py`](../tests/test_drift_precision.py) and
[`test_risk_extremes.py`](../tests/test_risk_extremes.py). These are local
repairs, not arbitrary-precision public outputs or an all-domain guarantee.

### Optimized scalar evaluation

The scalar paths remove broadcast masks, temporary arrays, and repeated setup,
not the conditioning above. Eligible scalar forward distances still use `log1p`
for close ratios; opposing carry cancellation uses the same precision ladder.
Eligible scalar prices retain the degree-17 expansion, 48-step continued
fraction, overlap blends, and operation order of the normalized array formulas.
Extreme scales, zero widths, and the direct-upper-bound transition retain the
full kernel. NumPy exponential functions and intrinsic signed-zero conventions
are retained rather than replaced with a different approximation.

For ordinary built-in float inputs, `value_and_greeks` can evaluate price and
first Greeks without repeated broadcast setup. Its admission checks exclude
expiry, zero width, extreme scales and tails, close same-sign carry rates that
need conditioned Theta, and nondefault diagnostic modes. Higher risks still use
their scaled-density formulas. Outside these domains the full validated paths
remain in use. Where validation is shared instead, it is restricted to stable
inputs and diagnostic modes that cannot invoke warning/callback mutation
between price and Greek evaluation. Observable modes retain separate calls.

These optimizations do not change public scalar/array shapes, Greek units,
boundary conventions, validation, or IV termination rules. Exact equality in
the benchmark fixtures is narrower evidence than all-domain or cross-platform
bitwise equivalence.

The conditioned formulas intentionally correct prices, bounds, Greeks, IV
decisions, and downstream hedges or limits affected by lost carry, tail underflow,
or cancellation. They
are not a promise of bitwise agreement with older arithmetic or across platforms.
They also cannot recover information already lost when inputs were rounded.

The normalization and call/put time-value symmetries follow
[Jäckel, *Let's be rational*, §2, equations (2.1)–(2.6)](http://www.jaeckel.org/LetsBeRational.pdf).
The Mills-ratio representation and small-width expansion are motivated by
[§6, especially (6.10)–(6.14)](http://www.jaeckel.org/LetsBeRational.pdf).
This is not Jäckel's complete four-region implementation or his rational/Householder
IV algorithm, and does not inherit its iteration or precision claims. Special
functions are supplied by SciPy: [`log_ndtr`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_ndtr.html)
is the logarithmic normal CDF, and [`erfcx`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.erfcx.html)
is the scaled complementary error function, avoiding a separately underflowed
`erfc` multiplied by an overflowing exponential.

## Greeks, units, and calendar signs

These are fixed-input spot BSM partials, not smile-adjusted total derivatives.
Black-76's public module exposes price, bounds, and IV, not these spot Greeks.
Let $a=e^{-qT}$, $p=\phi(d_1)$, $s=+1$ for calls and $-1$ for puts, and
$H=(r-q)T/w-d_2/2$. At strictly positive maturity and volatility:

| Risk | Analytic definition and value |
| --- | --- |
| Delta | $V_S=s a\Phi(s d_1)$ |
| Gamma | $V_{SS}=a p/(S w)$ |
| Vega | $V_\sigma=A p\sqrt{T}$ |
| Theta | $-V_T=-A p\sigma/(2\sqrt{T})+s[qA\Phi(s d_1)-rB\Phi(s d_2)]$ |
| Rho | $V_r=sTB\Phi(s d_2)$ |
| Vanna | $V_{S\sigma}=-a p d_2/\sigma$ |
| Volga (Vomma) | $V_{\sigma\sigma}=\mathrm{Vega}\cdot d_1d_2/\sigma$ |
| Charm | $-\partial_T\Delta=q\Delta-a pH/T$ |
| Speed | $\partial_S\Gamma=-\Gamma(1+d_1/w)/S$ |
| Color | $-\partial_T\Gamma=\Gamma[q+1/(2T)+d_1H/T]$ |

Vega and Rho are per absolute decimal volatility/rate; divide by 100 for a
one-percentage-point change. Volga is per squared absolute volatility, Vanna
per spot and absolute volatility. Theta, Charm, and Color are per calendar
year; advancing calendar time decreases remaining $T$. Spot derivatives carry
one additional inverse spot unit per differentiation. There is no automatic
percent or daily conversion.

For $S=K$, $r=q=0$, $d_1=w/2$ and $d_2=-w/2$:

$$
\Theta=-\frac{S\phi(w/2)\sigma}{2\sqrt T}<0,\qquad
\mathrm{Charm}=-\frac{\phi(w/2)\sigma}{4\sqrt T}<0,\qquad
\mathrm{Color}=\Gamma\left(\frac1{2T}+\frac{\sigma^2}{8}\right)>0.
$$

Speed and Volga are negative there, not absolute magnitudes. These are local
analytic signs, not universal signs for arbitrary carry and moneyness. See
[`test_call_put_higher_risk_parity_and_calendar_signs`](../tests/test_risk.py)
and the independent calendar finite differences in
[`test_conditioned_risk.py`](../tests/test_conditioned_risk.py).

## Deterministic, expiry, and range boundaries

- Spot expiry price is the binary intrinsic payoff. Delta is 1/0 for an
  exercised/unexercised call and −1/0 for a put, with +0.5/−0.5 at equality.
  Gamma, Vega, Theta, and Rho are zero by operational convention.
- At positive $T$ and zero computed $w$, spot price is discounted deterministic
  intrinsic. With exercise weight $u$ (call 0, 0.5, 1; put −1, −0.5, 0),
  Delta is $au$, Theta is $u(qA-rB)$, and Rho is $uTB$; Gamma and Vega are zero
  by convention, not claims about all one-sided volatility limits at the kink.
  Equal rates use the original spot/strike ordering. Equal spot and strike with
  distinct rates use the carry sign, not a midpoint. For unequal spot/strike
  and unequal rates, a small log-space equality tolerance remains for the
  deterministic exercise boundary.
- Black-76 returns discounted forward intrinsic at zero time or zero width,
  including at $T=0$ with $D\ne1$. $D>1$ is valid. It never constructs
  $-\log(D)/T$; even extremely small $T$ need not cause rate-mapping overflow.
- `d1_d2` rejects literal zero maturity or volatility. `advanced_greeks` rejects
  nonpositive maturity/volatility, computed zero width, and unsupported numeric
  range or nonfinite risk results. Portfolio risk therefore cannot cross expiry
  or substitute deterministic higher derivatives.
- Pricing rejects nonfinite inputs, nonpositive spot/forward/strike/discount,
  negative maturity/volatility, incompatible shapes, and unsupported discount
  exponents or discounted assets. A representable price does not imply every
  Greek is representable. A discount factor that underflows in isolation need
  not destroy a representable final monetary amount; conversely, both
  discounted assets must fit even when the requested option price would fit.
  Near the largest float, finite headroom and complementary-tail arithmetic
  avoid overflowing an otherwise representable price. Final monetary
  underflow can still produce zero; subnormal results do not carry a uniform
  relative-error guarantee.

Near-limit risk repairs distinguish tested finite, exact-maximum, and
above-range products using original monetary factors, but still use rounded
normal probabilities. They do not certify exact mathematical representability.
For example, let $M_{\max}$ be the largest binary64 float and take a call with
$S=K=M_{\max}/4$, $T=8$, $r=0$, $\sigma=0.25$, and
`q = nextafter(-0.03125, -infinity)`. Binary64 $\Phi(d_2)=0.5$ gives returned
Rho $M_{\max}$, while the exact-input mathematical Rho is about
$0.564\cdot\mathrm{ulp}(M_{\max})$ above it. CDF rounding can therefore move Rho
across the representability boundary within one ULP. Higher-risk validation
rejects nonfinite computed risks, not every mathematically out-of-range risk
whose computed value is finite. See
[`test_risk_extremes.py`](../tests/test_risk_extremes.py) and
[IV and monetary limits](../BENCHMARKS.md#iv-and-monetary-limits).

## IV, Vega, and observable errors

Spot IV uses safeguarded Newton steps inside an expanding bracket, otherwise
bisection; Black-76 uses bisection. Both cap expansion at `max_volatility`.
The monetary scale $M$ includes the upper bound and absolute target, with a
smallest-subnormal floor (spot also explicitly includes the lower bound).
Effective price tolerance $\tau$ is `relative_price_tolerance` times $M$
(default $10^{-12}M$), plus spot's absolute `price_tolerance` (default zero).
The financial bound allowance $\beta=32\cdot\mathrm{ulp}(M)$ is separate.

Exit priority matters:

1. Invalid inputs and controls are rejected before endpoint success.
   Out-of-bound quotes beyond $\beta$ are arbitrage errors even under loose
   convergence tolerances, including when a bound subtraction overflows.
   Nonfinite bounds or the lower residual cannot certify a solve.
2. Equal lower and upper bounds return `lower_bound`. Otherwise, a target at
   or above the upper bound requires infinite volatility. A nonfinite
   effective price tolerance is rejected before further convergence exits.
3. A target within $\beta$ below the upper bound requires infinite volatility
   if it is more than $\beta$ above the lower bound. A loose $\tau$ cannot
   override this. If both financial allowances overlap and the target is
   strictly below the distinct upper bound, lower-bound admission wins.
4. A remaining target within $\max(\tau,\beta)$ of the lower bound returns
   zero IV with `lower_bound`.
5. Expansion stops at an endpoint satisfying the price tolerance, a positive
   residual, or the cap. A qualifying endpoint returns `price_residual`,
   including a slightly negative residual at the cap. Without qualification,
   a negative cap residual is a bracketing failure, not a width success.
6. Iteration tests price residual before a width exit. Last evaluated
   candidates retain their price/width success opportunities before iteration
   exhaustion is reported.

A `volatility_bracket` result certifies finite binary64 endpoints $l,h$ and
residuals $R_l,R_h$, with $0\le l\le\sigma\le h\le$ `max_volatility`,
$R_l\le0\le R_h$, and $h-l\le$ `volatility_tolerance`. Merely reaching the cap
or exhausting iterations cannot create this certificate. It need not satisfy
the price tolerance. `lower_bound` is a boundary-admission result, while
`price_residual` certifies $|V-\mathrm{target}|\le\tau$; neither promises a
signed narrow bracket.

These signs belong to rounded model evaluations, not an arbitrary-precision
root enclosure. At tiny tolerances, the reported interval can exclude the
mathematical root even when its binary64 sign and width checks pass. Local
price reversals and rounded plateaus further preclude a global strict
monotonicity claim. Residual is model minus target in original monetary units,
including Black-76 PV units; normalized residual divides by $M$.
`InputValidationError`, `NoArbitrageError`, and `ImpliedVolatilityError`
distinguish invalid controls, out-of-bound quotes, and infinite-volatility,
bracketing, or convergence failures. See
[`test_iv_termination.py`](../tests/test_iv_termination.py),
[`test_monetary_bounds.py`](../tests/test_monetary_bounds.py), and
[IV and monetary limits](../BENCHMARKS.md#iv-and-monetary-limits).

Locally, $|\delta\sigma|\approx|\delta V|/\mathrm{Vega}$, so a small
monetary residual is not a volatility accuracy certificate. In
[`test_low_vega_price_tolerance_does_not_certify_volatility`](../tests/test_iv_reference.py),
$T=0.25$, $\sigma=0.251337$, and OTM asset/strike 50/100 (reversed for puts)
make volatilities displaced by $10^{-4}$ indistinguishable within $10^{-10}M$.
The same file shows an ATM $T=10^{-8}$ premium below half a cent: cent rounding
turns it into zero and the lower-bound IV result, not the original 0.73.
Near the upper bound, loss of price distance to the bound likewise limits IV
information; see [Jäckel §6, equation (6.18)](http://www.jaeckel.org/LetsBeRational.pdf).

NumPy arithmetic and SciPy special-function reporting are separate. Public
regressions cover NumPy `ignore`, `warn`, `raise`, underflow callbacks (`call`),
and logging (`log`), and SciPy underflow `ignore`, `warn`, and `raise`.
See [SciPy `errstate`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.errstate.html).
Solve-local reuse is disabled outside its conservative domain or with nondefault
NumPy settings/observable SciPy underflow. Direct discount-product and CDF events
remain observable. Theta can recover a finite carry leg after the direct
rate-times-discounted-asset product has reported overflow, but only when an
interior CDF probability rescales it. Saturated infinities and `inf * 0`
diagnostics remain; this does not suppress unrelated Greek overflow.
Rho likewise repairs lost $KT$, discount, and probability products only after
their direct overflow, underflow, or invalid events have been observable.
Original monetary/time factors recover selected finite and subnormal results;
near-maximum re-evaluation uses the computed CDF weight and retains true
overflow relative to that weight. Deterministic Rho includes its exercise
weight in this scaling. The CDF limitation above still applies.
See [`test_risk_extremes.py`](../tests/test_risk_extremes.py).

`d1_d2` reports the rate/time and yield/time underflows before constructing
its width. Its callback regression mutates the volatility array during that
reporting and requires the subsequent terms to use the changed value; it
observes four underflow callbacks for that fixture, not a universal event count.
Internal limiting arithmetic suppresses selected intermediate events, so not
every underflow emits a warning. Explicit raise modes can interrupt before a
repair, even for an otherwise representable result, with `FloatingPointError`
or `SpecialFunctionError`. Price/bracket exits need not evaluate unused Greeks.

## Signed portfolios, P&L, and limits

A position scales per-unit Greeks by signed contracts times the multiplier.
`Exposure` further scales Delta/Vanna/Charm by spot, Gamma/Color by spot squared,
and Speed by spot cubed. Thus its Delta and Gamma are currency sensitivities to
fractional spot changes; the Gamma P&L term still needs one half. Other Greeks
retain the units above. Gross contracts and notional use absolute quantities,
not net contracts, premiums, or Delta. Currencies never offset.

Each row resolves its own volatility source before aggregation; equal contracts
are not merged before source calls. Exact rational products and sums of the
resolved factors are rounded only at the requested reporting level. Integral
inputs, including supported NumPy integer scalars, retain their integer values
without conversion through binary64; supplied `Fraction` values remain exact.
Floating-point inputs retain their resolved binary values.

The optimized portfolio path represents ordinary binary products as an integer
numerator and a power-of-two denominator. It multiplies integers, aligns
denominator exponents for signed sums, and rounds the exact ratio only at the
requested reporting level; neither large integer is first converted to float.
This avoids repeated rational normalization without replacing exact netting
with floating-point summation. Supported non-binary values retain the `Fraction`
path, including groups mixing rational and binary rows. A one-row group can
reuse its already rounded exposure because it has the same exact terms. Gross
columns remain nonnegative and unnetted, currency groups remain separate, and
position/source order is unchanged. No volatility-source caching or merging of
equal contracts precedes source resolution. P&L's exact products and residual
semantics remain unchanged.

This preserves a unit residual in quantities $(2^{54},1,-2^{54})$, avoids phantom
risk in $(1,2,-3)$ and integral counts $(2^{53},1,-(2^{53}+1))$, and retains fees
when equal marks and executions cancel. Position limits use the same exact
signed summation before rounding.
It does not make the underlying model Greeks exact, and totals need not equal a
naive sum of already rounded row displays. Individual nonfinite row exposures are
rejected; an unrepresentable aggregate, including gross exposure, can be infinite.

P&L uses opening fixed-vol Delta, Gamma, and Vega with realized input changes.
Its `theta` component is diffusion-only $-\sigma^2S^2\Gamma\cdot dt/2$ times
signed units; `carry` contains the rest of opening calendar Theta plus supplied
signed carry cash. Trades are end-marked value plus signed execution cash and
fees. Total is final minus initial value plus execution and carry cash. Products,
netting, and the explicit residual are formed before final rounding; separately
rounded displayed fields need not reconcile bit for bit. The residual includes
rate changes, higher orders, interactions, and approximation error, not alpha.

Position limits apply absolute net contracts per exact contract; notional limits
are gross. Delta/Gamma/Vega limits apply absolute net currency exposures. Equality
is within limit. Small signed residuals must remain actionable even after large
offsets; [`test_risk_netting.py`](../tests/test_risk_netting.py) covers permutations,
all reporting groups, currency separation, scenario source calls, executions,
P&L components, and overflowing partial sums against Decimal arithmetic.

## Public error budgets and reproduction

These are assertions visible in the public tests, not newly measured maxima or
an all-domain precision certification. References convert binary inputs exactly.
For a reference $y$, `ulp(float(y))` budgets final binary rounding, including
subnormal results; it is not an absolute unit-sized floor.

| Public test | Example coverage and asserted budget |
| --- | --- |
| [`test_black_geometry.py`](../tests/test_black_geometry.py), `test_prices_match_independent_decimal_geometry` | Spot/forward calls and puts at scales $e^{\pm512}$, tails, and adjacent widths at 0.02; independent 110-digit normal integrals/asymptotics. Absolute error $\le10^{-10}\lvert y\rvert+8\cdot\mathrm{ulp}(\mathrm{float}(y))$. |
| [`test_carry_geometry.py`](../tests/test_carry_geometry.py) | Exact-input tail prices, seeded carry cancellation, adjacent rates across precision handoffs at monetary scales $2^{-700},1,2^{700}$, scalar/true-broadcast isolation, native and forced-portable precision, and hostile Decimal contexts. Price error $\le2\cdot10^{-11}\lvert y\rvert+8\cdot\mathrm{ulp}(\mathrm{float}(y))$; standardized terms use $2^{-50}\lvert y\rvert+2\cdot\mathrm{ulp}(\mathrm{float}(y))$. Adjacent-price increments allow $2\cdot10^{-11}\lvert y_{\rm next}\rvert+16\cdot\mathrm{ulp}(V_{\rm next})$. |
| Same carry-geometry tests, boundary and root cases | Independent small-width limits cover subnormal carry/width, computed-zero and expiry lanes, deeply underflowed deterministic carry, and direct Black-76 $D=1.25$. Adjacent-volatility drift roots and exact dyadic roots check signs and nonzero Vanna/Volga/Charm with the strict price-sized budget, not a summand-scale floor. Discounted parity and adjacent-rate put monotonicity provide separate economic controls. |
| [`test_conditioned_risk.py`](../tests/test_conditioned_risk.py) | Adjacent spots around 256, $T=2^{-32}$, $\sigma=2^{-37}/6$, density distances near ±6/±12; equal/opposing carry, ordinary markets, and $\sigma=10^{-180}$. Prices now use $2\cdot10^{-11}\lvert y\rvert+8\cdot\mathrm{ulp}(\mathrm{float}(y))$; standardized terms and first/higher Greeks retain $10^{-10}$ times reference scale plus 8 ULPs. Higher references use independently refined eighth-order finite differences of high-precision first partials, with calendar minus signs. |
| Same conditioned-risk tests, Theta | Scale is $\max(\lvert\Theta\rvert,\lvert\Theta_{\rm diffusion}\rvert+\lvert rV\rvert+\lvert(q-r)A\Phi(sd_1)\rvert)$, not two large cancelling carry legs. At equal carry and tiny width, this prevents a large monetary floor from hiding lost Theta. |
| [`test_risk_netting.py`](../tests/test_risk_netting.py), `test_higher_risk_zero_neighbors_keep_their_summand_scale` | Adjacent spots around Speed/Charm zeros: $5\cdot10^{-11}\lvert y\rvert+64\epsilon L+8\cdot\mathrm{ulp}(\mathrm{float}(y))$, where $L$ is the sum of absolute analytic summands and $\epsilon=2^{-52}$. Relative error alone is inappropriate at a cancellation zero. |
| [`test_tail_scaling.py`](../tests/test_tail_scaling.py), `test_scaled_normal_tails_reach_all_first_order_consumers` | Normal distances 37.8, 40, 43.75 with large asset or discount scales; price and all first Greeks against independent Decimal continued fractions, relative tolerance $2\cdot10^{-11}$ and absolute tolerance $8\cdot\mathrm{ulp}(0)$. |
| [`test_iv_reference.py`](../tests/test_iv_reference.py), `test_independent_call_put_iv_and_arbitrage` | Independent 70-digit prices across monetary scales and negative carry; repricing budget $(10^{-13}+3\cdot10^{-14})$ times the reference upper bound, and fixture-specific absolute IV tolerance $2\cdot10^{-9}$. |

The carry-geometry adjacent-price allowance above is one-sided and local to
its published fixtures: it tolerates small reversals, not just forward
increments. It is neither a global monotonicity budget nor a universal bound
on reversals. The stricter ordered tiny-ATM fixtures in
[`test_width_seam.py`](../tests/test_width_seam.py) do not establish ordering
for every finite input. New bounds, termination, drift, and risk controls in
[`test_monetary_bounds.py`](../tests/test_monetary_bounds.py),
[`test_iv_termination.py`](../tests/test_iv_termination.py),
[`test_drift_precision.py`](../tests/test_drift_precision.py), and
[`test_risk_extremes.py`](../tests/test_risk_extremes.py) supplement, rather than
relax, the published budgets.

The strict price budget has no unit-sized absolute floor, inverse-width
allowance, or Greek summand-scale relaxation; an exact zero reference requires
zero when no nonzero scale is supplied. The independent Decimal oracle starts
at 110 digits (460 for extremely small volatility), then increases precision
for bounded tail distances to cover both alternating normal-integral
cancellation and the small complementary tail. Geometry is recomputed at that
precision. These reference digits are distinct from the production 34/100-digit
repair policy.

From the repository root, focused reproductions are:

```bash
uv run pytest -q tests/test_carry_geometry.py
uv run pytest -q tests/test_conditioned_risk.py -k regular-calendar-signs
uv run pytest -q tests/test_black_geometry.py -k prices_match_independent_decimal_geometry
uv run pytest -q tests/test_risk_netting.py -k higher_risk_zero_neighbors
uv run pytest -q tests/test_iv_reference.py -k low_vega
```

The referenced files retain the full fixture matrices and budgets. Agreement of
scalar/broadcast prices or IV round trips is useful consistency evidence, but
not a substitute for these independent references. Finite differences themselves
need a step and precision budget; they do not certify behavior at expiry or a kink.

## Benchmark provenance

[`BENCHMARKS.md`](../BENCHMARKS.md#corrected-reference-scenario-comparison)
records a historical comparison of corrected reference
`20acaace90e75614e5c7218f1a95969cf437b49a` with the optimized checkout identified
there, using [`benchmarks/scenarios.py`](../benchmarks/scenarios.py). Its synthetic
signed portfolios covered 48 positions over three scenarios, 96 distinct
contracts over two shocks, and a three-position control. Complete ordered
input/output proofs matched exactly for those revisions, including float
values, currency groups, and scalar Greeks; stateful-source, validation,
netting, deep-wing, and immutability checks were outside timing. These results
predate the carry-precision and drift-root repairs above: they establish neither
current-version equality/performance nor an independent mathematical error budget.

The calibrated comparison used an Intel i5-7360U, Python 3.13.5, NumPy 2.5.1,
SciPy 1.18.0, one math thread, and enabled GC. Two ABBA blocks gave four fresh
processes per side. Each workload's first invocation was recorded separately,
then five warm calls per process supplied 20 pooled samples per side. Wall p50/p95
used nearest rank; CPU used the pooled sample median. No host swapout-counter
change was recorded across those intervals. Small, process-clustered samples,
scheduling, thermal state, hardware, and dependencies limit interpretation;
p99 from 20 samples is the maximum, not a reliable tail-latency estimate.

For a new comparison, use the same absolute path to the public driver from
each checkout, with `PYTHONPATH=src` selecting that checkout's library. The
benchmark guide gives the ABBA command and proof-comparison instructions;
fresh proofs and timings are required. One local invocation from the repository root:

```bash
PYTHONPATH=src .venv/bin/python "$PWD/benchmarks/scenarios.py"
```

The guide keeps separate corrected-reference IV, quote-report, array-preparation,
and prepared-policy controls distinct from the scenario samples. The initial
prepared-policy control regressed; an isolated nine-warm-call follow-up was
nearly unchanged. Neither establishes reliable prepared-policy acceleration or
an end-to-end hedge speedup. Historical scalar/broadcast, solve-local IV, and slab-preparation
tables retain their original labels and comparison revisions. Older
pre-correction results can be faster while producing different numerical
results; they are not like-for-like baselines. Traced allocations are not RSS.
No universal throughput, precision, or latency guarantee follows.
