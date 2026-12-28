"""Scalar BSM risks, explicit-market portfolios, scenarios and P&L attribution.

All volatility/rate changes are absolute decimals, never percent/vol points.
Time uses ACT/365F years. Calendar derivatives advance time (decrease maturity).
Full higher-order risk requires strictly positive maturity and volatility; expiry
and deterministic exercise-boundary limits are deliberately rejected rather than
presented as ordinary finite derivatives. Only linear, single-currency European
contracts are supported. No quotes, FX, curves or market data are fetched.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
from fractions import Fraction
from itertools import pairwise
from math import exp, frexp, fsum, isfinite, ldexp, log, pi, sqrt
from numbers import Integral, Real
from types import MappingProxyType
from typing import Protocol, TypeAlias

import numpy as np

from quant_pricing._black import (
    _ATM_ROOT_FRACTION,
    log_forward,
    precise_standardized,
)
from quant_pricing.black_scholes import OptionType, value_and_greeks
from quant_pricing.conventions import utc_timestamp, year_fraction
from quant_pricing.exceptions import InputValidationError
from quant_pricing.market import OptionContract, Portfolio, Position, Underlying


class VolatilitySource(Protocol):
    """Absolute annual volatility at k=log(K/F), ACT/365F maturity T."""

    def volatility(self, log_moneyness: float, time_to_expiry: float) -> float: ...


def _finite(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise InputValidationError(f"{name} must be finite")


def _positive(value: float, name: str) -> None:
    _finite(value, name)
    if value <= 0:
        raise InputValidationError(f"{name} must be strictly positive")


@dataclass(frozen=True, slots=True)
class RiskGreeks:
    """Per underlying unit, in quote currency C and spot unit S.

    delta: C/S; gamma: C/S²; vega: C/absolute vol; theta: C/year;
    rho: C/absolute rate; vanna: C/(S*vol); volga (vomma): C/vol²;
    charm: C/(S*calendar year); speed: C/S³;
    color: C/(S²*calendar year). No automatic 0.01 or day conversion.
    """

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    vanna: float
    volga: float
    charm: float
    speed: float
    color: float

    @property
    def vomma(self) -> float:
        """Standard synonym for volga, with identical absolute-vol units."""
        return self.volga


def _scaled_density(log_density: float) -> tuple[float, int]:
    if log_density < -700.0:
        log_two = log(2.0)
        exponent = int(log_density / log_two)
        return exp(log_density - exponent * log_two), exponent
    return frexp(exp(log_density))


def _density_product(
    density: tuple[float, int],
    *numerators: float,
    denominators: tuple[float, ...] = (),
) -> float:
    """Scale before rounding, retaining tiny densities and polynomial factors."""
    mantissa, exponent = density
    if mantissa == 0.0 or any(value == 0.0 for value in numerators):
        return 0.0
    for value in numerators:
        fraction, power = frexp(value)
        mantissa *= fraction
        exponent += power
    for value in denominators:
        fraction, power = frexp(value)
        mantissa /= fraction
        exponent -= power
    return ldexp(mantissa, exponent)


def _density_ratio(
    density: tuple[float, int],
    ratio: Fraction,
    *numerators: float,
    denominators: tuple[float, ...] = (),
) -> float:
    """Apply an exact ratio without rounding its scale into binary64 first."""
    numerator, denominator = ratio.numerator, ratio.denominator
    if numerator == 0:
        return 0.0
    power = numerator.bit_length() - denominator.bit_length()
    fraction = (
        numerator / (denominator << power)
        if power >= 0
        else (numerator << -power) / denominator
    )
    return _density_product(
        (density[0] * fraction, density[1] + power),
        *numerators,
        denominators=denominators,
    )


def advanced_greeks(
    option_type: OptionType | str,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> RiskGreeks:
    """Analytic partial derivatives holding all other BSM inputs fixed.

    These are fixed-vol partials, not smile-adjusted total derivatives. Charm
    and color are calendar-time derivatives of delta and gamma respectively.
    Undefined expiry/zero-vol higher derivatives are explicitly unsupported.
    """
    for name, value in (
        ("spot", spot),
        ("strike", strike),
        ("time_to_expiry", time_to_expiry),
        ("volatility", volatility),
    ):
        _positive(value, name)
    _finite(rate, "rate")
    _finite(dividend_yield, "dividend_yield")
    valuation = value_and_greeks(
        option_type, spot, strike, time_to_expiry, rate, volatility, dividend_yield
    )
    base = valuation.greeks
    try:
        spot = float(spot)
        strike = float(strike)
        time_to_expiry = float(time_to_expiry)
        rate = float(rate)
        volatility = float(volatility)
        dividend_yield = float(dividend_yield)
        root_time = sqrt(time_to_expiry)
        width = volatility * root_time
        if width == 0.0 or not isfinite(volatility * volatility):
            raise InputValidationError("risk inputs exceed numerical range")
        x = float(
            log_forward(
                np.float64(spot),
                np.float64(strike),
                np.float64(time_to_expiry),
                np.float64(rate),
                np.float64(dividend_yield),
            )
        )
        d1 = x / width + 0.5 * width
        d2 = x / width - 0.5 * width
        if isfinite(width) and (
            min(abs(d1), abs(d2))
            <= width * (_ATM_ROOT_FRACTION if spot == strike else 2.0**-12)
            or width < 2.0**-1022
            or (spot == strike and rate != dividend_yield and abs(x) < 2.0**-1022)
        ):
            d1, d2 = precise_standardized(
                spot, strike, time_to_expiry, rate, volatility, dividend_yield
            )
        log_density = (
            -dividend_yield * time_to_expiry - 0.5 * d1 * d1 - 0.5 * log(2.0 * pi)
        )
        if log_density < -16384.0:
            # Even the largest product of the finite input powers below cannot
            # lift this discounted density into the subnormal range.
            vanna = volga = speed = color = 0.0
            charm = dividend_yield * float(base.delta)
        elif spot == strike and (
            width < 2.0**-1022 or min(abs(d1), abs(d2)) < 2.0**-1021
        ):
            # At ATM, d1=(c+sigma²/2)*sqrt(T)/sigma and H=d1/2.
            # A positive subnormal width or standardized drift may already
            # have lost most of its bits. Cancel analytic ratios before
            # rounding instead of dividing rounded geometry. Exact dyadic
            # drifts retain unequal carry and true zeros at either drift root.
            density = _scaled_density(log_density)
            sigma = Fraction.from_float(volatility)
            variance = sigma * sigma
            expiry = Fraction.from_float(time_to_expiry)
            yield_ = Fraction.from_float(dividend_yield)
            exact_carry = Fraction.from_float(rate) - yield_
            upper = exact_carry + variance / 2
            lower = exact_carry - variance / 2
            vanna = _density_ratio(density, -lower / variance, root_time)
            volga = _density_ratio(
                density,
                upper * lower / (variance * sigma),
                spot,
                time_to_expiry,
                root_time,
            )
            charm = fsum(
                (
                    dividend_yield * float(base.delta),
                    _density_ratio(
                        density,
                        -upper / (2 * sigma),
                        denominators=(root_time,),
                    ),
                )
            )
            speed = _density_ratio(
                density,
                -(variance + upper) / (variance * sigma),
                denominators=(spot, spot, root_time),
            )
            color = _density_ratio(
                density,
                (
                    yield_ * expiry
                    + Fraction(1, 2)
                    + upper * upper * expiry / (2 * variance)
                ),
                denominators=(spot, volatility, root_time, time_to_expiry),
            )
        else:
            density = _scaled_density(log_density)
            # This is T*d1_time, without subtracting the volatility drift twice.
            if spot == strike:
                # With log(S/K) = 0, (r-q)*T/width - d2/2 = d1/2.
                # Reuse precise d1 to retain residuals lost by rounded carry.
                time_factor = 0.5 * d1
            else:
                carry_rate = rate - dividend_yield
                carry = (
                    carry_rate * time_to_expiry
                    if isfinite(carry_rate)
                    else rate * time_to_expiry - dividend_yield * time_to_expiry
                )
                carry_distance = carry / width
                half_d2 = 0.5 * d2
                time_factor = fsum((carry_distance, -half_d2))
                if (
                    abs(time_factor)
                    <= max(abs(carry_distance), abs(half_d2)) * 2.0**-12
                ):
                    # H=(b-a)/(2w), a=log(S/K), b=(r-q+sigma²/2)T.
                    # Reversing S and K lets the conditioned drift helper
                    # resolve this numerator without rounded cancellation.
                    time_factor = (
                        0.5
                        * precise_standardized(
                            strike,
                            spot,
                            time_to_expiry,
                            rate,
                            volatility,
                            dividend_yield,
                        )[0]
                    )
            vanna = _density_product(density, -d2, denominators=(volatility,))
            volga = _density_product(
                density,
                spot,
                root_time,
                d1,
                d2,
                denominators=(volatility,),
            )
            charm = fsum(
                (
                    dividend_yield * float(base.delta),
                    _density_product(
                        density,
                        -time_factor,
                        denominators=(time_to_expiry,),
                    ),
                )
            )
            # Combining the numerator avoids overflowing d1/width, and keeps
            # cancellation at the speed zero on the scale of its summands.
            speed = _density_product(
                density,
                -fsum((width, d1)),
                denominators=(spot, spot, width, width),
            )
            color = _density_product(
                density,
                fsum((dividend_yield * time_to_expiry, 0.5, d1 * time_factor)),
                denominators=(spot, width, time_to_expiry),
            )
        result = RiskGreeks(
            price=float(valuation.price),
            delta=float(base.delta),
            gamma=float(base.gamma),
            vega=float(base.vega),
            theta=float(base.theta),
            rho=float(base.rho),
            vanna=vanna,
            volga=volga,
            charm=charm,
            speed=speed,
            color=color,
        )
    except (OverflowError, ZeroDivisionError) as error:
        raise InputValidationError("risk inputs exceed numerical range") from error
    for field in fields(result):
        _finite(getattr(result, field.name), field.name)
    return result


@dataclass(frozen=True, slots=True)
class RiskInputs:
    """Explicit spot, continuously compounded rates and scalar/smile volatility."""

    spot: float
    volatility: float | VolatilitySource
    rate: float = 0.0
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        _positive(self.spot, "spot")
        _finite(self.rate, "rate")
        _finite(self.dividend_yield, "dividend_yield")
        if isinstance(self.volatility, (int, float)):
            _positive(self.volatility, "volatility")
        elif not callable(getattr(self.volatility, "volatility", None)):
            raise InputValidationError(
                "volatility must be a scalar or VolatilitySource"
            )


@dataclass(frozen=True, slots=True)
class RiskScenario:
    """Parallel shocks across positions; spot_return is fractional, others absolute.

    Sticky forward moneyness: preserve the source function, querying it at the
    shocked k=log(K/S)-(r-q)T and remaining T. Add volatility_shift + skew_shift*k +
    curvature_shift*k²/2. A scalar source is a flat smile. Elapsed years cannot
    move through expiry. Rate shifts leave the explicit dividend yield fixed.
    """

    spot_return: float = 0.0
    volatility_shift: float = 0.0
    elapsed_years: float = 0.0
    rate_shift: float = 0.0
    skew_shift: float = 0.0
    curvature_shift: float = 0.0

    def __post_init__(self) -> None:
        for field in fields(self):
            _finite(getattr(self, field.name), field.name)
        if self.spot_return <= -1 or self.elapsed_years < 0:
            raise InputValidationError("spot_return must exceed -1; elapsed_years >= 0")


@dataclass(frozen=True, slots=True)
class Exposure:
    """Signed monetary risks, safely additive only within one currency.

    delta=S*dV/dS and gamma=S²*d²V/dS² are currency per fractional spot
    change and its square (the gamma P&L term still needs 1/2). vanna and
    charm are multiplied by S, speed by S³, color by S². Other risks retain
    RiskGreeks units. Gross notional is sum(abs(quantity)*multiplier*spot),
    not option premium or delta-adjusted notional. gross_contracts is unnetted.
    """

    value: float = 0.0
    delta: float = 0.0
    gamma: float = 0.0
    vega: float = 0.0
    theta: float = 0.0
    rho: float = 0.0
    vanna: float = 0.0
    volga: float = 0.0
    charm: float = 0.0
    speed: float = 0.0
    color: float = 0.0
    gross_notional: float = 0.0
    gross_contracts: float = 0.0

    def __add__(self, other: Exposure) -> Exposure:
        return Exposure(
            **{
                field.name: getattr(self, field.name) + getattr(other, field.name)
                for field in fields(self)
            }
        )


@dataclass(frozen=True, slots=True)
class PositionRisk:
    position: Position
    spot: float
    time_to_expiry: float
    volatility: float
    greeks: RiskGreeks
    exposure: Exposure
    vol_bucket: int


@dataclass(frozen=True, slots=True)
class RiskReport:
    """Currency-separated totals; bucket i has bounds [edge[i-1], edge[i])."""

    as_of: datetime
    scenario: RiskScenario
    positions: tuple[PositionRisk, ...]
    totals: Mapping[str, Exposure]
    by_underlying: Mapping[Underlying, Exposure]
    by_expiry: Mapping[tuple[str, datetime], Exposure]
    by_strike: Mapping[tuple[str, Underlying, float], Exposure]
    by_vol_bucket: Mapping[tuple[str, int], Exposure]
    vol_buckets: tuple[float, ...]


# Binary terms retain an integer numerator and a denominator exponent, without
# reducing products. Non-binary real inputs keep the existing Fraction path.
_ExposureTerms: TypeAlias = tuple[Fraction | tuple[int, int], ...]
_ResolvedRisk: TypeAlias = tuple[PositionRisk, _ExposureTerms]


def _dyadic(value: float | Integral) -> tuple[int, int]:
    if isinstance(value, float):
        numerator, denominator = float(value).as_integer_ratio()
        return numerator, denominator.bit_length() - 1
    return int(value), 0


def _exact(value: float | Integral | Fraction) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Integral):
        return Fraction(int(value))
    return Fraction.from_float(float(value))


def _rounded(value: Fraction | tuple[int, int]) -> float:
    if isinstance(value, tuple):
        numerator, power = value
        try:
            # Integer true division rounds the exact ratio once, including
            # subnormals; converting either integer to float first would not.
            return numerator / (1 << power)
        except OverflowError:
            return float("inf") if numerator > 0 else -float("inf")
    try:
        return float(value)
    except OverflowError:
        return float("inf") if value > 0 else -float("inf")


def _exposure_terms(
    position: Position, spot: float, greek: RiskGreeks
) -> _ExposureTerms:
    # Keep the resolved row's factors exact until the requested reporting level.
    # Summing already-rounded row exposures can invent risk even in a flat book.
    greeks = (
        greek.price,
        greek.delta,
        greek.gamma,
        greek.vega,
        greek.theta,
        greek.rho,
        greek.vanna,
        greek.volga,
        greek.charm,
        greek.speed,
        greek.color,
    )
    if all(
        isinstance(value, (float, Integral))
        for value in (position.contracts, position.contract.multiplier, spot, *greeks)
    ):
        quantity_n, quantity_e = _dyadic(position.contracts)
        multiplier_n, multiplier_e = _dyadic(position.contract.multiplier)
        spot_n, spot_e = _dyadic(spot)
        binary_units = quantity_n * multiplier_n, quantity_e + multiplier_e
        delta_units = binary_units[0] * spot_n, binary_units[1] + spot_e
        gamma_units = delta_units[0] * spot_n, delta_units[1] + spot_e
        speed_units = gamma_units[0] * spot_n, gamma_units[1] + spot_e
        scales = (
            binary_units,
            delta_units,
            gamma_units,
            binary_units,
            binary_units,
            binary_units,
            delta_units,
            binary_units,
            delta_units,
            speed_units,
            gamma_units,
        )
        return (
            *(
                (scale[0] * numerator, scale[1] + power)
                for scale, (numerator, power) in zip(
                    scales, map(_dyadic, greeks), strict=True
                )
            ),
            (abs(binary_units[0]) * spot_n, delta_units[1]),
            (abs(quantity_n), quantity_e),
        )
    quantity = _exact(position.contracts)
    units = quantity * _exact(position.contract.multiplier)
    s = _exact(spot)
    s2 = s * s
    return (
        units * _exact(greek.price),
        units * s * _exact(greek.delta),
        units * s2 * _exact(greek.gamma),
        units * _exact(greek.vega),
        units * _exact(greek.theta),
        units * _exact(greek.rho),
        units * s * _exact(greek.vanna),
        units * _exact(greek.volga),
        units * s * _exact(greek.charm),
        units * s2 * s * _exact(greek.speed),
        units * s2 * _exact(greek.color),
        abs(units) * s,
        abs(quantity),
    )


def _rounded_exposure(values: _ExposureTerms) -> Exposure:
    return Exposure(*map(_rounded, values))


def _position_risk(
    position: Position,
    as_of: datetime,
    inputs: Mapping[Underlying, RiskInputs],
    scenario: RiskScenario,
    buckets: tuple[float, ...],
) -> _ResolvedRisk:
    contract = position.contract
    currency = contract.underlying.currency
    if contract.exercise_style != "european" or (
        contract.quote_currency != currency or contract.settlement_currency != currency
    ):
        raise InputValidationError("risk requires single-currency European contracts")
    try:
        market = inputs[contract.underlying]
    except KeyError as error:
        raise InputValidationError(
            f"missing risk inputs for {contract.underlying.symbol} ({currency})"
        ) from error
    maturity = year_fraction(as_of, contract.expiry) - scenario.elapsed_years
    _positive(maturity, "remaining maturity")
    spot = market.spot * (1.0 + scenario.spot_return)
    rate = market.rate + scenario.rate_shift
    _positive(spot, "scenario spot")
    _finite(rate, "scenario rate")
    k = -float(
        log_forward(
            np.float64(spot),
            np.float64(contract.strike),
            np.float64(maturity),
            np.float64(rate),
            np.float64(market.dividend_yield),
        )
    )
    source = market.volatility
    volatility = (
        float(source)
        if isinstance(source, (int, float))
        else source.volatility(k, maturity)
    )
    _positive(volatility, "source volatility")
    volatility += (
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
    terms = _exposure_terms(position, spot, greek)
    exposure = _rounded_exposure(terms)
    for field in fields(exposure):
        _finite(getattr(exposure, field.name), field.name)
    return (
        PositionRisk(
            position,
            spot,
            maturity,
            volatility,
            greek,
            exposure,
            bisect_right(buckets, volatility),
        ),
        terms,
    )


def value_portfolio(
    portfolio: Portfolio,
    as_of: datetime,
    inputs: Mapping[Underlying, RiskInputs],
    *,
    vol_buckets: tuple[float, ...] = (),
) -> RiskReport:
    """Price signed contracts, multiplying every per-unit Greek by the multiplier."""
    return scenario_portfolio(
        portfolio, as_of, inputs, RiskScenario(), vol_buckets=vol_buckets
    )


def _sum_signed(values: list[float]) -> float:
    if all(isinstance(value, (float, Integral)) for value in values):
        return _sum_exposure_column(tuple(map(_dyadic, values)))
    return _rounded(sum((_exact(value) for value in values), Fraction()))


def _sum_exposure_column(values: _ExposureTerms) -> float:
    numerator = power = 0
    for value in values:
        if isinstance(value, Fraction):
            # A group can mix ordinary binary rows and rational quantities.
            return _rounded(
                sum(
                    (
                        term
                        if isinstance(term, Fraction)
                        else Fraction(term[0], 1 << term[1])
                        for term in values
                    ),
                    Fraction(),
                )
            )
        term_n, term_e = value
        if term_e > power:
            numerator <<= term_e - power
            power = term_e
        else:
            term_n <<= power - term_e
        numerator += term_n
    return _rounded((numerator, power))


def _sum_exposures(exposures: list[_ResolvedRisk]) -> Exposure:
    if len(exposures) == 1:
        return exposures[0][0].exposure
    return Exposure(
        *(
            _sum_exposure_column(column)
            for column in zip(*(terms for _, terms in exposures), strict=True)
        )
    )


def scenario_portfolio(
    portfolio: Portfolio,
    as_of: datetime,
    inputs: Mapping[Underlying, RiskInputs],
    scenario: RiskScenario,
    *,
    vol_buckets: tuple[float, ...] = (),
) -> RiskReport:
    """Fully reprice a deterministic input shock; no Taylor approximation."""
    as_of = utc_timestamp(as_of)
    buckets = tuple(vol_buckets)
    for edge in buckets:
        _positive(edge, "vol bucket edge")
    if any(left >= right for left, right in pairwise(buckets)):
        raise InputValidationError("vol bucket edges must be strictly increasing")
    rows: list[PositionRisk] = []
    totals: dict[str, list[_ResolvedRisk]] = {}
    underlyings: dict[Underlying, list[_ResolvedRisk]] = {}
    expiries: dict[tuple[str, datetime], list[_ResolvedRisk]] = {}
    strikes: dict[tuple[str, Underlying, float], list[_ResolvedRisk]] = {}
    volatility: dict[tuple[str, int], list[_ResolvedRisk]] = {}
    for position in portfolio.positions:
        resolved = _position_risk(position, as_of, inputs, scenario, buckets)
        row = resolved[0]
        rows.append(row)
        contract = row.position.contract
        currency = contract.quote_currency
        expiry_key = (currency, contract.expiry)
        strike_key = (currency, contract.underlying, contract.strike)
        vol_key = (currency, row.vol_bucket)
        totals.setdefault(currency, []).append(resolved)
        underlyings.setdefault(contract.underlying, []).append(resolved)
        expiries.setdefault(expiry_key, []).append(resolved)
        strikes.setdefault(strike_key, []).append(resolved)
        volatility.setdefault(vol_key, []).append(resolved)
    return RiskReport(
        as_of,
        scenario,
        tuple(rows),
        MappingProxyType({key: _sum_exposures(group) for key, group in totals.items()}),
        MappingProxyType(
            {key: _sum_exposures(group) for key, group in underlyings.items()}
        ),
        MappingProxyType(
            {key: _sum_exposures(group) for key, group in expiries.items()}
        ),
        MappingProxyType(
            {key: _sum_exposures(group) for key, group in strikes.items()}
        ),
        MappingProxyType(
            {key: _sum_exposures(group) for key, group in volatility.items()}
        ),
        buckets,
    )


@dataclass(frozen=True, slots=True)
class Trade:
    """End-timestamp execution: signed contracts, price in contract premium_basis.

    Buy quantities are positive and consume cash; sell quantities are negative
    and generate cash. Fees are nonnegative currency cash outflows. Trades are
    marked at the end market, so their P&L is mark minus execution cost and fees.
    """

    contract: OptionContract
    contracts: float
    price: float
    fees: float = 0.0

    def __post_init__(self) -> None:
        _finite(self.contracts, "trade contracts")
        _finite(self.price, "trade price")
        _finite(self.fees, "trade fees")
        if self.price < 0 or self.fees < 0:
            raise InputValidationError("trade price and fees must be nonnegative")

    @property
    def cash(self) -> float:
        return _rounded(_trade_cash(self))


def _trade_cash(trade: Trade) -> Fraction:
    cost = _exact(trade.contracts) * _exact(trade.price)
    if trade.contract.premium_basis == "per_unit":
        cost *= _exact(trade.contract.multiplier)
    return -cost - _exact(trade.fees)


def _marked_values(report: RiskReport) -> dict[str, Fraction]:
    values: dict[str, Fraction] = {}
    for row in report.positions:
        contract = row.position.contract
        currency = contract.quote_currency
        value = (
            _exact(row.position.contracts)
            * _exact(contract.multiplier)
            * _exact(row.greeks.price)
        )
        values[currency] = values.get(currency, Fraction()) + value
    return values


@dataclass(frozen=True, slots=True)
class PnlAttribution:
    """Currency amounts, reconciled exactly by the explicit residual.

    Delta/Gamma/Vega use opening fixed-vol partials and realized absolute input
    changes; Gamma includes 1/2. Theta is diffusion-only -sigma²*S²*Gamma/2*dt.
    Carry is the remaining opening calendar theta times dt plus supplied signed
    carry cash (e.g. financing), so theta+model carry equals full calendar theta.
    Trades are end marked value plus signed execution cash. Residual contains
    rates, higher orders, interactions, and all approximation error; it is not
    claimed as unexplained trading alpha. Total = final-initial+trade_cash+cash.
    """

    initial_value: float
    final_value: float
    trade_cash: float
    carry_cash: float
    total_pnl: float
    delta: float
    gamma: float
    vega: float
    theta: float
    carry: float
    trades: float
    residual: float


def attribute_pnl(
    portfolio: Portfolio,
    start: datetime,
    end: datetime,
    start_inputs: Mapping[Underlying, RiskInputs],
    end_inputs: Mapping[Underlying, RiskInputs],
    *,
    trades: tuple[Trade, ...] = (),
    carry_cash: Mapping[str, float] | None = None,
) -> Mapping[str, PnlAttribution]:
    """Attribute opening holdings and end-time trades without implicit cash flows."""
    elapsed = year_fraction(start, end)
    opening = value_portfolio(portfolio, start, start_inputs)
    closing = value_portfolio(portfolio, end, end_inputs)
    trade_report = value_portfolio(
        Portfolio(tuple(Position(trade.contract, trade.contracts) for trade in trades)),
        end,
        end_inputs,
    )
    cash = dict(carry_cash or {})
    for amount in cash.values():
        _finite(amount, "carry cash")
    components: dict[str, list[Fraction]] = {}
    dt = _exact(elapsed)
    for before, after in zip(opening.positions, closing.positions, strict=True):
        contract = before.position.contract
        currency = contract.quote_currency
        parts = components.setdefault(currency, [Fraction()] * 5)
        units = _exact(before.position.contracts) * _exact(contract.multiplier)
        ds = _exact(after.spot) - _exact(before.spot)
        dv = _exact(after.volatility) - _exact(before.volatility)
        diffusion = (
            -units
            * _exact(before.greeks.gamma)
            * _exact(before.spot) ** 2
            * _exact(before.volatility) ** 2
            / 2
        )
        parts[0] += units * _exact(before.greeks.delta) * ds
        parts[1] += units * _exact(before.greeks.gamma) * ds * ds / 2
        parts[2] += units * _exact(before.greeks.vega) * dv
        parts[3] += diffusion * dt
        parts[4] += (units * _exact(before.greeks.theta) - diffusion) * dt
    trade_cash: dict[str, Fraction] = {}
    for trade in trades:
        currency = trade.contract.quote_currency
        trade_cash[currency] = trade_cash.get(currency, Fraction()) + _trade_cash(trade)
    initial_values = _marked_values(opening)
    held_values = _marked_values(closing)
    traded_values = _marked_values(trade_report)
    result: dict[str, PnlAttribution] = {}
    currencies = sorted(set(opening.totals) | set(trade_report.totals) | set(cash))
    for currency in currencies:
        initial = initial_values.get(currency, Fraction())
        held_final = held_values.get(currency, Fraction())
        traded_value = traded_values.get(currency, Fraction())
        execution_cash = trade_cash.get(currency, Fraction())
        extra_cash = _exact(cash.get(currency, 0.0))
        delta, gamma, vega, theta, carry = components.get(currency, [Fraction()] * 5)
        carry += extra_cash
        trade_pnl = traded_value + execution_cash
        final = held_final + traded_value
        total = final - initial + execution_cash + extra_cash
        explained = delta + gamma + vega + theta + carry + trade_pnl
        result[currency] = PnlAttribution(
            _rounded(initial),
            _rounded(final),
            _rounded(execution_cash),
            _rounded(extra_cash),
            _rounded(total),
            _rounded(delta),
            _rounded(gamma),
            _rounded(vega),
            _rounded(theta),
            _rounded(carry),
            _rounded(trade_pnl),
            _rounded(total - explained),
        )
    return MappingProxyType(result)


@dataclass(frozen=True, slots=True)
class RiskLimits:
    """Nonnegative absolute limits, applied independently in each currency.

    Position is absolute net contracts per exact contract, not signed long-only.
    Notional is gross; delta/gamma/vega bound absolute net currency totals using
    Exposure units. No offset across currencies is ever permitted.
    """

    max_position: float | None = None
    max_notional: float | None = None
    max_delta: float | None = None
    max_gamma: float | None = None
    max_vega: float | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                _finite(value, field.name)
                if value < 0:
                    raise InputValidationError(f"{field.name} must be nonnegative")


@dataclass(frozen=True, slots=True)
class LimitBreach:
    metric: str
    scope: str
    actual: float
    limit: float

    @property
    def message(self) -> str:
        return (
            f"{self.scope}: |{self.metric}|={self.actual:g} exceeds {self.limit:g}; "
            f"reduce absolute exposure by at least {self.actual - self.limit:g}"
        )


class RiskLimitError(InputValidationError):
    """Actionable breaches retained alongside the human-readable explanation."""

    def __init__(self, breaches: tuple[LimitBreach, ...]) -> None:
        self.breaches = breaches
        super().__init__("; ".join(breach.message for breach in breaches))


def check_limits(
    report: RiskReport, limits: RiskLimits, *, raise_on_breach: bool = False
) -> tuple[LimitBreach, ...]:
    """Return every violation in deterministic order; equality is within limit."""
    breaches: list[LimitBreach] = []
    contracts: dict[OptionContract, list[float]] = {}
    for row in report.positions:
        position = row.position
        contracts.setdefault(position.contract, []).append(position.contracts)
    if limits.max_position is not None:
        for contract, quantities in contracts.items():
            quantity = _sum_signed(quantities)
            if abs(quantity) > limits.max_position:
                breaches.append(
                    LimitBreach(
                        "position",
                        f"{contract.symbol} ({contract.quote_currency})",
                        abs(quantity),
                        limits.max_position,
                    )
                )
    for currency, exposure in report.totals.items():
        for metric, limit in (
            ("gross_notional", limits.max_notional),
            ("delta", limits.max_delta),
            ("gamma", limits.max_gamma),
            ("vega", limits.max_vega),
        ):
            value = abs(getattr(exposure, metric))
            if limit is not None and value > limit:
                breaches.append(LimitBreach(metric, currency, value, limit))
    result = tuple(breaches)
    if raise_on_breach and result:
        raise RiskLimitError(result)
    return result
