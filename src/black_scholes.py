"""Black-Scholes option pricing model and Greeks computation.

Implements the analytical Black-Scholes formula for European call and put
options, along with first- and second-order Greeks used for portfolio risk
management.

References:
    Black, F. & Scholes, M. (1973). The Pricing of Options and Corporate
    Liabilities. Journal of Political Economy, 81(3), 637-654.
"""

import numpy as np
from scipy.stats import norm


def _validate_inputs(S: float, K: float, T: float, r: float, sigma: float) -> None:
    """Validate common Black-Scholes inputs.

    Args:
        S: Current spot price of the underlying asset.
        K: Strike price of the option.
        T: Time to expiration in years.
        r: Risk-free interest rate (annualized, continuous compounding).
        sigma: Volatility of the underlying asset (annualized).

    Raises:
        ValueError: If any input is non-positive where required.
    """
    if S <= 0:
        raise ValueError(f"Spot price must be positive, got {S}")
    if K <= 0:
        raise ValueError(f"Strike price must be positive, got {K}")
    if T <= 0:
        raise ValueError(f"Time to expiry must be positive, got {T}")
    if sigma <= 0:
        raise ValueError(f"Volatility must be positive, got {sigma}")


def d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Compute the d1 term of the Black-Scholes formula.

    Args:
        S: Spot price of the underlying.
        K: Strike price.
        T: Time to expiration (years).
        r: Risk-free rate.
        sigma: Volatility.

    Returns:
        The d1 value.
    """
    return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))


def d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Compute the d2 term of the Black-Scholes formula.

    Args:
        S: Spot price of the underlying.
        K: Strike price.
        T: Time to expiration (years).
        r: Risk-free rate.
        sigma: Volatility.

    Returns:
        The d2 value.
    """
    return d1(S, K, T, r, sigma) - sigma * np.sqrt(T)


def black_scholes_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """Compute the Black-Scholes price for a European option.

    Args:
        S: Spot price of the underlying.
        K: Strike price.
        T: Time to expiration (years).
        r: Risk-free rate.
        sigma: Volatility.
        option_type: Either 'call' or 'put'.

    Returns:
        Theoretical option price.

    Raises:
        ValueError: If option_type is not 'call' or 'put'.
    """
    _validate_inputs(S, K, T, r, sigma)
    option_type = option_type.lower()
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    d1_val = d1(S, K, T, r, sigma)
    d2_val = d2(S, K, T, r, sigma)

    if option_type == "call":
        price = S * norm.cdf(d1_val) - K * np.exp(-r * T) * norm.cdf(d2_val)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2_val) - S * norm.cdf(-d1_val)

    return price


def delta(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """Compute option delta -- sensitivity of price to underlying movement.

    Delta measures how much the option price changes for a $1 move in the
    underlying. Call deltas range [0, 1]; put deltas range [-1, 0].

    Args:
        S: Spot price.
        K: Strike price.
        T: Time to expiration (years).
        r: Risk-free rate.
        sigma: Volatility.
        option_type: 'call' or 'put'.

    Returns:
        Delta value.
    """
    _validate_inputs(S, K, T, r, sigma)
    d1_val = d1(S, K, T, r, sigma)

    if option_type.lower() == "call":
        return norm.cdf(d1_val)
    else:
        return norm.cdf(d1_val) - 1.0


def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Compute option gamma -- rate of change of delta per $1 underlying move.

    Gamma is identical for calls and puts with the same parameters.

    Args:
        S: Spot price.
        K: Strike price.
        T: Time to expiration (years).
        r: Risk-free rate.
        sigma: Volatility.

    Returns:
        Gamma value.
    """
    _validate_inputs(S, K, T, r, sigma)
    d1_val = d1(S, K, T, r, sigma)
    return norm.pdf(d1_val) / (S * sigma * np.sqrt(T))


def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Compute option vega -- sensitivity of price to a 1% change in volatility.

    Vega is identical for calls and puts. Returned per 1-point (100%) move in
    vol; divide by 100 for per-1% interpretation.

    Args:
        S: Spot price.
        K: Strike price.
        T: Time to expiration (years).
        r: Risk-free rate.
        sigma: Volatility.

    Returns:
        Vega value (per 1-point vol move).
    """
    _validate_inputs(S, K, T, r, sigma)
    d1_val = d1(S, K, T, r, sigma)
    return S * norm.pdf(d1_val) * np.sqrt(T)


def theta(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """Compute option theta -- time decay per calendar day.

    Theta measures how much value the option loses as one calendar day passes,
    all else equal. Typically negative for long positions.

    Args:
        S: Spot price.
        K: Strike price.
        T: Time to expiration (years).
        r: Risk-free rate.
        sigma: Volatility.
        option_type: 'call' or 'put'.

    Returns:
        Theta value (per calendar day, divide annual theta by 365).
    """
    _validate_inputs(S, K, T, r, sigma)
    d1_val = d1(S, K, T, r, sigma)
    d2_val = d2(S, K, T, r, sigma)

    common_term = -(S * norm.pdf(d1_val) * sigma) / (2.0 * np.sqrt(T))

    if option_type.lower() == "call":
        annual_theta = common_term - r * K * np.exp(-r * T) * norm.cdf(d2_val)
    else:
        annual_theta = common_term + r * K * np.exp(-r * T) * norm.cdf(-d2_val)

    return annual_theta / 365.0


def rho(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """Compute option rho -- sensitivity of price to a 1% change in rates.

    Args:
        S: Spot price.
        K: Strike price.
        T: Time to expiration (years).
        r: Risk-free rate.
        sigma: Volatility.
        option_type: 'call' or 'put'.

    Returns:
        Rho value (per 1% rate move, i.e. divided by 100).
    """
    _validate_inputs(S, K, T, r, sigma)
    d2_val = d2(S, K, T, r, sigma)

    if option_type.lower() == "call":
        return K * T * np.exp(-r * T) * norm.cdf(d2_val) / 100.0
    else:
        return -K * T * np.exp(-r * T) * norm.cdf(-d2_val) / 100.0
