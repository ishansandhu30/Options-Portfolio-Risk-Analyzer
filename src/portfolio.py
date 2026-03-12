"""Portfolio construction and aggregation for multi-leg options strategies.

Provides the OptionLeg dataclass for individual option contracts and the
Portfolio class that aggregates legs to compute position-level and
portfolio-level Greeks, theoretical value, and P&L.
"""

from dataclasses import dataclass, field
from typing import List, Dict

import numpy as np
import pandas as pd

from . import black_scholes as bs


@dataclass
class OptionLeg:
    """A single option contract within a portfolio.

    Attributes:
        strike: Strike price of the option.
        expiry: Time to expiration in years.
        option_type: 'call' or 'put'.
        position: 'long' or 'short'.
        quantity: Number of contracts (each contract = 100 shares).
        premium: Premium paid (positive) or received (negative) per share.
        label: Optional human-readable label for the leg.
    """

    strike: float
    expiry: float
    option_type: str
    position: str
    quantity: int = 1
    premium: float = 0.0
    label: str = ""

    def __post_init__(self):
        self.option_type = self.option_type.lower()
        self.position = self.position.lower()
        if self.option_type not in ("call", "put"):
            raise ValueError(f"option_type must be 'call' or 'put', got '{self.option_type}'")
        if self.position not in ("long", "short"):
            raise ValueError(f"position must be 'long' or 'short', got '{self.position}'")

    @property
    def direction(self) -> int:
        """Return +1 for long, -1 for short."""
        return 1 if self.position == "long" else -1

    def theoretical_value(self, S: float, r: float, sigma: float) -> float:
        """Compute the current theoretical value of this leg.

        Args:
            S: Spot price of the underlying.
            r: Risk-free rate.
            sigma: Volatility.

        Returns:
            Theoretical value (per share) scaled by direction and quantity.
        """
        price = bs.black_scholes_price(S, self.strike, self.expiry, r, sigma, self.option_type)
        return self.direction * self.quantity * price * 100  # 100 shares per contract

    def pnl(self, S: float, r: float, sigma: float) -> float:
        """Compute the unrealized P&L for this leg.

        Args:
            S: Current spot price.
            r: Risk-free rate.
            sigma: Volatility.

        Returns:
            P&L accounting for the premium paid/received.
        """
        current_value = bs.black_scholes_price(
            S, self.strike, self.expiry, r, sigma, self.option_type
        )
        pnl_per_share = self.direction * (current_value - abs(self.premium))
        return pnl_per_share * self.quantity * 100

    def greeks(self, S: float, r: float, sigma: float) -> Dict[str, float]:
        """Compute all Greeks for this leg, scaled by direction and quantity.

        Args:
            S: Spot price.
            r: Risk-free rate.
            sigma: Volatility.

        Returns:
            Dictionary with keys: delta, gamma, vega, theta, rho.
        """
        scale = self.direction * self.quantity * 100
        return {
            "delta": bs.delta(S, self.strike, self.expiry, r, sigma, self.option_type) * scale,
            "gamma": bs.gamma(S, self.strike, self.expiry, r, sigma) * scale,
            "vega": bs.vega(S, self.strike, self.expiry, r, sigma) * scale,
            "theta": bs.theta(S, self.strike, self.expiry, r, sigma, self.option_type) * scale,
            "rho": bs.rho(S, self.strike, self.expiry, r, sigma, self.option_type) * scale,
        }


class Portfolio:
    """A collection of option legs forming a multi-leg strategy.

    Supports portfolio-level Greek aggregation, P&L computation, and
    payoff-at-expiry analysis across a range of spot prices.

    Example:
        >>> portfolio = Portfolio("Iron Condor")
        >>> portfolio.add_leg(OptionLeg(strike=95, expiry=0.25, option_type="put",
        ...                             position="long", quantity=1, premium=1.50))
        >>> greeks = portfolio.portfolio_greeks(S=100, r=0.05, sigma=0.20)
    """

    def __init__(self, name: str = "Unnamed Portfolio"):
        self.name = name
        self.legs: List[OptionLeg] = []

    def add_leg(self, leg: OptionLeg) -> None:
        """Add an option leg to the portfolio."""
        self.legs.append(leg)

    def remove_leg(self, index: int) -> OptionLeg:
        """Remove and return the leg at the given index."""
        return self.legs.pop(index)

    def portfolio_greeks(self, S: float, r: float, sigma: float) -> Dict[str, float]:
        """Aggregate Greeks across all legs.

        Args:
            S: Spot price.
            r: Risk-free rate.
            sigma: Volatility.

        Returns:
            Dictionary of summed Greeks across the portfolio.
        """
        totals = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}
        for leg in self.legs:
            leg_greeks = leg.greeks(S, r, sigma)
            for key in totals:
                totals[key] += leg_greeks[key]
        return totals

    def total_theoretical_value(self, S: float, r: float, sigma: float) -> float:
        """Sum theoretical values across all legs.

        Args:
            S: Spot price.
            r: Risk-free rate.
            sigma: Volatility.

        Returns:
            Total portfolio theoretical value.
        """
        return sum(leg.theoretical_value(S, r, sigma) for leg in self.legs)

    def total_pnl(self, S: float, r: float, sigma: float) -> float:
        """Sum P&L across all legs.

        Args:
            S: Spot price.
            r: Risk-free rate.
            sigma: Volatility.

        Returns:
            Total portfolio P&L.
        """
        return sum(leg.pnl(S, r, sigma) for leg in self.legs)

    def payoff_at_expiry(self, spot_range: np.ndarray) -> np.ndarray:
        """Compute the intrinsic payoff of the portfolio at expiration.

        This ignores time value and computes the payoff purely from
        intrinsic value minus premiums paid.

        Args:
            spot_range: Array of spot prices at expiration.

        Returns:
            Array of portfolio payoffs corresponding to each spot price.
        """
        payoff = np.zeros_like(spot_range, dtype=float)
        for leg in self.legs:
            if leg.option_type == "call":
                intrinsic = np.maximum(spot_range - leg.strike, 0.0)
            else:
                intrinsic = np.maximum(leg.strike - spot_range, 0.0)
            payoff += leg.direction * leg.quantity * (intrinsic - abs(leg.premium)) * 100
        return payoff

    def greeks_table(self, S: float, r: float, sigma: float) -> pd.DataFrame:
        """Build a DataFrame showing per-leg and total Greeks.

        Args:
            S: Spot price.
            r: Risk-free rate.
            sigma: Volatility.

        Returns:
            DataFrame with one row per leg plus a totals row.
        """
        rows = []
        for i, leg in enumerate(self.legs):
            label = leg.label or f"Leg {i + 1}"
            g = leg.greeks(S, r, sigma)
            rows.append(
                {
                    "Leg": label,
                    "Type": f"{leg.position.capitalize()} {leg.option_type.capitalize()}",
                    "Strike": leg.strike,
                    "Qty": leg.quantity,
                    "Delta": round(g["delta"], 4),
                    "Gamma": round(g["gamma"], 4),
                    "Vega": round(g["vega"], 4),
                    "Theta": round(g["theta"], 4),
                    "Rho": round(g["rho"], 4),
                }
            )

        totals = self.portfolio_greeks(S, r, sigma)
        rows.append(
            {
                "Leg": "TOTAL",
                "Type": "",
                "Strike": "",
                "Qty": "",
                "Delta": round(totals["delta"], 4),
                "Gamma": round(totals["gamma"], 4),
                "Vega": round(totals["vega"], 4),
                "Theta": round(totals["theta"], 4),
                "Rho": round(totals["rho"], 4),
            }
        )

        return pd.DataFrame(rows)

    def summary(self, S: float, r: float, sigma: float) -> str:
        """Return a formatted summary string of the portfolio.

        Args:
            S: Spot price.
            r: Risk-free rate.
            sigma: Volatility.

        Returns:
            Multi-line string summarizing the portfolio.
        """
        lines = [
            f"Portfolio: {self.name}",
            f"Underlying Spot: ${S:.2f}  |  Rate: {r:.2%}  |  Vol: {sigma:.2%}",
            "-" * 70,
        ]
        greeks_df = self.greeks_table(S, r, sigma)
        lines.append(greeks_df.to_string(index=False))
        lines.append("-" * 70)
        lines.append(f"Total Theoretical Value: ${self.total_theoretical_value(S, r, sigma):,.2f}")
        return "\n".join(lines)
