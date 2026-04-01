#!/usr/bin/env python3
"""Sample portfolio analysis demonstrating a bull call spread and an iron condor.

Run from the project root:
    python -m examples.sample_portfolio
"""

import os
import sys

import numpy as np

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.portfolio import OptionLeg, Portfolio
from src.monte_carlo import MonteCarloEngine, SimulationConfig
from src.visualization import RiskVisualizer


def build_bull_call_spread(spot: float, expiry: float = 0.0833) -> Portfolio:
    """Build a bull call spread.

    A bull call spread buys a lower-strike call and sells a higher-strike
    call, creating a net debit position that profits from moderate upside.

    Args:
        spot: Current spot price.
        expiry: Time to expiration in years.

    Returns:
        Portfolio representing the bull call spread.
    """
    portfolio = Portfolio("Bull Call Spread")

    portfolio.add_leg(OptionLeg(
        strike=round(spot, 2),
        expiry=expiry,
        option_type="call",
        position="long",
        quantity=1,
        premium=3.50,
        label="Long ATM Call",
    ))
    portfolio.add_leg(OptionLeg(
        strike=round(spot * 1.05, 2),
        expiry=expiry,
        option_type="call",
        position="short",
        quantity=1,
        premium=1.80,
        label="Short OTM Call",
    ))

    return portfolio


def build_iron_condor(spot: float, expiry: float = 0.0833) -> Portfolio:
    """Build an iron condor for premium collection.

    Args:
        spot: Current spot price.
        expiry: Time to expiration in years.

    Returns:
        Portfolio representing the iron condor.
    """
    portfolio = Portfolio("Iron Condor")

    portfolio.add_leg(OptionLeg(
        strike=round(spot * 0.92, 2),
        expiry=expiry,
        option_type="put",
        position="long",
        quantity=1,
        premium=0.30,
        label="Long Far OTM Put",
    ))
    portfolio.add_leg(OptionLeg(
        strike=round(spot * 0.96, 2),
        expiry=expiry,
        option_type="put",
        position="short",
        quantity=1,
        premium=0.95,
        label="Short OTM Put",
    ))
    portfolio.add_leg(OptionLeg(
        strike=round(spot * 1.04, 2),
        expiry=expiry,
        option_type="call",
        position="short",
        quantity=1,
        premium=1.00,
        label="Short OTM Call",
    ))
    portfolio.add_leg(OptionLeg(
        strike=round(spot * 1.08, 2),
        expiry=expiry,
        option_type="call",
        position="long",
        quantity=1,
        premium=0.35,
        label="Long Far OTM Call",
    ))

    return portfolio


def analyze_portfolio(
    portfolio: Portfolio,
    spot: float,
    rate: float,
    vol: float,
    tag: str,
) -> None:
    """Run complete analysis on a portfolio: Greeks, Monte Carlo, and charts.

    Args:
        portfolio: The options portfolio.
        spot: Spot price.
        rate: Risk-free rate.
        vol: Volatility.
        tag: Prefix for output filenames to avoid collisions.
    """
    print("=" * 70)
    print(f"  ANALYSIS: {portfolio.name}")
    print("=" * 70)

    # Portfolio summary and Greeks
    print(f"\n{portfolio.summary(spot, rate, vol)}")

    # Monte Carlo
    engine = MonteCarloEngine()
    config = SimulationConfig(
        num_simulations=10_000,
        time_horizon=1 / 252,
        drift=rate,
        volatility=vol,
        risk_free_rate=rate,
        spot_price=spot,
        random_seed=42,
    )
    result = engine.run(portfolio, config)
    print(f"\n{result.summary()}")

    # Visualizations
    viz = RiskVisualizer()

    path = viz.plot_pnl_surface(portfolio, r=rate, base_spot=spot, filename=f"{tag}_pnl_surface.png")
    print(f"\n  Saved: {path}")

    path = viz.plot_greeks_exposure(portfolio, r=rate, sigma=vol, base_spot=spot, filename=f"{tag}_greeks.png")
    print(f"  Saved: {path}")

    path = viz.plot_var_distribution(result, filename=f"{tag}_var_dist.png")
    print(f"  Saved: {path}")

    path = viz.plot_payoff_diagram(portfolio, base_spot=spot, filename=f"{tag}_payoff.png")
    print(f"  Saved: {path}")


def main():
    spot = 100.0
    rate = 0.05
    vol = 0.20

    print("\n" + "#" * 70)
    print("#  OPTIONS PORTFOLIO RISK ANALYZER - SAMPLE PORTFOLIOS")
    print("#" * 70)

    # ── Bull Call Spread ────────────────────────────────────────────────
    bull_spread = build_bull_call_spread(spot)
    analyze_portfolio(bull_spread, spot, rate, vol, tag="bull_spread")

    print("\n")

    # ── Iron Condor ─────────────────────────────────────────────────────
    iron_condor = build_iron_condor(spot)
    analyze_portfolio(iron_condor, spot, rate, vol, tag="iron_condor")

    # ── Side-by-side VaR comparison ─────────────────────────────────────
    print("\n" + "=" * 70)
    print("  SIDE-BY-SIDE SCENARIO COMPARISON")
    print("=" * 70)

    engine = MonteCarloEngine()
    base_config = SimulationConfig(
        num_simulations=10_000,
        time_horizon=1 / 252,
        drift=rate,
        volatility=vol,
        risk_free_rate=rate,
        spot_price=spot,
        random_seed=42,
    )

    portfolios = {"Bull Call Spread": bull_spread, "Iron Condor": iron_condor}

    for name, port in portfolios.items():
        result = engine.run(port, base_config)
        print(f"\n  {name}:")
        print(f"    VaR 95%:  ${result.var_95:>10,.2f}")
        print(f"    VaR 99%:  ${result.var_99:>10,.2f}")
        print(f"    CVaR 95%: ${result.cvar_95:>10,.2f}")
        print(f"    Mean P&L: ${result.mean_pnl:>10,.2f}")

    print("\n  All outputs saved to: output/")
    print("=" * 70)


if __name__ == "__main__":
    main()
