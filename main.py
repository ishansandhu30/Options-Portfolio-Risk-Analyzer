#!/usr/bin/env python3
"""Options Portfolio Risk Analyzer -- CLI entry point.

Builds a sample iron condor portfolio on a $100 underlying, computes
portfolio-level Greeks, runs Monte Carlo VaR analysis under multiple
market scenarios, and generates all visualizations.

Usage:
    python main.py
    python main.py --spot 105 --vol 0.25 --sims 20000
"""

import argparse
import json
import os
import sys

import numpy as np

from src.portfolio import OptionLeg, Portfolio
from src.monte_carlo import MonteCarloEngine, SimulationConfig
from src.visualization import RiskVisualizer


def build_iron_condor(
    spot: float,
    expiry: float = 0.0833,
) -> Portfolio:
    """Build an iron condor portfolio centered around the given spot price.

    An iron condor sells an OTM call spread and an OTM put spread to
    collect premium while capping risk on both sides.

    Structure:
        - Long  1x Put  at spot * 0.90  (wing protection)
        - Short 1x Put  at spot * 0.95  (short put)
        - Short 1x Call at spot * 1.05  (short call)
        - Long  1x Call at spot * 1.10  (wing protection)

    Args:
        spot: Current spot price of the underlying.
        expiry: Time to expiration in years (default ~1 month).

    Returns:
        Constructed iron condor Portfolio.
    """
    portfolio = Portfolio("Iron Condor")

    portfolio.add_leg(OptionLeg(
        strike=round(spot * 0.90, 2),
        expiry=expiry,
        option_type="put",
        position="long",
        quantity=1,
        premium=0.45,
        label="Long Put (wing)",
    ))
    portfolio.add_leg(OptionLeg(
        strike=round(spot * 0.95, 2),
        expiry=expiry,
        option_type="put",
        position="short",
        quantity=1,
        premium=1.20,
        label="Short Put",
    ))
    portfolio.add_leg(OptionLeg(
        strike=round(spot * 1.05, 2),
        expiry=expiry,
        option_type="call",
        position="short",
        quantity=1,
        premium=1.15,
        label="Short Call",
    ))
    portfolio.add_leg(OptionLeg(
        strike=round(spot * 1.10, 2),
        expiry=expiry,
        option_type="call",
        position="long",
        quantity=1,
        premium=0.40,
        label="Long Call (wing)",
    ))

    return portfolio


def load_scenarios(config_path: str) -> dict:
    """Load market scenarios from a JSON configuration file.

    Args:
        config_path: Path to scenarios.json.

    Returns:
        Dictionary of scenario configurations.
    """
    with open(config_path, "r") as f:
        data = json.load(f)
    return data["scenarios"]


def main():
    parser = argparse.ArgumentParser(
        description="Options Portfolio Risk Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py\n"
            "  python main.py --spot 105 --vol 0.25 --sims 20000\n"
            "  python main.py --horizon 5\n"
        ),
    )
    parser.add_argument("--spot", type=float, default=100.0, help="Underlying spot price (default: 100)")
    parser.add_argument("--vol", type=float, default=0.20, help="Base volatility (default: 0.20)")
    parser.add_argument("--rate", type=float, default=0.05, help="Risk-free rate (default: 0.05)")
    parser.add_argument("--sims", type=int, default=10_000, help="Number of Monte Carlo simulations (default: 10000)")
    parser.add_argument("--horizon", type=int, default=1, help="Time horizon in trading days (default: 1)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(project_root, "config", "scenarios.json")

    spot = args.spot
    vol = args.vol
    rate = args.rate

    # ── 1. Build Portfolio ──────────────────────────────────────────────
    print("=" * 70)
    print("  OPTIONS PORTFOLIO RISK ANALYZER")
    print("=" * 70)

    portfolio = build_iron_condor(spot)

    print(f"\n{portfolio.summary(spot, rate, vol)}")

    # ── 2. Portfolio Greeks ─────────────────────────────────────────────
    greeks = portfolio.portfolio_greeks(spot, rate, vol)
    print("\nPortfolio Greeks (aggregate):")
    for greek_name, value in greeks.items():
        print(f"  {greek_name.capitalize():>8}: {value:>10.4f}")

    # ── 3. Monte Carlo Simulation ───────────────────────────────────────
    print("\n" + "=" * 70)
    print("  MONTE CARLO SIMULATION")
    print("=" * 70)

    engine = MonteCarloEngine()
    base_config = SimulationConfig(
        num_simulations=args.sims,
        time_horizon=args.horizon / 252,
        drift=rate,
        volatility=vol,
        risk_free_rate=rate,
        spot_price=spot,
        random_seed=args.seed,
    )

    base_result = engine.run(portfolio, base_config)
    print(f"\n{base_result.summary()}")

    # ── 4. Scenario Analysis ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  SCENARIO ANALYSIS")
    print("=" * 70)

    scenarios = load_scenarios(config_path)
    scenario_results = {}

    for scenario_key, scenario_params in scenarios.items():
        scenario_params_with_spot = {**scenario_params, "spot_price": spot}
        result = engine.run_scenario(portfolio, scenario_params_with_spot, base_config)
        scenario_results[scenario_params.get("name", scenario_key)] = result
        print(f"\n--- {scenario_params.get('name', scenario_key)} ---")
        print(f"  VaR 95%:  ${result.var_95:>10,.2f}")
        print(f"  VaR 99%:  ${result.var_99:>10,.2f}")
        print(f"  CVaR 95%: ${result.cvar_95:>10,.2f}")
        print(f"  CVaR 99%: ${result.cvar_99:>10,.2f}")
        print(f"  Mean P&L: ${result.mean_pnl:>10,.2f}")

    # ── 5. Generate Visualizations ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("  GENERATING VISUALIZATIONS")
    print("=" * 70)

    viz = RiskVisualizer()

    path = viz.plot_pnl_surface(portfolio, r=rate, base_spot=spot)
    print(f"  P&L Surface:          {path}")

    path = viz.plot_greeks_exposure(portfolio, r=rate, sigma=vol, base_spot=spot)
    print(f"  Greeks Exposure:      {path}")

    path = viz.plot_var_distribution(base_result)
    print(f"  VaR Distribution:     {path}")

    path = viz.plot_payoff_diagram(portfolio, base_spot=spot)
    print(f"  Payoff Diagram:       {path}")

    path = viz.plot_scenario_comparison(scenario_results)
    print(f"  Scenario Comparison:  {path}")

    print("\n" + "=" * 70)
    print("  ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nAll visualizations saved to: {os.path.join(project_root, 'output')}/")


if __name__ == "__main__":
    main()
