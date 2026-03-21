"""Visualization module for options portfolio risk analysis.

Generates P&L surface plots, Greek exposure charts, VaR distribution
histograms, and payoff diagrams. All figures are saved to the output/
directory.
"""

import os
from typing import Optional, Dict, List

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
from matplotlib import cm

from .portfolio import Portfolio
from .monte_carlo import SimulationResult
from . import black_scholes as bs


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")


def _ensure_output_dir(output_dir: str = OUTPUT_DIR) -> str:
    """Create the output directory if it does not exist."""
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


class RiskVisualizer:
    """Generates and saves risk analysis visualizations for option portfolios.

    All plot methods return the matplotlib Figure object and also save the
    figure to the output directory.

    Args:
        output_dir: Directory to save figures. Defaults to project output/.
    """

    def __init__(self, output_dir: str = OUTPUT_DIR):
        self.output_dir = _ensure_output_dir(output_dir)
        plt.style.use("seaborn-v0_8-darkgrid")

    def _save_figure(self, fig: plt.Figure, filename: str) -> str:
        """Save figure and return the file path."""
        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return filepath

    def plot_pnl_surface(
        self,
        portfolio: Portfolio,
        r: float = 0.05,
        spot_range: Optional[np.ndarray] = None,
        vol_range: Optional[np.ndarray] = None,
        base_spot: float = 100.0,
        filename: str = "pnl_surface.png",
    ) -> str:
        """Generate a 3D P&L surface across spot price and volatility.

        The surface shows how portfolio theoretical value changes as the
        underlying price and implied volatility move.

        Args:
            portfolio: Portfolio to analyze.
            r: Risk-free rate.
            spot_range: Array of spot prices. Defaults to +/-20% of base_spot.
            vol_range: Array of volatilities. Defaults to 0.05 to 0.60.
            base_spot: Reference spot price for range generation.
            filename: Output filename.

        Returns:
            Path to the saved figure.
        """
        if spot_range is None:
            spot_range = np.linspace(base_spot * 0.80, base_spot * 1.20, 50)
        if vol_range is None:
            vol_range = np.linspace(0.05, 0.60, 50)

        S_grid, V_grid = np.meshgrid(spot_range, vol_range)
        pnl_grid = np.zeros_like(S_grid)

        base_value = portfolio.total_theoretical_value(base_spot, r, 0.20)

        for i in range(S_grid.shape[0]):
            for j in range(S_grid.shape[1]):
                pnl_grid[i, j] = (
                    portfolio.total_theoretical_value(S_grid[i, j], r, V_grid[i, j])
                    - base_value
                )

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection="3d")

        surf = ax.plot_surface(
            S_grid, V_grid * 100, pnl_grid,
            cmap=cm.RdYlGn, alpha=0.85, edgecolor="none",
        )

        ax.set_xlabel("Spot Price ($)", fontsize=11, labelpad=10)
        ax.set_ylabel("Volatility (%)", fontsize=11, labelpad=10)
        ax.set_zlabel("P&L ($)", fontsize=11, labelpad=10)
        ax.set_title(f"P&L Surface - {portfolio.name}", fontsize=14, fontweight="bold")

        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label="P&L ($)")

        return self._save_figure(fig, filename)

    def plot_greeks_exposure(
        self,
        portfolio: Portfolio,
        r: float = 0.05,
        sigma: float = 0.20,
        spot_range: Optional[np.ndarray] = None,
        base_spot: float = 100.0,
        filename: str = "greeks_exposure.png",
    ) -> str:
        """Plot portfolio Greeks as a function of the underlying spot price.

        Generates a 2x2 subplot grid showing delta, gamma, vega, and theta
        across a range of spot prices.

        Args:
            portfolio: Portfolio to analyze.
            r: Risk-free rate.
            sigma: Implied volatility.
            spot_range: Array of spot prices.
            base_spot: Reference spot price.
            filename: Output filename.

        Returns:
            Path to the saved figure.
        """
        if spot_range is None:
            spot_range = np.linspace(base_spot * 0.80, base_spot * 1.20, 100)

        greeks_data = {"delta": [], "gamma": [], "vega": [], "theta": []}
        for s in spot_range:
            g = portfolio.portfolio_greeks(s, r, sigma)
            for key in greeks_data:
                greeks_data[key].append(g[key])

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(
            f"Greek Exposures - {portfolio.name}", fontsize=16, fontweight="bold", y=1.02
        )

        greek_names = ["delta", "gamma", "vega", "theta"]
        colors = ["#2196F3", "#FF9800", "#4CAF50", "#F44336"]
        labels = ["Delta ($)", "Gamma ($)", "Vega ($)", "Theta ($/day)"]

        for idx, (ax, greek, color, label) in enumerate(
            zip(axes.flat, greek_names, colors, labels)
        ):
            ax.plot(spot_range, greeks_data[greek], color=color, linewidth=2)
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax.axvline(x=base_spot, color="gray", linestyle=":", alpha=0.5, label=f"Spot=${base_spot}")
            ax.set_xlabel("Spot Price ($)")
            ax.set_ylabel(label)
            ax.set_title(greek.capitalize(), fontsize=13, fontweight="bold")
            ax.legend(loc="best", fontsize=9)
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        return self._save_figure(fig, filename)

    def plot_var_distribution(
        self,
        result: SimulationResult,
        filename: str = "var_distribution.png",
    ) -> str:
        """Plot the P&L distribution histogram with VaR and CVaR markers.

        Args:
            result: SimulationResult from MonteCarloEngine.run().
            filename: Output filename.

        Returns:
            Path to the saved figure.
        """
        fig, ax = plt.subplots(figsize=(12, 7))

        ax.hist(
            result.portfolio_pnl, bins=100, density=True,
            alpha=0.7, color="#42A5F5", edgecolor="white", linewidth=0.5,
        )

        ax.axvline(
            result.var_95, color="#FF9800", linewidth=2, linestyle="--",
            label=f"VaR 95%: ${result.var_95:,.2f}",
        )
        ax.axvline(
            result.var_99, color="#F44336", linewidth=2, linestyle="--",
            label=f"VaR 99%: ${result.var_99:,.2f}",
        )
        ax.axvline(
            result.cvar_95, color="#FF9800", linewidth=2, linestyle=":",
            label=f"CVaR 95%: ${result.cvar_95:,.2f}",
        )
        ax.axvline(
            result.cvar_99, color="#F44336", linewidth=2, linestyle=":",
            label=f"CVaR 99%: ${result.cvar_99:,.2f}",
        )
        ax.axvline(
            result.mean_pnl, color="#4CAF50", linewidth=2,
            label=f"Mean: ${result.mean_pnl:,.2f}",
        )

        ax.set_xlabel("Portfolio P&L ($)", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title(
            "Monte Carlo P&L Distribution with VaR / CVaR",
            fontsize=14, fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3)

        return self._save_figure(fig, filename)

    def plot_payoff_diagram(
        self,
        portfolio: Portfolio,
        base_spot: float = 100.0,
        spot_range: Optional[np.ndarray] = None,
        filename: str = "payoff_diagram.png",
    ) -> str:
        """Plot the payoff-at-expiry diagram for the portfolio.

        Args:
            portfolio: Portfolio to analyze.
            base_spot: Reference spot price.
            spot_range: Array of spot prices at expiration.
            filename: Output filename.

        Returns:
            Path to the saved figure.
        """
        if spot_range is None:
            spot_range = np.linspace(base_spot * 0.75, base_spot * 1.25, 200)

        payoff = portfolio.payoff_at_expiry(spot_range)

        fig, ax = plt.subplots(figsize=(12, 7))

        ax.plot(spot_range, payoff, color="#1565C0", linewidth=2.5, label="Payoff at Expiry")
        ax.fill_between(
            spot_range, payoff, 0,
            where=(payoff >= 0), alpha=0.15, color="green", label="Profit",
        )
        ax.fill_between(
            spot_range, payoff, 0,
            where=(payoff < 0), alpha=0.15, color="red", label="Loss",
        )

        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.axvline(x=base_spot, color="gray", linestyle=":", alpha=0.6, label=f"Current Spot=${base_spot}")

        # Mark strikes
        strikes = sorted(set(leg.strike for leg in portfolio.legs))
        for strike in strikes:
            ax.axvline(x=strike, color="orange", linestyle="--", alpha=0.4, linewidth=1)

        ax.set_xlabel("Spot Price at Expiry ($)", fontsize=12)
        ax.set_ylabel("Profit / Loss ($)", fontsize=12)
        ax.set_title(
            f"Payoff Diagram - {portfolio.name}", fontsize=14, fontweight="bold"
        )
        ax.legend(loc="best", fontsize=10)
        ax.grid(True, alpha=0.3)

        return self._save_figure(fig, filename)

    def plot_scenario_comparison(
        self,
        scenario_results: Dict[str, SimulationResult],
        filename: str = "scenario_comparison.png",
    ) -> str:
        """Plot overlapping P&L distributions for multiple scenarios.

        Args:
            scenario_results: Dict mapping scenario name to SimulationResult.
            filename: Output filename.

        Returns:
            Path to the saved figure.
        """
        fig, ax = plt.subplots(figsize=(14, 7))

        colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]

        for idx, (name, result) in enumerate(scenario_results.items()):
            color = colors[idx % len(colors)]
            ax.hist(
                result.portfolio_pnl, bins=80, density=True, alpha=0.4,
                color=color, label=f"{name} (VaR95: ${result.var_95:,.0f})",
                edgecolor="white", linewidth=0.3,
            )
            ax.axvline(result.var_95, color=color, linewidth=1.5, linestyle="--")

        ax.set_xlabel("Portfolio P&L ($)", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title(
            "Scenario Comparison - P&L Distributions",
            fontsize=14, fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3)

        return self._save_figure(fig, filename)
