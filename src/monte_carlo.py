"""Monte Carlo simulation engine for portfolio risk estimation.

Uses Geometric Brownian Motion (GBM) to simulate future price paths of the
underlying asset, then revalues the portfolio at the horizon to estimate
the distribution of P&L, Value at Risk (VaR), and Expected Shortfall (CVaR).
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import black_scholes as bs
from .portfolio import Portfolio


@dataclass
class SimulationConfig:
    """Configuration for a Monte Carlo simulation run.

    Attributes:
        num_simulations: Number of price paths to generate.
        time_horizon: Horizon in years over which to simulate.
        drift: Annualized drift (mu) for GBM. Defaults to risk-free rate.
        volatility: Annualized volatility for GBM.
        risk_free_rate: Risk-free rate used for option revaluation.
        spot_price: Current spot price of the underlying.
        random_seed: Optional seed for reproducibility.
    """

    num_simulations: int = 10_000
    time_horizon: float = 1 / 252  # 1 trading day
    drift: float = 0.05
    volatility: float = 0.20
    risk_free_rate: float = 0.05
    spot_price: float = 100.0
    random_seed: Optional[int] = 42


@dataclass
class SimulationResult:
    """Container for Monte Carlo simulation outputs.

    Attributes:
        simulated_prices: Array of terminal spot prices.
        portfolio_pnl: Array of portfolio P&L at each simulated price.
        var_95: 95th-percentile Value at Risk (loss).
        var_99: 99th-percentile Value at Risk (loss).
        cvar_95: Expected Shortfall at 95% confidence.
        cvar_99: Expected Shortfall at 99% confidence.
        mean_pnl: Average P&L across simulations.
        std_pnl: Standard deviation of P&L.
        config: The SimulationConfig used.
    """

    simulated_prices: np.ndarray
    portfolio_pnl: np.ndarray
    var_95: float = 0.0
    var_99: float = 0.0
    cvar_95: float = 0.0
    cvar_99: float = 0.0
    mean_pnl: float = 0.0
    std_pnl: float = 0.0
    config: Optional[SimulationConfig] = None

    def summary(self) -> str:
        """Return a formatted summary of the simulation results."""
        lines = [
            "Monte Carlo Simulation Results",
            "=" * 50,
            f"Simulations:       {self.config.num_simulations:,}" if self.config else "",
            f"Time Horizon:      {self.config.time_horizon:.4f} years" if self.config else "",
            f"Volatility:        {self.config.volatility:.2%}" if self.config else "",
            f"Spot Price:        ${self.config.spot_price:.2f}" if self.config else "",
            "-" * 50,
            f"Mean P&L:          ${self.mean_pnl:,.2f}",
            f"Std Dev P&L:       ${self.std_pnl:,.2f}",
            f"VaR (95%):         ${self.var_95:,.2f}",
            f"VaR (99%):         ${self.var_99:,.2f}",
            f"CVaR/ES (95%):     ${self.cvar_95:,.2f}",
            f"CVaR/ES (99%):     ${self.cvar_99:,.2f}",
            "-" * 50,
            f"Simulated Price Range: ${self.simulated_prices.min():.2f} - ${self.simulated_prices.max():.2f}",
            f"P&L Range:         ${self.portfolio_pnl.min():,.2f} to ${self.portfolio_pnl.max():,.2f}",
        ]
        return "\n".join(line for line in lines if line)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to a DataFrame for further analysis."""
        return pd.DataFrame(
            {
                "simulated_price": self.simulated_prices,
                "portfolio_pnl": self.portfolio_pnl,
            }
        )


class MonteCarloEngine:
    """Engine for running GBM-based Monte Carlo simulations on option portfolios.

    The engine simulates terminal prices using the GBM model:
        S_T = S_0 * exp((mu - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)
    where Z ~ N(0, 1).

    It then revalues every leg of the portfolio at each simulated price to
    compute the P&L distribution.

    Example:
        >>> engine = MonteCarloEngine()
        >>> config = SimulationConfig(spot_price=100, volatility=0.25)
        >>> result = engine.run(portfolio, config)
        >>> print(result.summary())
    """

    def simulate_prices(self, config: SimulationConfig) -> np.ndarray:
        """Generate terminal prices under GBM.

        Args:
            config: Simulation configuration.

        Returns:
            Array of simulated terminal spot prices.
        """
        rng = np.random.default_rng(config.random_seed)
        Z = rng.standard_normal(config.num_simulations)

        drift_component = (config.drift - 0.5 * config.volatility ** 2) * config.time_horizon
        diffusion_component = config.volatility * np.sqrt(config.time_horizon) * Z

        return config.spot_price * np.exp(drift_component + diffusion_component)

    def compute_portfolio_pnl(
        self,
        portfolio: Portfolio,
        current_spot: float,
        simulated_prices: np.ndarray,
        r: float,
        sigma: float,
        time_decay: float = 0.0,
    ) -> np.ndarray:
        """Revalue the portfolio at each simulated price and compute P&L.

        For each simulated terminal price, every leg is repriced using
        Black-Scholes (with reduced time to expiry) and compared to its
        current value.

        Args:
            portfolio: The options portfolio.
            current_spot: Current spot price.
            simulated_prices: Array of terminal spot prices.
            r: Risk-free rate.
            sigma: Volatility for revaluation.
            time_decay: Time elapsed (years) to subtract from each leg's expiry.

        Returns:
            Array of P&L values, one per simulation.
        """
        # Compute current portfolio value
        current_value = portfolio.total_theoretical_value(current_spot, r, sigma)

        pnl = np.zeros(len(simulated_prices))
        for i, sim_price in enumerate(simulated_prices):
            future_value = 0.0
            for leg in portfolio.legs:
                remaining_expiry = max(leg.expiry - time_decay, 1e-6)
                leg_price = bs.black_scholes_price(
                    sim_price, leg.strike, remaining_expiry, r, sigma, leg.option_type
                )
                future_value += leg.direction * leg.quantity * leg_price * 100
            pnl[i] = future_value - current_value

        return pnl

    def run(self, portfolio: Portfolio, config: SimulationConfig) -> SimulationResult:
        """Execute the full Monte Carlo simulation pipeline.

        Steps:
            1. Simulate terminal prices using GBM.
            2. Revalue portfolio at each simulated price.
            3. Compute VaR and CVaR at 95% and 99% confidence levels.

        Args:
            portfolio: Options portfolio to analyze.
            config: Simulation parameters.

        Returns:
            SimulationResult containing all computed metrics.
        """
        simulated_prices = self.simulate_prices(config)

        pnl = self.compute_portfolio_pnl(
            portfolio=portfolio,
            current_spot=config.spot_price,
            simulated_prices=simulated_prices,
            r=config.risk_free_rate,
            sigma=config.volatility,
            time_decay=config.time_horizon,
        )

        # VaR: we want the loss at the given percentile (negative P&L)
        var_95 = float(np.percentile(pnl, 5))
        var_99 = float(np.percentile(pnl, 1))

        # CVaR (Expected Shortfall): average of losses beyond VaR
        cvar_95 = float(np.mean(pnl[pnl <= var_95]))
        cvar_99 = float(np.mean(pnl[pnl <= var_99]))

        return SimulationResult(
            simulated_prices=simulated_prices,
            portfolio_pnl=pnl,
            var_95=var_95,
            var_99=var_99,
            cvar_95=cvar_95,
            cvar_99=cvar_99,
            mean_pnl=float(np.mean(pnl)),
            std_pnl=float(np.std(pnl)),
            config=config,
        )

    def run_scenario(
        self,
        portfolio: Portfolio,
        scenario: Dict,
        base_config: SimulationConfig,
    ) -> SimulationResult:
        """Run a simulation under a specific market scenario.

        The scenario dict can override any SimulationConfig fields such as
        'volatility', 'drift', or 'spot_price'.

        Args:
            portfolio: Options portfolio.
            scenario: Dict of parameter overrides (e.g., {"volatility": 0.40}).
            base_config: Base configuration to modify.

        Returns:
            SimulationResult for the scenario.
        """
        scenario_config = SimulationConfig(
            num_simulations=scenario.get("num_simulations", base_config.num_simulations),
            time_horizon=scenario.get("time_horizon", base_config.time_horizon),
            drift=scenario.get("drift", base_config.drift),
            volatility=scenario.get("volatility", base_config.volatility),
            risk_free_rate=scenario.get("risk_free_rate", base_config.risk_free_rate),
            spot_price=scenario.get("spot_price", base_config.spot_price),
            random_seed=scenario.get("random_seed", base_config.random_seed),
        )
        return self.run(portfolio, scenario_config)
