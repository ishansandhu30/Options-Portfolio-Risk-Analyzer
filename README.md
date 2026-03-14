# Options Portfolio Risk Analyzer

A quantitative risk analysis tool for multi-leg options portfolios. Computes Greeks (delta, gamma, vega, theta, rho) using the Black-Scholes model, estimates Value at Risk (VaR) and Expected Shortfall (CVaR) via Monte Carlo simulation, and generates P&L surface plots and risk exposure visualizations.

## Features

- **Black-Scholes Pricing**: Analytical European option pricing with full Greeks computation (delta, gamma, vega, theta, rho) for calls and puts.
- **Portfolio Construction**: Flexible `OptionLeg` and `Portfolio` classes supporting arbitrary multi-leg strategies (iron condors, spreads, straddles, etc.).
- **Monte Carlo VaR**: GBM-based simulation engine computing VaR at 95% and 99% confidence levels, plus Expected Shortfall (CVaR).
- **Scenario Analysis**: Configurable market scenarios (base, high volatility, crash, low-vol grind) loaded from JSON.
- **Visualizations**: 3D P&L surfaces, Greek exposure charts, VaR distribution histograms, payoff diagrams, and multi-scenario comparisons.

## Project Structure

```
Options-Portfolio-Risk-Analyzer/
├── README.md
├── requirements.txt
├── main.py                  # CLI entry point
├── src/
│   ├── __init__.py
│   ├── black_scholes.py     # Black-Scholes pricing and Greeks
│   ├── portfolio.py         # OptionLeg / Portfolio construction
│   ├── monte_carlo.py       # Monte Carlo VaR and Expected Shortfall
│   └── visualization.py     # P&L surfaces, risk heatmaps, histograms
├── config/
│   └── scenarios.json       # Configurable market scenarios
├── examples/
│   └── sample_portfolio.py  # Bull call spread and iron condor examples
└── output/                  # Generated charts (created at runtime)
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Options-Portfolio-Risk-Analyzer.git
cd Options-Portfolio-Risk-Analyzer

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

- Python 3.9+
- NumPy
- SciPy
- Pandas
- Matplotlib

## Usage

### Run the main analysis

```bash
python main.py
```

This builds a sample iron condor on a $100 underlying, computes all Greeks, runs Monte Carlo VaR under four market scenarios, and saves visualizations to `output/`.

### CLI options

```bash
python main.py --spot 105 --vol 0.25 --rate 0.04 --sims 20000 --horizon 5 --seed 123
```

| Flag        | Description                          | Default |
|-------------|--------------------------------------|---------|
| `--spot`    | Underlying spot price                | 100.0   |
| `--vol`     | Base implied volatility              | 0.20    |
| `--rate`    | Risk-free interest rate              | 0.05    |
| `--sims`    | Number of Monte Carlo simulations    | 10,000  |
| `--horizon` | Time horizon in trading days         | 1       |
| `--seed`    | Random seed for reproducibility      | 42      |

### Run the sample portfolios

```bash
python -m examples.sample_portfolio
```

This demonstrates a bull call spread and an iron condor with full Greeks tables, Monte Carlo analysis, and separate visualization outputs.

## Market Scenarios

Edit `config/scenarios.json` to define custom scenarios. Each scenario can override volatility, drift, risk-free rate, and simulation parameters:

```json
{
    "custom_scenario": {
        "name": "Custom Scenario",
        "description": "Your custom market conditions.",
        "volatility": 0.35,
        "drift": -0.10,
        "risk_free_rate": 0.03,
        "num_simulations": 50000,
        "time_horizon": 0.00397
    }
}
```

## Output

All generated visualizations are saved to the `output/` directory:

- `pnl_surface.png` -- 3D surface of P&L across spot price and volatility
- `greeks_exposure.png` -- Delta, gamma, vega, theta vs. spot price
- `var_distribution.png` -- P&L histogram with VaR and CVaR markers
- `payoff_diagram.png` -- Payoff at expiry with profit/loss regions
- `scenario_comparison.png` -- Overlaid P&L distributions across scenarios

## Tech Stack

- **Python** -- Core language
- **NumPy** -- Numerical computation and vectorized operations
- **SciPy** -- Normal distribution CDF/PDF for Black-Scholes
- **Pandas** -- Tabular data for Greeks summaries
- **Matplotlib** -- All plotting and visualization

