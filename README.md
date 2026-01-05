# Value at Risk (VaR) Calculator

A comprehensive Python toolkit for calculating and analyzing portfolio Value at Risk using multiple methodologies.

## Overview

Built while working as a risk manager at an equity day trading firm, this calculator implements industry-standard VaR methodologies with backtesting and stress testing frameworks.

## Features

- **Multiple VaR Methodologies**
  - Historical Simulation
  - Parametric (Variance-Covariance) with Normal and Student's t distributions
  - Monte Carlo Simulation
  - Conditional VaR (CVaR/Expected Shortfall)

- **Backtesting Framework**
  - Kupiec Proportion of Failures (POF) test
  - Breach analysis and statistics
  - Rolling window validation

- **Stress Testing**
  - Historical crisis scenarios (2008 Financial Crisis, COVID-19, etc.)
  - Custom scenario builder
  - Reverse stress testing

- **Real Market Data Integration**
  - yfinance API integration
  - Tested on S&P 500 constituents
  - Production-ready data handling

## Installation

```bash
git clone https://github.com/riskarcane/var-calculator.git
cd var-calculator
pip install -r requirements.txt
```

## Quick Start

```python
from var_calculator import VaRCalculator
import pandas as pd

# Load your return data
returns = pd.read_csv('returns.csv')

# Initialize calculator
calculator = VaRCalculator(returns)

# Calculate 95% VaR
var_95 = calculator.historical_var(confidence_level=0.95)
print(f"95% VaR: {var_95['VaR']*100:.2f}%")

# Get CVaR (Expected Shortfall)
cvar_95 = calculator.conditional_var(confidence_level=0.95)
print(f"95% CVaR: {cvar_95['CVaR']*100:.2f}%")
```

## Testing

Run the comprehensive test suite:

```bash
python test_all.py
```

Test with real market data:

```bash
python test_real_data.py
```

## Example Output

### Portfolio Distribution with VaR
![Distribution Analysis](sample_outputs/var_distribution.png)
*Distribution of portfolio returns with 95% VaR and CVaR thresholds*

### VaR Methodology Comparison
![VaR Comparison](sample_outputs/var_comparison.png)
*Comparison across Historical, Parametric, Monte Carlo, and CVaR methods*

### Risk Dashboard
![Risk Dashboard](sample_outputs/risk_dashboard.png)
*Complete risk analysis with distribution, statistics, and backtesting*

### Sample Results
```
95% VaR Estimates:
Historical VaR:  2.16%
Parametric VaR:  2.42%
Monte Carlo VaR: 2.37%
CVaR (ES):       3.25%

Portfolio Statistics:
Annualized Return:    27.85%
Annualized Volatility: 24.39%
Sharpe Ratio:         1.14
```

## Project Structure

```
var-calculator/
├── var_calculator.py          # Core VaR calculation engine
├── var_visualizations.py      # Visualization toolkit
├── stress_testing.py          # Stress testing framework
├── example_basic.py           # Usage examples
├── test_all.py               # Automated test suite
├── test_real_data.py         # Real market data validation
└── requirements.txt          # Dependencies
```

## Methodologies

### Historical Simulation VaR
Non-parametric approach using actual historical returns. Captures real tail behavior without distributional assumptions.

### Parametric VaR
Assumes returns follow Normal or Student's t distribution. Fast computation, suitable for large portfolios.

### Monte Carlo VaR
Simulation-based approach with customizable distributions and time horizons. Flexible for complex portfolios.

### Conditional VaR (CVaR)
Measures expected loss beyond VaR threshold. Coherent risk measure preferred for optimization and limit setting.

## Backtesting

Validates VaR models using the Kupiec POF test:
- Compares actual breach frequency to expected frequency
- Statistical test at 95% confidence level
- Tracks breach severity and patterns

## Use Cases

- Daily risk monitoring for trading desks
- Regulatory capital calculation
- Risk limit setting and monitoring
- Model validation and backtesting
- Portfolio optimization with risk constraints

## Requirements

- Python 3.8+
- numpy
- pandas
- scipy
- matplotlib
- seaborn
- yfinance (for real data examples)

## License

MIT License - see LICENSE file for details.

## Contact

Questions? Reach out at risk.arcane@gmail.com

View on GitHub: https://github.com/riskarcane/var-calculator