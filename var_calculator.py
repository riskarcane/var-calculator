"""
Value at Risk (VaR) Calculator
A comprehensive toolkit for calculating portfolio VaR using multiple methodologies
Author: [Your Name]
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class VaRCalculator:
    """
    Advanced VaR calculator supporting multiple methodologies:
    - Historical Simulation
    - Parametric (Variance-Covariance)
    - Monte Carlo Simulation
    - Conditional VaR (Expected Shortfall)
    """
    
    def __init__(self, returns: pd.DataFrame, portfolio_weights: Optional[np.ndarray] = None):
        """
        Initialize VaR calculator with return data.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Historical returns for each asset (columns) over time (rows)
        portfolio_weights : np.ndarray, optional
            Portfolio weights for each asset. If None, assumes equal weighting.
        """
        self.returns = returns
        self.n_assets = len(returns.columns)
        
        if portfolio_weights is None:
            self.weights = np.array([1.0 / self.n_assets] * self.n_assets)
        else:
            if not np.isclose(np.sum(portfolio_weights), 1.0):
                raise ValueError("Portfolio weights must sum to 1.0")
            self.weights = np.array(portfolio_weights)
        
        # Calculate portfolio returns
        self.portfolio_returns = (returns * self.weights).sum(axis=1)
        
    def historical_var(self, confidence_level: float = 0.95) -> Dict[str, float]:
        """
        Calculate VaR using Historical Simulation method.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level (e.g., 0.95 for 95% VaR)
            
        Returns:
        --------
        dict : VaR and additional statistics
        """
        alpha = 1 - confidence_level
        var = np.percentile(self.portfolio_returns, alpha * 100)
        
        return {
            'VaR': -var,  # Convention: VaR is reported as positive number
            'confidence_level': confidence_level,
            'method': 'Historical Simulation',
            'mean_return': self.portfolio_returns.mean(),
            'std_return': self.portfolio_returns.std(),
            'worst_loss': -self.portfolio_returns.min()
        }
    
    def parametric_var(self, confidence_level: float = 0.95, 
                       distribution: str = 'normal') -> Dict[str, float]:
        """
        Calculate VaR using Parametric (Variance-Covariance) method.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level (e.g., 0.95 for 95% VaR)
        distribution : str
            Distribution assumption ('normal' or 't')
            
        Returns:
        --------
        dict : VaR and additional statistics
        """
        mu = self.portfolio_returns.mean()
        sigma = self.portfolio_returns.std()
        
        if distribution == 'normal':
            z_score = stats.norm.ppf(1 - confidence_level)
            var = -(mu + z_score * sigma)
        elif distribution == 't':
            # Use Student's t-distribution for fat tails
            df = 6  # degrees of freedom (can be calibrated)
            t_score = stats.t.ppf(1 - confidence_level, df)
            var = -(mu + t_score * sigma)
        else:
            raise ValueError("Distribution must be 'normal' or 't'")
        
        return {
            'VaR': var,
            'confidence_level': confidence_level,
            'method': f'Parametric ({distribution})',
            'mean_return': mu,
            'std_return': sigma,
            'z_score': z_score if distribution == 'normal' else t_score
        }
    
    def monte_carlo_var(self, confidence_level: float = 0.95, 
                       n_simulations: int = 10000,
                       time_horizon: int = 1) -> Dict[str, float]:
        """
        Calculate VaR using Monte Carlo Simulation.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level (e.g., 0.95 for 95% VaR)
        n_simulations : int
            Number of Monte Carlo simulations
        time_horizon : int
            Time horizon in days
            
        Returns:
        --------
        dict : VaR and additional statistics
        """
        mu = self.portfolio_returns.mean()
        sigma = self.portfolio_returns.std()
        
        # Generate random returns
        np.random.seed(42)  # For reproducibility
        simulated_returns = np.random.normal(
            mu * time_horizon,
            sigma * np.sqrt(time_horizon),
            n_simulations
        )
        
        alpha = 1 - confidence_level
        var = -np.percentile(simulated_returns, alpha * 100)
        
        return {
            'VaR': var,
            'confidence_level': confidence_level,
            'method': 'Monte Carlo',
            'n_simulations': n_simulations,
            'time_horizon': time_horizon,
            'mean_simulated': simulated_returns.mean(),
            'std_simulated': simulated_returns.std()
        }
    
    def conditional_var(self, confidence_level: float = 0.95) -> Dict[str, float]:
        """
        Calculate Conditional VaR (CVaR) or Expected Shortfall (ES).
        This measures the expected loss given that VaR is exceeded.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level (e.g., 0.95 for 95% CVaR)
            
        Returns:
        --------
        dict : CVaR and additional statistics
        """
        alpha = 1 - confidence_level
        var_threshold = np.percentile(self.portfolio_returns, alpha * 100)
        
        # Calculate expected loss beyond VaR
        tail_losses = self.portfolio_returns[self.portfolio_returns <= var_threshold]
        cvar = -tail_losses.mean()
        
        return {
            'CVaR': cvar,
            'VaR': -var_threshold,
            'confidence_level': confidence_level,
            'method': 'Conditional VaR (Expected Shortfall)',
            'tail_observations': len(tail_losses),
            'tail_percentage': len(tail_losses) / len(self.portfolio_returns) * 100
        }
    
    def calculate_all(self, confidence_level: float = 0.95) -> pd.DataFrame:
        """
        Calculate VaR using all methodologies and return comparison.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level for all calculations
            
        Returns:
        --------
        pd.DataFrame : Comparison of all VaR methods
        """
        results = []
        
        # Historical VaR
        hist_var = self.historical_var(confidence_level)
        results.append({
            'Method': hist_var['method'],
            'VaR': hist_var['VaR'],
            'CVaR': self.conditional_var(confidence_level)['CVaR']
        })
        
        # Parametric VaR (Normal)
        param_var_normal = self.parametric_var(confidence_level, 'normal')
        results.append({
            'Method': param_var_normal['method'],
            'VaR': param_var_normal['VaR'],
            'CVaR': np.nan  # Not directly applicable
        })
        
        # Parametric VaR (t-distribution)
        param_var_t = self.parametric_var(confidence_level, 't')
        results.append({
            'Method': param_var_t['method'],
            'VaR': param_var_t['VaR'],
            'CVaR': np.nan
        })
        
        # Monte Carlo VaR
        mc_var = self.monte_carlo_var(confidence_level)
        results.append({
            'Method': mc_var['method'],
            'VaR': mc_var['VaR'],
            'CVaR': np.nan
        })
        
        df = pd.DataFrame(results)
        return df


class VaRBacktester:
    """
    Backtesting framework for VaR models.
    Tests the accuracy of VaR predictions against actual losses.
    """
    
    def __init__(self, returns: pd.Series, var_estimates: pd.Series):
        """
        Initialize backtester.
        
        Parameters:
        -----------
        returns : pd.Series
            Actual portfolio returns
        var_estimates : pd.Series
            VaR estimates (as positive numbers representing potential loss)
        """
        self.returns = returns
        self.var_estimates = var_estimates
        
        # Align the series
        common_index = returns.index.intersection(var_estimates.index)
        self.returns = returns.loc[common_index]
        self.var_estimates = var_estimates.loc[common_index]
        
    def kupiec_test(self, confidence_level: float = 0.95) -> Dict[str, float]:
        """
        Kupiec's POF (Proportion of Failures) test.
        Tests if the number of VaR breaches matches the expected number.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level used for VaR calculation
            
        Returns:
        --------
        dict : Test statistics and results
        """
        # Count VaR breaches (losses exceeding VaR)
        breaches = (-self.returns > self.var_estimates).sum()
        n_obs = len(self.returns)
        
        # Expected number of breaches
        expected_breaches = n_obs * (1 - confidence_level)
        
        # Likelihood ratio test statistic
        p = breaches / n_obs
        p_expected = 1 - confidence_level
        
        if p == 0 or p == 1:
            lr_stat = np.nan
        else:
            lr_stat = -2 * (
                np.log((1 - p_expected) ** (n_obs - breaches) * p_expected ** breaches) -
                np.log((1 - p) ** (n_obs - breaches) * p ** breaches)
            )
        
        # Critical value at 95% confidence (chi-square with 1 df)
        critical_value = 3.841
        reject_null = lr_stat > critical_value if not np.isnan(lr_stat) else False
        
        return {
            'breaches': int(breaches),
            'expected_breaches': expected_breaches,
            'breach_rate': p,
            'expected_rate': p_expected,
            'lr_statistic': lr_stat,
            'critical_value': critical_value,
            'reject_model': reject_null
        }
    
    def calculate_breach_statistics(self) -> Dict[str, float]:
        """
        Calculate additional breach statistics.
        
        Returns:
        --------
        dict : Breach statistics
        """
        breaches = -self.returns > self.var_estimates
        breach_losses = -self.returns[breaches] - self.var_estimates[breaches]
        
        return {
            'total_breaches': int(breaches.sum()),
            'breach_rate': breaches.mean(),
            'average_breach_size': breach_losses.mean() if len(breach_losses) > 0 else 0,
            'max_breach_size': breach_losses.max() if len(breach_losses) > 0 else 0,
            'total_breach_loss': breach_losses.sum() if len(breach_losses) > 0 else 0
        }


def generate_sample_data(n_assets: int = 5, n_days: int = 252) -> pd.DataFrame:
    """
    Generate sample return data for demonstration.
    
    Parameters:
    -----------
    n_assets : int
        Number of assets
    n_days : int
        Number of trading days
        
    Returns:
    --------
    pd.DataFrame : Simulated returns
    """
    np.random.seed(42)
    
    # Generate correlated returns
    mean_returns = np.random.uniform(-0.001, 0.002, n_assets)
    volatilities = np.random.uniform(0.01, 0.03, n_assets)
    
    # Create correlation matrix
    correlation = np.random.uniform(0.3, 0.7, (n_assets, n_assets))
    correlation = (correlation + correlation.T) / 2
    np.fill_diagonal(correlation, 1.0)
    
    # Generate returns
    returns = np.random.multivariate_normal(
        mean_returns,
        np.outer(volatilities, volatilities) * correlation,
        n_days
    )
    
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='B')
    asset_names = [f'Asset_{i+1}' for i in range(n_assets)]
    
    return pd.DataFrame(returns, index=dates, columns=asset_names)


if __name__ == "__main__":
    # Example usage
    print("=" * 70)
    print("Value at Risk (VaR) Calculator - Demonstration")
    print("=" * 70)
    
    # Generate sample data
    returns_df = generate_sample_data(n_assets=5, n_days=252)
    print(f"\nGenerated {len(returns_df)} days of returns for {len(returns_df.columns)} assets")
    
    # Initialize calculator with equal weights
    calculator = VaRCalculator(returns_df)
    
    # Calculate VaR at 95% confidence
    print("\n" + "=" * 70)
    print("VaR Calculations (95% Confidence Level)")
    print("=" * 70)
    
    comparison = calculator.calculate_all(confidence_level=0.95)
    print("\n", comparison.to_string(index=False))
    
    # Historical VaR details
    print("\n" + "=" * 70)
    print("Historical VaR Details")
    print("=" * 70)
    hist_var = calculator.historical_var(0.95)
    for key, value in hist_var.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    
    # CVaR
    print("\n" + "=" * 70)
    print("Conditional VaR (Expected Shortfall)")
    print("=" * 70)
    cvar = calculator.conditional_var(0.95)
    for key, value in cvar.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    
    # Backtesting example
    print("\n" + "=" * 70)
    print("Backtesting VaR Model")
    print("=" * 70)
    
    # Use rolling historical VaR for backtesting
    window = 60
    var_estimates = pd.Series(index=returns_df.index[window:], dtype=float)
    
    for i in range(window, len(returns_df)):
        temp_returns = returns_df.iloc[i-window:i]
        temp_calc = VaRCalculator(temp_returns)
        var_estimates.iloc[i-window] = temp_calc.historical_var(0.95)['VaR']
    
    portfolio_returns = calculator.portfolio_returns[window:]
    
    backtester = VaRBacktester(portfolio_returns, var_estimates)
    kupiec_results = backtester.kupiec_test(0.95)
    
    print("\nKupiec POF Test Results:")
    for key, value in kupiec_results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    
    breach_stats = backtester.calculate_breach_statistics()
    print("\nBreach Statistics:")
    for key, value in breach_stats.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    
    print("\n" + "=" * 70)
    print("Analysis Complete")
    print("=" * 70)
