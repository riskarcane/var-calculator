"""
VaR Visualization Module
Interactive charts and visualizations for VaR analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


class VaRVisualizer:
    """
    Visualization toolkit for VaR analysis and backtesting.
    """
    
    def __init__(self, returns: pd.Series):
        """
        Initialize visualizer.
        
        Parameters:
        -----------
        returns : pd.Series
            Portfolio returns
        """
        self.returns = returns
        
    def plot_distribution_with_var(self, var_dict: dict, save_path: Optional[str] = None):
        """
        Plot return distribution with VaR and CVaR levels.
        
        Parameters:
        -----------
        var_dict : dict
            Dictionary containing VaR results
        save_path : str, optional
            Path to save the figure
        """
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Histogram with VaR
        ax1 = axes[0]
        ax1.hist(self.returns, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        
        var_value = var_dict.get('VaR', 0)
        cvar_value = var_dict.get('CVaR', var_value)
        
        # Add VaR line
        ax1.axvline(-var_value, color='red', linestyle='--', linewidth=2, 
                   label=f'VaR ({var_dict.get("confidence_level", 0.95)*100:.0f}%): {var_value:.4f}')
        
        # Add CVaR line if available
        if not np.isnan(cvar_value):
            ax1.axvline(-cvar_value, color='darkred', linestyle='--', linewidth=2,
                       label=f'CVaR: {cvar_value:.4f}')
        
        ax1.set_xlabel('Returns', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Portfolio Return Distribution with VaR', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Q-Q Plot
        ax2 = axes[1]
        from scipy import stats
        stats.probplot(self.returns, dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot (Normal Distribution)', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Theoretical Quantiles', fontsize=12)
        ax2.set_ylabel('Ordered Values', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
    def plot_var_comparison(self, var_results: pd.DataFrame, save_path: Optional[str] = None):
        """
        Compare VaR estimates from different methodologies.
        
        Parameters:
        -----------
        var_results : pd.DataFrame
            DataFrame with VaR results from different methods
        save_path : str, optional
            Path to save the figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        methods = var_results['Method']
        var_values = var_results['VaR']
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(methods)))
        bars = ax.bar(range(len(methods)), var_values, color=colors, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, var_values)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=15, ha='right')
        ax.set_ylabel('VaR (1-day, 95%)', fontsize=12)
        ax.set_title('VaR Comparison Across Methodologies', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
    def plot_rolling_var(self, window: int = 60, confidence_level: float = 0.95,
                        save_path: Optional[str] = None):
        """
        Plot rolling VaR estimates over time.
        
        Parameters:
        -----------
        window : int
            Rolling window size
        confidence_level : float
            Confidence level for VaR
        save_path : str, optional
            Path to save the figure
        """
        from var_calculator import VaRCalculator
        
        # Calculate rolling VaR
        rolling_var = []
        dates = []
        
        returns_df = pd.DataFrame({'returns': self.returns})
        
        for i in range(window, len(self.returns)):
            window_returns = returns_df.iloc[i-window:i]
            calc = VaRCalculator(window_returns)
            var_value = calc.historical_var(confidence_level)['VaR']
            rolling_var.append(var_value)
            dates.append(self.returns.index[i])
        
        rolling_var = pd.Series(rolling_var, index=dates)
        
        # Plot
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Returns with VaR overlay
        ax1 = axes[0]
        ax1.plot(self.returns.index[window:], self.returns.iloc[window:], 
                alpha=0.6, label='Daily Returns', color='blue')
        ax1.plot(rolling_var.index, -rolling_var, 'r-', linewidth=2, 
                label=f'Rolling VaR ({confidence_level*100:.0f}%)', alpha=0.8)
        ax1.fill_between(rolling_var.index, -rolling_var, 
                         alpha=0.2, color='red', label='Loss Region')
        ax1.axhline(0, color='black', linestyle='-', linewidth=0.5)
        ax1.set_ylabel('Returns', fontsize=12)
        ax1.set_title(f'Portfolio Returns vs Rolling VaR ({window}-day window)', 
                     fontsize=14, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Rolling VaR evolution
        ax2 = axes[1]
        ax2.plot(rolling_var.index, rolling_var, 'g-', linewidth=2)
        ax2.fill_between(rolling_var.index, rolling_var, alpha=0.3, color='green')
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('VaR', fontsize=12)
        ax2.set_title('Rolling VaR Evolution', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return rolling_var
        
    def plot_backtest_results(self, var_estimates: pd.Series, 
                             confidence_level: float = 0.95,
                             save_path: Optional[str] = None):
        """
        Visualize VaR backtesting results.
        
        Parameters:
        -----------
        var_estimates : pd.Series
            VaR estimates over time
        confidence_level : float
            Confidence level used
        save_path : str, optional
            Path to save the figure
        """
        # Align returns and VaR estimates
        common_index = self.returns.index.intersection(var_estimates.index)
        aligned_returns = self.returns.loc[common_index]
        aligned_var = var_estimates.loc[common_index]
        
        # Identify breaches
        breaches = -aligned_returns > aligned_var
        
        fig, axes = plt.subplots(3, 1, figsize=(14, 12))
        
        # Plot 1: Returns vs VaR with breaches highlighted
        ax1 = axes[0]
        ax1.plot(aligned_returns.index, aligned_returns, 
                alpha=0.5, label='Daily Returns', color='blue', linewidth=1)
        ax1.plot(aligned_var.index, -aligned_var, 'g-', 
                linewidth=2, label=f'VaR ({confidence_level*100:.0f}%)', alpha=0.8)
        
        # Highlight breaches
        breach_returns = aligned_returns[breaches]
        ax1.scatter(breach_returns.index, breach_returns, 
                   color='red', s=100, zorder=5, label='VaR Breaches', marker='x')
        
        ax1.axhline(0, color='black', linestyle='-', linewidth=0.5)
        ax1.set_ylabel('Returns', fontsize=12)
        ax1.set_title('VaR Backtesting: Returns vs VaR Estimates', 
                     fontsize=14, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Cumulative breaches
        ax2 = axes[1]
        cumulative_breaches = breaches.cumsum()
        expected_breaches = np.arange(1, len(breaches) + 1) * (1 - confidence_level)
        
        ax2.plot(cumulative_breaches.index, cumulative_breaches, 
                'r-', linewidth=2, label='Actual Breaches')
        ax2.plot(cumulative_breaches.index, expected_breaches, 
                'g--', linewidth=2, label='Expected Breaches')
        ax2.fill_between(cumulative_breaches.index, cumulative_breaches, expected_breaches,
                        alpha=0.3, color='yellow')
        ax2.set_ylabel('Cumulative Breaches', fontsize=12)
        ax2.set_title('Cumulative VaR Breaches vs Expected', fontsize=14, fontweight='bold')
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Breach severity
        ax3 = axes[2]
        breach_severity = (-aligned_returns[breaches] - aligned_var[breaches])
        
        if len(breach_severity) > 0:
            ax3.bar(range(len(breach_severity)), breach_severity, 
                   color='red', alpha=0.7, edgecolor='black')
            ax3.set_xlabel('Breach Number', fontsize=12)
            ax3.set_ylabel('Breach Severity', fontsize=12)
            ax3.set_title('VaR Breach Severity (Excess Loss)', fontsize=14, fontweight='bold')
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'No VaR Breaches', 
                    ha='center', va='center', fontsize=16, transform=ax3.transAxes)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
    def plot_var_surface(self, confidence_levels: Optional[np.ndarray] = None,
                        time_horizons: Optional[np.ndarray] = None,
                        save_path: Optional[str] = None):
        """
        Create 3D surface plot of VaR across confidence levels and time horizons.
        
        Parameters:
        -----------
        confidence_levels : np.ndarray, optional
            Array of confidence levels
        time_horizons : np.ndarray, optional
            Array of time horizons
        save_path : str, optional
            Path to save the figure
        """
        from var_calculator import VaRCalculator
        
        if confidence_levels is None:
            confidence_levels = np.linspace(0.90, 0.99, 10)
        if time_horizons is None:
            time_horizons = np.array([1, 2, 5, 10, 20])
        
        # Calculate VaR surface
        var_surface = np.zeros((len(confidence_levels), len(time_horizons)))
        
        returns_df = pd.DataFrame({'returns': self.returns})
        calc = VaRCalculator(returns_df)
        
        for i, conf in enumerate(confidence_levels):
            for j, horizon in enumerate(time_horizons):
                var_result = calc.monte_carlo_var(conf, n_simulations=5000, time_horizon=horizon)
                var_surface[i, j] = var_result['VaR']
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(12, 8))
        
        im = ax.imshow(var_surface, cmap='RdYlGn_r', aspect='auto')
        
        # Set ticks
        ax.set_xticks(np.arange(len(time_horizons)))
        ax.set_yticks(np.arange(len(confidence_levels)))
        ax.set_xticklabels([f'{h}d' for h in time_horizons])
        ax.set_yticklabels([f'{c*100:.1f}%' for c in confidence_levels])
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('VaR', fontsize=12)
        
        # Add values in cells
        for i in range(len(confidence_levels)):
            for j in range(len(time_horizons)):
                text = ax.text(j, i, f'{var_surface[i, j]:.4f}',
                              ha="center", va="center", color="black", fontsize=9)
        
        ax.set_xlabel('Time Horizon', fontsize=12)
        ax.set_ylabel('Confidence Level', fontsize=12)
        ax.set_title('VaR Surface: Confidence Level vs Time Horizon', 
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def create_risk_dashboard(returns: pd.Series, var_calculator, save_path: Optional[str] = None):
    """
    Create comprehensive risk dashboard with multiple visualizations.
    
    Parameters:
    -----------
    returns : pd.Series
        Portfolio returns
    var_calculator : VaRCalculator
        Initialized VaR calculator
    save_path : str, optional
        Path to save the figure
    """
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Return distribution
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.hist(returns, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    hist_var = var_calculator.historical_var(0.95)
    ax1.axvline(-hist_var['VaR'], color='red', linestyle='--', linewidth=2, 
               label=f'VaR (95%): {hist_var["VaR"]:.4f}')
    ax1.set_xlabel('Returns')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Return Distribution', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Summary statistics
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    stats_text = f"""
    Summary Statistics
    ==================
    Mean: {returns.mean():.4f}
    Std Dev: {returns.std():.4f}
    Skewness: {returns.skew():.4f}
    Kurtosis: {returns.kurtosis():.4f}
    Min: {returns.min():.4f}
    Max: {returns.max():.4f}
    
    VaR (95%): {hist_var['VaR']:.4f}
    CVaR (95%): {var_calculator.conditional_var(0.95)['CVaR']:.4f}
    """
    ax2.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
            verticalalignment='center')
    
    # 3. Time series
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(returns.index, returns, alpha=0.6, linewidth=1)
    ax3.axhline(0, color='black', linestyle='-', linewidth=0.5)
    ax3.axhline(-hist_var['VaR'], color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Returns')
    ax3.set_title('Return Time Series', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. VaR comparison
    ax4 = fig.add_subplot(gs[2, :2])
    var_comparison = var_calculator.calculate_all(0.95)
    methods = var_comparison['Method']
    var_values = var_comparison['VaR']
    colors = plt.cm.Set3(np.linspace(0, 1, len(methods)))
    bars = ax4.bar(range(len(methods)), var_values, color=colors, edgecolor='black')
    ax4.set_xticks(range(len(methods)))
    ax4.set_xticklabels(methods, rotation=15, ha='right')
    ax4.set_ylabel('VaR')
    ax4.set_title('VaR Methodology Comparison', fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Rolling volatility
    ax5 = fig.add_subplot(gs[2, 2])
    rolling_vol = returns.rolling(window=20).std()
    ax5.plot(rolling_vol.index, rolling_vol, color='purple', linewidth=1.5)
    ax5.set_xlabel('Date')
    ax5.set_ylabel('Volatility')
    ax5.set_title('Rolling Volatility (20d)', fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    plt.suptitle('Risk Management Dashboard', fontsize=16, fontweight='bold', y=0.995)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


if __name__ == "__main__":
    from var_calculator import generate_sample_data, VaRCalculator
    
    # Generate sample data
    returns_df = generate_sample_data(n_assets=5, n_days=252)
    calculator = VaRCalculator(returns_df)
    portfolio_returns = calculator.portfolio_returns
    
    # Initialize visualizer
    viz = VaRVisualizer(portfolio_returns)
    
    # Create visualizations
    print("Creating distribution plot...")
    hist_var = calculator.historical_var(0.95)
    cvar = calculator.conditional_var(0.95)
    combined_dict = {**hist_var, **cvar}
    viz.plot_distribution_with_var(combined_dict)
    
    print("\nCreating VaR comparison plot...")
    var_comparison = calculator.calculate_all(0.95)
    viz.plot_var_comparison(var_comparison)
    
    print("\nCreating rolling VaR plot...")
    rolling_var = viz.plot_rolling_var(window=60)
    
    print("\nCreating VaR surface plot...")
    viz.plot_var_surface()
    
    print("\nCreating risk dashboard...")
    create_risk_dashboard(portfolio_returns, calculator)
    
    print("\nAll visualizations created successfully!")
