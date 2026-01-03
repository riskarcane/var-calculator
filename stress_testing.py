"""
Portfolio Stress Testing Framework
Applies historical and hypothetical stress scenarios to portfolios
Author: [Your Name]
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class StressScenario:
    """
    Represents a stress scenario with shocks to multiple risk factors.
    """
    
    def __init__(self, name: str, description: str, shocks: Dict[str, float],
                 date: Optional[str] = None, category: str = "Hypothetical"):
        """
        Initialize a stress scenario.
        
        Parameters:
        -----------
        name : str
            Scenario name
        description : str
            Detailed description
        shocks : dict
            Dictionary mapping asset/factor names to percentage shocks
            Example: {'Asset_1': -0.20, 'Asset_2': -0.15} for 20% and 15% drops
        date : str, optional
            Date of historical scenario
        category : str
            'Historical' or 'Hypothetical'
        """
        self.name = name
        self.description = description
        self.shocks = shocks
        self.date = date
        self.category = category
    
    def __repr__(self):
        return f"StressScenario(name='{self.name}', category='{self.category}')"


class StressTester:
    """
    Applies stress scenarios to portfolios and calculates impacts.
    """
    
    def __init__(self, positions: pd.DataFrame, current_prices: Optional[pd.Series] = None):
        """
        Initialize stress tester.
        
        Parameters:
        -----------
        positions : pd.DataFrame
            Current portfolio positions (quantity held for each asset)
            Columns: asset names, Values: quantities
        current_prices : pd.Series, optional
            Current market prices for each asset
        """
        self.positions = positions
        
        if current_prices is None:
            # Assume prices of 1 if not provided
            self.current_prices = pd.Series(1.0, index=positions.columns)
        else:
            self.current_prices = current_prices
        
        # Calculate current portfolio value
        self.portfolio_value = (positions * self.current_prices).sum(axis=1).iloc[0]
        
    def apply_scenario(self, scenario: StressScenario) -> Dict[str, float]:
        """
        Apply a stress scenario and calculate portfolio impact.
        
        Parameters:
        -----------
        scenario : StressScenario
            Stress scenario to apply
            
        Returns:
        --------
        dict : Results including P&L, percentage impact, and details
        """
        # Calculate stressed prices
        stressed_prices = self.current_prices.copy()
        
        for asset, shock in scenario.shocks.items():
            if asset in stressed_prices.index:
                stressed_prices[asset] = self.current_prices[asset] * (1 + shock)
        
        # Calculate stressed portfolio value
        stressed_value = (self.positions * stressed_prices).sum(axis=1).iloc[0]
        
        # Calculate P&L
        pnl = stressed_value - self.portfolio_value
        pnl_pct = (pnl / self.portfolio_value) * 100
        
        # Calculate contribution by asset
        contributions = {}
        for asset in self.positions.columns:
            if asset in scenario.shocks:
                position_value = self.positions[asset].iloc[0] * self.current_prices[asset]
                asset_pnl = position_value * scenario.shocks[asset]
                contributions[asset] = asset_pnl
        
        return {
            'scenario_name': scenario.name,
            'scenario_category': scenario.category,
            'current_portfolio_value': self.portfolio_value,
            'stressed_portfolio_value': stressed_value,
            'pnl': pnl,
            'pnl_percentage': pnl_pct,
            'contributions': contributions
        }
    
    def apply_multiple_scenarios(self, scenarios: List[StressScenario]) -> pd.DataFrame:
        """
        Apply multiple scenarios and return comparison table.
        
        Parameters:
        -----------
        scenarios : list
            List of StressScenario objects
            
        Returns:
        --------
        pd.DataFrame : Comparison of scenario impacts
        """
        results = []
        
        for scenario in scenarios:
            result = self.apply_scenario(scenario)
            results.append({
                'Scenario': result['scenario_name'],
                'Category': result['scenario_category'],
                'P&L': result['pnl'],
                'P&L %': result['pnl_percentage'],
                'Stressed Value': result['stressed_portfolio_value']
            })
        
        df = pd.DataFrame(results)
        df = df.sort_values('P&L')
        return df
    
    def reverse_stress_test(self, loss_threshold: float, 
                           assets_to_shock: List[str],
                           max_shock: float = -0.50) -> Dict[str, float]:
        """
        Find the shock level that would cause a specific loss threshold.
        
        Parameters:
        -----------
        loss_threshold : float
            Target loss amount (negative number)
        assets_to_shock : list
            List of assets to apply shocks to
        max_shock : float
            Maximum shock to consider (e.g., -0.50 for 50% drop)
            
        Returns:
        --------
        dict : Shock levels that cause the target loss
        """
        # Use binary search to find shock level
        low_shock = 0.0
        high_shock = abs(max_shock)
        tolerance = 0.001  # 0.1% tolerance
        
        # Create uniform shocks
        best_shocks = {}
        iterations = 0
        max_iterations = 100
        
        while high_shock - low_shock > tolerance and iterations < max_iterations:
            mid_shock = (low_shock + high_shock) / 2
            
            # Apply uniform shock
            shocks = {asset: -mid_shock for asset in assets_to_shock}
            scenario = StressScenario(
                name="Reverse Stress Test",
                description="Binary search for target loss",
                shocks=shocks
            )
            
            result = self.apply_scenario(scenario)
            
            if result['pnl'] < loss_threshold:
                # Shock is too severe, reduce it
                high_shock = mid_shock
            else:
                # Shock is not severe enough, increase it
                low_shock = mid_shock
                best_shocks = shocks
            
            iterations += 1
        
        return {
            'required_shock': -low_shock,
            'resulting_pnl': result['pnl'],
            'asset_shocks': best_shocks,
            'iterations': iterations
        }


# Historical Scenario Library
HISTORICAL_SCENARIOS = {
    'black_monday_1987': StressScenario(
        name="Black Monday (1987)",
        description="October 19, 1987 - Dow Jones fell 22.6% in a single day",
        shocks={
            'Equities': -0.226,
            'Bonds': -0.05,
            'Volatility': 3.0  # VIX spike
        },
        date="1987-10-19",
        category="Historical"
    ),
    
    'ltcm_1998': StressScenario(
        name="LTCM Crisis (1998)",
        description="Long-Term Capital Management collapse, Russian default",
        shocks={
            'Equities': -0.15,
            'Bonds': 0.10,  # Flight to quality
            'Emerging_Markets': -0.40,
            'Volatility': 2.0
        },
        date="1998-08",
        category="Historical"
    ),
    
    'dotcom_burst_2000': StressScenario(
        name="Dot-com Bubble Burst (2000-2002)",
        description="Technology stock crash",
        shocks={
            'Tech_Stocks': -0.78,  # NASDAQ fell 78%
            'Equities': -0.37,     # S&P 500 fell 37%
            'Bonds': 0.15
        },
        date="2000-03 to 2002-10",
        category="Historical"
    ),
    
    'financial_crisis_2008': StressScenario(
        name="Global Financial Crisis (2008)",
        description="Lehman Brothers collapse, credit freeze",
        shocks={
            'Equities': -0.37,
            'Financial_Stocks': -0.60,
            'Credit_Spreads': 0.05,  # 500 bps widening
            'Real_Estate': -0.35,
            'Commodities': -0.45,
            'Volatility': 4.0
        },
        date="2008-09 to 2009-03",
        category="Historical"
    ),
    
    'european_debt_2011': StressScenario(
        name="European Debt Crisis (2011)",
        description="Sovereign debt crisis in Europe",
        shocks={
            'European_Equities': -0.25,
            'European_Banks': -0.40,
            'Euro': -0.15,
            'Greek_Bonds': -0.70,
            'Spanish_Italian_Bonds': -0.30
        },
        date="2011",
        category="Historical"
    ),
    
    'covid_2020': StressScenario(
        name="COVID-19 Pandemic (2020)",
        description="Global pandemic and economic shutdown",
        shocks={
            'Equities': -0.34,
            'Oil': -0.65,
            'Travel_Leisure': -0.50,
            'Tech_Stocks': 0.10,  # Some sectors benefited
            'Volatility': 5.0
        },
        date="2020-02 to 2020-03",
        category="Historical"
    ),
    
    'banking_crisis_2023': StressScenario(
        name="Banking Crisis (2023)",
        description="Silicon Valley Bank and Credit Suisse failures",
        shocks={
            'Regional_Banks': -0.45,
            'European_Banks': -0.25,
            'Bonds': 0.08,  # Flight to safety
            'Volatility': 1.5
        },
        date="2023-03",
        category="Historical"
    )
}


# Hypothetical Scenario Library
HYPOTHETICAL_SCENARIOS = {
    'severe_recession': StressScenario(
        name="Severe Recession",
        description="GDP contraction of 5%, unemployment rises to 12%",
        shocks={
            'Equities': -0.40,
            'Cyclical_Stocks': -0.50,
            'Credit_Spreads': 0.04,
            'Commodities': -0.30,
            'Real_Estate': -0.25
        },
        category="Hypothetical"
    ),
    
    'inflation_shock': StressScenario(
        name="Inflation Shock",
        description="Inflation rises to 10%, central banks raise rates 400bps",
        shocks={
            'Bonds': -0.20,
            'Long_Bonds': -0.30,
            'Equities': -0.25,
            'Real_Estate': -0.20,
            'Commodities': 0.30
        },
        category="Hypothetical"
    ),
    
    'geopolitical_crisis': StressScenario(
        name="Geopolitical Crisis",
        description="Major military conflict affecting global trade",
        shocks={
            'Equities': -0.30,
            'Emerging_Markets': -0.45,
            'Oil': 0.50,
            'Defense_Stocks': 0.20,
            'Safe_Haven': 0.15
        },
        category="Hypothetical"
    ),
    
    'cyber_attack': StressScenario(
        name="Major Cyber Attack",
        description="Widespread cyber attack on financial infrastructure",
        shocks={
            'Financial_Stocks': -0.35,
            'Tech_Stocks': -0.30,
            'Cyber_Security': 0.25,
            'Volatility': 2.5
        },
        category="Hypothetical"
    ),
    
    'climate_shock': StressScenario(
        name="Climate Catastrophe",
        description="Major climate event affecting global supply chains",
        shocks={
            'Energy': -0.20,
            'Agriculture': -0.40,
            'Insurance': -0.35,
            'Renewable_Energy': 0.15,
            'Real_Estate': -0.25
        },
        category="Hypothetical"
    )
}


def generate_sample_portfolio(n_assets: int = 5) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Generate sample portfolio for demonstration.
    
    Parameters:
    -----------
    n_assets : int
        Number of assets in portfolio
        
    Returns:
    --------
    tuple : (positions DataFrame, current_prices Series)
    """
    np.random.seed(42)
    
    asset_names = [f'Asset_{i+1}' for i in range(n_assets)]
    
    # Generate positions (quantities held)
    positions = pd.DataFrame(
        np.random.randint(100, 1000, size=(1, n_assets)),
        columns=asset_names
    )
    
    # Generate current prices
    current_prices = pd.Series(
        np.random.uniform(50, 200, n_assets),
        index=asset_names
    )
    
    return positions, current_prices


if __name__ == "__main__":
    print("=" * 80)
    print("Portfolio Stress Testing Framework - Demonstration")
    print("=" * 80)
    
    # Generate sample portfolio
    positions, current_prices = generate_sample_portfolio(n_assets=5)
    
    print("\nPortfolio Positions:")
    print(positions)
    print("\nCurrent Prices:")
    print(current_prices)
    
    # Initialize stress tester
    tester = StressTester(positions, current_prices)
    print(f"\nCurrent Portfolio Value: ${tester.portfolio_value:,.2f}")
    
    # Apply a single historical scenario
    print("\n" + "=" * 80)
    print("Applying Historical Scenario: Global Financial Crisis (2008)")
    print("=" * 80)
    
    # Map generic asset names to scenario factors
    crisis_scenario = StressScenario(
        name="Financial Crisis 2008 (Simplified)",
        description="Applying -37% shock to equities",
        shocks={asset: -0.37 for asset in positions.columns}
    )
    
    result = tester.apply_scenario(crisis_scenario)
    print(f"\nScenario: {result['scenario_name']}")
    print(f"Current Value: ${result['current_portfolio_value']:,.2f}")
    print(f"Stressed Value: ${result['stressed_portfolio_value']:,.2f}")
    print(f"P&L: ${result['pnl']:,.2f} ({result['pnl_percentage']:.2f}%)")
    
    # Apply multiple scenarios
    print("\n" + "=" * 80)
    print("Multi-Scenario Analysis")
    print("=" * 80)
    
    scenarios = [
        StressScenario("Mild Downturn", "10% market decline", 
                      {asset: -0.10 for asset in positions.columns}),
        StressScenario("Moderate Stress", "25% market decline",
                      {asset: -0.25 for asset in positions.columns}),
        StressScenario("Severe Crisis", "45% market decline",
                      {asset: -0.45 for asset in positions.columns}),
        StressScenario("Extreme Event", "60% market decline",
                      {asset: -0.60 for asset in positions.columns})
    ]
    
    comparison = tester.apply_multiple_scenarios(scenarios)
    print("\n", comparison.to_string(index=False))
    
    # Reverse stress test
    print("\n" + "=" * 80)
    print("Reverse Stress Test")
    print("=" * 80)
    
    target_loss = -100000  # Find shock that causes $100k loss
    print(f"\nFinding shock level that causes ${abs(target_loss):,.2f} loss...")
    
    reverse_result = tester.reverse_stress_test(
        loss_threshold=target_loss,
        assets_to_shock=list(positions.columns)
    )
    
    print(f"\nRequired Shock: {reverse_result['required_shock']*100:.2f}%")
    print(f"Resulting P&L: ${reverse_result['resulting_pnl']:,.2f}")
    print(f"Iterations: {reverse_result['iterations']}")
    
    print("\n" + "=" * 80)
    print("Analysis Complete")
    print("=" * 80)
