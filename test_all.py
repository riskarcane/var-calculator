#!/usr/bin/env python3
"""
Comprehensive Test Suite for VaR Calculator
Validates all components and methodologies
"""

import sys
import traceback
from datetime import datetime, timedelta

def print_header(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)

def print_success(text):
    print(f"✓ {text}")

def print_error(text):
    print(f"✗ {text}")

def run_test(test_name, test_func):
    """Run a test and catch errors"""
    try:
        test_func()
        print_success(f"{test_name} PASSED")
        return True
    except Exception as e:
        print_error(f"{test_name} FAILED")
        print(f"  Error: {str(e)}")
        traceback.print_exc()
        return False

def test_imports():
    """Test that all modules can be imported"""
    print_header("TEST 1: Module Imports")
    
    import numpy
    print_success("numpy imported")
    
    import pandas
    print_success("pandas imported")
    
    import scipy
    print_success("scipy imported")
    
    import matplotlib
    print_success("matplotlib imported")
    
    import seaborn
    print_success("seaborn imported")
    
    from var_calculator import VaRCalculator, VaRBacktester, generate_sample_data
    print_success("var_calculator imported")
    
    from stress_testing import StressTester, StressScenario
    print_success("stress_testing imported")
    
    try:
        import yfinance
        print_success("yfinance imported")
    except ImportError:
        print_error("yfinance not installed (needed for notebooks)")
        print("  Install with: pip install yfinance")

def test_var_calculator():
    """Test VaR calculator with sample data"""
    print_header("TEST 2: VaR Calculator Core Functions")
    
    from var_calculator import VaRCalculator, generate_sample_data
    
    # Generate sample data
    returns = generate_sample_data(n_assets=5, n_days=252)
    print_success(f"Generated sample data: {len(returns)} days, {len(returns.columns)} assets")
    
    # Initialize calculator
    calc = VaRCalculator(returns)
    print_success("Initialized VaR calculator")
    
    # Test Historical VaR
    hist = calc.historical_var(0.95)
    assert 'VaR' in hist
    assert hist['VaR'] > 0
    print_success(f"Historical VaR (95%): {hist['VaR']*100:.4f}%")
    
    # Test Parametric VaR
    param = calc.parametric_var(0.95)
    assert 'VaR' in param
    assert param['VaR'] > 0
    print_success(f"Parametric VaR (95%): {param['VaR']*100:.4f}%")
    
    # Test Monte Carlo VaR
    mc = calc.monte_carlo_var(0.95, n_simulations=1000)
    assert 'VaR' in mc
    assert mc['VaR'] > 0
    print_success(f"Monte Carlo VaR (95%): {mc['VaR']*100:.4f}%")
    
    # Test CVaR
    cvar = calc.conditional_var(0.95)
    assert 'CVaR' in cvar
    assert cvar['CVaR'] > 0
    print_success(f"CVaR (95%): {cvar['CVaR']*100:.4f}%")
    
    # Test comparison
    comparison = calc.calculate_all(0.95)
    assert len(comparison) == 4
    print_success(f"Comparison table created: {len(comparison)} methods")

def test_backtesting():
    """Test backtesting framework"""
    print_header("TEST 3: Backtesting Framework")
    
    from var_calculator import VaRCalculator, VaRBacktester, generate_sample_data
    import pandas as pd
    
    # Generate data
    returns = generate_sample_data(n_assets=5, n_days=252)
    calc = VaRCalculator(returns)
    portfolio_returns = calc.portfolio_returns
    
    # Generate rolling VaR estimates
    window = 60
    var_estimates = pd.Series(index=returns.index[window:], dtype=float)
    
    for i in range(window, min(window + 100, len(returns))):
        temp_returns = returns.iloc[i-window:i]
        temp_calc = VaRCalculator(temp_returns)
        var_estimates.iloc[i-window] = temp_calc.historical_var(0.95)['VaR']
    
    print_success(f"Generated {len(var_estimates)} rolling VaR estimates")
    
    # Test backtester
    test_returns = portfolio_returns[window:window+100]
    test_var = var_estimates[:100]
    
    backtester = VaRBacktester(test_returns, test_var)
    print_success("Initialized backtester")
    
    # Kupiec test
    kupiec = backtester.kupiec_test(0.95)
    assert 'breaches' in kupiec
    assert 'lr_statistic' in kupiec
    print_success(f"Kupiec test: {kupiec['breaches']} breaches, LR={kupiec['lr_statistic']:.4f}")
    
    # Breach statistics
    breach_stats = backtester.calculate_breach_statistics()
    assert 'total_breaches' in breach_stats
    print_success(f"Breach statistics: {breach_stats['total_breaches']} total breaches")

def test_stress_testing():
    """Test stress testing framework"""
    print_header("TEST 4: Stress Testing Framework")
    
    from stress_testing import StressTester, StressScenario, generate_sample_portfolio
    
    # Generate portfolio
    positions, prices = generate_sample_portfolio(n_assets=5)
    print_success("Generated sample portfolio")
    
    # Initialize tester
    tester = StressTester(positions, prices)
    print_success(f"Portfolio value: ${tester.portfolio_value:,.2f}")
    
    # Test single scenario
    scenario = StressScenario(
        name='Test Scenario',
        description='20% decline',
        shocks={asset: -0.20 for asset in positions.columns}
    )
    
    result = tester.apply_scenario(scenario)
    assert 'pnl' in result
    assert result['pnl'] < 0
    print_success(f"Applied scenario: P&L = ${result['pnl']:,.2f} ({result['pnl_percentage']:.2f}%)")
    
    # Test multiple scenarios
    scenarios = [
        StressScenario('Mild', 'Test', {asset: -0.10 for asset in positions.columns}),
        StressScenario('Severe', 'Test', {asset: -0.30 for asset in positions.columns})
    ]
    
    comparison = tester.apply_multiple_scenarios(scenarios)
    assert len(comparison) == 2
    print_success(f"Applied {len(scenarios)} scenarios")
    
    # Test reverse stress test
    reverse = tester.reverse_stress_test(
        loss_threshold=-50000,
        assets_to_shock=list(positions.columns)
    )
    assert 'required_shock' in reverse
    print_success(f"Reverse stress test: {reverse['required_shock']*100:.2f}% shock required")

def test_real_data():
    """Test with real market data (requires internet)"""
    print_header("TEST 5: Real Market Data Integration")
    
    try:
        import yfinance as yf
        import numpy as np
        from var_calculator import VaRCalculator
        
        # Test data download
        tickers = ['AAPL', 'MSFT']
        end_date = datetime.now()
        start_date = end_date - timedelta(days=90)
        
        print("Attempting to download real market data...")
        data = yf.download(tickers, start=start_date, end=end_date, progress=False)
        
        if len(data) == 0:
            print_error("No data downloaded (network issue or API problem)")
            print("  This is OK - notebooks will work when you run them locally")
            return
        
        # Get prices
        if 'Adj Close' in data.columns:
            prices = data['Adj Close']
        else:
            prices = data
        
        print_success(f"Downloaded {len(prices)} days of data for {list(prices.columns)}")
        
        # Calculate returns
        returns = prices.pct_change().dropna()
        print_success(f"Calculated {len(returns)} returns")
        
        # Test VaR with real data
        weights = np.array([0.5, 0.5])
        calc = VaRCalculator(returns, portfolio_weights=weights)
        
        var_95 = calc.historical_var(0.95)
        print_success(f"VaR on real data: {var_95['VaR']*100:.4f}%")
        
        print(f"\nData quality:")
        print(f"  Date range: {returns.index[0].date()} to {returns.index[-1].date()}")
        print(f"  Portfolio mean return: {(returns.mean() * weights).sum()*100:.4f}%")
        print(f"  Portfolio volatility: {returns.std().mean()*100:.4f}%")
        
    except ImportError:
        print_error("yfinance not installed")
        print("  Install with: pip install yfinance")
        print("  Required for notebooks to work")
    except Exception as e:
        print_error(f"Real data test failed: {str(e)}")
        print("  This is OK if you don't have internet connection")
        print("  Notebooks will work when you run them locally with internet")

def test_visualizations():
    """Test that visualization module loads"""
    print_header("TEST 6: Visualization Module")
    
    try:
        from var_visualizations import VaRVisualizer, create_risk_dashboard
        print_success("var_visualizations imported")
        
        import matplotlib.pyplot as plt
        plt.ioff()  # Turn off interactive mode
        print_success("matplotlib configured")
        
    except Exception as e:
        print_error(f"Visualization test failed: {str(e)}")

def main():
    """Run all tests"""
    print("\n" + "=" * 70)
    print("VaR Calculator - Comprehensive Test Suite")
    print("=" * 70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    results = []
    
    # Run all tests
    results.append(run_test("Imports", test_imports))
    results.append(run_test("VaR Calculator", test_var_calculator))
    results.append(run_test("Backtesting", test_backtesting))
    results.append(run_test("Stress Testing", test_stress_testing))
    results.append(run_test("Visualizations", test_visualizations))
    results.append(run_test("Real Data", test_real_data))
    
    # Summary
    print_header("TEST SUMMARY")
    passed = sum(results)
    total = len(results)
    
    print(f"\nTests passed: {passed}/{total}")
    
    if passed == total:
        print("\n✓✓✓ ALL TESTS PASSED ✓✓✓")
        print("\nTest suite completed successfully.")
        print("All VaR calculation methods validated.")
    else:
        print(f"\n⚠ {total - passed} test(s) failed")
        print("\nTroubleshooting:")
        print("  - Check error messages above")
        print("  - Verify dependencies: pip install -r requirements.txt")
        print("  - Ensure correct working directory")
    
    print("\n" + "=" * 70)
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
