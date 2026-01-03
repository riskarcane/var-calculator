"""
Example: Basic VaR Calculator Usage
Demonstrates simple VaR calculations with sample data
"""

from var_calculator import VaRCalculator, generate_sample_data
import pandas as pd

def main():
    print("=" * 80)
    print("VaR Calculator - Basic Usage Example")
    print("=" * 80)
    
    # Step 1: Load or generate return data
    print("\n1. Generating sample portfolio returns...")
    returns_df = generate_sample_data(n_assets=5, n_days=252)
    print(f"   Generated {len(returns_df)} days of returns for {len(returns_df.columns)} assets")
    print(f"\n   Sample returns (first 5 rows):")
    print(returns_df.head())
    
    # Step 2: Initialize VaR calculator with custom weights
    print("\n2. Initializing VaR calculator...")
    weights = [0.3, 0.25, 0.2, 0.15, 0.1]
    calculator = VaRCalculator(returns_df, portfolio_weights=weights)
    print(f"   Portfolio weights: {weights}")
    
    # Step 3: Calculate 95% VaR using different methods
    print("\n3. Calculating 95% VaR using all methods...")
    print("=" * 80)
    
    # Historical VaR
    print("\nHistorical Simulation VaR:")
    print("-" * 40)
    hist_var = calculator.historical_var(confidence_level=0.95)
    for key, value in hist_var.items():
        if isinstance(value, float):
            print(f"  {key:.<25} {value:.6f}")
        else:
            print(f"  {key:.<25} {value}")
    
    # Parametric VaR (Normal)
    print("\nParametric VaR (Normal Distribution):")
    print("-" * 40)
    param_var = calculator.parametric_var(confidence_level=0.95, distribution='normal')
    for key, value in param_var.items():
        if isinstance(value, float):
            print(f"  {key:.<25} {value:.6f}")
        else:
            print(f"  {key:.<25} {value}")
    
    # Parametric VaR (t-distribution)
    print("\nParametric VaR (Student's t Distribution):")
    print("-" * 40)
    param_var_t = calculator.parametric_var(confidence_level=0.95, distribution='t')
    for key, value in param_var_t.items():
        if isinstance(value, float):
            print(f"  {key:.<25} {value:.6f}")
        else:
            print(f"  {key:.<25} {value}")
    
    # Monte Carlo VaR
    print("\nMonte Carlo VaR:")
    print("-" * 40)
    mc_var = calculator.monte_carlo_var(confidence_level=0.95, n_simulations=10000)
    for key, value in mc_var.items():
        if isinstance(value, float):
            print(f"  {key:.<25} {value:.6f}")
        else:
            print(f"  {key:.<25} {value}")
    
    # Conditional VaR
    print("\nConditional VaR (Expected Shortfall):")
    print("-" * 40)
    cvar = calculator.conditional_var(confidence_level=0.95)
    for key, value in cvar.items():
        if isinstance(value, float):
            print(f"  {key:.<25} {value:.6f}")
        else:
            print(f"  {key:.<25} {value}")
    
    # Step 4: Compare all methods
    print("\n4. VaR Comparison Summary:")
    print("=" * 80)
    comparison = calculator.calculate_all(confidence_level=0.95)
    print(comparison.to_string(index=False))
    
    # Step 5: Multi-confidence level analysis
    print("\n5. Multi-Confidence Level Analysis:")
    print("=" * 80)
    confidence_levels = [0.90, 0.95, 0.99]
    
    results = []
    for conf in confidence_levels:
        hist = calculator.historical_var(conf)
        cvar_val = calculator.conditional_var(conf)
        results.append({
            'Confidence': f"{conf*100:.0f}%",
            'VaR': hist['VaR'],
            'CVaR': cvar_val['CVaR']
        })
    
    multi_conf_df = pd.DataFrame(results)
    print(multi_conf_df.to_string(index=False))
    
    # Step 6: Interpretation
    print("\n6. Interpretation:")
    print("=" * 80)
    var_95 = hist_var['VaR']
    cvar_95 = cvar['CVaR']
    
    print(f"""
    With 95% confidence, we can say:
    
    - The portfolio is not expected to lose more than {var_95:.4f} in a single day
    - In the worst 5% of cases, losses will exceed {var_95:.4f}
    - The expected loss, conditional on VaR being exceeded, is {cvar_95:.4f}
    
    If portfolio value is $1,000,000:
    - 95% VaR: Maximum expected loss is ${var_95 * 1000000:,.2f}
    - 95% CVaR: Expected loss (if VaR exceeded) is ${cvar_95 * 1000000:,.2f}
    """)
    
    print("\n" + "=" * 80)
    print("Example Complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
