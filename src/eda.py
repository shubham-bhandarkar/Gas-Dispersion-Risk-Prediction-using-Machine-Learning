"""
Exploratory Data Analysis
Generates distribution plots, correlation matrix, and distance analysis.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Import project config
from config import PROCESSED_DIR, FIG_DIR, TARGET, ORIGINAL_TARGET

def load_data():
    """Load the processed dataset."""
    filepath = PROCESSED_DIR / "final_dataset.parquet"
    if not filepath.exists():
        raise FileNotFoundError(
            f"Processed data not found at {filepath}\n"
            "Run data_loader.py first."
        )
    df = pd.read_parquet(filepath)
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df

def plot_target_distribution(df):
    """Histogram of concentration (original and log-transformed)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original concentration
    ax1.hist(df["concentration"], bins=100, color='steelblue', edgecolor='black', alpha=0.7)
    ax1.set_xlabel("Concentration (mg/m³)")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Original Concentration Distribution")
    ax1.axvline(df["concentration"].mean(), color='red', linestyle='--', label=f"Mean: {df['concentration'].mean():.1f}")
    ax1.axvline(df["concentration"].median(), color='green', linestyle='--', label=f"Median: {df['concentration'].median():.1f}")
    ax1.legend()
    
    # Log-transformed concentration
    ax2.hist(df["log_concentration"], bins=100, color='darkorange', edgecolor='black', alpha=0.7)
    ax2.set_xlabel("log(concentration + 1)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Log-Transformed Concentration")
    ax2.axvline(df["log_concentration"].mean(), color='red', linestyle='--', label=f"Mean: {df['log_concentration'].mean():.2f}")
    ax2.axvline(df["log_concentration"].median(), color='green', linestyle='--', label=f"Median: {df['log_concentration'].median():.2f}")
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "concentration_distribution.png", dpi=150)
    plt.close()
    print("✅ Saved: concentration_distribution.png")

def plot_correlation_matrix(df):
    """Correlation heatmap of numeric features."""
    # Select numeric columns (exclude non-feature columns)
    exclude = ["exp", "concentration", "log_concentration", "run_type"]
    numeric_cols = df.select_dtypes(include=np.number).columns
    numeric_cols = [c for c in numeric_cols if c not in exclude]
    

    if len(numeric_cols) > 25:
        # Compute correlation with target
        corr_with_target = df[numeric_cols].corrwith(df[TARGET]).abs().sort_values(ascending=False)
        top_cols = corr_with_target.head(20).index.tolist()
        # Ensure target is included
        if TARGET not in top_cols:
            top_cols = [TARGET] + top_cols[:-1]
        numeric_cols = top_cols
    
    corr = df[numeric_cols].corr()
    
    plt.figure(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap='coolwarm', center=0, 
                annot=True, fmt='.2f', square=True, 
                linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title("Correlation Matrix (Top Features)", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "correlation_matrix.png", dpi=150)
    plt.close()
    print("Saved: correlation_matrix.png")

def plot_distance_analysis(df):
    """Scatter plot of concentration vs distance with log scales."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Sample for performance if dataset is large
    sample = df.sample(min(5000, len(df)), random_state=42)
    
    # Linear scale
    ax1.scatter(sample["arc_distance"], sample["concentration"], 
                alpha=0.4, s=10, c='steelblue')
    ax1.set_xlabel("Arc Distance (m)")
    ax1.set_ylabel("Concentration (mg/m³)")
    ax1.set_title("Concentration vs Distance")
    
    # Log-log scale to show power-law relationship
    ax2.scatter(sample["arc_distance"], sample["concentration"], 
                alpha=0.4, s=10, c='darkorange')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel("Arc Distance (m) [log scale]")
    ax2.set_ylabel("Concentration (mg/m³) [log scale]")
    ax2.set_title("Concentration vs Distance (Log-Log)")
    
    # Fit a power law and show
    from scipy import stats
    log_dist = np.log(sample["arc_distance"] + 1e-6)
    log_conc = np.log(sample["concentration"] + 1e-6)
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_dist, log_conc)
    x_fit = np.logspace(np.log10(sample["arc_distance"].min()), 
                        np.log10(sample["arc_distance"].max()), 100)
    y_fit = np.exp(intercept) * x_fit**slope
    ax2.plot(x_fit, y_fit, 'r--', label=f'Power law: slope={slope:.2f} (R²={r_value**2:.2f})')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / "distance_analysis.png", dpi=150)
    plt.close()
    print("Saved: distance_analysis.png")

def main():
    """Run all EDA plots."""
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    df = load_data()
    print(f"Target variable: {TARGET}")
    print(f"Number of features: {len(df.columns) - 4} (excluding exp, target, etc.)")
    
    # Ensure figure directory exists
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    
    # Generate plots
    plot_target_distribution(df)
    plot_correlation_matrix(df)
    plot_distance_analysis(df)
    
    print("\n" + "=" * 60)
    print("EDA COMPLETE")
    print("=" * 60)
    print(f"Plots saved to: {FIG_DIR}")

if __name__ == "__main__":
    main()