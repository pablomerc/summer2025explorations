#!/usr/bin/env python3
"""
Example: Calculating Mutual Information between Two Random Variables
using the mutinfo package.

This example demonstrates how to use different mutual information estimators
available in the codebase.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal

# Add the mutinfo package to the path
import sys
sys.path.append('MI-normalizing-gaussian/mutinfo/source/python')

# Import the estimators
from mutinfo.estimators.knn import KSG, WKL
from mutinfo.estimators.smi import SMI, PCMI, CCMI
from mutinfo.distributions.base import CorrelatedNormal

def generate_correlated_gaussian_data(n_samples=1000, correlation=0.8, dim_x=2, dim_y=2):
    """
    Generate correlated Gaussian data with known mutual information.

    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    correlation : float
        Correlation coefficient between variables
    dim_x, dim_y : int
        Dimensions of X and Y variables

    Returns:
    --------
    x, y : numpy.ndarray
        Samples from correlated Gaussian distribution
    true_mi : float
        True mutual information value
    """
    # Create a correlated Gaussian distribution
    rv = CorrelatedNormal(correlation, dim_x, dim_y)
    x, y = rv.rvs(n_samples)

    # Calculate true mutual information
    true_mi = rv.mutual_information()

    return x, y, true_mi

def estimate_mutual_information(x, y, methods=['ksg', 'wkl', 'smi']):
    """
    Estimate mutual information using different methods.

    Parameters:
    -----------
    x, y : numpy.ndarray
        Samples from the two random variables
    methods : list
        List of methods to use for estimation

    Returns:
    --------
    results : dict
        Dictionary with estimated MI values for each method
    """
    results = {}

    # Ensure data is in the right format (n_samples, features)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    print(f"Data shapes: X={x.shape}, Y={y.shape}")

    # Method 1: KSG (Kraskov-Stogbauer-Grassberger)
    if 'ksg' in methods:
        print("\n--- Using KSG Estimator ---")
        ksg_estimator = KSG(k_neighbors=5)
        mi_ksg = ksg_estimator(x, y)
        results['KSG'] = mi_ksg
        print(f"KSG MI estimate: {mi_ksg:.4f}")

    # Method 2: WKL (Weighted Kozachenko-Leonenko)
    if 'wkl' in methods:
        print("\n--- Using WKL Estimator ---")
        wkl_estimator = WKL(k_neighbors=5)
        mi_wkl = wkl_estimator(x, y)
        results['WKL'] = mi_wkl
        print(f"WKL MI estimate: {mi_wkl:.4f}")

    # Method 3: SMI (Sliced Mutual Information)
    if 'smi' in methods:
        print("\n--- Using SMI Estimator ---")
        # Create SMI estimator with KSG as base estimator
        smi_estimator = SMI(
            estimator=KSG(k_neighbors=5),
            projection_dim=1,  # Project to 1D
            n_projection_samples=32  # Number of random projections
        )
        mi_smi = smi_estimator(x, y)
        results['SMI'] = mi_smi
        print(f"SMI MI estimate: {mi_smi:.4f}")

    # Method 4: PCMI (Principal Component Mutual Information)
    if 'pcmi' in methods:
        print("\n--- Using PCMI Estimator ---")
        pcmi_estimator = PCMI(
            estimator=KSG(k_neighbors=5),
            projection_dim=1
        )
        mi_pcmi = pcmi_estimator(x, y)
        results['PCMI'] = mi_pcmi
        print(f"PCMI MI estimate: {mi_pcmi:.4f}")

    # Method 5: CCMI (Canonical Correlation Mutual Information)
    if 'ccmi' in methods:
        print("\n--- Using CCMI Estimator ---")
        ccmi_estimator = CCMI(
            estimator=KSG(k_neighbors=5),
            projection_dim=1
        )
        mi_ccmi = ccmi_estimator(x, y)
        results['CCMI'] = mi_ccmi
        print(f"CCMI MI estimate: {mi_ccmi:.4f}")

    return results

def plot_results(x, y, true_mi, estimated_mi):
    """
    Plot the data and comparison of estimated vs true MI.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Scatter plot of the data
    axes[0].scatter(x[:, 0], y[:, 0], alpha=0.6, s=20)
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    axes[0].set_title(f'Correlated Gaussian Data\n(True MI = {true_mi:.4f})')
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Comparison of estimates
    methods = list(estimated_mi.keys())
    estimates = list(estimated_mi.values())

    x_pos = np.arange(len(methods))
    axes[1].bar(x_pos, estimates, alpha=0.7, label='Estimated MI')
    axes[1].axhline(y=true_mi, color='red', linestyle='--', label=f'True MI = {true_mi:.4f}')
    axes[1].set_xlabel('Estimation Method')
    axes[1].set_ylabel('Mutual Information')
    axes[1].set_title('Comparison of MI Estimates')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(methods, rotation=45)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def main():
    """
    Main function demonstrating mutual information estimation.
    """
    print("=== Mutual Information Estimation Example ===\n")

    # Set random seed for reproducibility
    np.random.seed(42)

    # Generate correlated Gaussian data
    print("Generating correlated Gaussian data...")
    correlation = 0.8
    n_samples = 1000
    dim_x, dim_y = 2, 2

    x, y, true_mi = generate_correlated_gaussian_data(
        n_samples=n_samples,
        correlation=correlation,
        dim_x=dim_x,
        dim_y=dim_y
    )

    print(f"Generated {n_samples} samples with correlation {correlation}")
    print(f"True mutual information: {true_mi:.4f}")

    # Estimate mutual information using different methods
    estimated_mi = estimate_mutual_information(
        x, y,
        methods=['ksg', 'wkl', 'smi', 'pcmi', 'ccmi']
    )

    # Print summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"True MI: {true_mi:.4f}")
    print("-" * 30)
    for method, estimate in estimated_mi.items():
        error = abs(estimate - true_mi)
        print(f"{method:6s}: {estimate:.4f} (error: {error:.4f})")

    # Plot results
    plot_results(x, y, true_mi, estimated_mi)

    # Example with different correlation values
    print("\n" + "="*50)
    print("TESTING DIFFERENT CORRELATION VALUES")
    print("="*50)

    correlations = [0.1, 0.3, 0.5, 0.7, 0.9]
    results_by_correlation = {}

    for corr in correlations:
        print(f"\nCorrelation: {corr}")
        x_temp, y_temp, true_mi_temp = generate_correlated_gaussian_data(
            n_samples=500, correlation=corr, dim_x=1, dim_y=1
        )

        # Use only KSG for speed
        ksg_estimator = KSG(k_neighbors=5)
        estimated_mi_temp = ksg_estimator(x_temp, y_temp)

        results_by_correlation[corr] = {
            'true': true_mi_temp,
            'estimated': estimated_mi_temp,
            'error': abs(estimated_mi_temp - true_mi_temp)
        }

        print(f"  True MI: {true_mi_temp:.4f}")
        print(f"  Estimated MI: {estimated_mi_temp:.4f}")
        print(f"  Error: {abs(estimated_mi_temp - true_mi_temp):.4f}")

    # Plot correlation vs MI
    fig, ax = plt.subplots(figsize=(8, 6))
    corrs = list(results_by_correlation.keys())
    true_mis = [results_by_correlation[c]['true'] for c in corrs]
    est_mis = [results_by_correlation[c]['estimated'] for c in corrs]

    ax.plot(corrs, true_mis, 'o-', label='True MI', linewidth=2, markersize=8)
    ax.plot(corrs, est_mis, 's-', label='Estimated MI (KSG)', linewidth=2, markersize=8)
    ax.set_xlabel('Correlation Coefficient')
    ax.set_ylabel('Mutual Information')
    ax.set_title('Mutual Information vs Correlation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    main()
