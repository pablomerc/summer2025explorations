#!/usr/bin/env python3
"""
Sliced Mutual Information (SMI) Estimation Example

This example demonstrates how to use the Sliced Mutual Information estimator,
which is designed to handle high-dimensional data by projecting it to lower
dimensions before estimating mutual information.

Reference: Z. Goldfeld, K. Greenewald and T. Nuradha, "k-Sliced Mutual Information:
A Quantitative Study of Scalability with Dimension". NeurIPS, 2022.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys

# Add the mutinfo package to the path
sys.path.append('MI-normalizing-gaussian/mutinfo/source/python')

# Import the estimators
from mutinfo.estimators.knn import KSG
from mutinfo.estimators.smi import SMI, PCMI, CCMI
from mutinfo.distributions.base import CorrelatedNormal

def generate_high_dimensional_data(n_samples=1000, correlation=0.8, dim_x=10, dim_y=5):
    """
    Generate high-dimensional correlated Gaussian data.

    Parameters:
    -----------
    n_samples : int
        Number of samples
    correlation : float
        Correlation coefficient
    dim_x, dim_y : int
        Dimensions of X and Y variables

    Returns:
    --------
    x, y : numpy.ndarray
        High-dimensional samples
    true_mi : float
        True mutual information
    """
    # Create correlated Gaussian distribution
    rv = CorrelatedNormal(correlation, dim_x, dim_y)
    x, y = rv.rvs(n_samples)
    true_mi = rv.mutual_information()

    return x, y, true_mi

def compare_estimators(x, y, true_mi):
    """
    Compare different mutual information estimators.

    Parameters:
    -----------
    x, y : numpy.ndarray
        Data samples
    true_mi : float
        True mutual information value
    """
    print(f"Data shapes: X={x.shape}, Y={y.shape}")
    print(f"True mutual information: {true_mi:.4f}")
    print("-" * 60)

    results = {}

    # 1. Direct KSG estimation (may struggle with high dimensions)
    print("1. Direct KSG estimation:")
    try:
        ksg_direct = KSG(k_neighbors=5)
        mi_direct = ksg_direct(x, y)
        results['KSG Direct'] = mi_direct
        print(f"   Result: {mi_direct:.4f}")
    except Exception as e:
        print(f"   Error: {e}")
        results['KSG Direct'] = None

    # 2. Sliced Mutual Information (SMI)
    print("\n2. Sliced Mutual Information (SMI):")
    try:
        # Create SMI estimator with different projection dimensions
        smi_estimator = SMI(
            estimator=KSG(k_neighbors=5),
            projection_dim=1,  # Project to 1D
            n_projection_samples=64  # Number of random projections
        )
        mi_smi = smi_estimator(x, y)
        results['SMI (1D)'] = mi_smi
        print(f"   Result: {mi_smi:.4f}")
    except Exception as e:
        print(f"   Error: {e}")
        results['SMI (1D)'] = None

    # 3. SMI with 2D projections
    print("\n3. SMI with 2D projections:")
    try:
        smi_2d = SMI(
            estimator=KSG(k_neighbors=5),
            projection_dim=2,
            n_projection_samples=32
        )
        mi_smi_2d = smi_2d(x, y)
        results['SMI (2D)'] = mi_smi_2d
        print(f"   Result: {mi_smi_2d:.4f}")
    except Exception as e:
        print(f"   Error: {e}")
        results['SMI (2D)'] = None

    # 4. Principal Component Mutual Information (PCMI)
    print("\n4. Principal Component Mutual Information (PCMI):")
    try:
        pcmi_estimator = PCMI(
            estimator=KSG(k_neighbors=5),
            projection_dim=1
        )
        mi_pcmi = pcmi_estimator(x, y)
        results['PCMI'] = mi_pcmi
        print(f"   Result: {mi_pcmi:.4f}")
    except Exception as e:
        print(f"   Error: {e}")
        results['PCMI'] = None

    # 5. Canonical Correlation Mutual Information (CCMI)
    print("\n5. Canonical Correlation Mutual Information (CCMI):")
    try:
        ccmi_estimator = CCMI(
            estimator=KSG(k_neighbors=5),
            projection_dim=1
        )
        mi_ccmi = ccmi_estimator(x, y)
        results['CCMI'] = mi_ccmi
        print(f"   Result: {mi_ccmi:.4f}")
    except Exception as e:
        print(f"   Error: {e}")
        results['CCMI'] = None

    return results

def plot_comparison(results, true_mi):
    """
    Plot comparison of different estimators.
    """
    # Filter out None results
    valid_results = {k: v for k, v in results.items() if v is not None}

    if not valid_results:
        print("No valid results to plot.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Plot 1: Bar chart of estimates
    methods = list(valid_results.keys())
    estimates = list(valid_results.values())

    x_pos = np.arange(len(methods))
    bars = ax1.bar(x_pos, estimates, alpha=0.7, color='skyblue')
    ax1.axhline(y=true_mi, color='red', linestyle='--', linewidth=2, label=f'True MI = {true_mi:.4f}')

    # Add value labels on bars
    for bar, estimate in zip(bars, estimates):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{estimate:.3f}', ha='center', va='bottom')

    ax1.set_xlabel('Estimation Method')
    ax1.set_ylabel('Mutual Information')
    ax1.set_title('Comparison of MI Estimators')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(methods, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Error comparison
    errors = [abs(est - true_mi) for est in estimates]
    bars2 = ax2.bar(x_pos, errors, alpha=0.7, color='lightcoral')

    # Add error labels on bars
    for bar, error in zip(bars2, errors):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{error:.3f}', ha='center', va='bottom')

    ax2.set_xlabel('Estimation Method')
    ax2.set_ylabel('Absolute Error')
    ax2.set_title('Estimation Errors')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(methods, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def test_dimensionality_scaling():
    """
    Test how different estimators scale with dimensionality.
    """
    print("\n" + "="*60)
    print("DIMENSIONALITY SCALING TEST")
    print("="*60)

    n_samples = 500
    correlation = 0.7
    dimensions = [2, 5, 10, 15, 20]

    results_by_dim = {}

    for dim in dimensions:
        print(f"\nTesting with dimension {dim}:")
        x, y, true_mi = generate_high_dimensional_data(
            n_samples=n_samples,
            correlation=correlation,
            dim_x=dim,
            dim_y=dim
        )

        # Test SMI with different projection dimensions
        try:
            # SMI with 1D projection
            smi_1d = SMI(KSG(k_neighbors=5), projection_dim=1, n_projection_samples=32)
            mi_smi_1d = smi_1d(x, y)

            # SMI with 2D projection
            smi_2d = SMI(KSG(k_neighbors=5), projection_dim=2, n_projection_samples=16)
            mi_smi_2d = smi_2d(x, y)

            results_by_dim[dim] = {
                'true': true_mi,
                'smi_1d': mi_smi_1d,
                'smi_2d': mi_smi_2d,
                'error_1d': abs(mi_smi_1d - true_mi),
                'error_2d': abs(mi_smi_2d - true_mi)
            }

            print(f"  True MI: {true_mi:.4f}")
            print(f"  SMI (1D): {mi_smi_1d:.4f} (error: {abs(mi_smi_1d - true_mi):.4f})")
            print(f"  SMI (2D): {mi_smi_2d:.4f} (error: {abs(mi_smi_2d - true_mi):.4f})")

        except Exception as e:
            print(f"  Error: {e}")
            results_by_dim[dim] = None

    # Plot scaling results
    valid_dims = [d for d in dimensions if results_by_dim[d] is not None]
    if valid_dims:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        true_mis = [results_by_dim[d]['true'] for d in valid_dims]
        smi_1d_mis = [results_by_dim[d]['smi_1d'] for d in valid_dims]
        smi_2d_mis = [results_by_dim[d]['smi_2d'] for d in valid_dims]

        # Plot 1: MI estimates vs dimension
        ax1.plot(valid_dims, true_mis, 'o-', label='True MI', linewidth=2, markersize=8)
        ax1.plot(valid_dims, smi_1d_mis, 's-', label='SMI (1D)', linewidth=2, markersize=8)
        ax1.plot(valid_dims, smi_2d_mis, '^-', label='SMI (2D)', linewidth=2, markersize=8)
        ax1.set_xlabel('Dimension')
        ax1.set_ylabel('Mutual Information')
        ax1.set_title('MI Estimates vs Dimension')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Errors vs dimension
        errors_1d = [results_by_dim[d]['error_1d'] for d in valid_dims]
        errors_2d = [results_by_dim[d]['error_2d'] for d in valid_dims]

        ax2.plot(valid_dims, errors_1d, 's-', label='SMI (1D) Error', linewidth=2, markersize=8)
        ax2.plot(valid_dims, errors_2d, '^-', label='SMI (2D) Error', linewidth=2, markersize=8)
        ax2.set_xlabel('Dimension')
        ax2.set_ylabel('Absolute Error')
        ax2.set_title('Estimation Errors vs Dimension')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

def main():
    """
    Main function demonstrating Sliced Mutual Information estimation.
    """
    print("=== Sliced Mutual Information Estimation Example ===\n")

    # Set random seed for reproducibility
    np.random.seed(42)

    # Generate high-dimensional data
    print("Generating high-dimensional correlated Gaussian data...")
    x, y, true_mi = generate_high_dimensional_data(
        n_samples=1000,
        correlation=0.8,
        dim_x=10,
        dim_y=5
    )

    # Compare different estimators
    results = compare_estimators(x, y, true_mi)

    # Plot results
    plot_comparison(results, true_mi)

    # Test dimensionality scaling
    test_dimensionality_scaling()

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("The Sliced Mutual Information (SMI) estimator is designed to handle")
    print("high-dimensional data by projecting it to lower dimensions before")
    print("estimating mutual information. This approach helps overcome the")
    print("curse of dimensionality that affects traditional k-NN estimators.")
    print("\nKey advantages of SMI:")
    print("- Scales better with high dimensions")
    print("- Uses random orthogonal projections")
    print("- Averages over multiple projections for robustness")
    print("- Can be combined with any base MI estimator")

if __name__ == "__main__":
    main()
