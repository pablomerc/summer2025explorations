import torch
import matplotlib.pyplot as plt
from custom_distributions import (
    create_circle_base,
    create_asymmetric_gaussian_base,
    create_banana_base,
    create_cross_base,
    create_spiral_base
)
from zuko.lazy import UnconditionalDistribution
from torch.distributions import MultivariateNormal

def test_asymmetric_distributions():
    """Test and visualize all asymmetric base distributions."""

    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Asymmetric Base Distributions for MAF Flows', fontsize=16)

    # Define all distributions to test
    distributions_to_test = [
        ("Symmetric Gaussian", UnconditionalDistribution(
            MultivariateNormal,
            loc=torch.zeros(2),
            covariance_matrix=torch.eye(2) * 2.0
        )),
        ("Asymmetric Gaussian", create_asymmetric_gaussian_base(
            loc=torch.zeros(2),
            scale_x=1.0,
            scale_y=2.0,
            correlation=0.7
        )),
        ("Banana", create_banana_base(
            loc=torch.zeros(2),
            scale=1.0,
            bend=0.5
        )),
        ("Cross", create_cross_base(
            loc=torch.zeros(2),
            scale=0.3,
            length=2.0
        )),
        ("Spiral", create_spiral_base(
            loc=torch.zeros(2),
            turns=3,
            radius=1.0,
            sigma=0.1
        )),
        ("Circle", create_circle_base(
            loc=torch.zeros(2),
            concentration=1.0,
            sigma=0.1
        ))
    ]

    # Test each distribution
    for idx, (name, dist) in enumerate(distributions_to_test):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]

        # Sample from the distribution
        samples = dist().sample((1000,))
        samples_np = samples.numpy()

        # Compute log probabilities for coloring
        log_probs = dist().log_prob(samples)

        # Plot
        scatter = ax.scatter(samples_np[:, 0], samples_np[:, 1],
                           c=log_probs.numpy(), cmap='viridis',
                           alpha=0.6, s=20)
        ax.set_title(name, fontsize=12)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)

        # Add colorbar
        plt.colorbar(scatter, ax=ax, label='Log Probability')

        # Print statistics
        print(f"{name}:")
        print(f"  Mean: {samples_np.mean(axis=0)}")
        print(f"  Std: {samples_np.std(axis=0)}")
        print(f"  Log prob mean: {log_probs.mean().item():.4f}")
        print(f"  Log prob std: {log_probs.std().item():.4f}")
        print()

    plt.tight_layout()
    plt.show()

def compare_with_symmetric():
    """Compare asymmetric vs symmetric base distributions."""

    # Create asymmetric and symmetric distributions
    asymmetric = create_asymmetric_gaussian_base(
        loc=torch.zeros(2),
        scale_x=1.0,
        scale_y=2.0,
        correlation=0.7
    )

    symmetric = UnconditionalDistribution(
        MultivariateNormal,
        loc=torch.zeros(2),
        covariance_matrix=torch.eye(2) * 2.0
    )

    # Sample from both
    asym_samples = asymmetric().sample((1000,))
    sym_samples = symmetric().sample((1000,))

    # Plot comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Asymmetric
    asym_log_probs = asymmetric().log_prob(asym_samples)
    scatter1 = ax1.scatter(asym_samples[:, 0], asym_samples[:, 1],
                          c=asym_log_probs, cmap='viridis', alpha=0.6, s=20)
    ax1.set_title('Asymmetric Gaussian Base')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-4, 4)
    ax1.set_ylim(-4, 4)
    plt.colorbar(scatter1, ax=ax1, label='Log Probability')

    # Symmetric
    sym_log_probs = symmetric().log_prob(sym_samples)
    scatter2 = ax2.scatter(sym_samples[:, 0], sym_samples[:, 1],
                          c=sym_log_probs, cmap='viridis', alpha=0.6, s=20)
    ax2.set_title('Symmetric Gaussian Base')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-4, 4)
    ax2.set_ylim(-4, 4)
    plt.colorbar(scatter2, ax=ax2, label='Log Probability')

    plt.tight_layout()
    plt.show()

    # Print comparison statistics
    print("Comparison Statistics:")
    print(f"Asymmetric - Mean: {asym_samples.mean(axis=0)}, Std: {asym_samples.std(axis=0)}")
    print(f"Symmetric - Mean: {sym_samples.mean(axis=0)}, Std: {sym_samples.std(axis=0)}")
    print(f"Asymmetric - Log prob mean: {asym_log_probs.mean().item():.4f}")
    print(f"Symmetric - Log prob mean: {sym_log_probs.mean().item():.4f}")

if __name__ == "__main__":
    print("Testing all asymmetric base distributions...")
    test_asymmetric_distributions()

    print("\nComparing asymmetric vs symmetric...")
    compare_with_symmetric()
