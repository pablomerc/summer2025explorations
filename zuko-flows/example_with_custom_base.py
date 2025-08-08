import torch
import torch.utils.data as data
import torch.optim as optim
import matplotlib.pyplot as plt
from zuko.flows import MAF
from custom_distributions import create_circle_base

# Two moons data generation function
def two_moons(n: int, sigma: float = 1e-1):
    theta = 2 * torch.pi * torch.rand(n)
    label = (theta > torch.pi).float()

    x = torch.stack(
        (
            torch.cos(theta) + label - 1/2,
            torch.sin(theta) + label/2 - 1/4,
        ),
        axis=-1,
    )

    return torch.normal(x, sigma), label

def main():
    # Create dataset
    n_training_samples = 8000
    trainset = data.TensorDataset(*two_moons(n_training_samples))
    trainloader = data.DataLoader(trainset, batch_size=64, shuffle=True)

    # Create MAF with custom circle base distribution
    maf = MAF(features=2, context=0, transforms=5)

    # Set the custom base distribution
    custom_base = create_circle_base(
        loc=torch.zeros(2),
        concentration=1.0,
        sigma=0.1
    )
    maf.base = custom_base

    print("MAF with custom Circle base distribution:")
    print(maf)

    # Training loop
    optimizer = optim.Adam(maf.parameters(), lr=1e-3)
    epochs = 10

    print(f"\nTraining for {epochs} epochs...")
    for epoch in range(epochs):
        losses = []
        for x, _ in trainloader:  # x: [batch, 2]
            dist = maf()
            loss = -dist.log_prob(x).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Epoch {epoch+1}/{epochs} | Loss: {sum(losses)/len(losses):.4f}")

    print("\nTraining completed!")

    # Visualization
    print("\n" + "="*50)
    print("VISUALIZATION: Base vs Target Distributions")
    print("="*50)

    # Generate samples for visualization
    N_viz = 1000

    # Sample from base distribution
    base_samples = maf.base().sample((N_viz,))

    # Sample from trained flow
    flow_samples = maf().sample((N_viz,))

    # Get some training data
    train_data, _ = two_moons(N_viz)

    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 12))

    # Plot base distribution
    ax1.scatter(base_samples[:, 0], base_samples[:, 1], alpha=0.6, s=10)
    ax1.set_title('Base Distribution (Circle)')
    ax1.set_xlim(-2, 2)
    ax1.set_ylim(-2, 2)
    ax1.grid(True, alpha=0.3)

    # Plot target distribution (training data)
    ax2.scatter(train_data[:, 0], train_data[:, 1], alpha=0.6, s=10)
    ax2.set_title('Target Distribution (Two Moons)')
    ax2.set_xlim(-2, 2)
    ax2.set_ylim(-2, 2)
    ax2.grid(True, alpha=0.3)

    # Plot flow samples
    ax3.scatter(flow_samples[:, 0], flow_samples[:, 1], alpha=0.6, s=10)
    ax3.set_title('Flow Samples (Trained)')
    ax3.set_xlim(-2, 2)
    ax3.set_ylim(-2, 2)
    ax3.grid(True, alpha=0.3)

    # Plot comparison
    ax4.scatter(train_data[:, 0], train_data[:, 1], alpha=0.4, s=10, label='Target', color='blue')
    ax4.scatter(flow_samples[:, 0], flow_samples[:, 1], alpha=0.4, s=10, label='Flow', color='red')
    ax4.set_title('Comparison: Target vs Flow')
    ax4.set_xlim(-2, 2)
    ax4.set_ylim(-2, 2)
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
