import torch
from zuko.flows import MAF
from zuko.lazy import UnconditionalDistribution
from torch.distributions import MultivariateNormal
import torch.utils.data as data
import torch.optim as optim
import matplotlib.pyplot as plt

from custom_distributions import (
    create_circle_base,
    create_asymmetric_gaussian_base,
    create_banana_base,
    create_cross_base,
    create_spiral_base
)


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


# # Create a custom 2D base distribution (full-covariance Gaussian)
# loc = torch.zeros(2)
# cov = torch.eye(2) * 2.0
# # cov=torch.tensor([[1.0, 2.0], [0.0, 1.0]])
# custom_base = UnconditionalDistribution(
#     MultivariateNormal, loc=loc, covariance_matrix=cov)




# Choose which asymmetric base distribution to use
# Uncomment one of these options:

# Option 1: Asymmetric Gaussian (elliptical with correlation)
custom_base = create_asymmetric_gaussian_base(
    loc=torch.zeros(2),      # mean
    scale_x=1.0,             # x-axis scale
    scale_y=2.0,             # y-axis scale (larger = more stretched)
    correlation=0.7          # correlation between x and y
)

# Option 2: Banana-shaped distribution
# custom_base = create_banana_base(
#     loc=torch.zeros(2),      # mean
#     scale=1.0,               # base Gaussian scale
#     bend=0.5                 # how much to bend (higher = more curved)
# )

# Option 3: Cross-shaped distribution
# custom_base = create_cross_base(
#     loc=torch.zeros(2),      # mean
#     scale=0.3,               # width of each arm
#     length=2.0               # length of each arm
# )

# Option 4: Spiral distribution
# custom_base = create_spiral_base(
#     loc=torch.zeros(2),      # mean
#     turns=3,                 # number of spiral turns
#     radius=1.0,              # maximum radius
#     sigma=0.1                # noise level
# )

# Option 5: Circle distribution (already asymmetric)
# custom_base = create_circle_base(
#     loc=torch.zeros(2),      # mean direction
#     concentration=1.0,       # how concentrated around the mean
#     sigma=0.1               # noise level
# )

# Option 6: Original symmetric Gaussian (for comparison)
# custom_base = UnconditionalDistribution(
#     MultivariateNormal,
#     loc=torch.zeros(2),
#     covariance_matrix=torch.eye(2) * 2.0
# )


print("Custom asymmetric base distribution:")
print(custom_base)

# Create dataset
# n_training_samples = 16384
n_training_samples=16000
trainset = data.TensorDataset(*two_moons(n_training_samples))
trainloader = data.DataLoader(trainset, batch_size=64, shuffle=True)

# Create MAF for 2D data with custom base distribution
maf = MAF(features=2, context=0, transforms=5)

maf.base = custom_base

print("MAF with custom base distribution:")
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

# Visualization: Base vs Target distributions and transformation mapping
print("\n" + "="*50)
print("VISUALIZATION: Base vs Target Distributions")
print("="*50)

# Generate samples for visualization
N_viz = 1000
with torch.no_grad():
    # Sample from base distribution
    base_dist = maf.base()
    base_samples = base_dist.sample((N_viz,))
    base_log_probs = base_dist.log_prob(base_samples)

    # Instead of transforming base samples (which can be unstable),
    # let's sample from the flow and then map back to base using inverse transform
    flow_dist = maf()
    direct_samples = flow_dist.sample((N_viz,))
    direct_log_probs = flow_dist.log_prob(direct_samples)

    # Map the direct samples back to base using inverse transform
    transform = flow_dist.transform
    base_from_direct = transform.inv(direct_samples)
    base_from_direct_log_probs = base_dist.log_prob(base_from_direct)

# Convert to numpy for plotting
base_samples_np = base_samples.numpy()
direct_samples_np = direct_samples.numpy()
base_from_direct_np = base_from_direct.numpy()

# Generate and plot the training data for subplot
with torch.no_grad():
    train_data, _ = two_moons(N_viz)
    train_data_np = train_data.numpy()

# Create the 2x2 visualization
fig, axes = plt.subplots(2, 2, figsize=(8, 8))

# Plot 1: Base distribution
ax1 = axes[0, 0]
scatter1 = ax1.scatter(base_samples_np[:, 0], base_samples_np[:, 1],
           c=base_log_probs.numpy(), cmap='viridis', alpha=0.6, s=20)
ax1.set_title('Asymmetric Base Distribution')
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(-4, 4)
ax1.set_ylim(-4, 4)
plt.colorbar(scatter1, ax=ax1, label='Log Probability')

# Plot 2: Direct sampling from flow
ax2 = axes[0, 1]
scatter2 = ax2.scatter(direct_samples_np[:, 0], direct_samples_np[:, 1],
           c=direct_log_probs.numpy(), cmap='viridis', alpha=0.6, s=20)
ax2.set_title('Direct Sampling from Flow\n(Target Distribution)')
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(-2, 2)
ax2.set_ylim(-2, 2)
plt.colorbar(scatter2, ax=ax2, label='Log Probability')

# Plot 3: Base from direct samples
ax3 = axes[1, 0]
scatter3 = ax3.scatter(base_from_direct_np[:, 0], base_from_direct_np[:, 1],
           c=base_from_direct_log_probs.numpy(), cmap='viridis', alpha=0.6, s=20)
ax3.set_title('Base from Direct Samples\n(Sampling Flow and then Inverse Transform)')
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.grid(True, alpha=0.3)
ax3.set_xlim(-4, 4)
ax3.set_ylim(-4, 4)
plt.colorbar(scatter3, ax=ax3, label='Log Probability')

# Plot 4: Training data (two moons)
ax4 = axes[1, 1]
ax4.scatter(train_data_np[:, 0], train_data_np[:, 1], alpha=0.6, s=20, c='tab:purple')
ax4.set_title('Training Data: Two Moons Distribution')
ax4.set_xlabel('X')
ax4.set_ylabel('Y')
ax4.grid(True, alpha=0.3)
ax4.set_xlim(-2, 2)
ax4.set_ylim(-2, 2)

plt.tight_layout()
plt.show()

# Print statistics
print(f"\nStatistics:")
print(f"Base samples - Mean: {base_samples_np.mean(axis=0)}, Std: {base_samples_np.std(axis=0)}")
print(f"Direct samples - Mean: {direct_samples_np.mean(axis=0)}, Std: {direct_samples_np.std(axis=0)}")
print(f"Base from direct samples - Mean: {base_from_direct_np.mean(axis=0)}, Std: {base_from_direct_np.std(axis=0)}")
print(f"\nLog probability statistics:")
print(f"Base log probs - Mean: {base_log_probs.mean().item():.4f}, Std: {base_log_probs.std().item():.4f}")
print(f"Direct log probs - Mean: {direct_log_probs.mean().item():.4f}, Std: {direct_log_probs.std().item():.4f}")
print(f"Base from direct log probs - Mean: {base_from_direct_log_probs.mean().item():.4f}, Std: {base_from_direct_log_probs.std().item():.4f}")

# Additional visualization: Show the two moons data that we trained on
print("\n" + "="*50)
print("TRAINING DATA: Two Moons Distribution")
print("="*50)

# Generate and plot the training data
with torch.no_grad():
    train_data, _ = two_moons(1000)
    train_data_np = train_data.numpy()

plt.figure(figsize=(6, 6))
plt.scatter(train_data_np[:, 0], train_data_np[:, 1], alpha=0.6, s=20)
plt.title('Training Data: Two Moons Distribution')
plt.xlabel('X')
plt.ylabel('Y')
plt.grid(True, alpha=0.3)
plt.xlim(-2, 2)
plt.ylim(-2, 2)
plt.show()

print(f"Training data statistics:")
print(f"Mean: {train_data_np.mean(axis=0)}, Std: {train_data_np.std(axis=0)}")

# New visualization: Probability density plot of the trained flow
print("\n" + "="*50)
print("PROBABILITY DENSITY OF TRAINED FLOW")
print("="*50)

# Create a full grid of coordinates for visualization
num_points = 100  # Define the number of points for the grid
x_coords = torch.linspace(-2, 2, num_points)  # Match the range from your plots
y_coords = torch.linspace(-2, 2, num_points)
X, Y = torch.meshgrid(x_coords, y_coords, indexing='ij')

# Flatten and stack coordinates
coords = torch.stack([X.flatten(), Y.flatten()], dim=1)  # Shape: (num_points^2, 2)

# Evaluate log probabilities in batches
with torch.no_grad():
    flow_dist = maf()
    log_probs = flow_dist.log_prob(coords)
print(f"Log probabilities shape: {log_probs.shape}")

# Reshape back to grid for plotting
log_probs_grid = log_probs.reshape(num_points, num_points)

# Plot the log probability density
plt.figure(figsize=(8, 6))
plt.imshow(log_probs_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
plt.colorbar(label='Log Probability')
plt.title("Log Probability Density of Trained Flow")
plt.xlabel('x')
plt.ylabel('y')
plt.show()

# Also plot the actual probability density (exp of log_prob)
probs_grid = torch.exp(log_probs_grid)
plt.figure(figsize=(8, 6))
plt.imshow(probs_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
plt.colorbar(label='Probability Density')
plt.title("Probability Density of Trained Flow")
plt.xlabel('x')
plt.ylabel('y')
plt.show()

# Print some statistics about the probability density
print(f"\nProbability Density Statistics:")
print(f"Max probability: {probs_grid.max().item():.6f}")
print(f"Min probability: {probs_grid.min().item():.6f}")
print(f"Mean probability: {probs_grid.mean().item():.6f}")
print(f"Std probability: {probs_grid.std().item():.6f}")
print(f"Total probability mass: {probs_grid.sum().item() * (4.0/num_points)**2:.6f}")  # Approximate integral
