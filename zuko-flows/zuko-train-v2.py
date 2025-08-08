# %%
import matplotlib.pyplot as plt
import torch
import torch.utils.data as data

import zuko

_ = torch.random.manual_seed(0)

# %% [markdown]
# # 1 - Data
# We will make a 2 moons data distribution

# %%
def two_moons(n: int, sigma: float = 1e-1):
    theta = 2 * torch.pi * torch.rand(n)
    label = (theta > torch.pi).float()

    # x = torch.stack(
    #     (
    #         torch.cos(theta) + label - 1 / 2,

    #         torch.sin(theta) + label / 2 - 1 / 4,
    #     ),
    #     axis=-1,
    # )

    x = torch.stack(
        (
            torch.cos(theta) + label -1/2,

            torch.sin(theta) +label/2 -1/4,
        ),
        axis=-1,
    )

    return torch.normal(x, sigma), label


samples, labels = two_moons(16384)

plt.figure(figsize=(4.8, 4.8))
plt.hist2d(*samples.T, bins=64, range=((-2, 2), (-2, 2)))
plt.title("Samples from two moons target distribution")
plt.show()

# %%
trainset = data.TensorDataset(*two_moons(16384))
trainloader = data.DataLoader(trainset, batch_size=64, shuffle=True)

# %% [markdown]
# ## 2.2 - Unconditional Flow

# %%
flow = zuko.flows.NSF(features=2, transforms=3, hidden_features=(64, 64))
# flow

# %%
optimizer = torch.optim.Adam(flow.parameters(), lr=1e-3)

for epoch in range(8):
    losses = []

    for x, label in trainloader:
        loss = -flow().log_prob(x).mean()
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        losses.append(loss.detach())

    losses = torch.stack(losses)

    print(f"({epoch})", losses.mean().item(), "±", losses.std().item())

# %%
flow.base

# %%
samples = flow().sample((16384,))

plt.figure(figsize=(4.8, 4.8))
plt.hist2d(*samples.T, bins=64, range=((-2, 2), (-2, 2)))
plt.title("Samples from flow")
plt.show()

# %%
N_viz = 1000000
with torch.no_grad():
    # Sample from base distribution
    base_dist = flow.base()
    base_samples = base_dist.sample((N_viz,))
    base_log_probs = base_dist.log_prob(base_samples)

#Plot
plt.figure(figsize=(4.8, 4.8))
plt.hist2d(*base_samples.T, bins=64, range=((-2, 2), (-2, 2)))
plt.title("Samples from base distribution")
plt.show()

# %%
# Create a full grid of coordinates for visualization
num_points = 100  # Define the number of points for the grid
x_coords = torch.linspace(-2, 2, num_points)  # Match the range from your plots
y_coords = torch.linspace(-2, 2, num_points)
X, Y = torch.meshgrid(x_coords, y_coords, indexing='ij')

# Flatten and stack coordinates
coords = torch.stack([X.flatten(), Y.flatten()], dim=1)  # Shape: (num_points^2, 2)

# Evaluate log probabilities in batches
with torch.no_grad():
    log_probs = flow().log_prob(coords)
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

# %% [markdown]
# ### 2.3 - Conditional Flow

# %%
flow = zuko.flows.NSF(features=2, context=1, transforms=3, hidden_features=(64, 64))

# %%
optimizer = torch.optim.Adam(flow.parameters(), lr=1e-3)

for epoch in range(8):
    losses = []

    for x, label in trainloader:
        c = label.unsqueeze(dim=-1)

        loss = -flow(c).log_prob(x).mean()
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        losses.append(loss.detach())

    losses = torch.stack(losses)

    print(f"({epoch})", losses.mean().item(), "±", losses.std().item())

# %%
# sample from the flow conditioned on the top moon label
samples = flow(torch.tensor([0.0])).sample((16384,))

plt.figure(figsize=(4.8, 4.8))
plt.hist2d(*samples.T, bins=64, range=((-2, 2), (-2, 2)))
plt.title("Samples from flow conditioned on the top moon label")
plt.show()

# %%
# sample from the flow conditioned on the bottom moon label
samples = flow(torch.tensor([1.0])).sample((16384,))

plt.figure(figsize=(4.8, 4.8))
plt.hist2d(*samples.T, bins=64, range=((-2, 2), (-2, 2)))
plt.title("Samples from flow conditioned on the bottom moon label")
plt.show()

# %%
# Visualize conditional probability densities
# Create a full grid of coordinates for visualization
num_points = 100
x_coords = torch.linspace(-2, 2, num_points)
y_coords = torch.linspace(-2, 2, num_points)
X, Y = torch.meshgrid(x_coords, y_coords, indexing='ij')

# Flatten and stack coordinates
coords = torch.stack([X.flatten(), Y.flatten()], dim=1)  # Shape: (num_points^2, 2)

# Evaluate conditional log probabilities for both labels
with torch.no_grad():
    # Condition on label 0 (top moon)
    context_0 = torch.zeros(num_points**2, 1)  # Shape: (num_points^2, 1)
    log_probs_0 = flow(context_0).log_prob(coords)

    # Condition on label 1 (bottom moon)
    context_1 = torch.ones(num_points**2, 1)  # Shape: (num_points^2, 1)
    log_probs_1 = flow(context_1).log_prob(coords)

print(f"Conditional log probabilities shape: {log_probs_0.shape}")

# Reshape back to grid for plotting
log_probs_0_grid = log_probs_0.reshape(num_points, num_points)
log_probs_1_grid = log_probs_1.reshape(num_points, num_points)

# Plot conditional log probability densities
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Top moon (label 0)
im0 = axes[0].imshow(log_probs_0_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
axes[0].set_title("Log Probability Density - Top Moon (label 0)")
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
plt.colorbar(im0, ax=axes[0], label='Log Probability')

# Bottom moon (label 1)
im1 = axes[1].imshow(log_probs_1_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
axes[1].set_title("Log Probability Density - Bottom Moon (label 1)")
axes[1].set_xlabel('x')
axes[1].set_ylabel('y')
plt.colorbar(im1, ax=axes[1], label='Log Probability')

plt.tight_layout()
plt.show()

# Also plot the actual conditional probability densities
probs_0_grid = torch.exp(log_probs_0_grid)
probs_1_grid = torch.exp(log_probs_1_grid)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Top moon (label 0)
im0 = axes[0].imshow(probs_0_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
axes[0].set_title("Probability Density - Top Moon (label 0)")
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
plt.colorbar(im0, ax=axes[0], label='Probability Density')

# Bottom moon (label 1)
im1 = axes[1].imshow(probs_1_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
axes[1].set_title("Probability Density - Bottom Moon (label 1)")
axes[1].set_xlabel('x')
axes[1].set_ylabel('y')
plt.colorbar(im1, ax=axes[1], label='Probability Density')

plt.tight_layout()
plt.show()
