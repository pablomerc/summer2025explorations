import torch
import matplotlib.pyplot as plt

def circle(n: int, sigma: float = 1e-1):
    theta = 2 * torch.pi * torch.rand(n)
    phi = 2 * torch.pi * torch.rand(n)
    label = (theta > torch.pi).float()

    # Create samples based on theta (meaningful) and label
    x = torch.stack(
        (
            torch.cos(theta),
            torch.sin(theta),
        ),
        axis=-1,
    )

    # Return samples, theta (meaningful), and phi (non-meaningful)
    return torch.normal(x, sigma), theta, phi,label

def two_moons(n: int, sigma: float = 1e-1):
    theta = 2 * torch.pi * torch.rand(n)
    phi = 2 * torch.pi * torch.rand(n)
    label = (theta > torch.pi).float()

    # Create samples based on theta (meaningful) and label
    x = torch.stack(
        (
            torch.cos(theta) + label - 1/2,
            torch.sin(theta) + label/2 - 1/4,
        ),
        axis=-1,
    )

    # Return samples, theta (meaningful), and phi (non-meaningful)
    return torch.normal(x, sigma), theta, phi,label

# Show a plot coloring by label
samples_moons,theta_moons,phi_moons,label_moons=two_moons(100000)
samples_circle,_,_,label_circle=circle(100000)

fig, axes = plt.subplots(2,2,figsize=(10,8))

# Plot circle with label coloring
scatter1 = axes[0,0].scatter(samples_circle[:,0], samples_circle[:,1], c=label_circle, alpha=0.6, s=1, cmap='RdBu')
axes[0,0].set_title('Circle')
axes[0,0].set_xlabel('X')
axes[0,0].set_ylabel('Y')
axes[0,0].set_xlim(-2,2)
axes[0,0].set_ylim(-2,2)

# Plot two moons with label coloring
scatter2 = axes[0,1].scatter(samples_moons[:,0], samples_moons[:,1], c=label_moons, alpha=0.6, s=1, cmap='RdBu')
axes[0,1].set_title('Two Moons (colored by label)')
axes[0,1].set_xlabel('X')
axes[0,1].set_ylabel('Y')
axes[0,1].set_xlim(-2,2)
axes[0,1].set_ylim(-2,2)

# Plot two moons colored by theta
scatter3 = axes[1,0].scatter(samples_moons[:,0], samples_moons[:,1], c=theta_moons, alpha=0.6, s=1, cmap='viridis')
axes[1,0].set_title('Two Moons (colored by theta)')
axes[1,0].set_xlabel('X')
axes[1,0].set_ylabel('Y')
axes[1,0].set_xlim(-2,2)
axes[1,0].set_ylim(-2,2)

# Plot two moons colored by phi
scatter4 = axes[1,1].scatter(samples_moons[:,0], samples_moons[:,1], c=phi_moons, alpha=0.6, s=1, cmap='plasma')
axes[1,1].set_title('Two Moons (colored by phi)')
axes[1,1].set_xlabel('X')
axes[1,1].set_ylabel('Y')
axes[1,1].set_xlim(-2,2)
axes[1,1].set_ylim(-2,2)

plt.tight_layout()
plt.show()
