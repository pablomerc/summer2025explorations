# Fixed notebook content - copy this into your notebook cells

# Cell 1: Data generation (unchanged)
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

# Set seed for reproducibility
np.random.seed(42)

# Number of samples
N = 5000

# Generate half-moon dataset
X, y = make_moons(n_samples=N, noise=0.05)

# Plot dataset
plt.figure(figsize=(6, 6))
plt.scatter(X[:, 0], X[:, 1], alpha=0.6, s=1)
plt.title(f"Half-Moon Dataset (N={N} samples)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.axis('equal')
plt.show()
"""

# Cell 2: Model architecture (FIXED)
"""
import torch
import torch.nn as nn
from coupling_layers import RealNVPCoupling, SplineCoupling

class FlowBlock(nn.Module):
    # A single transform block: e.g. [ActNorm → InvertibleConv → Coupling].
    def __init__(self, dim, hidden_dim, block_type='realnvp', **kwargs):
        super().__init__()
        # You can switch on block_type to build different sub-modules
        if block_type == 'realnvp':
            self.net = RealNVPCoupling(dim, hidden_dim, **kwargs)
        elif block_type == 'spline':
            self.net = SplineCoupling(dim, hidden_dim, **kwargs)
        # …and so on
    def forward(self, x):
        return self.net(x)

    def inverse(self, y):
        return self.net.inverse(y)

class NormalizingFlow(nn.Module):
    def __init__(self, dim, num_blocks, block_type, hidden_dim, **kwargs):
        super().__init__()
        self.dim = dim
        self.blocks = nn.ModuleList([
            FlowBlock(dim, hidden_dim, block_type=block_type, **kwargs)
            for _ in range(num_blocks)
        ])
    def forward(self, x):
        log_det = 0
        for blk in self.blocks:
            x, ld = blk(x)        # each block returns (transformed, log_det)
            log_det = log_det + ld
        return x, log_det

    def sample(self, num_samples):
        # sample z ~ N(0,I), then apply inverse of each block in reverse order
        z = torch.randn(num_samples, self.dim).to(next(self.parameters()).device)
        for blk in reversed(self.blocks):
            z = blk.inverse(z)
        return z

    def log_prob(self, x):
        z, log_det = self.forward(x)
        base = -0.5 * torch.sum(z**2 + torch.log(2*torch.pi), dim=1)
        return base + log_det
"""

# Cell 3: Training (example)
"""
# Convert data to PyTorch tensors
X_tensor = torch.FloatTensor(X)

# Initialize model
dim = 2
num_blocks = 4
hidden_dim = 64
model = NormalizingFlow(dim, num_blocks, 'realnvp', hidden_dim)

# Define optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training loop
num_epochs = 100
for epoch in range(num_epochs):
    optimizer.zero_grad()

    # Compute negative log-likelihood
    log_probs = model.log_prob(X_tensor)
    loss = -torch.mean(log_probs)

    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
"""

# Cell 4: Sampling (example)
"""
# Generate samples from the learned distribution
with torch.no_grad():
    samples = model.sample(1000).numpy()

# Plot samples
plt.figure(figsize=(6, 6))
plt.scatter(samples[:, 0], samples[:, 1], alpha=0.6, s=1, label='Generated')
plt.scatter(X[:, 0], X[:, 1], alpha=0.6, s=1, label='Original')
plt.title("Generated vs Original Data")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.axis('equal')
plt.show()
"""
