from torch.distributions.von_mises import VonMises
from zuko.lazy import UnconditionalDistribution
import matplotlib.pyplot as plt
import torch


def circle(n: int, sigma: float = 1e-1):
    theta = 2 * torch.pi * torch.rand(n)

    x = torch.stack(
        (
            torch.cos(theta),
            torch.sin(theta),
        ),
        axis=-1,
    )
    return torch.normal(x, sigma)

# Now make a custom pytorch distribution
class Circle(torch.distributions.Distribution):
    def __init__(self, loc: torch.Tensor, concentration: torch.Tensor):
        super().__init__()
        self.loc = loc
        self.concentration = concentration
        self.sigma = 0.1  # Add sigma as an instance variable

    def sample(self, sample_shape: torch.Size = torch.Size([])):
        n = sample_shape[0] if sample_shape else 1
        return circle(n, self.sigma)

    def log_prob(self, value: torch.Tensor):
        # For a circular distribution, we want to penalize distance from the unit circle
        # and also consider the concentration around the mean direction
        radius = value.norm(dim=-1)
        angle = torch.atan2(value[:, 1], value[:, 0])
        target_angle = torch.atan2(self.loc[1], self.loc[0])

        # Penalize distance from unit circle
        radius_penalty = -0.5 * (radius - 1.0)**2 / (self.sigma**2)

        # Penalize angular distance from mean direction
        angular_diff = torch.abs(angle - target_angle)
        angular_diff = torch.minimum(angular_diff, 2*torch.pi - angular_diff)
        angular_penalty = -self.concentration * angular_diff

        return radius_penalty + angular_penalty

custom_base = UnconditionalDistribution(Circle, loc=torch.zeros(2), concentration=1.0)

print(custom_base)

# Sample and visualize
samples = custom_base().sample((1000,))

# Plot
plt.figure(figsize=(8, 8))
plt.scatter(samples[:, 0], samples[:, 1], alpha=0.6, s=20)
plt.title('Custom Circle Distribution')
plt.xlabel('X')
plt.ylabel('Y')
plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.xlim(-1.5, 1.5)
plt.ylim(-1.5, 1.5)
plt.show()
