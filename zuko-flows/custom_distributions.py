import torch
import torch.distributions as distributions
from zuko.lazy import UnconditionalDistribution

def circle(n: int, sigma: float = 1e-1):
    """Generate points around a unit circle with some noise."""
    theta = 2 * torch.pi * torch.rand(n)

    x = torch.stack(
        (
            torch.cos(theta),
            torch.sin(theta),
        ),
        axis=-1,
    )
    return torch.normal(x, sigma)

class Circle(distributions.Distribution):
    """Custom circular distribution for 2D data."""

    def __init__(self, loc: torch.Tensor, concentration: torch.Tensor, sigma: float = 0.1):
        super().__init__()
        self.loc = loc
        self.concentration = concentration
        self.sigma = sigma

        # Ensure loc and concentration are tensors with proper shapes
        if not isinstance(self.loc, torch.Tensor):
            self.loc = torch.tensor(self.loc, dtype=torch.float32)
        if not isinstance(self.concentration, torch.Tensor):
            self.concentration = torch.tensor(self.concentration, dtype=torch.float32)

        # Set batch shape and event shape
        self._batch_shape = self.loc.shape[:-1] if self.loc.dim() > 0 else torch.Size([])
        self._event_shape = torch.Size([2])  # 2D distribution

    @property
    def batch_shape(self):
        return self._batch_shape

    @property
    def event_shape(self):
        return self._event_shape

    def sample(self, sample_shape: torch.Size = torch.Size([])):
        n = sample_shape[0] if sample_shape else 1
        samples = circle(n, self.sigma)

        # Expand to match batch shape if needed
        if self.batch_shape:
            samples = samples.unsqueeze(0).expand(*self.batch_shape, *samples.shape)

        return samples

    def log_prob(self, value: torch.Tensor):
        # For a circular distribution, we want to penalize distance from the unit circle
        # and also consider the concentration around the mean direction

        # Ensure we're working with the right shape
        if value.dim() == 1:
            value = value.unsqueeze(0)

        # Calculate radius and angle safely
        radius = torch.norm(value, dim=-1)
        angle = torch.atan2(value[..., 1], value[..., 0])
        target_angle = torch.atan2(self.loc[..., 1], self.loc[..., 0])

        # Penalize distance from unit circle (with numerical stability)
        radius_penalty = -0.5 * (radius - 1.0)**2 / (self.sigma**2 + 1e-8)

        # Penalize angular distance from mean direction (with numerical stability)
        angular_diff = torch.abs(angle - target_angle)
        angular_diff = torch.minimum(angular_diff, 2*torch.pi - angular_diff)
        angular_penalty = -self.concentration * angular_diff

        # Add a small constant to avoid log(0) issues
        total_log_prob = radius_penalty + angular_penalty

        # Ensure we don't return NaN or infinite values
        total_log_prob = torch.clamp(total_log_prob, min=-100.0, max=100.0)

        return total_log_prob


class AsymmetricGaussian(distributions.Distribution):
    """Asymmetric 2D Gaussian with different scales and correlation."""

    def __init__(self, loc: torch.Tensor, scale_x: float = 1.0, scale_y: float = 2.0, correlation: float = 0.7):
        super().__init__()
        self.loc = loc
        self.scale_x = scale_x
        self.scale_y = scale_y
        self.correlation = correlation

        # Create covariance matrix
        self.cov = torch.tensor([
            [scale_x**2, correlation * scale_x * scale_y],
            [correlation * scale_x * scale_y, scale_y**2]
        ])

        # Create the underlying multivariate normal
        self.normal = distributions.MultivariateNormal(loc=loc, covariance_matrix=self.cov)

        # Set shapes
        self._batch_shape = self.loc.shape[:-1] if self.loc.dim() > 0 else torch.Size([])
        self._event_shape = torch.Size([2])

    @property
    def batch_shape(self):
        return self._batch_shape

    @property
    def event_shape(self):
        return self._event_shape

    def sample(self, sample_shape: torch.Size = torch.Size([])):
        return self.normal.sample(sample_shape)

    def log_prob(self, value: torch.Tensor):
        return self.normal.log_prob(value)


class BananaDistribution(distributions.Distribution):
    """Banana-shaped distribution using a non-linear transformation of a Gaussian."""

    def __init__(self, loc: torch.Tensor = torch.zeros(2), scale: float = 1.0, bend: float = 0.5):
        super().__init__()
        self.loc = loc
        self.scale = scale
        self.bend = bend

        # Base Gaussian
        self.base_normal = distributions.MultivariateNormal(
            loc=torch.zeros(2),
            covariance_matrix=torch.eye(2) * scale**2
        )

        self._batch_shape = self.loc.shape[:-1] if self.loc.dim() > 0 else torch.Size([])
        self._event_shape = torch.Size([2])

    @property
    def batch_shape(self):
        return self._batch_shape

    @property
    def event_shape(self):
        return self._event_shape

    def _transform(self, z):
        """Transform base Gaussian to banana shape."""
        x, y = z[..., 0], z[..., 1]
        # Banana transformation: x' = x, y' = y + bend * x^2
        return torch.stack([x, y + self.bend * x**2], dim=-1)

    def _inverse_transform(self, x):
        """Inverse transform from banana to base Gaussian."""
        x_coord, y_coord = x[..., 0], x[..., 1]
        # Inverse: x = x', y = y' - bend * x'^2
        return torch.stack([x_coord, y_coord - self.bend * x_coord**2], dim=-1)

    def _log_det_jacobian(self, x):
        """Log determinant of the Jacobian of the inverse transform."""
        # For this transformation, the Jacobian is 1, so log det = 0
        return torch.zeros_like(x[..., 0])

    def sample(self, sample_shape: torch.Size = torch.Size([])):
        base_samples = self.base_normal.sample(sample_shape)
        return self._transform(base_samples) + self.loc

    def log_prob(self, value: torch.Tensor):
        # Transform back to base space
        base_value = self._inverse_transform(value - self.loc)
        base_log_prob = self.base_normal.log_prob(base_value)
        # Add log determinant of Jacobian (which is 0 in this case)
        return base_log_prob + self._log_det_jacobian(value - self.loc)


class CrossDistribution(distributions.Distribution):
    """Cross-shaped distribution using mixture of Gaussians."""

    def __init__(self, loc: torch.Tensor = torch.zeros(2), scale: float = 0.3, length: float = 2.0):
        super().__init__()
        self.loc = loc
        self.scale = scale
        self.length = length

        # Create 5 Gaussian components for cross shape
        # Center, top, bottom, left, right
        self.centers = torch.tensor([
            [0.0, 0.0],      # center
            [0.0, length],   # top
            [0.0, -length],  # bottom
            [-length, 0.0],  # left
            [length, 0.0]    # right
        ])

        self.components = [
            distributions.MultivariateNormal(
                loc=center,
                covariance_matrix=torch.eye(2) * scale**2
            ) for center in self.centers
        ]

        # Equal weights for all components
        self.weights = torch.ones(5) / 5

        self._batch_shape = self.loc.shape[:-1] if self.loc.dim() > 0 else torch.Size([])
        self._event_shape = torch.Size([2])

    @property
    def batch_shape(self):
        return self._batch_shape

    @property
    def event_shape(self):
        return self._event_shape

    def sample(self, sample_shape: torch.Size = torch.Size([])):
        # Sample component indices
        component_indices = torch.multinomial(self.weights, sample_shape[0], replacement=True)

        # Sample from each component
        samples = torch.zeros(sample_shape[0], 2)
        for i, idx in enumerate(component_indices):
            samples[i] = self.components[idx].sample()

        return samples + self.loc

    def log_prob(self, value: torch.Tensor):
        # Compute log probabilities for all components
        log_probs = torch.stack([
            comp.log_prob(value - self.loc) for comp in self.components
        ], dim=-1)

        # Add log weights
        log_probs = log_probs + torch.log(self.weights)

        # Use logsumexp for numerical stability
        return torch.logsumexp(log_probs, dim=-1)


class SpiralDistribution(distributions.Distribution):
    """Spiral-shaped distribution."""

    def __init__(self, loc: torch.Tensor = torch.zeros(2), turns: int = 3, radius: float = 1.0, sigma: float = 0.1):
        super().__init__()
        self.loc = loc
        self.turns = turns
        self.radius = radius
        self.sigma = sigma

        self._batch_shape = self.loc.shape[:-1] if self.loc.dim() > 0 else torch.Size([])
        self._event_shape = torch.Size([2])

    @property
    def batch_shape(self):
        return self._batch_shape

    @property
    def event_shape(self):
        return self._event_shape

    def sample(self, sample_shape: torch.Size = torch.Size([])):
        n = sample_shape[0] if sample_shape else 1

        # Generate spiral points
        t = torch.linspace(0, 2 * torch.pi * self.turns, n)
        r = self.radius * t / (2 * torch.pi * self.turns)  # Increasing radius

        x = r * torch.cos(t)
        y = r * torch.sin(t)

        spiral_points = torch.stack([x, y], dim=-1)

        # Add noise
        samples = torch.normal(spiral_points, self.sigma)

        return samples + self.loc

    def log_prob(self, value: torch.Tensor):
        # This is a simplified log_prob that penalizes distance from the spiral
        # For a more accurate implementation, you'd need to compute the actual density

        # Transform to polar coordinates
        centered = value - self.loc
        r = torch.norm(centered, dim=-1)
        theta = torch.atan2(centered[..., 1], centered[..., 0])

        # Expected radius for given angle
        expected_r = self.radius * theta / (2 * torch.pi)

        # Penalize distance from expected radius
        radius_penalty = -0.5 * (r - expected_r)**2 / (self.sigma**2 + 1e-8)

        return torch.clamp(radius_penalty, min=-100.0, max=100.0)


# Convenience function to create a Circle distribution wrapped in UnconditionalDistribution
def create_circle_base(loc: torch.Tensor = None, concentration: float = 1.0, sigma: float = 0.1):
    """
    Create a Circle distribution wrapped in UnconditionalDistribution for use with zuko flows.

    Args:
        loc: Mean direction (2D tensor). Defaults to [0, 0].
        concentration: How concentrated the distribution is around the mean direction.
        sigma: Standard deviation of the noise around the circle.

    Returns:
        UnconditionalDistribution wrapping a Circle distribution.
    """
    if loc is None:
        loc = torch.zeros(2)

    return UnconditionalDistribution(
        Circle,
        loc=loc,
        concentration=concentration,
        sigma=sigma
    )


def create_asymmetric_gaussian_base(loc: torch.Tensor = None, scale_x: float = 1.0, scale_y: float = 2.0, correlation: float = 0.7):
    """Create an asymmetric Gaussian base distribution."""
    if loc is None:
        loc = torch.zeros(2)

    return UnconditionalDistribution(
        AsymmetricGaussian,
        loc=loc,
        scale_x=scale_x,
        scale_y=scale_y,
        correlation=correlation
    )


def create_banana_base(loc: torch.Tensor = None, scale: float = 1.0, bend: float = 0.5):
    """Create a banana-shaped base distribution."""
    if loc is None:
        loc = torch.zeros(2)

    return UnconditionalDistribution(
        BananaDistribution,
        loc=loc,
        scale=scale,
        bend=bend
    )


def create_cross_base(loc: torch.Tensor = None, scale: float = 0.3, length: float = 2.0):
    """Create a cross-shaped base distribution."""
    if loc is None:
        loc = torch.zeros(2)

    return UnconditionalDistribution(
        CrossDistribution,
        loc=loc,
        scale=scale,
        length=length
    )


def create_spiral_base(loc: torch.Tensor = None, turns: int = 3, radius: float = 1.0, sigma: float = 0.1):
    """Create a spiral-shaped base distribution."""
    if loc is None:
        loc = torch.zeros(2)

    return UnconditionalDistribution(
        SpiralDistribution,
        loc=loc,
        turns=turns,
        radius=radius,
        sigma=sigma
    )


# Example usage:
if __name__ == "__main__":
    # Test the distributions
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Test each distribution
    distributions_to_test = [
        ("Circle", create_circle_base()),
        ("Asymmetric Gaussian", create_asymmetric_gaussian_base()),
        ("Banana", create_banana_base()),
        ("Cross", create_cross_base()),
        ("Spiral", create_spiral_base()),
        ("Symmetric Gaussian", UnconditionalDistribution(
            distributions.MultivariateNormal,
            loc=torch.zeros(2),
            covariance_matrix=torch.eye(2)
        ))
    ]

    for idx, (name, dist) in enumerate(distributions_to_test):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]

        samples = dist().sample((1000,))

        ax.scatter(samples[:, 0], samples[:, 1], alpha=0.6, s=20)
        ax.set_title(name)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)

    plt.tight_layout()
    plt.show()
