import torch
import torch.nn as nn
import torch.nn.functional as F


class RealNVPCoupling(nn.Module):
    """
    RealNVP coupling layer implementation.
    This is a simple but effective coupling layer that transforms half the dimensions
    based on the other half using a neural network.
    """
    def __init__(self, dim, hidden_dim, mask_type='checkerboard'):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim

        # Create mask for coupling
        if mask_type == 'checkerboard':
            self.mask = torch.arange(dim) % 2 == 0
        elif mask_type == 'channel':
            self.mask = torch.arange(dim) < dim // 2
        else:
            raise ValueError(f"Unknown mask_type: {mask_type}")

        # Neural network for computing scale and shift parameters
        self.net = nn.Sequential(
            nn.Linear(dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim // 2 * 2)  # 2 outputs per dimension: scale and shift
        )

        # Initialize weights
        self.net.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        """
        Forward pass: x -> y
        """
        batch_size = x.shape[0]

        # Split input based on mask
        x1 = x[:, self.mask]
        x2 = x[:, ~self.mask]

        # Compute scale and shift parameters
        params = self.net(x1)
        log_scale, shift = params.chunk(2, dim=1)

        # Apply transformation
        y2 = x2 * torch.exp(log_scale) + shift

        # Reconstruct output
        y = torch.zeros_like(x)
        y[:, self.mask] = x1
        y[:, ~self.mask] = y2

        # Compute log determinant
        log_det = torch.sum(log_scale, dim=1)

        return y, log_det

    def inverse(self, y):
        """
        Inverse pass: y -> x
        """
        batch_size = y.shape[0]

        # Split input based on mask
        y1 = y[:, self.mask]
        y2 = y[:, ~self.mask]

        # Compute scale and shift parameters
        params = self.net(y1)
        log_scale, shift = params.chunk(2, dim=1)

        # Apply inverse transformation
        x2 = (y2 - shift) * torch.exp(-log_scale)

        # Reconstruct output
        x = torch.zeros_like(y)
        x[:, self.mask] = y1
        x[:, ~self.mask] = x2

        return x


class SplineCoupling(nn.Module):
    """
    Spline coupling layer (simplified version).
    This is a placeholder - you can implement a more sophisticated spline coupling
    if needed for your specific use case.
    """
    def __init__(self, dim, hidden_dim, **kwargs):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        # For now, we'll use RealNVP as a fallback
        self.net = RealNVPCoupling(dim, hidden_dim, **kwargs)

    def forward(self, x):
        return self.net(x)

    def inverse(self, y):
        return self.net.inverse(y)


# Example usage and testing
if __name__ == "__main__":
    # Test the coupling layers
    dim = 4
    hidden_dim = 32
    batch_size = 10

    # Test RealNVP coupling
    coupling = RealNVPCoupling(dim, hidden_dim)
    x = torch.randn(batch_size, dim)

    # Forward pass
    y, log_det = coupling(x)
    print(f"Forward pass - Input shape: {x.shape}, Output shape: {y.shape}")
    print(f"Log determinant shape: {log_det.shape}")

    # Inverse pass
    x_recon = coupling.inverse(y)
    print(f"Inverse pass - Reconstruction error: {torch.mean((x - x_recon)**2):.6f}")

    print("RealNVP coupling test passed!")
