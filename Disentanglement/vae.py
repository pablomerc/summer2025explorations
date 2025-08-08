import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    """
    Variational Autoencoder (VAE) implementation for 1x64x64 input images.
    """
    def __init__(self, latent_dim: int = 4):
        super(VAE, self).__init__()
        # Encoder network
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),  # -> 32×32×32
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), # -> 64×16×16
            nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),# -> 128×8×8
            nn.ReLU(True),
            nn.Flatten()
        )
        self.fc_mu     = nn.Linear(128*8*8, latent_dim)
        self.fc_logvar = nn.Linear(128*8*8, latent_dim)

        # Decoder network
        self.fc_decode = nn.Linear(latent_dim, 128*8*8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), # -> 64×16×16
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # -> 32×32×32
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),   # -> 1×64×64
            nn.Sigmoid()
        )

        # Initialize weights for better training
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights to prevent collapse to black images"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        """
        Encodes input to latent parameters.
        Returns:
            mu:    mean of latent Gaussian
            logvar:log-variance of latent Gaussian
        """
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Applies the reparameterization trick to sample z ~ N(mu, sigma^2).
        """
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decodes latent vectors to reconstructed images.
        """
        h = self.fc_decode(z).view(-1, 128, 8, 8)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> (torch.Tensor, torch.Tensor, torch.Tensor):
        """
        Forward pass through the VAE.
        Returns:
            recon_x: reconstructed image
            mu:      latent mean
            logvar:  latent log-variance
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,beta=1) -> torch.Tensor:
    """
    Computes the VAE loss as sum of reconstruction loss and KL divergence.
    Uses binary cross-entropy for reconstruction.
    """
    # Reconstruction term (binary cross-entropy) - use mean reduction for better scaling
    recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum')
    # KL divergence term - also use mean reduction for consistency
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta*kld
