# train.py

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

from vae import VAE, vae_loss
from data import generate_white_dot_dataset

import os
os.makedirs("checkpoints", exist_ok=True)

def visualize_reconstructions(model, loader, device, num_examples=8):
    """
    Visualize original images and their reconstructions side by side.

    Args:
        model: Trained VAE model
        loader: DataLoader with test data
        device: Device to run inference on
        num_examples: Number of examples to show
    """
    model.eval()

    # Get a batch of data
    x, _ = next(iter(loader))
    x = x.to(device)

    # Get reconstructions
    with torch.no_grad():
        recon, _, _ = model(x)

    # Convert to numpy for plotting
    x_np = x.cpu().numpy()
    recon_np = recon.cpu().numpy()

    # Create subplot grid
    fig, axes = plt.subplots(2, num_examples, figsize=(2*num_examples, 4))

    for i in range(num_examples):
        # Original image
        axes[0, i].imshow(x_np[i, 0], cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f'Original {i+1}')
        axes[0, i].axis('off')

        # Reconstructed image
        axes[1, i].imshow(recon_np[i, 0], cmap='gray', vmin=0, vmax=1)
        axes[1, i].set_title(f'Reconstruction {i+1}')
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.show()

def train():
    # Hyper-parameters
    num_samples = 10_000
    image_size  = 64
    dot_radius  = 5
    batch_size  = 128
    lr          = 1e-3  # Reduced learning rate for better stability
    epochs      = 10
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # === 1) Generate your dataset ===
    # Returns images in shape (N, H, W), dtype=uint8, values {0,255},
    # and labels in shape (N,2) normalized to [0,1].
    images, labels = generate_white_dot_dataset(
        num_samples,
        image_size=image_size,
        dot_radius=dot_radius,
        normalize=True
    )

    # Convert to float32 in [0,1] and add channel dim
    images = images.astype(np.float32) / 255.0
    images = torch.from_numpy(images).unsqueeze(1)   # → (N,1,H,W)

    # Convert labels to torch (we only need images for VAE training,
    # but you could use labels for supervision or plotting)
    labels = torch.from_numpy(labels).float()        # → (N,2)

    # Wrap in TensorDataset & DataLoader
    dataset = TensorDataset(images, labels)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # === 2) Build model & optimizer ===
    model = VAE(latent_dim=4).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # === 3) Training loop ===
    for epoch in range(1, epochs+1):
        model.train()
        total_loss = 0.0

        for x, _ in loader:
            x = x.to(device)                 # (batch_size,1,64,64)
            optimizer.zero_grad()

            recon, mu, logvar = model(x)
            loss = vae_loss(recon, x, mu, logvar, beta=1)  # Reduce KL weight to prevent collapse

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            # Debug: Print reconstruction statistics every few epochs
            if epoch % 5 == 0 and total_loss == loss.item():  # First batch of epoch
                print(f"  Debug - Input range: [{x.min():.3f}, {x.max():.3f}]")
                print(f"  Debug - Recon range: [{recon.min():.3f}, {recon.max():.3f}]")
                print(f"  Debug - Recon mean: {recon.mean():.3f}")

        avg_loss = total_loss / len(loader.dataset)
        print(f"[Epoch {epoch:2d}] Avg loss: {avg_loss:.4f}")

        # (Optional) save a checkpoint:
        # torch.save(model.state_dict(), f"checkpoint_epoch{epoch}.pt")
    # Save the model
    torch.save(model.state_dict(), "checkpoints/vae_model.pth")

    # Visualize reconstructions after training
    print("\nGenerating reconstruction examples...")
    visualize_reconstructions(model, loader, device, num_examples=8)

if __name__ == "__main__":
    train()
