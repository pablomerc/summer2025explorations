# sample.py

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from vae import VAE
from data import generate_white_dot_dataset

# Helper functions
def visualize_latent_space(mu: np.ndarray, dims=(0,1)):
    """
    Scatter plot of two latent dimensions from encoded means.
    mu: array of shape (N, latent_dim)
    dims: tuple of two indices to plot
    """
    dim0, dim1 = dims
    plt.figure(figsize=(6,6))
    plt.scatter(mu[:, dim0], mu[:, dim1], s=5, alpha=0.7)
    plt.xlabel(f"z[{dim0}]")
    plt.ylabel(f"z[{dim1}]")
    plt.title(f"Latent space (dim {dim0} vs {dim1})")
    plt.grid(True)
    plt.show()


def sample_random(model: VAE, device: torch.device, num_samples=16, latent_dim=4):
    model.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim).to(device)
        recon = model.decode(z).cpu().numpy()
    return recon


def latent_traversal(model: VAE, device: torch.device, latent_dim=4, sweep_range=(-3,3), steps=8):
    model.eval()
    grids = np.linspace(sweep_range[0], sweep_range[1], steps)
    all_travs = []
    with torch.no_grad():
        for i in range(latent_dim):
            z = torch.zeros(steps, latent_dim).to(device)
            z[:, i] = torch.from_numpy(grids).float().to(device)
            recon = model.decode(z).cpu().numpy()
            all_travs.append(recon)
    return np.array(all_travs)


def plot_grid(images: np.ndarray, nrow: int, title: str = None):
    images = np.asarray(images)
    N = images.shape[0]
    ncol = int(np.ceil(N / nrow))
    fig, axes = plt.subplots(ncol, nrow, figsize=(nrow*2, ncol*2))
    axes = axes.flatten()
    for idx in range(N):
        img = images[idx]
        # Squeeze channel if present
        if img.ndim == 3 and img.shape[0] == 1:
            img = img[0]
        axes[idx].imshow(img, cmap='gray', vmin=0, vmax=1)
        axes[idx].axis('off')
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()

def plot_reconstructions_and_original(original_images: np.ndarray, reconstructed_images: np.ndarray, nrow: int, title: str = None):
    fig,axes=plt.subplots(2,nrow,figsize=(nrow*2,2*2))
    for i in range(nrow):
        axes[0,i].imshow(original_images[i][0],cmap='gray',vmin=0,vmax=1)
        axes[0,i].axis('off')
        axes[1,i].imshow(reconstructed_images[i][0],cmap='gray',vmin=0,vmax=1)
        axes[1,i].axis('off')
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    latent_dim = 4

    # Load trained model
    model = VAE(latent_dim=latent_dim).to(device)
    state = torch.load("checkpoints/vae_model.pth", map_location=device)
    model.load_state_dict(state)
    model.eval()

    # First generate 10 images and plot the reconstructions from the model
    images, _ = generate_white_dot_dataset(10, image_size=64, dot_radius=5, normalize=True)
    images = images.astype(np.float32) / 255.0
    images = torch.from_numpy(images).unsqueeze(1).to(device)
    with torch.no_grad():
        recon, mu, _ = model(images)

    # plot the reconstructions next to the original images
    plot_reconstructions_and_original(images, recon, nrow=10, title="Reconstructions")



    # 1) Visualize latent scatter for 100 real dots
    images, _ = generate_white_dot_dataset(100, image_size=64, dot_radius=5, normalize=True)
    images = images.astype(np.float32) / 255.0
    images = torch.from_numpy(images).unsqueeze(1).to(device)
    with torch.no_grad():
        _, mu, _ = model(images)
    mu = mu.cpu().numpy()
    visualize_latent_space(mu, dims=(0,1))

    # print the first two dimensions of mu
    print('First two dimensions of mu for those 100 generated images: \n',mu[:,:2])

    # 2) Sample random outputs
    samples = sample_random(model, device, num_samples=16, latent_dim=latent_dim)
    plot_grid(samples, nrow=4, title="Random Samples from Prior")

    # 3) Latent traversals
    traversals = latent_traversal(model, device, latent_dim=latent_dim, sweep_range=(-3,3), steps=8)
    for dim in range(latent_dim):
        plot_grid(traversals[dim], nrow=8, title=f"Traversal on latent dim {dim}")

if __name__ == "__main__":
    main()
