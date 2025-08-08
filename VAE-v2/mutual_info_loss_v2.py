import torch
import zuko
import matplotlib.pyplot as plt
import numpy as np


def train_flows(z1, z2, latent_dim, batch_size=64, epochs=20, **flow_kwargs):
    """
    Returns (cond_flow, uncond_flow) trained on samples z1, z2.
    """
    dataset = torch.utils.data.TensorDataset(z1, z2)
    loader = torch.utils.data.DataLoader(dataset, batch_size, shuffle=True)

    cond_flow = zuko.flows.NSF(
        features=latent_dim,
        context=latent_dim,
        **flow_kwargs
    )
    uncond_flow = zuko.flows.NSF(
        features=latent_dim,
        **flow_kwargs
    )

    opt_c = torch.optim.Adam(cond_flow.parameters())
    opt_u = torch.optim.Adam(uncond_flow.parameters())

    for _ in range(epochs):
        for x_batch, z2_batch in loader:
            # 1) zero grads on _both_ optimizers
            opt_c.zero_grad()
            opt_u.zero_grad()

            # 2) compute conditional and unconditional losses
            loss_c = -cond_flow(z2_batch).log_prob(x_batch).mean()
            loss_u = -uncond_flow().log_prob(x_batch).mean()

            # 3) sum them and do one backward pass
            (loss_c + loss_u).backward()

            # 4) step both optimizers
            opt_c.step()
            opt_u.step()


    return cond_flow, uncond_flow


def estimate_mutual_information(cond_flow, uncond_flow, z2_samples, n_samples=1000):
    """
    Estimate I(Z1;Z2) by averaging KLs over z2_samples.
    """
    # Batch of conditional distributions
    dist_q = cond_flow(z2_samples)
    # Sample shape: (n_samples, batch, latent_dim)
    x = dist_q.sample((n_samples,))

    # Compute log probabilities under both flows
    log_q = dist_q.log_prob(x)  # (n_samples, batch)
    # Flatten samples for unconditional log_prob
    flattened = x.reshape(-1, x.size(-1))
    log_p_flat = uncond_flow().log_prob(flattened)
    log_p = log_p_flat.reshape_as(log_q)

    # KL per context and average
    kl_per_context = (log_q - log_p).mean(dim=0)
    return kl_per_context.mean().item()


if __name__ == "__main__":
    # Test different correlation coefficients
    r_values = [0.3, 0.5, 0.7, 0.9]
    true_mi_values = []
    estimated_mi_values = []

    torch.manual_seed(0)
    N = 5000

    for r in r_values:
        print(f"\nTesting correlation r = {r}")

        # Generate synthetic bivariate Gaussian data
        mean = torch.zeros(2)
        cov = torch.tensor([[1.0, r], [r, 1.0]])

        z = torch.distributions.MultivariateNormal(mean, cov).sample((N,))
        z1 = z[:, 0].unsqueeze(1)
        z2 = z[:, 1].unsqueeze(1)

        print("Training flows on synthetic data...")
        cond_flow, uncond_flow = train_flows(
            z1, z2,
            latent_dim=1,
            batch_size=128,
            epochs=10,
            transforms=3,
            hidden_features=(8, 8)
        )

        # Estimate MI
        idx = torch.randperm(N)[:200]
        z2_samples = z2[idx]
        mi_est = estimate_mutual_information(
            cond_flow, uncond_flow,
            z2_samples,
            n_samples=1000
        )

        # Analytical MI for joint Gaussian: -0.5 * log(1 - r^2)
        true_mi = -0.5 * torch.log(torch.tensor(1 - r**2)).item()

        print(f"Estimated I(Z1;Z2) ≈ {mi_est:.4f}")
        print(f"True    I(Z1;Z2) = {true_mi:.4f}")

        true_mi_values.append(true_mi)
        estimated_mi_values.append(mi_est)

    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(r_values, true_mi_values, 'b-o', label='True MI', linewidth=2, markersize=8)
    plt.plot(r_values, estimated_mi_values, 'r-s', label='Estimated MI', linewidth=2, markersize=8)
    plt.xlabel('Correlation Coefficient (r)', fontsize=12)
    plt.ylabel('Mutual Information I(Z1;Z2)', fontsize=12)
    plt.title('Mutual Information vs Correlation Coefficient', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Print summary
    print("\n" + "="*50)
    print("SUMMARY:")
    print("="*50)
    for i, r in enumerate(r_values):
        print(f"r = {r:.1f}: True MI = {true_mi_values[i]:.4f}, Estimated MI = {estimated_mi_values[i]:.4f}")
