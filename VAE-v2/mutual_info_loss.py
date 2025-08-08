import zuko
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt


### - Define a function to calculate KL divergence between two flows
def estimate_kl(q_flow, p_flow, context_q=None, context_p=None, n_samples=10_000):
    """
    Estimate the KL divergence between two distributions using the reparameterization trick.

    Args:
        q_flow: The flow model for the first distribution.
        p_flow: The flow model for the second distribution.
        context_q and context_p: The context for the flow models.
        n_samples: The number of samples to draw from the distributions.

    Returns:
        The estimated KL divergence.
        Estimated using MC sampling with the following formula
        KL(Q || P) = E_q[log(Q(x)) - log(P(x))]
        KL(Q || P) = Sum_i (log(Q(x_i)) - log(P(x_i))) / n_samples
    """
    # 1) draw x_i ~ Q
    x = q_flow(context_q).sample((n_samples,))
    # 2) compute log probs under each
    if context_q is not None:
        log_q =      q_flow(context_q).log_prob(x)   # log Q(x_i)
    else:
        log_q =      q_flow().log_prob(x)   # log Q(x_i)
    if context_p is not None:
        log_p =      p_flow(context_p).log_prob(x)   # log P(x_i)
    else:
        log_p =      p_flow().log_prob(x)   # log P(x_i)
    # 3) sample mean of log Q − log P
    return (log_q - log_p).mean().item()

def train_flows(z1, z2, batch_size=64, epochs=8, verbose=True):
    """
    Trains two normalizing flows: one conditional (z1|z2) and one unconditional (z1),
    and prints their negative log-likelihood losses per epoch.
    """
    trainset = TensorDataset(z1, z2)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    cond_flow = zuko.flows.NSF(features=1, context=1, transforms=3, hidden_features=(8, 8))
    uncond_flow = zuko.flows.NSF(features=1, transforms=3, hidden_features=(8, 8))
    optimizer_cond = torch.optim.Adam(cond_flow.parameters(), lr=1e-3)
    optimizer_uncond = torch.optim.Adam(uncond_flow.parameters(), lr=1e-3)
    for epoch in range(epochs):
        cond_losses = []
        uncond_losses = []
        for x, y in trainloader:
            # Use y as the conditioning variable
            c = y.unsqueeze(dim=-1)

            cond_loss = -cond_flow(c).log_prob(x).mean()
            cond_loss.backward()
            uncond_loss = -uncond_flow().log_prob(x).mean()
            uncond_loss.backward()

            optimizer_cond.step()
            optimizer_uncond.step()
            optimizer_cond.zero_grad()
            optimizer_uncond.zero_grad()

            cond_losses.append(cond_loss.detach())
            uncond_losses.append(uncond_loss.detach())

        cond_losses = torch.stack(cond_losses)
        uncond_losses = torch.stack(uncond_losses)

        if verbose:
            print(f"(Epoch {epoch+1}) Cond: {cond_losses.mean().item():.4f} ± {cond_losses.std().item():.4f} | Uncond: {uncond_losses.mean().item():.4f} ± {uncond_losses.std().item():.4f}")
    return cond_flow, uncond_flow


def plot_learned_distributions(cond_flow, uncond_flow, context_value=0.0, x_range=(-1, 1), num_points=100):
    """
    Plots the learned conditional and unconditional probability densities for x in x_range.
    """
    x = torch.linspace(x_range[0], x_range[1], num_points).unsqueeze(1)  # shape (num_points, 1)
    context = torch.full((num_points, 1), context_value)  # shape (num_points, 1)

    with torch.no_grad():
        # Conditional: p(x | context_value)
        cond_log_prob = cond_flow(context).log_prob(x)
        cond_prob = torch.exp(cond_log_prob)

        # Unconditional: p(x)
        uncond_log_prob = uncond_flow().log_prob(x)
        uncond_prob = torch.exp(uncond_log_prob)

    plt.figure(figsize=(7, 4))
    plt.plot(x.numpy(), cond_prob.numpy(), label=f'Conditional (context={context_value})')
    plt.plot(x.numpy(), uncond_prob.numpy(), label='Unconditional')
    plt.xlabel('x')
    plt.ylabel('Probability Density')
    plt.title('Learned Probability Densities')
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    # Generate synthetic correlated data (bivariate normal)
    torch.manual_seed(0)
    N = 1000
    mean = torch.zeros(2)
    # cov = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
    # cov = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    cov = torch.tensor([[1.0, 0.9], [0.9, 1.0]])
    z = torch.distributions.MultivariateNormal(mean, cov).sample((N,))
    z1 = z[:, 0].unsqueeze(1)  # shape (N, 1)
    z2 = z[:, 1].unsqueeze(1)  # shape (N, 1)

    print("Training flows on synthetic correlated data...")
    cond_flow, uncond_flow = train_flows(z1, z2, batch_size=64, epochs=8, verbose=True)

    context_value = z2[0].item()  # Use the first sample's z2 as context
    context_tensor = torch.full((1000, 1), context_value)
    # Estimate KL(cond_flow(context=0.0) || uncond_flow)
    kl = estimate_kl(
        q_flow=cond_flow,
        p_flow=uncond_flow,
        context_q=context_tensor,
        context_p=None,
        n_samples=1000
    )
    print(f"KL[cond_flow(context={context_value:.2f}) || uncond_flow] ≈ {kl:.4f}")

    # kl_reverse = estimate_kl(
    # q_flow=uncond_flow,
    # p_flow=cond_flow,
    # context_q=None,
    # context_p=context_tensor,
    # n_samples=10000
    # )
    # print(f"KL[uncond_flow || cond_flow(context={context_value})] ≈ {kl_reverse:.4f}")

    # plot_learned_distributions(cond_flow, uncond_flow, context_value=0.0, x_range=(-1, 1), num_points=100)
