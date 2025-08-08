import matplotlib.pyplot as plt
import torch
import torch.utils.data as data
import zuko

from zuko.distributions import BoxUniform
from zuko.flows import (
    GeneralCouplingTransform,
    MaskedAutoregressiveTransform,
)
from zuko.lazy import (
    Flow,
    UnconditionalDistribution,
    UnconditionalTransform,
)
from zuko.transforms import (
    AffineTransform,
    MonotonicRQSTransform,
    RotationTransform,
    SigmoidTransform,
)

# Set random seed
_ = torch.random.manual_seed(0)

def two_moons(n: int, sigma: float = 1e-1):
    theta = 2 * torch.pi * torch.rand(n)
    label = (theta > torch.pi).float()

    x = torch.stack(
        (
            torch.cos(theta) + label - 1/2,
            torch.sin(theta) + label/2 - 1/4,
        ),
        axis=-1,
    )

    return torch.normal(x, sigma), label

# Create a very simple, stable flow for 2D data with 1D context
flow = Flow(
    transform=[
        # Simple affine coupling transform with minimal complexity
        GeneralCouplingTransform(
            features=2,  # 2D data
            context=1,   # 1D labels
            univariate=MonotonicRQSTransform,  # rational-quadratic spline
            shapes=([4], [4], [3]),            # fewer bins for stability
            hidden_features=(64, 64),          # much smaller network
            activation=torch.nn.Tanh,          # Tanh is more stable
        ),
    ],
    base=UnconditionalDistribution(
        BoxUniform,
        torch.full([2], -1.5),  # Match data range more closely
        torch.full([2], +1.5),  # Match data range more closely
        buffer=True,
    ),
)

print("Flow configuration:")
print(flow)

# Create dataset and dataloader
# trainset = data.TensorDataset(*two_moons(16384))
trainset = data.TensorDataset(*two_moons(16384))
trainloader = data.DataLoader(trainset, batch_size=64, shuffle=True)

# Debug: Check data range
for x, label in trainloader:
    print(f"Data range: x.min()={x.min():.3f}, x.max()={x.max():.3f}")
    print(f"Data shape: {x.shape}, label shape: {label.shape}")

    # Test flow on first batch
    try:
        log_probs = flow(label.unsqueeze(-1)).log_prob(x)
        print(f"Initial log_probs: mean={log_probs.mean():.3f}, std={log_probs.std():.3f}")
        print(f"Log_probs range: min={log_probs.min():.3f}, max={log_probs.max():.3f}")
        if torch.isnan(log_probs).any() or torch.isinf(log_probs).any():
            print("ERROR: Initial log_probs contain NaN or inf!")
        else:
            print("SUCCESS: Initial log_probs are finite!")
    except Exception as e:
        print(f"ERROR: Flow failed to compute log_probs: {e}")
    break

# Training loop
optimizer = torch.optim.Adam(flow.parameters(), lr=1e-4, weight_decay=1e-5)  # Add weight decay

# Initialize weights more conservatively
for param in flow.parameters():
    if param.dim() > 1:
        torch.nn.init.xavier_uniform_(param, gain=0.1)  # Smaller gain for stability
    else:
        torch.nn.init.constant_(param, 0.0)  # Initialize biases to zero

# print("Before starting, lets look at some log probabilities")
# for x, label in trainloader:
#     print(flow(label.unsqueeze(-1)).log_prob(x))
#     break

for epoch in range(8):
    losses = []

    for x, label in trainloader:
        # Use label as context for the flow
        log_probs = flow(label.unsqueeze(-1)).log_prob(x)

        # Debug: check for NaN or infinite values
        if torch.isnan(log_probs).any() or torch.isinf(log_probs).any():
            # print(f"Warning: Found NaN or inf in log_probs: {log_probs}")
            print(f"Warning: Found NaN or inf in log_probs")
            continue

        # print('Negative mean log prob', -log_probs.mean())
        loss = -log_probs.mean()  # Add context dimension
        loss.backward()

        # Check gradient norms before clipping
        total_norm = torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=0.1)  # Much more conservative
        if total_norm > 0.1:
            print(f"Gradient norm clipped: {total_norm:.4f}")

        optimizer.step()
        optimizer.zero_grad()

        losses.append(loss.detach())

    losses = torch.stack(losses)
    print(f"Epoch {epoch}: {losses.mean().item():.4f} ± {losses.std().item():.4f}")

# # Generate samples
# samples = flow(torch.zeros(16384, 1)).sample()  # Use zero context for sampling

# plt.figure(figsize=(4.8, 4.8))
# plt.hist2d(*samples.T, bins=64, range=((-2, 2), (-2, 2)))
# plt.title("Generated Samples")
# plt.show()
