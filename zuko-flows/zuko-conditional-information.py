### Using conditional normalizing flows to learn the shared information content of the data

# --- Imports ---
import matplotlib.pyplot as plt
import torch
import torch.utils.data as data

import zuko

_ = torch.random.manual_seed(0)

# --- Define the target distribution ---

def two_moons(n: int, sigma: float = 1e-1):
    theta = 2 * torch.pi * torch.rand(n)
    phi = 2 * torch.pi * torch.rand(n)
    label = (theta > torch.pi).float()

    # Create samples based on theta (meaningful) and label
    x = torch.stack(
        (
            torch.cos(theta) + label - 1/2,
            torch.sin(theta) + label/2 - 1/4,
        ),
        axis=-1,
    )

    # Return samples, theta (meaningful), and phi (non-meaningful)
    return torch.normal(x, sigma), theta, phi

plot_samples = False

if plot_samples:
    samples, theta, phi = two_moons(16384)

    plt.figure(figsize=(4.8, 4.8))
    plt.hist2d(*samples.T, bins=64, range=((-2, 2), (-2, 2)))
    plt.title("Samples from two moons target distribution")
    plt.show()

    print('Shape of samples:', samples.shape)
    print('Shape of theta:', theta.shape)
    print('Shape of phi:', phi.shape)


# Define the data loader - now properly unpacking the three returned values
trainset = data.TensorDataset(*two_moons(16384))
trainloader = data.DataLoader(trainset, batch_size=64, shuffle=True)

# --- Define the flow ---

# Part 1 - Flow conditioned on theta (the meaningful variable)

flow = zuko.flows.NSF(features=2, context=1, transforms=3, hidden_features=(64, 64))

optimizer = torch.optim.Adam(flow.parameters(), lr=1e-3)

for epoch in range(8):
    losses = []

    for x, theta, phi in trainloader:
        # Use theta as the conditioning variable (meaningful)
        c = theta.unsqueeze(dim=-1)

        loss = -flow(c).log_prob(x).mean()
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        losses.append(loss.detach())

    losses = torch.stack(losses)

    print(f"({epoch})", losses.mean().item(), "±", losses.std().item())


# sample from the flow conditioned on a specific theta value
theta_0_1=0.8
theta_cond=theta_0_1*(2 * torch.pi)

samples = flow(torch.tensor([theta_cond])).sample((16384,))

plt.figure(figsize=(4.8, 4.8))
plt.hist2d(*samples.T, bins=64, range=((-2, 2), (-2, 2)))
plt.title(f"Samples from flow conditioned on theta = {theta_0_1*2} pi")
plt.show()

### --- interactive visualization ---
# Interactive visualization with slider
from matplotlib.widgets import Slider
import numpy as np

# Create the figure and the line that we will manipulate
fig, ax = plt.subplots(figsize=(8, 6))
plt.subplots_adjust(bottom=0.15)  # Make room for the slider

# Initial samples
initial_theta = 0.0
samples = flow(torch.tensor([initial_theta])).sample((16384,))
hist = ax.hist2d(*samples.T, bins=64, range=((-2, 2), (-2, 2)), cmap='viridis')
ax.set_title(f'Samples from flow conditioned on theta = {initial_theta/torch.pi:.2f} pi')
ax.set_xlabel('x')
ax.set_ylabel('y')

# Add a slider
ax_slider = plt.axes([0.1, 0.02, 0.65, 0.03])
slider = Slider(
    ax=ax_slider,
    label='Theta',
    valmin=0,
    valmax=2*np.pi,
    valinit=initial_theta,
    valstep=0.1
)

# The function to be called anytime a slider's value changes
def update(val):
    theta_val = slider.val
    # Generate new samples with the current theta value
    new_samples = flow(torch.tensor([theta_val])).sample((16384,))

    # Clear the current plot
    ax.clear()

    # Create new histogram
    ax.hist2d(*new_samples.T, bins=64, range=((-2, 2), (-2, 2)), cmap='viridis')
    ax.set_title(f'Samples from flow conditioned on theta = {theta_val:.2f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # Redraw the figure
    fig.canvas.draw_idle()

# Register the update function with each slider
slider.on_changed(update)

plt.show()


### --- Part 2 - Flow conditioned on phi (the non-meaningful variable) ---

flow_phi = zuko.flows.NSF(features=2, context=1, transforms=3, hidden_features=(64, 64))

optimizer = torch.optim.Adam(flow_phi.parameters(), lr=1e-3)

for epoch in range(8):
    losses = []

    for x, theta, phi in trainloader:
        # Use phi as the conditioning variable (non-meaningful)
        c = phi.unsqueeze(dim=-1)

        loss = -flow_phi(c).log_prob(x).mean()
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        losses.append(loss.detach())

    losses = torch.stack(losses)

    print(f"Phi flow ({epoch})", losses.mean().item(), "±", losses.std().item())

# sample from the flow conditioned on a specific phi value
phi_cond=0.8*(2 * torch.pi)

samples = flow_phi(torch.tensor([phi_cond])).sample((16384,))

plt.figure(figsize=(4.8, 4.8))
plt.hist2d(*samples.T, bins=64, range=((-2, 2), (-2, 2)))
plt.title(f"Samples from flow conditioned on phi = {phi_cond/torch.pi:.2f} pi")
plt.show()

# Compare phi-conditioned flow with true marginal distribution
print("Comparing phi-conditioned flow with true marginal distribution:")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Phi-conditioned flow samples
samples_phi = flow_phi(torch.tensor([phi_cond])).sample((16384,))
axes[0].hist2d(*samples_phi.T, bins=64, range=((-2, 2), (-2, 2)))
axes[0].set_title(f"Phi-conditioned flow (phi={phi_cond/torch.pi:.1f}π)")
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')

# True marginal distribution (original data)
original_samples, _, _ = two_moons(16384)
axes[1].hist2d(*original_samples.T, bins=64, range=((-2, 2), (-2, 2)))
axes[1].set_title("True marginal distribution")
axes[1].set_xlabel('x')
axes[1].set_ylabel('y')

plt.tight_layout()
plt.show()

print("Note: If phi is truly non-meaningful, the left plot should look similar to the right plot.")
print("If they look different, it suggests the flow is still learning some spurious correlation.")



### -Optional: Interactive visualizations
# Interactive visualization with phi slider
print("\n=== Interactive Phi Slider ===")
from matplotlib.widgets import Slider
import numpy as np

# Create the figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plt.subplots_adjust(bottom=0.15)  # Make room for the slider

# Initial phi value
initial_phi = 0.0

# Left plot: Phi-conditioned flow
samples_phi = flow_phi(torch.tensor([initial_phi])).sample((16384,))
hist_left = axes[0].hist2d(*samples_phi.T, bins=64, range=((-2, 2), (-2, 2)), cmap='viridis')
axes[0].set_title(f'Phi-conditioned flow (phi = {initial_phi:.2f})')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')

# Right plot: True marginal distribution
original_samples, _, _ = two_moons(16384)
hist_right = axes[1].hist2d(*original_samples.T, bins=64, range=((-2, 2), (-2, 2)), cmap='viridis')
axes[1].set_title('True marginal distribution')
axes[1].set_xlabel('x')
axes[1].set_ylabel('y')

# Add a slider for phi
ax_slider = plt.axes([0.1, 0.02, 0.65, 0.03])
slider = Slider(
    ax=ax_slider,
    label='Phi',
    valmin=0,
    valmax=2*np.pi,
    valinit=initial_phi,
    valstep=0.1
)

# The function to be called anytime the slider's value changes
def update_phi(val):
    phi_val = slider.val
    # Generate new samples with the current phi value
    new_samples = flow_phi(torch.tensor([phi_val])).sample((16384,))

    # Clear the left plot
    axes[0].clear()

    # Create new histogram
    axes[0].hist2d(*new_samples.T, bins=64, range=((-2, 2), (-2, 2)), cmap='viridis')
    axes[0].set_title(f'Phi-conditioned flow (phi = {phi_val:.2f})')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')

    # Redraw the figure
    fig.canvas.draw_idle()

# Register the update function with the slider
slider.on_changed(update_phi)

plt.title('Interactive plot: Use the slider to change phi and see how the conditional distribution changes.')
plt.show()

print("Interactive plot: Use the slider to change phi and see how the conditional distribution changes.")
print("If phi is truly non-meaningful, the left plot should always look similar to the right plot.")



### Optional: Interactive visualization with both sliders
# Interactive visualization with both theta and phi sliders
print("\n=== Interactive Three-Way Comparison ===")
from matplotlib.widgets import Slider
import numpy as np

# Create the figure with three subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
plt.subplots_adjust(bottom=0.2)  # Make room for the sliders

# Initial values
initial_theta = 0.0
initial_phi = 0.0

# Left plot: Theta-conditioned flow
samples_theta = flow(torch.tensor([initial_theta])).sample((16384,))
hist_theta = axes[0].hist2d(*samples_theta.T, bins=64, range=((-2, 2), (-2, 2)), cmap='viridis')
axes[0].set_title(f'Theta-conditioned flow\n(theta = {initial_theta:.2f})')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')

# Middle plot: Phi-conditioned flow
samples_phi = flow_phi(torch.tensor([initial_phi])).sample((16384,))
hist_phi = axes[1].hist2d(*samples_phi.T, bins=64, range=((-2, 2), (-2, 2)), cmap='viridis')
axes[1].set_title(f'Phi-conditioned flow\n(phi = {initial_phi:.2f})')
axes[1].set_xlabel('x')
axes[1].set_ylabel('y')

# Right plot: True marginal distribution
original_samples, _, _ = two_moons(16384)
hist_marginal = axes[2].hist2d(*original_samples.T, bins=64, range=((-2, 2), (-2, 2)), cmap='viridis')
axes[2].set_title('True marginal distribution')
axes[2].set_xlabel('x')
axes[2].set_ylabel('y')

# Add sliders for theta and phi
ax_slider_theta = plt.axes([0.1, 0.05, 0.35, 0.03])
ax_slider_phi = plt.axes([0.55, 0.05, 0.35, 0.03])

slider_theta = Slider(
    ax=ax_slider_theta,
    label='Theta',
    valmin=0,
    valmax=2*np.pi,
    valinit=initial_theta,
    valstep=0.1
)

slider_phi = Slider(
    ax=ax_slider_phi,
    label='Phi',
    valmin=0,
    valmax=2*np.pi,
    valinit=initial_phi,
    valstep=0.1
)

# The function to be called anytime the sliders' values change
def update_plots(val):
    theta_val = slider_theta.val
    phi_val = slider_phi.val

    # Update theta-conditioned flow
    new_samples_theta = flow(torch.tensor([theta_val])).sample((16384,))
    axes[0].clear()
    axes[0].hist2d(*new_samples_theta.T, bins=64, range=((-2, 2), (-2, 2)), cmap='viridis')
    axes[0].set_title(f'Theta-conditioned flow\n(theta = {theta_val:.2f})')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')

    # Update phi-conditioned flow
    new_samples_phi = flow_phi(torch.tensor([phi_val])).sample((16384,))
    axes[1].clear()
    axes[1].hist2d(*new_samples_phi.T, bins=64, range=((-2, 2), (-2, 2)), cmap='viridis')
    axes[1].set_title(f'Phi-conditioned flow\n(phi = {phi_val:.2f})')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('y')

    # Redraw the figure
    fig.canvas.draw_idle()

# Register the update function with both sliders
slider_theta.on_changed(update_plots)
slider_phi.on_changed(update_plots)

plt.title('Interactive three-way plot: Use the sliders to explore how the distributions change!')
plt.show()

print("Interactive three-way plot:")
print("1. Left: Theta-conditioned flow (should change with theta since theta is meaningful)")
print("2. Middle: Phi-conditioned flow (should stay similar since phi is non-meaningful)")
print("3. Right: True marginal distribution (reference)")
print("Use the sliders to explore how the distributions change!")


### Final part: Interactive visualization but now with probability densities instead of sampling
# Interactive visualization with probability densities
print("\n=== Interactive Probability Density Comparison ===")
from matplotlib.widgets import Slider
import numpy as np

# Create a grid for probability evaluation
num_points = 100
x_coords = torch.linspace(-2, 2, num_points)
y_coords = torch.linspace(-2, 2, num_points)
X, Y = torch.meshgrid(x_coords, y_coords, indexing='ij')
coords = torch.stack([X.flatten(), Y.flatten()], dim=1)  # Shape: (num_points^2, 2)

# Create the figure with three subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
plt.subplots_adjust(bottom=0.2)  # Make room for the sliders

# Initial values
initial_theta = 0.0
initial_phi = 0.0

# Store colorbar objects globally
colorbar_theta = None
colorbar_phi = None

true_samples, _, _ = two_moons(10000)

# Store last KL values
last_kl_theta = [None]
last_kl_phi = [None]

# Function to evaluate and plot probability densities
def plot_probability_densities(theta_val, phi_val, true_samples):
    with torch.no_grad():
        # Theta-conditioned flow
        context_theta = torch.full((num_points**2, 1), theta_val, dtype=torch.float32)
        log_probs_theta = flow(context_theta).log_prob(coords)
        probs_theta_grid = torch.exp(log_probs_theta).reshape(num_points, num_points)

        # Phi-conditioned flow
        context_phi = torch.full((num_points**2, 1), phi_val, dtype=torch.float32)
        log_probs_phi = flow_phi(context_phi).log_prob(coords)
        probs_phi_grid = torch.exp(log_probs_phi).reshape(num_points, num_points)

        # Plot theta-conditioned probability density
        im0 = axes[0].imshow(probs_theta_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
        axes[0].set_title(f'Theta-conditioned probability\n(theta = {theta_val:.2f})')
        axes[0].set_xlabel('x')
        axes[0].set_ylabel('y')

        # Plot phi-conditioned probability density
        im1 = axes[1].imshow(probs_phi_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
        axes[1].set_title(f'Phi-conditioned probability\n(phi = {phi_val:.2f})')
        axes[1].set_xlabel('x')
        axes[1].set_ylabel('y')

        # Plot true marginal distribution (histogram)
        axes[2].hist2d(*true_samples.T, bins=50, range=((-2, 2), (-2, 2)), cmap='viridis')
        axes[2].set_title('True marginal distribution')
        axes[2].set_xlabel('x')
        axes[2].set_ylabel('y')


# Initial plot
plot_probability_densities(initial_theta, initial_phi, true_samples)

# Add sliders for theta and phi
ax_slider_theta = plt.axes([0.1, 0.05, 0.35, 0.03])
ax_slider_phi = plt.axes([0.55, 0.05, 0.35, 0.03])

slider_theta = Slider(
    ax=ax_slider_theta,
    label='Theta',
    valmin=0,
    valmax=2*np.pi,
    valinit=initial_theta,
    valstep=0.1
)

slider_phi = Slider(
    ax=ax_slider_phi,
    label='Phi',
    valmin=0,
    valmax=2*np.pi,
    valinit=initial_phi,
    valstep=0.1
)

# The function to be called anytime the sliders' values change
def update_probability_plots(val):
    theta_val = slider_theta.val
    phi_val = slider_phi.val
    plot_probability_densities(theta_val, phi_val, true_samples)
    fig.canvas.draw_idle()

# Register the update function with both sliders
slider_theta.on_changed(update_probability_plots)
slider_phi.on_changed(update_probability_plots)

plt.show()

print("Interactive probability density plot:")
print("1. Left: Theta-conditioned probability density (should change with theta)")
print("2. Middle: Phi-conditioned probability density (should stay similar)")
print("3. Right: True marginal distribution (reference)")
print("Use the sliders to explore how the probability densities change!")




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

#And lets train the unconditional flow baseline to compare against
# Let's also train the unconditional flow
trainset_uncond = data.TensorDataset(*two_moons(16384))
trainloader_uncond = data.DataLoader(trainset, batch_size=64, shuffle=True)


uncond_flow = zuko.flows.NSF(features=2, transforms=3, hidden_features=(64, 64))

optimizer = torch.optim.Adam(uncond_flow.parameters(), lr=1e-3)

for epoch in range(8):
    losses = []

    for x, theta, phi in trainloader_uncond:
        loss = -uncond_flow().log_prob(x).mean()
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        losses.append(loss.detach())

    losses = torch.stack(losses)

    print(f"({epoch})", losses.mean().item(), "±", losses.std().item())


# #theta uncond
# kl_estimate_theta_uncond=estimate_kl(flow, uncond_flow, torch.tensor([theta]))
# print(f"KL(flow_theta || flow_uncond) = {kl_estimate_theta_uncond:.4f}")

# #phi uncond
# kl_estimate_phi_uncond=estimate_kl(flow_phi, uncond_flow, torch.tensor([phi]))
# print(f"KL(flow_phi || flow_uncond) = {kl_estimate_phi_uncond:.4f}")


### --- Create animated video of probability density evolution ---
print("\n=== Creating Animated Video ===")
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

# Create a grid for probability evaluation (same as before)
num_points = 100
x_coords = torch.linspace(-2, 2, num_points)
y_coords = torch.linspace(-2, 2, num_points)
X, Y = torch.meshgrid(x_coords, y_coords, indexing='ij')
coords = torch.stack([X.flatten(), Y.flatten()], dim=1)  # Shape: (num_points^2, 2)

# Generate true samples for reference
true_samples, _, _ = two_moons(10000)

# Create the figure for animation
fig_anim, axes_anim = plt.subplots(1, 3, figsize=(18, 5))
plt.subplots_adjust(bottom=0.15, top=0.82)  # Add more space at the top

# Initialize plots
theta_vals = np.linspace(0, 2*np.pi, 40)
phi_vals = np.linspace(0, 2*np.pi, 40)

# Unconditional flow
log_probs_uncond = uncond_flow().log_prob(coords)
probs_uncond_grid = torch.exp(log_probs_uncond).reshape(num_points, num_points)


# Create initial plots
with torch.no_grad():
    # Theta-conditioned flow
    context_theta = torch.full((num_points**2, 1), theta_vals[0], dtype=torch.float32)
    log_probs_theta = flow(context_theta).log_prob(coords)
    probs_theta_grid = torch.exp(log_probs_theta).reshape(num_points, num_points)

    # Phi-conditioned flow
    context_phi = torch.full((num_points**2, 1), phi_vals[0], dtype=torch.float32)
    log_probs_phi = flow_phi(context_phi).log_prob(coords)
    probs_phi_grid = torch.exp(log_probs_phi).reshape(num_points, num_points)


    # Plot theta-conditioned probability density
    im0 = axes_anim[0].imshow(probs_theta_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
    axes_anim[0].set_title(f'Theta-conditioned probability\n(theta = {theta_vals[0]:.2f})')
    axes_anim[0].set_xlabel('x')
    axes_anim[0].set_ylabel('y')

    # Plot phi-conditioned probability density
    im1 = axes_anim[1].imshow(probs_phi_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
    axes_anim[1].set_title(f'Phi-conditioned probability\n(phi = {phi_vals[0]:.2f})')
    axes_anim[1].set_xlabel('x')
    axes_anim[1].set_ylabel('y')

    # Plot unconditional flow probability density
    im2 = axes_anim[2].imshow(probs_uncond_grid.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
    axes_anim[2].set_title('Unconditional flow probability')
    axes_anim[2].set_xlabel('x')
    axes_anim[2].set_ylabel('y')
    # cb2 = plt.colorbar(im2, ax=axes_anim[2], fraction=0.046, pad=0.04)

# Store text objects for KL boxes
kl_text_theta = axes_anim[0].text(0.05, 0.95, '', transform=axes_anim[0].transAxes, fontsize=12, color='white', va='top', ha='left', bbox=dict(facecolor='black', alpha=0.5))
kl_text_phi = axes_anim[1].text(0.05, 0.95, '', transform=axes_anim[1].transAxes, fontsize=12, color='white', va='top', ha='left', bbox=dict(facecolor='black', alpha=0.5))

# Animation function
def animate(frame):
    # First 40 frames: evolve theta, keep phi constant
    if frame < 40:
        theta_idx = frame
        phi_idx = 0
        phase = "Theta evolution"
    # Next 40 frames: keep theta constant, evolve phi
    else:
        theta_idx = 39  # Keep theta at final value
        phi_idx = frame - 40
        phase = "Phi evolution"

    theta_val = theta_vals[theta_idx]
    phi_val = phi_vals[phi_idx]

    with torch.no_grad():
        # Update theta-conditioned flow
        context_theta = torch.full((num_points**2, 1), theta_val, dtype=torch.float32)
        log_probs_theta = flow(context_theta).log_prob(coords)
        probs_theta_grid = torch.exp(log_probs_theta).reshape(num_points, num_points)

        # Update phi-conditioned flow
        context_phi = torch.full((num_points**2, 1), phi_val, dtype=torch.float32)
        log_probs_phi = flow_phi(context_phi).log_prob(coords)
        probs_phi_grid = torch.exp(log_probs_phi).reshape(num_points, num_points)

        # Update plots
        im0.set_array(probs_theta_grid.T)
        axes_anim[0].set_title(f'Theta-conditioned probability\n(theta = {theta_val/torch.pi:.2f}π)')

        im1.set_array(probs_phi_grid.T)
        axes_anim[1].set_title(f'Phi-conditioned probability\n(phi = {phi_val/torch.pi:.2f}π)')
        im2.set_array(probs_uncond_grid.T)
        axes_anim[2].set_title('Unconditional flow probability')

        # Compute KL divergences (use small n_samples for speed)
        if frame == 0:
            last_kl_theta[0] = estimate_kl(flow, uncond_flow, torch.tensor([theta_val], dtype=torch.float32), None, n_samples=500)
            last_kl_phi[0] = estimate_kl(flow_phi, uncond_flow, torch.tensor([phi_val], dtype=torch.float32), None, n_samples=500)
        elif phase == "Theta evolution":
            last_kl_theta[0] = estimate_kl(flow, uncond_flow, torch.tensor([theta_val], dtype=torch.float32), None, n_samples=500)
        elif phase == "Phi evolution":
            last_kl_phi[0] = estimate_kl(flow_phi, uncond_flow, torch.tensor([phi_val], dtype=torch.float32), None, n_samples=500)

        # Update KL text boxes
        kl_text_theta.set_text(f'KL(cond||uncond):\n{last_kl_theta[0]:.3f}')
        kl_text_phi.set_text(f'KL(cond||uncond):\n{last_kl_phi[0]:.3f}')

    # Add phase indicator
    fig_anim.suptitle(f'Animation Frame {frame+1}/80 - {phase}', fontsize=14, y=0.96)

    return im0, im1, im2, kl_text_theta, kl_text_phi

# Create animation
print("Creating animation...")
anim = FuncAnimation(fig_anim, animate, frames=80, interval=200, blit=False, repeat=True)

# Save as GIF
print("Saving animation as GIF...")
writer = PillowWriter(fps=5)
anim.save('probability_density_evolution.gif', writer=writer)

print("Animation saved as 'probability_density_evolution.gif'")
print("The animation shows:")
print("1. Frames 1-20: Theta evolution (phi constant)")
print("2. Frames 21-40: Phi evolution (theta constant)")
print("3. Notice how theta changes affect the distribution significantly")
print("4. Notice how phi changes have minimal effect on the distribution")

plt.show()
