#Make a plot of a 2D gaussian + colormap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# Create a grid of points
x = np.linspace(-3, 3, 100)
y = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(x, y)

# Define the 2D Gaussian function
def gaussian_2d(x, y, mu_x=0, mu_y=0, sigma_x=1, sigma_y=1, rho=0):
    """
    2D Gaussian function with correlation coefficient rho
    """
    z = (1 / (2 * np.pi * sigma_x * sigma_y * np.sqrt(1 - rho**2))) * \
        np.exp(-0.5 / (1 - rho**2) *
               (((x - mu_x) / sigma_x)**2 +
                ((y - mu_y) / sigma_y)**2 -
                2 * rho * (x - mu_x) * (y - mu_y) / (sigma_x * sigma_y)))
    return z

# Calculate the Gaussian values
Z = gaussian_2d(X, Y)

# Create the plot
plt.figure(figsize=(5, 4))

# Create a filled contour plot with colormap
contour = plt.contourf(X, Y, Z, levels=50, cmap='viridis')
plt.colorbar(contour, label='Probability Density')

# Add contour lines
plt.contour(X, Y, Z, levels=10, colors='white', alpha=0.3, linewidths=0.5)

# Set labels and title
plt.xlabel('X')
plt.ylabel('Y')
plt.title('2D Gaussian Distribution')
plt.axis('equal')

# Show the plot
plt.tight_layout()
plt.show()
