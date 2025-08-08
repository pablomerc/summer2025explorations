import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Parameters
N = 1000  # number of samples
M = 10     # number of features (highest power)

# Generate data
np.random.seed(0)
x = np.random.uniform(-2, 2, size=(N, 1))
X = np.hstack([x ** (i + 1) for i in range(M)])

# Run PCA
pca = PCA()
pca.fit(X)
explained_variance_ratio = pca.explained_variance_ratio_

# Print explained variances
print("Explained variance ratios:", explained_variance_ratio)

# Plot explained variances
plt.figure(figsize=(6, 4))
plt.bar(range(1, M + 1), explained_variance_ratio, tick_label=[f'PC{i+1}' for i in range(M)])
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.title('PCA Explained Variance Ratios')
plt.tight_layout()
plt.show()
