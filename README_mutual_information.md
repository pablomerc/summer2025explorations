# Mutual Information Estimation with the mutinfo Package

This guide explains how to use the `mutinfo` package to calculate mutual information between two random variables using various estimation methods.

## Overview

The `mutinfo` package provides several mutual information estimators:

1. **KSG (Kraskov-Stogbauer-Grassberger)** - Traditional k-NN based estimator
2. **WKL (Weighted Kozachenko-Leonenko)** - Weighted k-NN estimator
3. **SMI (Sliced Mutual Information)** - Advanced method for high-dimensional data
4. **PCMI (Principal Component Mutual Information)** - Uses PCA projections
5. **CCMI (Canonical Correlation Mutual Information)** - Uses CCA projections

## Key Methods

### Sliced Mutual Information (SMI)
This is the most sophisticated method in the codebase, designed to handle high-dimensional data by:
- Projecting data to lower dimensions using random orthogonal projections
- Estimating MI on the projected data using a base estimator (like KSG)
- Averaging over multiple random projections for robustness

**Reference**: Z. Goldfeld, K. Greenewald and T. Nuradha, "k-Sliced Mutual Information: A Quantitative Study of Scalability with Dimension". NeurIPS, 2022.

## Quick Start

### Basic Usage

```python
import sys
sys.path.append('MI-normalizing-gaussian/mutinfo/source/python')

from mutinfo.estimators.knn import KSG
from mutinfo.estimators.smi import SMI
import numpy as np

# Generate some correlated data
n_samples = 1000
x = np.random.randn(n_samples, 2)
y = x + 0.5 * np.random.randn(n_samples, 2)

# Method 1: Direct KSG estimation
ksg_estimator = KSG(k_neighbors=5)
mi_ksg = ksg_estimator(x, y)
print(f"KSG MI estimate: {mi_ksg:.4f}")

# Method 2: Sliced Mutual Information
smi_estimator = SMI(
    estimator=KSG(k_neighbors=5),
    projection_dim=1,  # Project to 1D
    n_projection_samples=32  # Number of random projections
)
mi_smi = smi_estimator(x, y)
print(f"SMI estimate: {mi_smi:.4f}")
```

### For High-Dimensional Data

```python
# Generate high-dimensional data
x = np.random.randn(1000, 20)  # 20-dimensional
y = x[:, :10] + 0.3 * np.random.randn(1000, 10)  # 10-dimensional

# SMI works better for high dimensions
smi_estimator = SMI(
    estimator=KSG(k_neighbors=5),
    projection_dim=2,  # Project to 2D
    n_projection_samples=64  # More projections for better accuracy
)
mi_smi = smi_estimator(x, y)
print(f"SMI estimate: {mi_smi:.4f}")
```

## Available Estimators

### 1. KSG (Kraskov-Stogbauer-Grassberger)
```python
from mutinfo.estimators.knn import KSG

estimator = KSG(k_neighbors=5)
mi = estimator(x, y)
```

**Parameters:**
- `k_neighbors`: Number of nearest neighbors (default: 1)
- `tree_type`: Type of metric tree ('kd_tree' or 'ball_tree')

### 2. WKL (Weighted Kozachenko-Leonenko)
```python
from mutinfo.estimators.knn import WKL

estimator = WKL(k_neighbors=5)
mi = estimator(x, y)
```

### 3. SMI (Sliced Mutual Information)
```python
from mutinfo.estimators.smi import SMI

estimator = SMI(
    estimator=KSG(k_neighbors=5),  # Base estimator
    projection_dim=1,              # Projection dimension
    n_projection_samples=32        # Number of random projections
)
mi = estimator(x, y)
```

**Parameters:**
- `estimator`: Base mutual information estimator
- `projection_dim`: Dimension to project to (int or tuple)
- `n_projection_samples`: Number of Monte Carlo projection samples

### 4. PCMI (Principal Component Mutual Information)
```python
from mutinfo.estimators.smi import PCMI

estimator = PCMI(
    estimator=KSG(k_neighbors=5),
    projection_dim=1
)
mi = estimator(x, y)
```

### 5. CCMI (Canonical Correlation Mutual Information)
```python
from mutinfo.estimators.smi import CCMI

estimator = CCMI(
    estimator=KSG(k_neighbors=5),
    projection_dim=1
)
mi = estimator(x, y)
```

## Data Format Requirements

- **Input format**: `x` and `y` should be numpy arrays with shape `(n_samples, n_features)`
- **Sample count**: `x` and `y` must have the same number of samples
- **Dimensions**: Can handle different feature dimensions for `x` and `y`

## When to Use Each Method

### Use KSG when:
- Data is low-dimensional (≤ 5 dimensions)
- You want a simple, well-established method
- Computational speed is important

### Use SMI when:
- Data is high-dimensional (> 5 dimensions)
- You need robust estimation
- You can afford more computational time

### Use PCMI when:
- You want to use principal components for projection
- Data has clear principal directions of variation

### Use CCMI when:
- You want to use canonical correlations for projection
- You're interested in linear relationships between variables

## Example with Real Data

```python
import numpy as np
import sys
sys.path.append('MI-normalizing-gaussian/mutinfo/source/python')

from mutinfo.estimators.knn import KSG
from mutinfo.estimators.smi import SMI
from mutinfo.distributions.base import CorrelatedNormal

# Generate correlated Gaussian data with known MI
rv = CorrelatedNormal(correlation=0.8, dim_x=5, dim_y=3)
x, y = rv.rvs(1000)
true_mi = rv.mutual_information()

print(f"True mutual information: {true_mi:.4f}")

# Estimate using different methods
ksg_estimator = KSG(k_neighbors=5)
mi_ksg = ksg_estimator(x, y)
print(f"KSG estimate: {mi_ksg:.4f}")

smi_estimator = SMI(KSG(k_neighbors=5), projection_dim=1, n_projection_samples=32)
mi_smi = smi_estimator(x, y)
print(f"SMI estimate: {mi_smi:.4f}")
```

## Important Notes

1. **This is NOT a normalizing flow implementation**: Despite the folder name, this codebase does not implement mutual information estimation using normalizing flows. It implements sliced mutual information and traditional k-NN methods.

2. **SMI is the most advanced method**: For high-dimensional data, SMI is recommended as it scales better with dimensionality.

3. **Parameter tuning**:
   - For KSG/WKL: Adjust `k_neighbors` (typically 3-10)
   - For SMI: Adjust `projection_dim` (1-3) and `n_projection_samples` (16-128)

4. **Computational cost**: SMI is more computationally expensive due to multiple projections, but provides better estimates for high-dimensional data.

## Running the Examples

1. **Basic example**: Run `mutual_information_example.py`
2. **SMI-focused example**: Run `sliced_mutual_information_example.py`

Both examples demonstrate the usage and provide visualizations of the results.

## Dependencies

The package requires:
- numpy
- scipy
- scikit-learn
- matplotlib (for examples)

## References

- Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual information. Physical review E, 69(6), 066138.
- Goldfeld, Z., Greenewald, K., & Nuradha, T. (2022). k-Sliced Mutual Information: A Quantitative Study of Scalability with Dimension. NeurIPS.
- Kozachenko, L. F., & Leonenko, N. N. (1987). Sample estimate of the entropy of a random vector. Problemy Peredachi Informatsii, 23(2), 9-16.
