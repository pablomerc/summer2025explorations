import torch
import time
import numpy as np
from sklearn.decomposition import PCA
from typing import Optional, Tuple
from sklearn.preprocessing import StandardScaler



def correlation_matrix(dataset1: torch.Tensor = None, dataset2: torch.Tensor = None, dim: int = 20, N: int = 100) -> torch.Tensor:
    """
    Calculate the correlation matrix between two datasets of shape (dim, N).
    If no datasets are provided, generate random tensors with shape (dim, N).
    """
    if dataset1 is None:
        dataset1 = torch.randn(dim, N)
    if dataset2 is None:
        dataset2 = torch.randn(dim, N)
    # Concatenate along the first axis (dim), so shape becomes (2*dim, N)
    dim=dataset1.shape[0]
    combined = torch.cat([dataset1, dataset2], dim=0)
    # Compute correlation matrix (2*dim, 2*dim)
    corr_matrix = torch.corrcoef(combined)

    # Elements that correpond to correlatino between dataset1 and dataset2 are the ones in the bottom left corner of the matrix

    corr_across_datasets = corr_matrix[dim:, :dim]
    cross=corr_across_datasets.abs().sum()

    return corr_matrix, corr_across_datasets, cross

def pca_two_datasets(
    dataset1: Optional[torch.Tensor] = None,
    dataset2: Optional[torch.Tensor] = None,
    ncomps: int = 3,
    dim: int = 20,
    N: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform PCA separately on two datasets.

    Each input tensor is expected of shape (dim, N). If None, random data is generated.
    Returns:
      - dataset1_pca: array (N, ncomps)
      - dataset2_pca: array (N, ncomps)
      - explained_variance_ratio1: (ncomps,)
      - explained_variance_ratio2: (ncomps,)
    """
    # 1) Generate defaults
    if dataset1 is None:
        dataset1 = torch.randn(dim, N)
    if dataset2 is None:
        dataset2 = torch.randn(dim, N)

    # 2) Sanity check
    assert ncomps <= dim, f"ncomps ({ncomps}) must be ≤ dim ({dim})"

    def _run_pca(tensor: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        # Move to CPU and convert to numpy, then transpose to (N, dim)
        arr = tensor.detach().cpu().numpy().T
        print('Array shape passed to PCA',arr.shape)
        pca = PCA(n_components=ncomps)
        transformed = pca.fit_transform(arr)            # (N, ncomps)
        var_ratio  = pca.explained_variance_ratio_       # (ncomps,)
        return transformed, var_ratio

    d1_pca, var1 = _run_pca(dataset1)
    d2_pca, var2 = _run_pca(dataset2)

    return d1_pca, d2_pca, var1, var2


if __name__ == "__main__":
    # Example usage: no arguments, will generate random datasets
    # print(correlation_matrix())
    # Example usage: with custom datasets
    dataset1 = torch.randn(20, 4000)
    dataset2 = dataset1+torch.randn(20, 4000)

    # scaler1=StandardScaler()
    # scaler2=StandardScaler()
    # #change dataset1 to be a numpy array
    # dataset1=dataset1.numpy()
    # dataset1=scaler1.fit_transform(dataset1)
    # dataset1=torch.from_numpy(dataset1)
    # dataset2=dataset2.numpy()
    # dataset2=scaler2.fit_transform(dataset2)
    # dataset2=torch.from_numpy(dataset2)

    # Show the first 5 columns of each dataset
    print('Dataset 1 \n',dataset1[:,:5])
    print('Dataset 2 \n',dataset2[:,:5])

    start_time = time.time()
    corr_matrix, corr_across_datasets, cross = correlation_matrix(dataset1, dataset2)
    elapsed = time.time() - start_time


    # Show the combined dataset (first 5 columns)
    # print('Combined dataset \n',torch.cat([dataset1, dataset2], dim=0)[:,:5])

    # print('Full correlation matrix \n',corr_matrix)
    # print('Shape of full correlation matrix',correlation_matrix(dataset1, dataset2)[0].shape)
    # print('Correlation matrix across datasets \n',corr_across_datasets)

    print(f"Sum of |cross‐corr| = {cross:.4f}")

    dim=dataset1.shape[0]
    N=dataset1.shape[1]
    print(f"Time to compute correlation_matrix: {elapsed:.4f} seconds, for dim={dim} and N={N}")


    # # Experiment: is the sum of the cross-corr matrix preserved after PCA?
    # dataset1_pca, dataset2_pca, explained_variance_ratio1, explained_variance_ratio2 = pca_two_datasets(dataset1, dataset2)

    # # Convert PCA results back to the expected format for correlation_matrix
    # dataset1_pca_tensor = torch.from_numpy(dataset1_pca.T)  # Transpose to (ncomps, N)
    # dataset2_pca_tensor = torch.from_numpy(dataset2_pca.T)  # Transpose to (ncomps, N)

    # corr_matrix_pca, corr_across_datasets_pca, cross_pca = correlation_matrix(dataset1_pca_tensor, dataset2_pca_tensor)
    # print(f"Sum of |cross‐corr| after PCA = {cross_pca:.4f}")
    # print(f"Sum of |cross‐corr| before PCA = {cross:.4f}")
    # print(f"Explained variance ratio on dataset1 = {explained_variance_ratio1}")
    # print(f"Explained variance ratio on dataset2 = {explained_variance_ratio2}")
