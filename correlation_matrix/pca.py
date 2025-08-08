from sklearn.decomposition import PCA
import numpy as np

def apply_pca(dataset1, ncomps=2):
    '''
    fit_transform(X, y=None)
    X {array-like, sparse matrix} of shape (n_samples, n_features)'''

    # Standardize the data to ensure numerical stability
    # dataset1_centered = dataset1 - np.mean(dataset1, axis=0)
    # dataset1_scaled = dataset1_centered / np.std(dataset1, axis=0)
    dataset1_scaled=dataset1


    pca = PCA(n_components=ncomps)
    pca1 = pca.fit_transform(dataset1_scaled)
    var1 = pca.explained_variance_ratio_

    return pca1, var1


if __name__ == "__main__":
    N = 200
    dim = 20

    # Use normal distribution instead of uniform for better numerical stability
    # Also ensure the data has some structure/variance
    dataset1 = np.random.normal(0, 1, (N, dim))

    # Add some correlation structure to make PCA more meaningful
    # Create a few correlated features
    dataset1[:, 0] = dataset1[:, 1] * 0.8 + np.random.normal(0, 0.3, N)
    dataset1[:, 2] = dataset1[:, 3] * 0.6 + np.random.normal(0, 0.4, N)

    pca, var = apply_pca(dataset1, ncomps=2)

    print('Applied PCA to dataset 1')
    print('Dataset had size', dataset1.shape)
    print('PCA has size', pca.shape)
    print('Var has size', var.shape)
    print('Explained variance ratios:', var)
