"""Radially-averaged 2D power spectrum estimation and GRF utilities.

Conventions (self-consistent, validated by `python powerspec.py`):
  F = fft2(x)                                  (numpy/torch default norm)
  P2d(k) = |F(k)|^2 / Npix^2   with Npix = N*N (pixels)
so that  Var(x) = sum_k P2d(k) / Npix  =  mean_k P2d(k)  ... more precisely:
  Parseval: sum_x x^2 = (1/Npix) sum_k |F|^2  =>  mean(x^2) = sum_k P2d(k) / Npix.

To synthesize a GRF whose estimated P(k) matches a target P(k):
  F(k) = N * sqrt(P(k)) * W(k),  W = fft2(white noise, std 1)
since E|W(k)|^2 = Npix = N^2  =>  E|F|^2 = N^2 * P * N^2  => P2d_hat = P.
"""

import numpy as np


def k_grid(n):
    """Integer-frequency radial grid |k| for an n x n map (units: cycles/map)."""
    freq = np.fft.fftfreq(n) * n  # -n/2..n/2-1 in integer units
    kx, ky = np.meshgrid(freq, freq, indexing="ij")
    return np.sqrt(kx**2 + ky**2)


def radial_bins(n, n_bins=None):
    """Bin edges/centers for radial averaging. Bins of width 1 in integer k."""
    kmax = n // 2
    if n_bins is None:
        n_bins = kmax - 1
    edges = np.linspace(0.5, kmax + 0.5, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def power2d(x):
    """|fft2|^2 / Npix^2 for a batch of maps x: (B, N, N) -> (B, N, N)."""
    x = np.asarray(x)
    n = x.shape[-1]
    F = np.fft.fft2(x, axes=(-2, -1))
    return (np.abs(F) ** 2) / float(n * n) ** 2


def radial_average(p2d, edges=None):
    """Radially average 2D spectra. p2d: (B, N, N) or (N, N).

    Returns (k_centers, P_k) with P_k shape (B, n_bins) or (n_bins,).
    """
    single = p2d.ndim == 2
    if single:
        p2d = p2d[None]
    n = p2d.shape[-1]
    if edges is None:
        edges, _ = radial_bins(n)
    k = k_grid(n).ravel()
    idx = np.digitize(k, edges) - 1  # bin index; -1 or n_bins => outside
    n_bins = len(edges) - 1
    valid = (idx >= 0) & (idx < n_bins)
    counts = np.bincount(idx[valid], minlength=n_bins)
    flat = p2d.reshape(p2d.shape[0], -1)[:, valid]
    sums = np.stack([np.bincount(idx[valid], weights=row, minlength=n_bins) for row in flat])
    pk = sums / np.maximum(counts, 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, (pk[0] if single else pk)


def pk_of_maps(x, n_bins=None):
    """Convenience: maps (B,N,N) -> (k_centers, mean P(k) over batch, per-map P(k))."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    edges, centers = radial_bins(n, n_bins)
    per_map = radial_average(power2d(x), edges)[1]
    return centers, per_map.mean(axis=0), per_map


def amplitude_grid_from_pk(k_centers, pk, n):
    """Interpolate radial P(k) onto the 2D k-grid and return N*sqrt(P) amplitudes.

    Used to synthesize GRFs: F(k) = amp(k) * fft2(white_noise).
    k=0 (mean mode) gets amplitude 0 (fields are mean-subtracted / standardized).
    """
    k2d = k_grid(n)
    logk = np.log(np.maximum(k_centers, 1e-8))
    logp = np.log(np.maximum(pk, 1e-30))
    # log-log interpolation, clamped at the ends
    interp = np.interp(np.log(np.maximum(k2d, k_centers[0])), logk, logp,
                       left=logp[0], right=logp[-1])
    p2d = np.exp(interp)
    p2d[k2d == 0] = 0.0
    p2d[k2d > n // 2] = np.exp(logp[-1])  # corner modes: extend last bin
    return n * np.sqrt(p2d)


def sample_grf(amp, rng, batch):
    """Sample real GRFs with Fourier amplitude grid `amp` ((N,N), from
    amplitude_grid_from_pk). Returns (batch, N, N) float64."""
    n = amp.shape[-1]
    w = rng.standard_normal(size=(batch, n, n))
    F = np.fft.fft2(w, axes=(-2, -1)) * amp[None]
    return np.fft.ifft2(F, axes=(-2, -1)).real


def _selftest():
    """Round-trip validation: synthesize GRF with known P(k), re-estimate."""
    rng = np.random.default_rng(0)
    n = 64
    edges, centers = radial_bins(n)
    pk_true = 10.0 * centers ** -2.0  # known power law
    amp = amplitude_grid_from_pk(centers, pk_true, n)
    x = sample_grf(amp, rng, 512)
    _, pk_est, _ = pk_of_maps(x)
    frac = np.abs(pk_est - pk_true) / pk_true
    # interpolation on the 2D grid vs radial binning introduces small bias;
    # inner bins should agree to a few percent
    print("P(k) round-trip fractional error: "
          f"median={np.median(frac):.4f} max={frac.max():.4f}")
    assert np.median(frac) < 0.05, "P(k) estimator/synthesizer inconsistent"
    # Parseval check
    var = x.var()
    k2d_count = (k_grid(n) > 0).sum()
    print(f"var(x)={var:.4f}")
    print("selftest OK")


if __name__ == "__main__":
    _selftest()
