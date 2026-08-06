"""Surrogate source distributions for flow matching.

All surrogates operate in PREPROCESSED space (standardized log10 density):
  gaussian  - standard normal noise (control).
  grf       - Gaussian random field with the mean radially-averaged P(k) of the
              training maps. One FFT per sample.
  lognormal - monotone (histogram-matching) map applied to a GRF so the
              one-point CDF matches the training set; the input GRF's P(k) is
              iteratively refit so the OUTPUT approximately keeps the train
              P(k) (as in Psi-GAN's stage 1).

Fitting happens once on the train split; the fitted stats are cached to
<processed_dir>/surrogate_stats.npz. Samplers are torch-native so they run on
GPU inside the training loop.

Phase pairing (the `phase` coupling's x0 constructor) also lives here: it
combines target maps' Fourier PHASES with surrogate Fourier AMPLITUDES
(including Rayleigh scatter, i.e. amplitudes of an actual GRF draw).
At inference time surrogates are always sampled fresh - no target information.
"""

import os

import numpy as np
import torch

from powerspec import k_grid, pk_of_maps, power2d, radial_bins, sample_grf

N_QUANTILES = 2049


def mean_power2d(maps, chunk=2048):
    """Mean 2D power spectrum E|F(k)|^2 / Npix^2 over a set of maps.

    Includes the k=0 (DC) mode: the standardized log fields have per-map mean
    scatter (super-sample variance across cosmologies) that the surrogate must
    reproduce, otherwise a global 'restandardize' step inflates all k>0 power
    by ~30% to compensate for the missing DC variance.
    """
    n = maps.shape[-1]
    acc = np.zeros((n, n), dtype=np.float64)
    for i in range(0, maps.shape[0], chunk):
        acc += power2d(maps[i:i + chunk].astype(np.float64)).sum(axis=0)
    return acc / maps.shape[0]


def fit_surrogate_stats(train_maps, path=None, refit_iters=3, seed=0,
                        fit_batch=2048):
    """Fit surrogate parameters on the (preprocessed) train maps.

    Saves/returns dict with:
      k, pk          - mean radial P(k) of train maps (reporting/refit target)
      amp            - N*sqrt(P2d_mean) Fourier amplitude grid (exact 2D mean
                       train spectrum incl. DC) for GRF sampling
      grf_scale      - residual rescale of raw GRF samples (~1.0 by design)
      quantiles      - train-pixel quantiles (for histogram matching)
      amp_ln         - refit amplitude grid used INSIDE the lognormal surrogate
      ln_mean,ln_std - restandardization of the lognormal output
    """
    if path is not None and os.path.exists(path):
        return dict(np.load(path))
    train_maps = np.asarray(train_maps, dtype=np.float64)
    n = train_maps.shape[-1]
    rng = np.random.default_rng(seed)

    p2d = mean_power2d(train_maps)
    k, pk_mean, _ = pk_of_maps(train_maps)
    amp = n * np.sqrt(p2d)
    g = sample_grf(amp, rng, fit_batch)
    grf_scale = 1.0 / g.std()  # ≈ 1.0: exact spectrum => exact variance

    # one-point quantiles of the train pixels (standardized log space)
    q = np.quantile(train_maps.ravel(), np.linspace(0, 1, N_QUANTILES))

    # lognormal: refit the input GRF spectrum so hist-matched output keeps P(k)
    p2d_in = p2d.copy()
    k2d = k_grid(n)
    edges, _ = radial_bins(n)
    ln_mean, ln_std = 0.0, 1.0
    for _ in range(max(refit_iters, 1)):
        amp_ln = n * np.sqrt(p2d_in)
        g = sample_grf(amp_ln, rng, fit_batch)
        g = g / g.std(axis=(-2, -1), keepdims=True)
        y = _hist_match_np(g, q)
        _, pk_out, _ = pk_of_maps(y)
        ratio = np.clip(pk_mean / np.maximum(pk_out, 1e-20), 0.2, 5.0)
        # interpolate the radial correction onto the 2D grid (flat beyond ends)
        ratio2d = np.interp(k2d.ravel(), k, ratio).reshape(n, n)
        p2d_in = np.maximum(p2d_in * ratio2d, 1e-20)
        ln_mean, ln_std = y.mean(), y.std()
    amp_ln = n * np.sqrt(p2d_in)

    stats = {"k": k, "pk": pk_mean, "amp": amp, "grf_scale": np.float64(grf_scale),
             "quantiles": q, "amp_ln": amp_ln,
             "ln_mean": np.float64(ln_mean), "ln_std": np.float64(ln_std)}
    if path is not None:
        np.savez(path, **stats)
    return stats


def _hist_match_np(g, quantiles):
    """Map ~N(0,1) values through Phi then the train inverse-CDF (numpy)."""
    from scipy.special import ndtr
    u = ndtr(g)
    grid = np.linspace(0, 1, len(quantiles))
    return np.interp(u, grid, quantiles)


class SurrogateSampler:
    """Torch-native sampler for x0 ~ surrogate, and phase-paired x0 | x1."""

    def __init__(self, kind, stats, device, dtype=torch.float32):
        self.kind = kind
        self.device = device
        self.dtype = dtype
        if kind != "gaussian":
            amp_key = "amp_ln" if kind == "lognormal" else "amp"
            self.amp = torch.as_tensor(np.asarray(stats[amp_key]),
                                       device=device, dtype=torch.float64)
            self.grf_scale = float(stats["grf_scale"])
            self.quantiles = torch.as_tensor(np.asarray(stats["quantiles"]),
                                             device=device, dtype=torch.float64)
            self.ln_mean = float(stats["ln_mean"])
            self.ln_std = float(stats["ln_std"])
        self.n = None if kind == "gaussian" else self.amp.shape[-1]

    def _grf_fourier(self, batch, n, generator=None):
        w = torch.randn(batch, n, n, device=self.device, dtype=torch.float64,
                        generator=generator)
        return torch.fft.fft2(w) * self.amp[None]

    def _finalize(self, g):
        if self.kind == "grf":
            return (g * self.grf_scale).to(self.dtype)
        # lognormal: unit-variance GRF -> hist match -> restandardize
        g = g / g.std(dim=(-2, -1), keepdim=True)
        y = self._hist_match(g)
        return ((y - self.ln_mean) / self.ln_std).to(self.dtype)

    def _hist_match(self, g):
        u = torch.special.ndtr(g)
        nq = self.quantiles.shape[0]
        pos = u * (nq - 1)
        lo = pos.floor().long().clamp(0, nq - 2)
        frac = (pos - lo).clamp(0, 1)
        qlo = self.quantiles[lo]
        qhi = self.quantiles[lo + 1]
        return qlo + frac * (qhi - qlo)

    def sample(self, batch, n, generator=None):
        """Fresh surrogate draws (inference + independent/ot couplings)."""
        if self.kind == "gaussian":
            return torch.randn(batch, n, n, device=self.device, dtype=self.dtype,
                               generator=generator)
        g = torch.fft.ifft2(self._grf_fourier(batch, n, generator)).real
        return self._finalize(g)

    def phase_paired(self, x1, generator=None):
        """x0 with x1's Fourier phases and surrogate amplitudes (train only).

        Amplitudes come from an actual GRF draw (Rayleigh scatter), so the
        marginal of x0 is the surrogate distribution when phases are uniform.
        `gaussian` kind: pairs phases with flat white-noise amplitudes.
        """
        b, n = x1.shape[0], x1.shape[-1]
        F1 = torch.fft.fft2(x1.to(torch.float64))
        phase = F1 / F1.abs().clamp_min(1e-20)
        if self.kind == "gaussian":
            w = torch.randn(b, n, n, device=self.device, dtype=torch.float64,
                            generator=generator)
            Fs = torch.fft.fft2(w)
            g = torch.fft.ifft2(Fs.abs() * phase).real
            return (g / g.std(dim=(-2, -1), keepdim=True)).to(self.dtype)
        Fs = self._grf_fourier(b, n, generator)
        g = torch.fft.ifft2(Fs.abs() * phase).real
        return self._finalize(g)


def build_sampler(kind, processed_dir, device, train_maps=None):
    """Load cached surrogate stats (fitting if needed) and build a sampler."""
    stats = None
    if kind != "gaussian":
        path = os.path.join(processed_dir, "surrogate_stats.npz")
        if not os.path.exists(path):
            assert train_maps is not None, "need train maps to fit stats"
            fit_surrogate_stats(train_maps, path)
        stats = dict(np.load(path))
    return SurrogateSampler(kind, stats, device)
