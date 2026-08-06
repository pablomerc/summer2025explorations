"""CAMELS Multifield Dataset (CMD) loading and preprocessing.

Pipeline (fixed by the experiment spec):
  raw Mcdm maps (15000, 256, 256), strictly positive
  -> downsample to 64x64 by average-pooling 4x4 blocks (mass-preserving)
  -> x = log10(map)
  -> standardize with TRAIN-set scalar mean/std
Split by SIMULATION index (15 consecutive maps per sim share a cosmology):
  sims 0-849 train / 850-924 val / 925-999 test.

Processed arrays + stats are cached under <data_dir>/processed_<res>/.
"""

import json
import os

import numpy as np

DEFAULT_DATA_DIR = os.environ.get(
    "CMD_DATA_DIR", "/work1/jeroenaudenaert/pablomer/cosmology-experiment/data")
RAW_NAME = "Maps_Mcdm_IllustrisTNG_LH_z=0.00.npy"
PARAMS_NAME = "params_LH_IllustrisTNG.txt"
MAPS_PER_SIM = 15
SPLIT_FRACS = {"train": (0.0, 0.85), "val": (0.85, 0.925), "test": (0.925, 1.0)}


def sim_splits(n_sims):
    """Split by simulation index. For 1000 sims: 0-849 / 850-924 / 925-999."""
    return {s: (round(lo * n_sims), round(hi * n_sims))
            for s, (lo, hi) in SPLIT_FRACS.items()}


def pool_down(x, factor):
    """Average-pool square maps by `factor` (mass preserving, no interpolation)."""
    b, n, _ = x.shape
    m = n // factor
    return x.reshape(b, m, factor, m, factor).mean(axis=(2, 4))


def processed_dir(data_dir=DEFAULT_DATA_DIR, res=64):
    return os.path.join(data_dir, f"processed_{res}")


def prepare(data_dir=DEFAULT_DATA_DIR, res=64, chunk=1000):
    """Build processed split arrays + normalization stats. Idempotent."""
    out = processed_dir(data_dir, res)
    marker = os.path.join(out, "stats.json")
    if os.path.exists(marker):
        return out
    os.makedirs(out, exist_ok=True)
    raw_path = os.path.join(data_dir, RAW_NAME)
    raw = np.load(raw_path, mmap_mode="r")
    assert raw.shape[1] == raw.shape[2], raw.shape
    factor = raw.shape[1] // res
    n_maps = raw.shape[0]

    logmaps = np.empty((n_maps, res, res), dtype=np.float32)
    for i in range(0, n_maps, chunk):
        block = np.asarray(raw[i:i + chunk], dtype=np.float64)
        pooled = pool_down(block, factor)
        assert (pooled > 0).all(), "maps must be strictly positive before log"
        logmaps[i:i + chunk] = np.log10(pooled).astype(np.float32)

    splits = sim_splits(n_maps // MAPS_PER_SIM)
    tr_lo, tr_hi = splits["train"]
    train_flat = logmaps[tr_lo * MAPS_PER_SIM: tr_hi * MAPS_PER_SIM]
    mean = float(train_flat.mean(dtype=np.float64))
    std = float(train_flat.std(dtype=np.float64))

    for split, (lo, hi) in splits.items():
        arr = (logmaps[lo * MAPS_PER_SIM: hi * MAPS_PER_SIM] - mean) / std
        np.save(os.path.join(out, f"{split}.npy"), arr.astype(np.float32))

    params = np.loadtxt(os.path.join(data_dir, PARAMS_NAME))
    np.save(os.path.join(out, "params.npy"), params)

    with open(marker, "w") as f:
        json.dump({"mean": mean, "std": std, "res": res, "factor": factor,
                   "raw": RAW_NAME, "splits": splits,
                   "maps_per_sim": MAPS_PER_SIM}, f, indent=2)
    return out


def load_split(split, data_dir=DEFAULT_DATA_DIR, res=64):
    """Return (maps (M,res,res) float32 standardized-log, stats dict)."""
    out = processed_dir(data_dir, res)
    with open(os.path.join(out, "stats.json")) as f:
        stats = json.load(f)
    arr = np.load(os.path.join(out, f"{split}.npy"))
    return arr, stats


def to_physical(x, stats):
    """Invert preprocessing: standardized log-density -> physical density."""
    return 10.0 ** (np.asarray(x, dtype=np.float64) * stats["std"] + stats["mean"])


def to_log_density(x, stats):
    """standardized -> log10(density) (convenient metric space)."""
    return np.asarray(x, dtype=np.float64) * stats["std"] + stats["mean"]


def make_synthetic_raw(data_dir, n_sims=20, res=64, seed=0):
    """Tiny synthetic stand-in for the CMD file (smoke tests, CPU-safe).

    Lognormal-ish random fields with a power-law spectrum, strictly positive.
    """
    from powerspec import amplitude_grid_from_pk, radial_bins, sample_grf
    rng = np.random.default_rng(seed)
    edges, centers = radial_bins(res)
    pk = 0.5 * centers ** -2.5
    amp = amplitude_grid_from_pk(centers, pk, res)
    g = sample_grf(amp, rng, n_sims * MAPS_PER_SIM)
    g = (g - g.mean()) / g.std()
    maps = np.exp(1.0 + 0.8 * g).astype(np.float32)  # strictly positive
    os.makedirs(data_dir, exist_ok=True)
    np.save(os.path.join(data_dir, RAW_NAME), maps)
    params = np.column_stack([rng.uniform(0.1, 0.5, n_sims),
                              rng.uniform(0.6, 1.0, n_sims),
                              rng.uniform(0.5, 2.0, (n_sims, 4))])
    np.savetxt(os.path.join(data_dir, PARAMS_NAME), params)
    return data_dir
