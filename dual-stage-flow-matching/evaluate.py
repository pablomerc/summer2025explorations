"""Evaluation: compare generated samples to held-out reference maps.

All metrics are computed after UNDOING preprocessing:
  physical density rho = 10 ** (x * std + mean)      (P(k) is computed on rho)
  log-density        l = x * std + mean              (PDF / peaks use log10 rho)

Metrics per (run, integrator, NFE):
  pk_frac_mean   - mean |fractional error| of mean P(k) over k bins  [scalar]
  pk_frac_high   - same restricted to the upper half of k bins (small scales)
  pdf_w1         - Wasserstein-1 between pixel PDFs in log-density units
  peaks_w1/chi2  - distance between peak-height histograms (3x3 local maxima)
  nn_dist        - mean nearest-neighbor L2 distance to TRAIN maps
                   (preprocessed space; memorization guard). Reference value
                   from the val/test maps themselves is stored once per eval.

Outputs: <out-dir>/metrics.csv (+json), metric-vs-NFE plots, P(k) fractional
error curves, example-map figures.

Leakage sanity check for the phase coupling:
  python evaluate.py --leakage-check --data-dir ... --res 64
compares P(k)/PDF of phase-paired x0 (built from train maps) vs fresh draws.
"""

import argparse
import glob
import json
import os
import re

import numpy as np
from scipy import stats as sstats

import data as data_mod
from powerspec import pk_of_maps, radial_bins

RUN_ORDER = ["gaussian_independent", "grf_independent", "grf_ot", "grf_phase",
             "lognormal_phase", "lognormal_ot", "gaussian_ot"]
RUN_LABELS = {
    "gaussian_independent": "1: gaussian+indep (baseline)",
    "grf_independent": "2: grf+indep",
    "grf_ot": "3: grf+ot",
    "grf_phase": "4: grf+phase",
    "lognormal_phase": "5: lognormal+phase",
    "lognormal_ot": "6: lognormal+ot",
    "gaussian_ot": "7: gaussian+ot",
}
RUN_COLORS = {
    "gaussian_independent": "#444444", "grf_independent": "#1f77b4",
    "grf_ot": "#2ca02c", "grf_phase": "#d62728",
    "lognormal_phase": "#ff7f0e", "lognormal_ot": "#9467bd",
    "gaussian_ot": "#8c564b",
}


# ---------------------------------------------------------------- metrics ---

def pk_metrics(gen_phys, ref_k, ref_pk):
    """Fractional error of the mean P(k) vs reference, full and high-k."""
    _, pk_gen, _ = pk_of_maps(gen_phys)
    frac = (pk_gen - ref_pk) / ref_pk
    nb = len(frac)
    return {"pk_frac_mean": float(np.mean(np.abs(frac))),
            "pk_frac_high": float(np.mean(np.abs(frac[nb // 2:]))),
            "pk_frac_low": float(np.mean(np.abs(frac[:nb // 2]))),
            "pk_frac_per_bin": frac.tolist()}


def pdf_w1(gen_log, ref_log, n_pix=2_000_000, rng=None):
    rng = rng or np.random.default_rng(0)
    g = gen_log.ravel()
    r = ref_log.ravel()
    if g.size > n_pix:
        g = rng.choice(g, n_pix, replace=False)
    if r.size > n_pix:
        r = rng.choice(r, n_pix, replace=False)
    return float(sstats.wasserstein_distance(g, r))


def peak_heights(maps_log):
    """Heights of strict 3x3 local maxima (interior pixels only)."""
    c = maps_log[:, 1:-1, 1:-1]
    is_peak = np.ones(c.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            n = maps_log[:, 1 + dy:maps_log.shape[1] - 1 + dy,
                         1 + dx:maps_log.shape[2] - 1 + dx]
            is_peak &= c > n
    return c[is_peak]


def peak_metrics(gen_log, ref_log, n_bins=40):
    pg = peak_heights(gen_log)
    pr = peak_heights(ref_log)
    lo, hi = np.quantile(pr, [0.001, 0.999])
    bins = np.linspace(lo, hi, n_bins + 1)
    hg, _ = np.histogram(pg, bins=bins)
    hr, _ = np.histogram(pr, bins=bins)
    # normalize to per-map counts
    hg = hg / gen_log.shape[0]
    hr = hr / ref_log.shape[0]
    err = hr.copy().astype(float)
    err[err < 1e-3] = 1e-3
    chi2 = float(np.sum((hg - hr) ** 2 / err))
    w1 = float(sstats.wasserstein_distance(pg, pr))
    return {"peaks_chi2": chi2, "peaks_w1": w1,
            "peaks_per_map_gen": float(len(pg) / gen_log.shape[0]),
            "peaks_per_map_ref": float(len(pr) / ref_log.shape[0])}


def nn_distances(gen_pre, train_pre, chunk=256, device=None):
    """Min L2 distance of each generated map to the train set (preproc space)."""
    import torch
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.as_tensor(gen_pre.reshape(gen_pre.shape[0], -1), device=dev)
    t = torch.as_tensor(train_pre.reshape(train_pre.shape[0], -1), device=dev)
    mins = []
    for i in range(0, g.shape[0], chunk):
        d = torch.cdist(g[i:i + chunk], t)
        mins.append(d.min(dim=1).values.cpu().numpy())
    return np.concatenate(mins)


# ----------------------------------------------------------------- driver ---

def evaluate_run(run_dir, ref, train_pre, stats, n_max=None, rng=None):
    """Compute metrics for every sample file of one run. Returns list of rows."""
    rows = []
    sample_dir = os.path.join(run_dir, "samples")
    timing = {}
    tpath = os.path.join(sample_dir, "timing.json")
    if os.path.exists(tpath):
        timing = json.load(open(tpath))
    for f in sorted(glob.glob(os.path.join(sample_dir, "*_nfe*.npy"))):
        m = re.match(r"(\w+)_nfe(\d+)\.npy", os.path.basename(f))
        integrator, nfe = m.group(1), int(m.group(2))
        gen_pre = np.load(f)
        if n_max:
            gen_pre = gen_pre[:n_max]
        gen_log = data_mod.to_log_density(gen_pre, stats)
        gen_phys = 10.0 ** gen_log
        row = {"run": os.path.basename(run_dir.rstrip("/")),
               "integrator": integrator, "nfe": nfe,
               "n_samples": gen_pre.shape[0]}
        row.update(pk_metrics(gen_phys, ref["k"], ref["pk"]))
        row["pdf_w1"] = pdf_w1(gen_log, ref["log"], rng=rng)
        row.update(peak_metrics(gen_log, ref["log"]))
        nn = nn_distances(gen_pre[:512], train_pre)
        row["nn_dist_mean"] = float(nn.mean())
        row["nn_dist_q05"] = float(np.quantile(nn, 0.05))
        t = timing.get(f"{integrator}_nfe{nfe}", {})
        row["seconds_per_map"] = t.get("seconds_per_map")
        rows.append(row)
        print(f"[eval] {row['run']} {integrator} nfe={nfe}: "
              f"pk={row['pk_frac_mean']:.4f} pk_high={row['pk_frac_high']:.4f} "
              f"pdf_w1={row['pdf_w1']:.4f} peaks_w1={row['peaks_w1']:.4f}")
    return rows


def build_reference(split, data_dir, res, n_max=None):
    ref_pre, stats = data_mod.load_split(split, data_dir, res)
    if n_max:
        ref_pre = ref_pre[:n_max]
    ref_log = data_mod.to_log_density(ref_pre, stats)
    ref_phys = 10.0 ** ref_log
    k, pk, _ = pk_of_maps(ref_phys)
    return {"pre": ref_pre, "log": ref_log, "phys": ref_phys,
            "k": k, "pk": pk}, stats


# ------------------------------------------------------------------ plots ---

def plot_metric_vs_nfe(rows, metric, out_path, ylabel=None, ref_line=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    runs = sorted({r["run"] for r in rows},
                  key=lambda r: RUN_ORDER.index(r) if r in RUN_ORDER else 99)
    for run in runs:
        sub = sorted([r for r in rows
                      if r["run"] == run and r["integrator"] == "euler"],
                     key=lambda r: r["nfe"])
        if not sub:
            continue
        ax.plot([r["nfe"] for r in sub], [r[metric] for r in sub],
                marker="o", ms=4, label=RUN_LABELS.get(run, run),
                color=RUN_COLORS.get(run))
        mid = sorted([r for r in rows
                      if r["run"] == run and r["integrator"] == "midpoint"],
                     key=lambda r: r["nfe"])
        if mid:
            ax.plot([r["nfe"] for r in mid], [r[metric] for r in mid],
                    marker="s", ms=5, ls="--", alpha=0.6,
                    color=RUN_COLORS.get(run))
    if ref_line is not None:
        ax.axhline(ref_line, color="k", ls=":", lw=1, label="reference")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("NFE (model evaluations)")
    ax.set_ylabel(ylabel or metric)
    ax.set_title(f"{metric} vs NFE (solid=euler, dashed=midpoint)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pk_frac(rows, ref, out_path, nfe_list=(4, 128)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(nfe_list), figsize=(6 * len(nfe_list), 5),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, nfe in zip(axes, nfe_list):
        for run in RUN_ORDER:
            sub = [r for r in rows if r["run"] == run and
                   r["integrator"] == "euler" and r["nfe"] == nfe]
            if not sub:
                continue
            frac = np.array(sub[0]["pk_frac_per_bin"])
            ax.plot(ref["k"], np.abs(frac), label=RUN_LABELS.get(run, run),
                    color=RUN_COLORS.get(run))
        ax.axhline(0.1, color="k", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("k (cycles/box)")
        ax.set_title(f"NFE={nfe}")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("|fractional P(k) error|")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_examples(run_dirs, ref, stats, out_path, nfe_list=(4, 128), n_show=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = []
    labels = []
    rng = np.random.default_rng(7)
    idx = rng.choice(ref["log"].shape[0], n_show, replace=False)
    cols.append(ref["log"][idx])
    labels.append("real (test)")
    for rd in run_dirs:
        name = os.path.basename(rd.rstrip("/"))
        raw = os.path.join(rd, "samples", "raw_surrogate.npy")
        for nfe in nfe_list:
            f = os.path.join(rd, "samples", f"euler_nfe{nfe}.npy")
            if os.path.exists(f):
                arr = np.load(f)[:n_show]
                cols.append(data_mod.to_log_density(arr, stats))
                labels.append(f"{name}\nNFE={nfe}")
        if os.path.exists(raw) and name != "gaussian_independent":
            arr = np.load(raw)[:n_show]
            cols.append(data_mod.to_log_density(arr, stats))
            labels.append(f"{name}\nraw surrogate")
    vmin, vmax = np.quantile(ref["log"], [0.01, 0.999])
    fig, axes = plt.subplots(n_show, len(cols),
                             figsize=(1.9 * len(cols), 1.9 * n_show))
    axes = np.atleast_2d(axes)
    for j, (col, lab) in enumerate(zip(cols, labels)):
        for i in range(n_show):
            ax = axes[i, j]
            ax.imshow(col[i], vmin=vmin, vmax=vmax, cmap="magma")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(lab, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------- leakage check ---

def leakage_check(data_dir, res, out_dir, n=2048, seed=0):
    """Marginal of phase-paired x0 (train phases) vs fresh surrogate draws."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from surrogate import build_sampler
    train_pre, stats = data_mod.load_split("train", data_dir, res)
    proc_dir = data_mod.processed_dir(data_dir, res)
    os.makedirs(out_dir, exist_ok=True)
    report = {}
    for kind in ["grf", "lognormal"]:
        sampler = build_sampler(kind, proc_dir, device, train_pre)
        gen = torch.Generator(device=device).manual_seed(seed)
        idx = np.random.default_rng(seed).choice(train_pre.shape[0], n, False)
        x1 = torch.as_tensor(train_pre[idx], device=device)
        paired = sampler.phase_paired(x1, gen).cpu().numpy()
        fresh = sampler.sample(n, res, gen).cpu().numpy()
        _, pk_p, _ = pk_of_maps(paired)
        _, pk_f, _ = pk_of_maps(fresh)
        frac = np.abs(pk_p - pk_f) / pk_f
        w1 = sstats.wasserstein_distance(paired.ravel()[::17],
                                         fresh.ravel()[::17])
        ratio = pk_p / pk_f
        report[kind] = {"pk_frac_median": float(np.median(frac)),
                        "pk_frac_max": float(frac.max()),
                        "pk_ratio_low5": ratio[:5].tolist(),
                        "pk_ratio_high5": ratio[-5:].tolist(),
                        "pk_ratio_median": float(np.median(ratio)),
                        "pdf_w1": float(w1),
                        "std_paired": float(paired.std()),
                        "std_fresh": float(fresh.std())}
        print(f"[leakage] {kind}: median |dP/P| = {np.median(frac):.4f}, "
              f"max = {frac.max():.4f}, pdf W1 = {w1:.5f}, "
              f"paired/fresh ratio low-k={np.round(ratio[:3], 3)} "
              f"high-k={np.round(ratio[-3:], 3)}")
    with open(os.path.join(out_dir, "leakage_check.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


# ------------------------------------------------------------------- main ---

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-dirs", nargs="+", default=None)
    p.add_argument("--data-dir", default=data_mod.DEFAULT_DATA_DIR)
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--n-max", type=int, default=None,
                   help="cap on generated maps per file (debug)")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--leakage-check", action="store_true")
    args = p.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(here, "eval", args.split)
    os.makedirs(out_dir, exist_ok=True)

    if args.leakage_check:
        leakage_check(args.data_dir, args.res, out_dir)
        return

    run_dirs = args.run_dirs or sorted(glob.glob(os.path.join(here, "runs", "*")))
    run_dirs = [r for r in run_dirs if os.path.isdir(os.path.join(r, "samples"))]
    print(f"[eval] split={args.split} runs={[os.path.basename(r) for r in run_dirs]}")

    ref, stats = build_reference(args.split, args.data_dir, args.res)
    train_pre, _ = data_mod.load_split("train", args.data_dir, args.res)
    rng = np.random.default_rng(123)

    rows = []
    for rd in run_dirs:
        rows += evaluate_run(rd, ref, train_pre, stats, args.n_max, rng)

    # reference values: metric of the reference set against itself split in two
    half = ref["log"].shape[0] // 2
    ref_pdf = pdf_w1(ref["log"][:half], ref["log"][half:], rng=rng)
    nn_ref = nn_distances(ref["pre"][:512], train_pre)
    baseline = {"pdf_w1_ref_selfsplit": ref_pdf,
                "nn_dist_ref_mean": float(nn_ref.mean()),
                "nn_dist_ref_q05": float(np.quantile(nn_ref, 0.05))}

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"rows": rows, "baseline": baseline}, f, indent=2)
    import csv
    keys = [k for k in rows[0] if k != "pk_frac_per_bin"] if rows else []
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    if rows:
        plot_metric_vs_nfe(rows, "pk_frac_mean", os.path.join(out_dir, "pk_frac_mean_vs_nfe.png"),
                           "mean |fractional P(k) error|")
        plot_metric_vs_nfe(rows, "pk_frac_high", os.path.join(out_dir, "pk_frac_high_vs_nfe.png"),
                           "high-k mean |fractional P(k) error|")
        plot_metric_vs_nfe(rows, "pdf_w1", os.path.join(out_dir, "pdf_w1_vs_nfe.png"),
                           "pixel PDF W1 (log-density)", ref_line=ref_pdf)
        plot_metric_vs_nfe(rows, "peaks_w1", os.path.join(out_dir, "peaks_w1_vs_nfe.png"),
                           "peak-height W1")
        plot_metric_vs_nfe(rows, "peaks_chi2", os.path.join(out_dir, "peaks_chi2_vs_nfe.png"),
                           "peak-count chi^2")
        plot_metric_vs_nfe(rows, "nn_dist_mean", os.path.join(out_dir, "nn_dist_vs_nfe.png"),
                           "mean NN distance to train", ref_line=baseline["nn_dist_ref_mean"])
        plot_pk_frac(rows, ref, os.path.join(out_dir, "pk_frac_per_k.png"))
        plot_examples(run_dirs, ref, stats, os.path.join(out_dir, "example_maps.png"))
    print(f"[eval] wrote {out_dir}")


if __name__ == "__main__":
    main()
