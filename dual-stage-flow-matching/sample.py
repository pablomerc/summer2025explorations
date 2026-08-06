"""Sampling: integrate the learned velocity field from fresh surrogate draws.

Euler (all NFE) and midpoint (NFE=4,8 check) integration of
  dx/dt = v_theta(x, t),  t: 0 -> 1,  x(0) ~ surrogate source.
Inference NEVER sees target information: x(0) is always a fresh draw
(random phases), regardless of the coupling used in training.

Samples are saved in PREPROCESSED space as
  <run_dir>/samples/<integrator>_nfe{K}.npy   (n_samples, res, res) float32
plus timing.json with wall-clock seconds per map.

Evaluates with EMA weights.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")
try:
    torch.backends.cuda.preferred_blas_library("hipblas")
except Exception:
    pass

import data as data_mod
from models.unet import build_unet
from surrogate import build_sampler


@torch.no_grad()
def integrate(model, x0, nfe, integrator="euler"):
    """Integrate from x0 (B,N,N) with `nfe` model evaluations. Returns x1 hat."""
    x = x0.clone()
    b = x.shape[0]
    if integrator == "euler":
        dt = 1.0 / nfe
        for i in range(nfe):
            t = torch.full((b,), i * dt, device=x.device)
            x = x + model(x.unsqueeze(1), t).squeeze(1) * dt
    elif integrator == "midpoint":
        assert nfe % 2 == 0, "midpoint needs even NFE"
        steps = nfe // 2
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((b,), i * dt, device=x.device)
            v1 = model(x.unsqueeze(1), t).squeeze(1)
            xm = x + v1 * (dt / 2)
            v2 = model(xm.unsqueeze(1), t + dt / 2).squeeze(1)
            x = x + v2 * dt
    else:
        raise ValueError(integrator)
    return x


def load_model(run_dir, device, use_ema=True):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    ck = torch.load(os.path.join(run_dir, "ckpt_last.pt"),
                    map_location=device, weights_only=False)
    model = build_unet(img_size=cfg["res"], smoke=cfg.get("smoke_test", False))
    state = ck["ema"] if use_ema else ck["model"]
    model.load_state_dict({k: v.to(torch.float32) for k, v in state.items()})
    model.to(device).eval()
    return model, cfg, ck["step"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--data-dir", default=data_mod.DEFAULT_DATA_DIR)
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--nfe", type=int, nargs="+",
                   default=[1, 2, 4, 8, 16, 32, 64, 128])
    p.add_argument("--midpoint-nfe", type=int, nargs="*", default=[4, 8])
    p.add_argument("--n-samples", type=int, default=3000)
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-ema", action="store_true")
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, step = load_model(args.run_dir, device, not args.no_ema)
    print(f"[sample] {args.run_dir} step={step} source={cfg['source']} "
          f"device={device}")

    proc_dir = data_mod.processed_dir(args.data_dir, args.res)
    train_maps, _ = data_mod.load_split("train", args.data_dir, args.res)
    sampler = build_sampler(cfg["source"], proc_dir, device, train_maps)

    out_dir = os.path.join(args.run_dir, "samples")
    os.makedirs(out_dir, exist_ok=True)
    timing_path = os.path.join(out_dir, "timing.json")
    timing = json.load(open(timing_path)) if os.path.exists(timing_path) else {}

    jobs = [("euler", k) for k in args.nfe]
    jobs += [("midpoint", k) for k in args.midpoint_nfe]
    for integrator, nfe in jobs:
        tag = f"{integrator}_nfe{nfe}"
        out_path = os.path.join(out_dir, f"{tag}.npy")
        if os.path.exists(out_path):
            print(f"[sample] {tag} exists, skipping")
            continue
        gen = torch.Generator(device=device).manual_seed(args.seed)
        chunks = []
        t_start = time.time()
        for i in range(0, args.n_samples, args.batch):
            b = min(args.batch, args.n_samples - i)
            x0 = sampler.sample(b, args.res, gen).to(torch.float32)
            x1 = integrate(model, x0, nfe, integrator)
            chunks.append(x1.cpu().numpy().astype(np.float32))
        if device == "cuda":
            torch.cuda.synchronize()
        wall = time.time() - t_start
        np.save(out_path, np.concatenate(chunks))
        timing[tag] = {"seconds_total": wall,
                       "seconds_per_map": wall / args.n_samples,
                       "n_samples": args.n_samples, "step": step}
        with open(timing_path, "w") as f:
            json.dump(timing, f, indent=2)
        print(f"[sample] {tag}: {wall:.1f}s "
              f"({wall/args.n_samples*1e3:.2f} ms/map)")

    # also save a batch of raw surrogate draws for figures/reference
    raw_path = os.path.join(out_dir, "raw_surrogate.npy")
    if not os.path.exists(raw_path):
        gen = torch.Generator(device=device).manual_seed(args.seed + 1)
        x0 = sampler.sample(min(args.n_samples, 512), args.res, gen)
        np.save(raw_path, x0.cpu().numpy().astype(np.float32))


if __name__ == "__main__":
    main()
