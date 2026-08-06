"""Flow-matching training for surrogate-source cosmological field generation.

Straight-path interpolant (sigma=0):
  x_t = (1-t) x0 + t x1,   u = x1 - x0,   loss = MSE(v_theta(x_t, t), u)

x0 comes from a surrogate source (gaussian | grf | lognormal) paired to x1 by a
coupling (independent | ot | phase). The UNet, optimizer, schedule, and seeds
are identical across runs; ONLY the (source, coupling) pair differs.

Resumable: saves ckpt_last.pt every --ckpt-every steps and writes a DONE marker
at the end, so SLURM chain jobs can re-invoke with the same command line.

Smoke test (CPU-safe, ~2 min):
  python train.py --smoke-test
exercises data prep, all sources/couplings, training, sampling and evaluation.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

# ROCm (MI210/MI300X) hipBLASLt workaround - harmless elsewhere
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")
try:
    torch.backends.cuda.preferred_blas_library("hipblas")
except Exception:
    pass

import data as data_mod
from couplings import make_pairs
from models.unet import build_unet
from surrogate import build_sampler


class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.float(), alpha=1 - self.decay)
            else:
                s.copy_(v)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}


def cosine_lr(step, total, base_lr, warmup=1000):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    p = (step - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * p))


def git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
            text=True).strip()
    except Exception:
        return "unknown"


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["gaussian", "grf", "lognormal"],
                   default="gaussian")
    p.add_argument("--coupling", choices=["independent", "ot", "phase"],
                   default="independent")
    p.add_argument("--run-dir", default=None,
                   help="default: runs/<source>_<coupling>")
    p.add_argument("--data-dir", default=data_mod.DEFAULT_DATA_DIR)
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--steps", type=int, default=150000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt-every", type=int, default=2500)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args(argv)


def train(args):
    here = os.path.dirname(os.path.abspath(__file__))
    run_dir = args.run_dir or os.path.join(
        here, "runs", f"{args.source}_{args.coupling}")
    os.makedirs(run_dir, exist_ok=True)
    done_marker = os.path.join(run_dir, "DONE")
    if os.path.exists(done_marker):
        print(f"[train] {run_dir} already DONE, exiting.")
        return run_dir

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = args.precision == "bf16" and device == "cuda"

    data_mod.prepare(args.data_dir, args.res)
    train_maps, stats = data_mod.load_split("train", args.data_dir, args.res)
    proc_dir = data_mod.processed_dir(args.data_dir, args.res)
    sampler = build_sampler(args.source, proc_dir, device, train_maps)
    x1_all = torch.as_tensor(train_maps, device=device)

    model = build_unet(img_size=args.res, smoke=args.smoke_test).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    ema = EMA(model, args.ema_decay)

    cfg = {**vars(args), "run_dir": run_dir, "git_hash": git_hash(),
           "n_params": n_params, "device": device,
           "torch": torch.__version__, "argv": sys.argv}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    start_step = 0
    ckpt_path = os.path.join(run_dir, "ckpt_last.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        ema.load_state_dict(ck["ema"])
        start_step = ck["step"]
        torch.set_rng_state(ck["cpu_rng"])
        if device == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"[train] resumed from step {start_step}")

    loss_log = open(os.path.join(run_dir, "loss.csv"), "a")
    if start_step == 0:
        loss_log.write("step,loss,lr,seconds\n")

    n_train = x1_all.shape[0]
    print(f"[train] {args.source}+{args.coupling} res={args.res} "
          f"params={n_params/1e6:.1f}M device={device} amp={use_amp} "
          f"train_maps={n_train} steps {start_step}->{args.steps}")

    model.train()
    running, t0 = [], time.time()
    for step in range(start_step, args.steps):
        lr = cosine_lr(step, args.steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr

        idx = torch.randint(0, n_train, (args.batch,), device=device)
        x1 = x1_all[idx]
        x0, x1 = make_pairs(args.coupling, sampler, x1)
        t = torch.rand(args.batch, device=device)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        u = x1 - x0

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            v = model(xt.unsqueeze(1), t).squeeze(1)
            loss = torch.nn.functional.mse_loss(v.float(), u.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema.update(model)
        running.append(loss.item())

        if (step + 1) % args.log_every == 0:
            dt = time.time() - t0
            m = np.mean(running)
            loss_log.write(f"{step+1},{m:.6f},{lr:.3e},{dt:.1f}\n")
            loss_log.flush()
            ips = args.log_every / dt if step + 1 > args.log_every else \
                (step + 1 - start_step) / dt
            print(f"step {step+1}/{args.steps} loss {m:.4f} lr {lr:.2e} "
                  f"{ips:.2f} it/s", flush=True)
            running, t0 = [], time.time()

        if (step + 1) % args.ckpt_every == 0 or step + 1 == args.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "ema": ema.state_dict(), "step": step + 1,
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": (torch.cuda.get_rng_state()
                                     if device == "cuda" else None),
                        "config": cfg},
                       ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)

    loss_log.close()
    with open(done_marker, "w") as f:
        f.write(f"{args.steps}\n")
    print(f"[train] done -> {run_dir}")
    return run_dir


def smoke_test():
    """Full-pipeline smoke test on tiny synthetic data (CPU-safe)."""
    import tempfile
    tmp = tempfile.mkdtemp(prefix="dsfm_smoke_")
    print(f"[smoke] synthetic data in {tmp}")
    data_mod.make_synthetic_raw(tmp, n_sims=20, res=64)

    for source, coupling in [("gaussian", "independent"), ("grf", "ot"),
                             ("grf", "phase"), ("lognormal", "phase")]:
        args = parse_args([
            "--smoke-test", "--source", source, "--coupling", coupling,
            "--data-dir", tmp, "--res", "32", "--steps", "30", "--batch", "16",
            "--ckpt-every", "15", "--log-every", "10", "--precision", "fp32",
            "--run-dir", os.path.join(tmp, f"run_{source}_{coupling}")])
        run_dir = train(args)

    # exercise sampling + evaluation on the last run
    import evaluate
    import sample as sample_mod
    sample_mod.main(["--run-dir", run_dir, "--data-dir", tmp, "--res", "32",
                     "--nfe", "1", "4", "--n-samples", "32", "--batch", "16"])
    evaluate.main(["--run-dirs", run_dir, "--data-dir", tmp, "--res", "32",
                   "--split", "val", "--n-max", "64",
                   "--out-dir", os.path.join(tmp, "eval")])
    print("[smoke] OK - full pipeline ran end to end")


if __name__ == "__main__":
    a = parse_args()
    if a.smoke_test and a.steps == 150000:
        smoke_test()
    else:
        train(a)
