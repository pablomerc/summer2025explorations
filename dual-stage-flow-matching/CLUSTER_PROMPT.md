# Cluster task: Surrogate-source flow matching for cosmological fields

You are working on a GPU cluster. Your job is to implement and run the experiment
described below end-to-end, and produce a results report. Work inside the repo
`pablomerc/summer2025explorations` on branch `claude/dual-stage-generative-eval-6uibdo`
if it is available; otherwise work in a fresh directory and we will merge later.
Commit and push code + report (not datasets, not checkpoints > 100 MB).

## 1. The research idea

Standard flow matching (and diffusion) generates data by transporting **Gaussian
noise** to the data distribution. The hypothesis: for scientific fields with cheap
approximate simulators, we can replace the Gaussian source with a **fast surrogate
distribution** (e.g. a Gaussian random field or lognormal field with the correct
power spectrum) that already has the right macroscopic structure. The flow then only
performs **residual refinement** — correcting the surrogate's bias and adding
small-scale non-Gaussian structure. Because source and target are close, the learned
trajectories should be short and nearly straight, so high-quality samples should
need far fewer ODE steps (NFE), and small-scale statistics should be more accurate.

Three hypotheses to test:

- **H1 (efficiency):** surrogate-source flow matching reaches Gaussian-source
  quality with ~10–50x fewer ODE steps.
- **H2 (fidelity):** at equal NFE, surrogate-source models match small-scale
  summary statistics (power spectrum at high k, PDF, peak counts) better.
- **H3 (coupling):** the way source samples are paired to targets during training
  matters, in this order: physically phase-paired > minibatch OT > independent.

H3 is the most novel contribution — nobody has published this ablation on
cosmological fields.

## 2. Literature context (read before writing code, cite in the report)

- Baseline task + reference numbers: Mudur & Finkbeiner, "Can denoising diffusion
  probabilistic models generate realistic astrophysical fields?"
  (arXiv:2211.12444, code: github.com/nmudur/diffusion-models-astrophysical-fields-mlps).
  DDPM on CAMELS Multifield Dataset dark matter maps. Their follow-up
  "Diffusion-HMC" (arXiv:2405.05255, github.com/nmudur/diffusion-hmc) has a
  parameter-inference evaluation harness.
- Method machinery: Tong et al., OT-CFM / conditional flow matching
  ("Improving and generalizing flow-based generative models with minibatch optimal
  transport") — use their `torchcfm` library. Pooladian et al., "Multisample Flow
  Matching" (ICML 2023).
- Closest prior art to acknowledge and differentiate from:
  - Psi-GAN (MNRAS 536:3138, 2025): lognormal field -> realistic N-body field,
    but with a GAN as the refiner. We replace the GAN with OT-coupled flow matching.
  - Fotiadis et al., "Stochastic/Adaptive Flow Matching for Resolving Small-Scale
    Physics" (arXiv:2410.19814, ICML 2025): encoder-based informed source + FM,
    for weather/PDE super-resolution. Same architecture family, different domain,
    no physical-pairing ablation.
  - Mardani et al., CorrDiff (arXiv:2309.15214): two-stage regression + residual
    diffusion for atmospheric downscaling.
  - arXiv:2605.23114 "Increasing the Precision of Surrogate Models for Weak Lensing
    Mass Maps with Flow Matching" (Li & Kacprzak, May 2026): residual
    label-conditional FM for convergence maps. READ THIS FIRST and note in the
    report exactly how our setup differs (our deltas should be: surrogate used as
    the *source distribution* of the flow, and the three-way coupling ablation).
    If it turns out they already do surrogate-as-source with OT coupling, say so
    prominently in the report — the ablation and NFE study still stand.
- PriorGrad (arXiv:2106.06406): diffusion ancestor of data-dependent priors.

## 3. Data

Use the CAMELS Multifield Dataset (CMD), 2D maps, IllustrisTNG LH suite, field
`Mcdm` (cold dark matter density), z=0: file `Maps_Mcdm_IllustrisTNG_LH_z=0.00.npy`,
shape (15000, 256, 256) float32 (~4 GB). 1000 simulations x 15 maps each; params in
`params_IllustrisTNG.txt` (Omega_m, sigma_8 + 4 feedback params, one row per sim).

- Download: consult https://camels-multifield-dataset.readthedocs.io/ for the
  current direct-download URL (there is a plain https URL scheme under
  users.flatironinstitute.org as well as Globus). A previously-working pattern:
  `https://users.flatironinstitute.org/~fvillaescusa/priv/DEPnzxoWlaTQ6CjrXqsm0vYi8L7Jy/CMD/2D_maps/data/<filename>`
  — verify against the docs if it 404s.
- **Split by simulation index, not by map index** (maps from the same sim share a
  cosmology and are correlated): sims 0–849 train, 850–924 val, 925–999 test.
- Preprocessing: `x = log10(map)` (maps are strictly positive), then standardize
  with train-set mean/std. Store the inverse transform for evaluation in physical
  units.
- Start at 64x64 (downsample by average-pooling 4x4 blocks — this preserves mass;
  do NOT use interpolation) to iterate fast; rerun the final matrix at 128x128 if
  GPU budget allows. Keep 256x256 out of scope for now.
- Start **unconditional** (train on all cosmologies pooled). Parameter-conditioning
  is a stretch goal (FiLM-condition the UNet on [Omega_m, sigma_8]).

## 4. Surrogate source distributions

Implement in a module `surrogate.py`, all operating on the *preprocessed* (log,
standardized) fields:

1. **`gaussian`** — standard normal noise. This is the control.
2. **`grf`** — Gaussian random field with the mean radially-averaged power
   spectrum P(k) of the training maps: draw white noise, FFT, multiply amplitudes
   by sqrt(P(k)) interpolated on the 2D k-grid, inverse FFT, restandardize.
   Sampling cost is one FFT — effectively free.
3. **`lognormal`** (optional, after grf works) — apply a monotone map to the GRF
   matching the training set's one-point CDF (histogram matching / a lognormal
   transform refit to preserve P(k) approximately, as in Psi-GAN's stage 1).

## 5. Couplings (how (x0, x1) pairs are formed during training)

1. **`independent`** — x0 drawn independently of the batch's x1.
2. **`ot`** — minibatch optimal transport: within each batch, reassign x0 to x1 by
   solving exact OT on pairwise L2 costs (use `torchcfm`'s
   `ExactOptimalTransportConditionalFlowMatcher`, or POT directly). Batch >= 128 so
   the plan is meaningful.
3. **`phase`** — physically paired: for each target map x1, construct its surrogate
   x0 from x1's own Fourier **phases** combined with amplitudes drawn from the
   surrogate's amplitude distribution (sqrt of mean train P(k), optionally with the
   Rayleigh amplitude scatter of a GRF). Then x0 has exactly the large-scale
   structure of x1 but surrogate statistics. This is an exact coupling; no OT
   needed. **At inference time, sample fresh random phases** — inference never sees
   target information. Sanity-check for leakage: verify that the marginal
   distribution of phase-paired x0 over the train set is statistically identical to
   independently sampled surrogates (compare P(k) and PDF of both sets).

## 6. Model and training

- Velocity-field UNet, identical across ALL runs. A compact diffusion-style UNet
  (~20–40M params: 4 resolutions, base width 128, attention at 16x16 and 8x8,
  sinusoidal time embedding) is enough at 64x64. You may adapt the UNet from the
  Mudur & Finkbeiner repo or `torchcfm` examples — keep it fixed across runs.
- Flow matching objective, straight-path interpolant (sigma=0):
  x_t = (1-t) x0 + t x1, target velocity u = x1 - x0, loss = MSE(v_theta(x_t, t), u).
- Optimizer: AdamW, lr 2e-4, cosine decay, batch 128 (accumulate if VRAM-limited),
  EMA of weights (decay 0.9999) — **evaluate with EMA weights**.
- Training length: 150k steps at 64x64 (a few GPU-hours per run on an A100; scale
  to what the queue gives you, but keep it IDENTICAL across runs).
- Seed everything; save config + git hash with every run; one subdirectory per run.

## 7. Experiment matrix (7 runs, in this order)

| run | source | coupling |
|-----|-----------|-------------|
| 1 | gaussian | independent |  <- baseline/control, also validates the harness
| 2 | grf | independent |
| 3 | grf | ot |
| 4 | grf | phase |
| 5 | lognormal | phase |
| 6 | lognormal | ot |
| 7 | gaussian | ot |  <- isolates OT's effect without the surrogate

Runs 1–4 are the core result. 5–7 are ablation completeness; drop them first if
compute is tight.

## 8. Evaluation

Generate 3000 samples per run per NFE, NFE sweep = {1, 2, 4, 8, 16, 32, 64, 128}
using Euler integration (also midpoint at NFE={4,8} as a check). Undo preprocessing
before computing metrics. Compare against the **test set** maps. Metrics:

1. **Power spectrum:** radially-binned P(k); report median fractional error per k
   bin vs test set, and a single scalar: mean |fractional error| over k bins.
   Implement with numpy FFT (~30 lines); validate the implementation on a GRF with
   known P(k) before using it.
2. **One-point PDF:** Wasserstein-1 distance between generated and test pixel
   histograms (in log-density units).
3. **Peak counts:** histogram of local maxima heights (3x3 neighborhood), chi^2 or
   W1 distance vs test set. (Proxy for non-Gaussian information.)
4. **Diversity check:** nearest-neighbor distance of each generated map to the
   training set (guard against memorization, especially for phase coupling).
5. Optional stretch: parameter inference — train a small CNN regressor for
   (Omega_m, sigma_8) on real train maps, apply to generated maps of the
   conditional model. Only if the conditional stretch goal is reached.

**The money plot:** for each metric, metric-vs-NFE curves with one line per run.
H1 passes if run 4 at NFE 2–4 matches run 1 at NFE >= 64. H2 passes if run 4's
high-k power error at fixed NFE is clearly below run 1's. H3 passes if run 4 < run
3 < run 2 on the scalar metrics.

Also report: training loss curves, wall-clock sampling time per map at each NFE,
and a figure with example maps (real | gaussian-source | surrogate-source | raw
surrogate) at NFE 4 and NFE 128.

## 9. Checkpoints and honesty

- **Checkpoint A (after run 1):** does the Gaussian baseline produce maps whose
  P(k) is within ~10–20% of the test set at NFE 128, comparable to published
  DDPM results on this data (Mudur & Finkbeiner)? If not, fix the harness before
  proceeding — nothing downstream is meaningful.
- **Checkpoint B (after run 4):** is there ANY NFE regime where surrogate+phase
  beats gaussian+independent? If the effect is null or negative, that is a real
  finding — report it plainly with the curves. Do not tune run 4 harder than run 1;
  hyperparameters stay identical.
- Never evaluate on test data more than once per finished run. Use val split for
  any intermediate peeking.
- Report negative/ambiguous results exactly as they are. No cherry-picking NFE
  points; always show full curves.

## 10. Deliverables

1. Code under `dual-stage-flow-matching/` in the repo: `download_data.py`,
   `surrogate.py`, `train.py`, `sample.py`, `evaluate.py`, `models/unet.py`,
   `requirements.txt`, plus a small `--smoke-test` mode (tiny synthetic data,
   2 minutes, CPU-safe) that exercises the full pipeline.
2. `RESULTS.md`: setup summary, the run table with final scalar metrics, all
   metric-vs-NFE plots (PNGs committed), example-map figures, checkpoint A/B
   verdicts, an honest comparison against the prior art listed in section 2, and
   a "what to do next" section.
3. Everything committed and pushed to `claude/dual-stage-generative-eval-6uibdo`
   with clear messages. Do NOT commit data files or checkpoints; add a `.gitignore`.

## 11. Practical notes

- `pip install torch torchcfm pot numpy scipy matplotlib` (match torch to the
  cluster's CUDA; `torchcfm` is Tong et al.'s library, `pot` is Python Optimal
  Transport). If `torchcfm` gives dependency trouble, the sigma=0 CFM loss and
  minibatch-OT reassignment are ~40 lines to write directly with POT — do that
  rather than fighting the environment.
- Verify GPU with `nvidia-smi` before long runs; run the smoke test first.
- If the cluster uses SLURM, write an `sbatch` script per run (they are
  independent — submit runs 1–4 in parallel if possible).
- Long downloads/trainings: use checkpointing and make `train.py` resumable.
