# FNO Acoustic Surrogate on The Well — Design

**Date:** 2026-07-06
**Status:** Approved for planning
**Author:** brainstormed with user (arietul@gmail.com)

## Goal

Train a Fourier Neural Operator (FNO) on The Well's `acoustic_scattering_inclusions`
dataset so it acts as a neural surrogate for 2D acoustic wave propagation, then wrap it
with a non-dimensionalization layer so it can be applied to a target scenario: a 2D
circular pulse with ~5 MHz central frequency over a 10 cm x 10 cm domain.

## Key decisions (from brainstorming)

1. **Units strategy:** Train purely on The Well's non-dimensional data (the acoustic
   equations are scale-invariant, so the FNO learns the propagation operator), then
   remap to the 5 MHz / 10 cm scenario via non-dimensionalization. No new physics data
   generation.
1b. **Medium:** immersion / NDT setup — a plastic part in a water bath. Water is the
   reference/background (`c0 = 1480 m/s`); plastic defaults to acrylic (`c = 2730 m/s`),
   configurable. Match the water/plastic **speed ratio**, not impedance (see caveat).
2. **Dataset:** `acoustic_scattering_inclusions` (richest/superset case; 4000
   trajectories, 101 steps of 256x256, ~284 GB).
3. **Pipeline:** Reuse the repo's existing Hydra-configured benchmark trainer
   (`the_well/benchmark/train.py`) and its `neuralop`-based FNO.
4. **Resolution handling:** Match the non-dimensional wavelength-to-domain ratio and
   document the Nyquist caveat (see below) rather than forcing a literally-resolved
   5 MHz run.
5. **Training scope:** A **capped run first** (subset of trajectories and/or reduced
   epochs) that finishes in hours on the local RTX 3090, demonstrating the surrogate.
   A full multi-day run is a later, optional follow-up using the same, resumable config.

## Environment (verified)

- Local machine: NVIDIA RTX 3090 (24 GB VRAM), 24 CPU cores, ~661 GB free on C:.
- Windows 11, PowerShell primary shell; Bash available. `curl` ships with Windows 11
  (used by the downloader).
- `the_well` is present as the working-tree repo but its ML deps (torch, neuralop) are
  **not yet installed** — environment setup is part of this work.

## The physics reconciliation

The Well's variable-coefficient acoustic equations:

```
p_t + K(x,y) (u_x + v_y) = 0
u_t + (1/rho(x,y)) p_x   = 0
v_t + (1/rho(x,y)) p_y   = 0
```

with `K = 4.0` fixed, `rho ~ U(0.2, 7)` (plus inclusions), sound speed
`c = sqrt(K/rho)`, on a non-dimensional domain `[-1,1] x [-1,1]` at 256x256. Initial
condition: 1-4 high-pressure annular rings (`|r - rad| <= width`, cosine profile) —
this is the "circular pulse." There is **no time-dependent source wavelet**; it is an
initial-value problem.

### Non-dimensionalization mapping (exact for the PDE)

- **Length:** Well domain width = 2 units. Target width = 0.10 m
  => `L* = 0.10 / 2 = 0.05 m` per non-dimensional unit.
- **Speed:** the reference medium is **water** (the transducer radiates into water and
  the 5 MHz is defined there): `c0 = c_water = 1480 m/s`, mapped to a chosen
  non-dimensional reference speed `c_nd_ref` (default `c_nd_ref = 1`, i.e.
  `rho_ref = K = 4` so `c_nd = 1`).
- **Time:** `T* = L* * c_nd_ref / c0`. A non-dimensional duration `t_nd` corresponds to
  `t_phys = T* * t_nd` seconds.
- **Frequency:** a non-dimensional feature of spatial wavelength `lambda_nd` has physical
  wavelength `lambda_phys = L* * lambda_nd` and, at speed `c0`, physical frequency
  `f = c0 / lambda_phys`.

### Two media: water + plastic (immersion / NDT scenario)

The target is a plastic part in a water bath. This maps onto the inclusions dataset's
two-subdomain-plus-inclusions structure: water is the background medium, plastic is the
second medium / inclusion.

- Reference (background): **water**, `c_water = 1480 m/s`, `rho_water = 1000 kg/m^3`,
  impedance `Z_water = 1.48 MRayl`.
- Plastic default: **acrylic (PMMA)**, `c_plastic = 2730 m/s`, `rho_plastic ~ 1180`,
  `Z_plastic ~ 3.2 MRayl`. Configurable (e.g. PVC/PE ~2300, PTFE ~1350).
- Speed ratio `c_plastic / c_water ~ 1.85` (acrylic).

**Caveat — The Well cannot match both speed ratio and impedance ratio.** The Well fixes
`K = 4` and varies only `rho`, with `c = sqrt(K/rho)` and impedance `Z = rho*c =
sqrt(K*rho)`. So in the data, a *faster* region is necessarily a *lower-density,
lower-impedance* region. Real water->plastic is the opposite: plastic is both *faster*
and *higher impedance*. Because `rho` and `c` are coupled in the dataset, we can match
the **speed ratio** (governs refraction / wavefront geometry) **or** the impedance ratio
(governs reflection/transmission amplitude at the interface), but not both.

**Decision:** match the **speed ratio** (dominates the wavefront shape the surrogate
produces) and document that interface reflection/transmission *amplitudes* will not be
quantitatively faithful to a real water/acrylic boundary. The remap module exposes the
chosen plastic `c` so this is explicit and adjustable.

### The resolution caveat (documented, by decision #4)

A faithful 5 MHz pulse in water has wavelength `lambda = c/f = 1480/5e6 ~ 0.30 mm`.
Resolving it at >= ~10 points/wavelength over 10 cm needs ~3000+ grid points, but The
Well data is 256x256 (grid spacing ~0.39 mm). The literal triple
(5 MHz, 10 cm, 256 grid) is therefore Nyquist-inconsistent.

**Resolution:** We match the **non-dimensional wavelength-to-domain ratio**. The Well's
rings span roughly 3-15% of the domain, i.e. `lambda_nd` on the order of 0.1-0.3. We
choose the pulse `width` so that, under the mapping above, the reported central frequency
equals the requested value, and we document that a fully-resolved 5 MHz field would
require higher resolution (or a smaller effective domain). The surrogate itself is
unaffected: it operates entirely in non-dimensional space; the remap layer only relabels
axes and time into SI units for interpretation.

## Architecture

Five units with clear boundaries:

### 1. Environment + data acquisition
- Create a Python (>=3.10) venv; install `the_well[benchmark]` with a CUDA-enabled torch
  build for the 3090.
- `the-well-download --dataset acoustic_scattering_inclusions --base-path <repo>`.
  First run with `--first-only` for a smoke test, then the full (or capped) download.
- Downloader also fetches `stats.yaml` needed for z-score normalization.

### 2. Benchmark config additions
- New file `the_well/benchmark/configs/data/acoustic_scattering_inclusions.yaml`
  (mirrors the existing `acoustic_scattering_maze.yaml`), with `well_base_path` pointing
  at the local `datasets/` directory and `use_normalization: True`.
- Reuse `experiment/fno.yaml`, `model/fno.yaml` (modes1=modes2=16, hidden_channels=128),
  `server/local.yaml`.
- Channels are auto-derived by `train.py`:
  `dim_in = n_steps_input(4) * n_fields(3: p, vx, vy) + n_constant_fields(2: rho, c) = 14`;
  `dim_out = n_fields = 3`.

### 3. Capped training run
- `python -m the_well.benchmark.train experiment=fno data=acoustic_scattering_inclusions server=local`
  with overrides for the capped run.
- Local-run settings: `WANDB_MODE=offline`, AMP enabled, batch size tuned for 24 GB
  (start 16-32), `data_workers ~= 12`, checkpointing so runs are resumable.
- Cap via a reduced trajectory subset and/or reduced `trainer.epochs` so it completes in
  hours. Exact caps decided in the plan after the smoke test measures per-step time.

### 4. Physical remap module (`acoustic_remap.py`)
Standalone, pure, unit-tested, independent of the training harness. Functions to:
- build a circular-pulse initial condition (annular ring, cosine profile) on a 256x256
  non-dim grid, parameterized so the reported central frequency matches a target (Hz)
  given the water reference speed;
- convert SI <-> non-dimensional coordinates, time, speed, and frequency;
- report the physical time / frequency of a rollout given `L*`, `c0 = c_water`;
- expose the two-medium parameters (`c_water`, `c_plastic`) and set the non-dim density
  contrast to match the chosen **speed ratio** (documenting the impedance caveat).

### 5. Evaluation / demo
Script that loads the trained checkpoint, sets a circular-pulse IC, autoregressively
rolls out the FNO, and renders the pressure field over time with axes in cm and time in
us/MHz via the remap module. Produces a GIF and/or frame plots. This is the tangible
"acts as a neural surrogate" deliverable.

## Data flow

```
HF/curl download -> datasets/acoustic_scattering_inclusions/{data,stats.yaml}
   -> WellDataModule (z-score norm, n_steps_input=4 -> n_steps_output=1)
   -> FNO (neuralop) trains, checkpoints to experiments/
   -> checkpoint + acoustic_remap.py -> demo rollout (SI-labeled pressure field)
```

## Error handling / risks

- **No local torch/CUDA yet:** install a CUDA torch build matching the 3090; verify
  `torch.cuda.is_available()` before training.
- **VRAM:** default benchmark batch size (64) targets a cluster; start smaller and
  enable AMP; fall back to gradient checkpointing if needed.
- **Download size/time:** 284 GB. Capped run may use a partial download; verify file
  integrity and that `stats.yaml` is present before training.
- **wandb blocking:** force offline mode for the local run.
- **Windows path/curl quirks:** downloader shells out to `curl`; verify it resolves and
  resumes on Windows.
- **Long run:** checkpoint frequently so the capped (and any later full) run is
  resumable.

## Testing / verification

- Unit tests for `acoustic_remap.py` (round-trip SI<->non-dim; known-value frequency
  mapping; IC shape/energy sanity).
- Smoke test: `--first-only` download + a few training iterations on a tiny subset to
  confirm the pipeline runs end-to-end and to measure per-step time (informs the cap).
- End-to-end verification: capped training completes, checkpoint loads, demo rollout
  produces a physically sensible, SI-labeled pressure evolution.

## Deliverables

1. Reproducible environment setup (install + download commands / script).
2. `configs/data/acoustic_scattering_inclusions.yaml`.
3. Trained (capped) FNO checkpoint under `experiments/`.
4. `acoustic_remap.py` + tests.
5. Demo rollout script + output (GIF/plots) in SI units.
6. Short README documenting the unit mapping and the resolution caveat.

## Out of scope (YAGNI)

- Generating new physics data at literal 5 MHz / 10 cm scale.
- Multi-GPU / distributed training.
- Full 200-epoch convergence run (optional later follow-up on the same config).
- Comparison against other model architectures (AFNO, U-Net, etc.).
