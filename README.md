# DeepONet for the Linear Advection Operator
*A DeepONet (branch/trunk) that maps an initial condition and a query point to the advected solution.*
**Domain:** Scientific Machine Learning / CFD  |  **Stack:** Python, DeepONet, Autograd, Fourier features, NumPy

---

## Overview

A DeepONet learns the solution operator of the 1D linear advection equation u_t + c u_x = 0. The branch network encodes the initial condition sampled at fixed sensors; the trunk network (with Fourier features) encodes a query location (x, t). Their inner product predicts u(x, t) = u0(x - c t).

## Approach

Many random initial conditions are propagated analytically to build (function, query) -> value training data. Branch and trunk MLPs are trained jointly by inner product. Fourier features in the trunk overcome spectral bias so the network represents the shifted spatial modes accurately.

## Results

On held-out functions the DeepONet reaches ~0.136 relative L2 (R2 = 0.982), reconstructing the full space-time solution from the initial condition alone.

### Key numbers to reproduce

| Metric | Value |
|---|---|
| Test rel L2 | 0.1359 |
| Test R2 | 0.9815 |
| Sensors | 32 |
| Total Adam steps | 1400 |
| Random seed | 2 |

## Figures & Schematics

![DeepONet branch/trunk architecture.](02_Figures/schem01_deeponet.png)

*DeepONet branch/trunk architecture.*

![Advection domain and initial condition.](02_Figures/schem02_domain.png)

*Advection domain and initial condition.*

![Operator-learning pipeline.](02_Figures/schem03_pipeline.png)

*Operator-learning pipeline.*

![DeepONet training convergence.](02_Figures/fig01_training_curve.png)

*DeepONet training convergence.*

![Predicted vs exact space-time advection field and error.](02_Figures/fig02_spacetime.png)

*Predicted vs exact space-time advection field and error.*

![Solution snapshots at several times.](02_Figures/fig03_snapshots.png)

*Solution snapshots at several times.*

![Parity plot on held-out queries.](02_Figures/fig04_parity.png)

*Parity plot on held-out queries.*


## How to reproduce

Requirements: Python 3.10+, `numpy scipy scikit-learn matplotlib autograd imageio` (all CPU-only). The shared helper `mlkit.py` is bundled in `01_Code/`.

```bash
cd 01_Code
# training is resumable in chunks (keeps within short time budgets):
for i in 1 2 3 4 5; do CHUNK=300 python train.py; done
# then generate all figures, metrics and results:
FINAL=1 python train.py
```
The random seed is fixed, so your numbers should match the table below. Keep running training chunks until the loss plateaus, then run the `FINAL=1` pass.

Typical runtime: ~2-3 min on CPU (resumable).

> **PyTorch note:** the reference model here is implemented with a lightweight autograd engine so it runs anywhere with no heavy install. The architecture (spectral/Fourier layers, physics-informed loss, branch/trunk or MLP) maps one-to-one onto PyTorch `nn.Module`s; on a machine with PyTorch installed you can port `model` and `loss` directly to reproduce in the framework the job specs ask for.

## License

MIT. See `LICENSE`.

## Files

```
01_Code/
  mlkit.py
  train.py
02_Figures/
  fig01_training_curve.png
  fig02_spacetime.png
  fig03_snapshots.png
  fig04_parity.png
  schem01_deeponet.png
  schem02_domain.png
  schem03_pipeline.png
03_Results/
  metrics.json
```

---
*Part of a 25-project Machine Learning portfolio (scientific ML, neural operators, PINNs, and applied ML). Reproducible, fixed-seed, CPU-only.*
