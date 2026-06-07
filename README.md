<h1 align="center">F1 Telemetry — Reconstruction &amp; Brake Prediction</h1>

<p align="center">
  <em>A masked-autoencoder Transformer that learns the dynamics of driving:<br>
  it reconstructs missing sensors and predicts braking even when sensors fail mid-lap.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastF1-telemetry-555" alt="FastF1">
  <img src="https://img.shields.io/badge/self--supervised-Masked%20Autoencoder-blueviolet" alt="Masked Autoencoder">
  <img src="https://img.shields.io/badge/validation-OOD%20holdout%20circuit-2ea44f" alt="OOD">
</p>

---

## The idea

A model is trained, BERT-style, to reconstruct chunks of telemetry that are hidden from it
(*masked autoencoder*). In doing so it learns the dynamics of driving: what a lap looks like, how
speed, RPM, gear and throttle relate. Two direct consequences:

1. **Reconstruction** when a sensor fails mid-lap, the model rebuilds the missing signal from the
   other still-working sensors and the context (position on track, tyre, weather).
2. **Failure-robust brake prediction** it predicts braking even when stripped of the signals that
   would give it away.

> **Methodological honesty.** All evaluation is done on a whole circuit held out from training
> (OOD holdout). A sensor is always masked together with its derivative (otherwise the derivative
> would leak the signal), and the masked value is never fed to the model. No leakage, no shortcuts.

---

## Sensor reconstruction (the core of the project)

When a sensor drops for ~1.9 s (38 frames), the model reconstructs the missing value.
Measured on the **Dutch GP a circuit never seen during training**:

| Failed sensor | Reconstruction error (MAE) | R² |
|---------------|:--------------------------:|:--:|
| **Speed**     | **± 7.4 km/h**             | 0.97 |
| **Throttle**  | **± 6.3 pts (%)**          | 0.94 |
| **nGear**     | ± 0.27 gear                | 0.94 |
| **RPM**       | ± 393 rpm                  | 0.88 |
| DRS           | —                          | 0.83 |

Even in a full blackout (every sensor cut at once, only position and context remain), speed is
still reconstructed within **± 14 km/h**.

<p align="center">
  <img src="viz/reconstruction_drivers_dutch.png" alt="Per-driver reconstruction on an unseen circuit" width="90%">
</p>

<p align="center"><sub>Solid line = real signal · white dashed = AI reconstruction inside the masked region (red). Dutch GP = circuit never seen during training.</sub></p>

> Note: *Speed* also benefits from position (X/Y/Distance, never masked): this is legitimate sensor
> fusion (recovering speed from GPS). The cleanest proofs of *learned* inference are **Throttle, RPM
> and nGear**, which cannot be derived from position.

---

## Failure-robust brake prediction

Predicting braking is trivial *if you cheat*: `Throttle ≈ 1 − Brake` and `dSpeed < 0 ⟺ braking`.
A **"no-leak" curriculum** masks `Speed`, `RPM`, `Throttle` (+ derivatives) to force *real* prediction
rather than detection. The metric that matters is therefore the **no-leak F1**.

| Scenario (Dutch GP, OOD) | F1 | MCC |
|--------------------------|:--:|:---:|
| **Clean** (all sensors) | **0.91** | 0.88 |
| `RPM` failure | 0.91 | 0.88 |
| `Throttle` failure | 0.89 | 0.85 |
| `Speed` failure | 0.88 | 0.85 |
| `Speed+RPM` double failure | 0.83 | 0.77 |
| **No-leak** (true prediction) | **0.76** | 0.70 |

<p align="center">
  <img src="viz/resilience_bar.png" alt="Resilience to sensor failures" width="68%">
</p>

---

## Architecture

```
telemetry (T x 17 features)
        |
  Conv1D stem x2 (kernel 5) -> d_model
        |
  Sinusoidal positional encoding
        |
  Transformer encoder (multi-head, FFN 4x, norm-first)
        |
   +----+----+
   |         |
head_brake  head_recon   (reconstructs the 8 maskable sensors, MAE)
(brake 0/1) (self-supervision)
```

**Features (17)** in two blocks:
- **RAW maskable (8)**: `Speed, RPM, nGear, Throttle, DRS` + derivatives `dSpeed, dRPM, dThrottle`.
- **CONTEXT never masked (9)**: `Distance, X, Y, Compound, TyreLife, LapNumber, TrackTemp, AirTemp, Rainfall`.

**Key training levers**: feature-weighted Huber reconstruction; onset boost around 0->1 brake
transitions (±250 ms); curriculum masking (segments, blackout, no-leak); strict OOD validation.

---

## Data

High-frequency telemetry via [FastF1](https://github.com/theOehrly/Fast-F1) — **3 seasons (2022–2024)**,
FP3 / Qualifying / Race sessions, ~25 circuits and 27 drivers.

---

## Repository layout

| File | Role |
|------|------|
| `train.py` | training (`quick`/`cpu_big`/`full` modes), model, dataset, masking |
| `evaluate.py` | brake evaluation across the 5 failure scenarios + threshold sweep |
| `recon_eval.py` | reconstruction accuracy (per-sensor MAE/R², single failure vs blackout) |
| `viz_recon_drivers.py` | per-driver reconstruction figure (`python viz_recon_drivers.py "Italian Grand Prix"`) |
| `viz_recon_grid.py` | multi-circuit x multi-failure reconstruction grid |
| `visualize.py` / `viz_recon.py` | other visualizations (resilience, per-lap) |
| `viz/` | generated figures |

---

## Usage

```bash
# Training (serious CPU run). Windows PowerShell:
$env:MASCAGE_MODE='cpu_big'; python train.py

# Reconstruction accuracy (on the holdout circuit)
python recon_eval.py

# Brake prediction: robustness to sensor failures
python evaluate.py --checkpoint ia_f1_cpu_v5.pth

# Reconstruction figures
python viz_recon_drivers.py                       # per driver (holdout circuit)
python viz_recon_grid.py                          # multi-circuit x multi-failure
```

Useful env vars: `MASCAGE_HOLDOUT` (validation circuit), `MASCAGE_CKPT` (checkpoint to evaluate),
`MASCAGE_EPOCHS`, `MASCAGE_WARMSTART=none` (train from scratch).

The reference model `ia_f1_cpu_v5.pth` (12 MB) is versioned so the repo runs out of the box; other
checkpoints are git-ignored. The `*.meta.json` sidecar (normalization + thresholds) is kept for reproducibility.

---

## License

**© 2026 Léa Conchon-Sabri — All rights reserved.** See [`LICENSE`](LICENSE).

This repository is shared publicly for viewing and evaluation only (portfolio).
No reuse, copying, redistribution, or use of the code/weights/outputs to train or
evaluate models is permitted without prior written permission. For any usage request,
contact the author via her GitHub profile.

Third-party data/tools (e.g. [FastF1](https://github.com/theOehrly/Fast-F1)) remain under their own licenses.

---

<p align="center"><sub>Personal project — deep learning applied to F1 telemetry.</sub></p>
