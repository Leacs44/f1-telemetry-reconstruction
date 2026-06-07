"""
Pure eval of a checkpoint, without overwriting anything. Compares V2 / V3 / others.

Loads the checkpoint, does ONE forward pass on the OOD val (Dutch GP) for
5 scenarios:
  - clean
  - Throttle=0        (Throttle sensor failure, partial leak)
  - Speed=0           (Speed failure)
  - Speed+RPM=0       (double failure)
  - No-leak           (Speed+RPM+Throttle masked: THE true prediction indicator)

For each scenario, sweep the threshold over a fine grid. Displays:
  - F1 / MCC / onset_err / FP at the sidecar threshold (reproducibility)
  - F1 max and optimal threshold per scenario
  - Table at round thresholds

Usage:
    python evaluate.py                       # default: ia_f1_cpu_v3.pth
    python evaluate.py --checkpoint ia_f1_cpu_v2.pth
    python evaluate.py --checkpoint ia_f1_cpu_v3.pth --quick   # 50 val laps
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train import (
    BASE_DIR, DATA_PATH,
    FEATURES, N_MASKABLE, RAW_FEATURES, CONTEXT_FEATURES,
    HOLDOUT_CIRCUIT, SEQ_LEN, STRIDE, BATCH_SIZE,
    D_MODEL, N_HEADS, N_LAYERS, DROPOUT, MAX_LAPS_VAL,
    F1Transformer, F1LapDataset, predict, metrics_at_threshold,
    expand_mask_indices, device,
)

GRID = np.arange(0.30, 0.91, 0.01)
NO_LEAK_RAW = [0, 1, 3]  # Speed, RPM, Throttle


def load_meta(meta_path):
    with open(meta_path, encoding='utf-8') as fh:
        return json.load(fh)


def build_val_loader(mean, std, max_laps):
    df = pd.read_parquet(DATA_PATH)
    df['Brake'] = (df['Brake'].astype(np.float32) > 0).astype(np.float32)
    val_df = df[df['circuit'] == HOLDOUT_CIRCUIT].reset_index(drop=True)

    rng = np.random.default_rng(42)
    if max_laps is not None:
        val_lap_ids = val_df['lap_id'].unique()
        if len(val_lap_ids) > max_laps:
            kept = rng.choice(val_lap_ids, size=max_laps, replace=False)
            val_df = val_df[val_df['lap_id'].isin(kept)].reset_index(drop=True)

    val_ds = F1LapDataset(val_df, SEQ_LEN, STRIDE, mean=mean, std=std)
    pin = (device.type == 'cuda')
    return DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                      num_workers=0, pin_memory=pin)


def load_model(ckpt_path):
    """Loads the checkpoint into the current architecture (without driver embedding)."""
    model = F1Transformer(
        n_features=len(FEATURES), n_maskable=N_MASKABLE,
        d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
        dropout=DROPOUT,
    ).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        print(f"  [warn] unexpected keys in the checkpoint: {unexpected[:3]}...")
    if missing:
        print(f"  [warn] missing keys: {missing[:3]}...")
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='ia_f1_cpu_v5.pth',
                        help='name of the .pth (relative to BASE_DIR or absolute)')
    parser.add_argument('--meta', default=None,
                        help='sidecar .meta.json (default: derived from the checkpoint)')
    parser.add_argument('--quick', action='store_true',
                        help='limit to 50 val laps (quick sanity check)')
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(BASE_DIR, ckpt_path)
    meta_path = args.meta or ckpt_path.replace('.pth', '.meta.json')
    max_laps = 50 if args.quick else MAX_LAPS_VAL

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Sidecar not found: {meta_path}")

    meta = load_meta(meta_path)
    mean = np.array(meta['mean'], dtype=np.float32)
    std = np.array(meta['std'], dtype=np.float32)
    sidecar_threshold = float(meta.get('threshold', 0.5))

    print(f"=== Eval | Device {device} ===")
    print(f"    checkpoint : {ckpt_path}")
    print(f"    sidecar    : {meta_path}")
    print(f"    sidecar threshold: {sidecar_threshold:.3f}")
    if 'threshold_noleak' in meta:
        print(f"    no-leak threshold: {float(meta['threshold_noleak']):.3f}")

    val_loader = build_val_loader(mean, std, max_laps)
    print(f"    val loader : {len(val_loader.dataset)} windows "
          f"({len(val_loader)} batches)")

    model = load_model(ckpt_path)
    criterion = nn.BCEWithLogitsLoss()

    scenarios = {
        'clean':         None,
        'Throttle=0':    expand_mask_indices([3]),
        'Speed=0':       expand_mask_indices([0]),
        'Speed+RPM=0':   expand_mask_indices([0, 1]),
        'No-leak':       expand_mask_indices(NO_LEAK_RAW),
    }

    preds = {}
    for name, forced in scenarios.items():
        print(f"  forward : {name}...")
        yt, yp, loss = predict(model, val_loader, device, criterion,
                               forced_mask_features=forced)
        preds[name] = (yt, yp, loss)

    # --- Metrics at the sidecar threshold (reproducibility) ---
    print(f"\n--- At sidecar threshold t={sidecar_threshold:.2f} ---")
    print(f"{'scenario':<14} {'loss':<7} {'F1':<7} {'MCC':<7} {'onset':<7} {'FP':<6}")
    for name, (yt, yp, loss) in preds.items():
        m = metrics_at_threshold(yt, yp, sidecar_threshold)
        print(f"{name:<14} {loss:<7.4f} {m['f1']:<7.4f} {m['mcc']:<7.4f} "
              f"{m['onset_err']:<7.2f} {m['false_brake_rate']:<6.3f}")

    # --- F1 max per scenario + optimal threshold ---
    print(f"\n--- F1 max per scenario (over grid {GRID[0]:.2f}-{GRID[-1]:.2f}) ---")
    print(f"{'scenario':<14} {'F1 max':<8} {'thr*':<7} {'onset@*':<8} {'FP@*':<6}")
    f1s_per_scenario = {}
    for name, (yt, yp, _) in preds.items():
        f1s = np.array([metrics_at_threshold(yt, yp, float(t))['f1'] for t in GRID])
        f1s_per_scenario[name] = f1s
        i = int(np.argmax(f1s))
        m_star = metrics_at_threshold(yt, yp, float(GRID[i]))
        print(f"{name:<14} {f1s[i]:<8.4f} {GRID[i]:<7.2f} "
              f"{m_star['onset_err']:<8.2f} {m_star['false_brake_rate']:<6.3f}")

    # --- Table at round thresholds ---
    print(f"\n--- F1 per threshold (every 0.05) ---")
    print(f"{'thr':<6} " + " ".join(f"{n:<10}" for n in scenarios))
    for i, t in enumerate(GRID):
        if abs(round(t * 20) / 20 - t) < 1e-9:
            row = " ".join(f"{f1s_per_scenario[n][i]:<10.4f}" for n in scenarios)
            print(f"{t:<6.2f} {row}")

    print("\n(nothing written, meta.json intact)")


if __name__ == '__main__':
    main()
