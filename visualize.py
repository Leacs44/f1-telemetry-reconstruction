"""
Qualitative viz + metrics on OOD val.
Reads mean/std/threshold from the sidecar .meta.json (no recompute).
Sub-samples val to stay under a few CPU minutes.
"""
import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, matthews_corrcoef

from train import (
    F1Transformer, FEATURES, RAW_FEATURES, CONTEXT_FEATURES, N_MASKABLE,
    SEQ_LEN, STRIDE,
    D_MODEL, N_HEADS, N_LAYERS, DROPOUT, HOLDOUT_CIRCUIT,
    DATA_PATH, MODEL_PATH, BASE_DIR,
    prepare_lap_input, expand_mask_indices,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VIZ_DIR = os.path.join(BASE_DIR, "viz")
os.makedirs(VIZ_DIR, exist_ok=True)
# Default to the shipped model (v5) so the repo runs out of the box.
MODEL_PATH = os.environ.get('MASCAGE_MODEL_PATH', os.path.join(BASE_DIR, 'ia_f1_cpu_v5.pth'))
META_PATH = MODEL_PATH.replace('.pth', '.meta.json')

MAX_VAL_LAPS = 60       # sample for the aggregated metrics
N_PLOT_LAPS = 6         # nb of laps plotted individually

# Scenarios in terms of RAW sensors; expand_mask_indices() extends the derivatives.
# The last one ('No-leak') cuts Throttle ON TOP OF Speed/RPM: it's the true test
# of prediction (Throttle ~= 1-Brake in F1, so with Throttle available the model
# mostly does detection rather than prediction).
SCENARIOS_RAW = {
    'Nominal':       [],
    'Speed=0':       [0],
    'RPM=0':         [1],
    'Speed+RPM=0':   [0, 1],
    'Throttle=0':    [3],
    'No-leak':       [0, 1, 3],
}


def predict_lap(model, X_norm, forced_raw_features=None,
                seq_len=SEQ_LEN, stride=STRIDE):
    T = X_norm.shape[0]
    if T < seq_len:
        pad = np.zeros((seq_len - T, X_norm.shape[1]), dtype=np.float32)
        windows = [np.concatenate([X_norm, pad], axis=0)]
        starts = [0]
    else:
        starts = list(range(0, T - seq_len + 1, stride))
        if starts[-1] != T - seq_len:
            starts.append(T - seq_len)
        windows = [X_norm[s:s + seq_len] for s in starts]

    batch = torch.from_numpy(np.stack(windows)).float().to(device)
    mask = torch.zeros_like(batch)
    if forced_raw_features:
        feats_to_mask = expand_mask_indices(forced_raw_features)
        for f in feats_to_mask:
            mask[:, :, f] = 1.0
    with torch.no_grad():
        logits = model(batch, mask)
        probs = torch.sigmoid(logits).cpu().numpy()

    out = np.zeros(max(T, seq_len), dtype=np.float32)
    cnt = np.zeros(max(T, seq_len), dtype=np.float32)
    for i, s in enumerate(starts):
        out[s:s + seq_len] += probs[i]
        cnt[s:s + seq_len] += 1
    out /= np.maximum(cnt, 1)
    return out[:T]


def plot_lap(lap_df, y_true, preds, threshold, title, save_path):
    n = 1 + len(preds)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.0 * n), sharex=True)
    t = np.arange(len(lap_df))

    ax0 = axes[0]
    ax0.plot(t, lap_df['Speed'].values, color='tab:blue', label='Speed (km/h)')
    ax0.set_ylabel('Speed', color='tab:blue')
    ax0.grid(alpha=0.3)
    ax0b = ax0.twinx()
    ax0b.plot(t, lap_df['Throttle'].values, color='tab:orange', alpha=0.6, label='Throttle')
    ax0b.set_ylabel('Throttle', color='tab:orange')
    ax0.set_title(title)

    colors = {'Nominal': 'black', 'Speed=0': 'purple', 'RPM=0': 'green',
              'Speed+RPM=0': 'red', 'Throttle=0': 'brown', 'No-leak': 'darkmagenta'}
    for i, (name, y_pred) in enumerate(preds.items(), start=1):
        ax = axes[i]
        ax.fill_between(t, 0, y_true, color='tab:red', alpha=0.25, label='Real Brake')
        ax.plot(t, y_pred, color=colors.get(name, 'black'), linewidth=1.4,
                label=f'P(Brake) [{name}]')
        ax.axhline(threshold, color='gray', linestyle='--', alpha=0.5,
                   label=f'threshold={threshold:.2f}')
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel(name)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel('Sample index')
    plt.tight_layout()
    plt.savefig(save_path, dpi=110, bbox_inches='tight')
    plt.close(fig)


def compute_metrics(y_true, y_prob, threshold):
    yt = (y_true > 0.5).astype(np.int32)
    yp = (y_prob > threshold).astype(np.int32)
    f1 = f1_score(yt, yp, zero_division=0)
    mcc = matthews_corrcoef(yt, yp) if len(np.unique(yt)) > 1 else float('nan')
    fp = float(((yp == 1) & (yt == 0)).sum() / max((yt == 0).sum(), 1))
    fn = float(((yp == 0) & (yt == 1)).sum() / max((yt == 1).sum(), 1))
    return {'f1': f1, 'mcc': mcc, 'fp_rate': fp, 'fn_rate': fn}


def braking_onsets_per_lap(y_true_seq, y_pred_seq, threshold):
    errors = []
    yt_bin = (y_true_seq > 0.5).astype(np.int32)
    yp_bin = (y_pred_seq > threshold).astype(np.int32)
    true_starts = np.where(np.diff(np.concatenate([[0], yt_bin])) == 1)[0]
    pred_starts = np.where(np.diff(np.concatenate([[0], yp_bin])) == 1)[0]
    used = set()
    for ts in true_starts:
        if len(pred_starts) == 0:
            continue
        diffs = np.abs(pred_starts - ts)
        idx = int(np.argmin(diffs))
        if idx in used:
            continue
        if diffs[idx] < 50:
            errors.append(int(diffs[idx])); used.add(idx)
    return errors


def main():
    print(f"Device : {device}")

    if not os.path.exists(META_PATH):
        raise RuntimeError(
            f"Sidecar not found: {META_PATH}. Re-run train.py then tune_threshold.py.")
    with open(META_PATH, encoding='utf-8') as fh:
        meta = json.load(fh)
    mean = np.array(meta['mean'], dtype=np.float32)
    std = np.array(meta['std'], dtype=np.float32)
    threshold = float(meta.get('threshold', 0.5))
    print(f"Threshold loaded from meta.json: {threshold:.2f}")

    # Load only the useful columns + filter on the holdout in pandas
    # (simpler/more reliable than filters= pyarrow on a non-partitioned parquet).
    needed = list({'lap_id', 'circuit', 'driver', 'Brake',
                   *RAW_FEATURES, *CONTEXT_FEATURES})
    df = pd.read_parquet(DATA_PATH, columns=needed)
    df = df[df['circuit'] == HOLDOUT_CIRCUIT].reset_index(drop=True)
    df['Brake'] = (df['Brake'].astype(np.float32) > 0).astype(np.float32)
    print(f"Val ({HOLDOUT_CIRCUIT}): {len(df):,} pts / {df['lap_id'].nunique()} laps")

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Checkpoint not found: {MODEL_PATH}")

    model = F1Transformer(n_features=len(FEATURES), n_maskable=N_MASKABLE,
                          d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                          dropout=DROPOUT).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"Checkpoint: {MODEL_PATH}")

    # Reproducible subsample of the laps to stay under a few CPU minutes.
    rng = np.random.default_rng(42)
    lap_ids_all = df['lap_id'].unique()
    if len(lap_ids_all) > MAX_VAL_LAPS:
        lap_ids = rng.choice(lap_ids_all, size=MAX_VAL_LAPS, replace=False)
    else:
        lap_ids = lap_ids_all
    print(f"Sample: {len(lap_ids)} laps / {len(lap_ids_all)} available")

    agg_pred = {name: [] for name in SCENARIOS_RAW}
    agg_true = []
    onset_errors = []

    for li, lap_id in enumerate(lap_ids):
        sub = df[df['lap_id'] == lap_id].reset_index(drop=True)
        if len(sub) < SEQ_LEN:
            continue
        X_norm, y_true = prepare_lap_input(sub, mean, std)

        preds = {name: predict_lap(model, X_norm, forced_raw_features=fs or None)
                 for name, fs in SCENARIOS_RAW.items()}

        agg_true.append(y_true)
        for name, p in preds.items():
            agg_pred[name].append(p)

        onset_errors.extend(braking_onsets_per_lap(y_true, preds['Nominal'], threshold))

        if li < N_PLOT_LAPS:
            drv = sub['driver'].iloc[0] if 'driver' in sub.columns else '?'
            save = os.path.join(VIZ_DIR, f"lap_{li:02d}_{drv}.png")
            plot_lap(sub, y_true, preds, threshold,
                     title=f"{HOLDOUT_CIRCUIT} - lap_id {lap_id} ({drv}) - threshold {threshold:.2f}",
                     save_path=save)
            print(f"  Lap plot: {save}")

    y_true_all = np.concatenate(agg_true)
    print(f"\n=== OOD val metrics ({HOLDOUT_CIRCUIT}, threshold={threshold:.2f}) ===")
    header = f"{'Scenario':<14} | {'F1':>6} | {'MCC':>6} | {'FP rate':>8} | {'FN rate':>8}"
    print(header); print('-' * len(header))
    summary = {}
    for name in SCENARIOS_RAW:
        yp = np.concatenate(agg_pred[name])
        m = compute_metrics(y_true_all, yp, threshold)
        summary[name] = m
        print(f"{name:<14} | {m['f1']:.4f} | {m['mcc']:.4f} | "
              f"{m['fp_rate']:.4f} | {m['fn_rate']:.4f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    scen = list(summary.keys())
    f1s = [summary[s]['f1'] for s in scen]
    mccs = [summary[s]['mcc'] for s in scen]
    x = np.arange(len(scen)); w = 0.35
    ax.bar(x - w / 2, f1s, w, label='F1', color='tab:blue')
    ax.bar(x + w / 2, mccs, w, label='MCC', color='tab:orange')
    for i, v in enumerate(f1s):
        ax.text(i - w / 2, v + 0.01, f"{v:.2f}", ha='center', fontsize=8)
    for i, v in enumerate(mccs):
        ax.text(i + w / 2, v + 0.01, f"{v:.2f}", ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(scen, rotation=15)
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3, axis='y'); ax.legend()
    ax.set_title(f'Resilience to sensor failures - {HOLDOUT_CIRCUIT} (OOD val, threshold={threshold:.2f})')
    plt.tight_layout()
    path_res = os.path.join(VIZ_DIR, 'resilience_bar.png')
    plt.savefig(path_res, dpi=120, bbox_inches='tight'); plt.close()
    print(f"\nResilience plot: {path_res}")

    if onset_errors:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(onset_errors, bins=30, color='tab:blue', edgecolor='black', alpha=0.7)
        mean_err = np.mean(onset_errors); med_err = np.median(onset_errors)
        ax.axvline(mean_err, color='red', linestyle='--', label=f'mean={mean_err:.1f}')
        ax.axvline(med_err, color='green', linestyle='--', label=f'median={med_err:.1f}')
        ax.set_xlabel('Braking point error (samples)')
        ax.set_ylabel('Occurrences')
        ax.set_title(
            f'Braking point accuracy (n={len(onset_errors)} zones, threshold={threshold:.2f})')
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        path_onset = os.path.join(VIZ_DIR, 'onset_error_hist.png')
        plt.savefig(path_onset, dpi=120, bbox_inches='tight'); plt.close()
        print(f"Onset error plot: {path_onset}")
        print(f"\nOnset | mean={mean_err:.1f} samples | median={med_err:.1f} samples")

    print(f"\nAll plots in: {VIZ_DIR}")


if __name__ == "__main__":
    main()
