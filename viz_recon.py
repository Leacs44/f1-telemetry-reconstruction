"""
Visualization of the reconstruction (head_recon) during an explicit masking.
For each lap: shows the masked zone (red band), the real signal (color)
and the model prediction (white dotted) on Brake + Throttle + RPM + nGear,
with R2 computed on the masked zone.

Output: viz/recon/recon_XX_DRIVER.png
"""
import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

from train import (
    F1Transformer, FEATURES, RAW_FEATURES, CONTEXT_FEATURES, N_MASKABLE,
    SEQ_LEN,
    D_MODEL, N_HEADS, N_LAYERS, DROPOUT, HOLDOUT_CIRCUIT,
    DATA_PATH, MODEL_PATH, BASE_DIR,
    prepare_lap_input,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Default to the shipped model (v5) so the repo runs out of the box.
MODEL_PATH = os.environ.get('MASCAGE_MODEL_PATH', os.path.join(BASE_DIR, 'ia_f1_cpu_v5.pth'))
META_PATH = MODEL_PATH.replace('.pth', '.meta.json')
OUT_DIR = os.path.join(BASE_DIR, "viz", "recon")
os.makedirs(OUT_DIR, exist_ok=True)

# Features to display. For Brake: we take the output of head_brake (sigmoid).
# For the others: output of head_recon at the corresponding index.
# Recon index: 0=Speed 1=RPM 2=nGear 3=Throttle 4=DRS 5=dSpeed 6=dRPM 7=dThrottle
DISPLAY = [
    ('Brake',    'brake_head', 'red'),
    ('Throttle', 3,            'limegreen'),
    ('RPM',      1,            'orange'),
    ('nGear',    2,            'deepskyblue'),
]

N_LAPS = 6                  # nb of laps visualized
MASK_RATIO = 0.30           # 30% of the middle of the window masked
SAMPLE_RATE_HZ = 20         # for time display (info)

plt.style.use('dark_background')


def run_window(model, X_norm_win, mask_win):
    """A single forward pass on a SEQ_LEN window. Returns p_brake and recon."""
    xb = torch.from_numpy(X_norm_win[None, ...]).float().to(device)
    mb = torch.from_numpy(mask_win[None, ...]).float().to(device)
    with torch.no_grad():
        logits, recon = model(xb, mb, return_recon=True)
        probs = torch.sigmoid(logits).cpu().numpy()[0]
        recon = recon.cpu().numpy()[0]
    return probs, recon


def find_brake_event_center(sub_df):
    """Searches for a braking onset. If none, middle of the lap."""
    brake = (sub_df['Brake'].values > 0.5).astype(np.int32)
    onsets = np.where(np.diff(np.concatenate([[0], brake])) == 1)[0]
    if len(onsets):
        return int(onsets[len(onsets) // 2])
    return len(sub_df) // 2


def plot_recon(window_df, p_brake_win, recon_win, mean, std,
               mask_start, mask_len, title, save_path):
    n = len(DISPLAY)
    fig, axes = plt.subplots(n, 1, figsize=(11, 1.9 * n), sharex=True)

    T = len(window_df)
    t_axis = np.arange(T)
    m0, m1 = mask_start, mask_start + mask_len

    for i, (name, src, color) in enumerate(DISPLAY):
        ax = axes[i]

        # Ground truths + predictions
        if name == 'Brake':
            y_true = window_df['Brake'].values.astype(np.float32)
            y_pred = p_brake_win
            ax.set_ylim(-0.05, 1.10)
        else:
            y_true = window_df[name].values.astype(np.float32)
            y_pred_norm = recon_win[:, src]
            y_pred = y_pred_norm * std[src] + mean[src]
            ymin = float(min(y_true.min(), y_pred.min()))
            ymax = float(max(y_true.max(), y_pred.max()))
            pad = 0.05 * (ymax - ymin + 1e-6)
            ax.set_ylim(ymin - pad, ymax + pad)

        # Solid real line in color
        ax.plot(t_axis, y_true, color=color, linewidth=2.2, label='Real')

        # Model prediction: white dotted everywhere, thicker in the masked zone
        ax.plot(t_axis[:m0], y_pred[:m0],
                color='white', linewidth=0.9, linestyle=':', alpha=0.55)
        ax.plot(t_axis[m1:], y_pred[m1:],
                color='white', linewidth=0.9, linestyle=':', alpha=0.55)
        ax.plot(t_axis[m0:m1], y_pred[m0:m1],
                color='white', linewidth=1.8, linestyle='--', label='AI')

        # Masked zone: red band
        ax.axvspan(m0, m1, color='red', alpha=0.18, linewidth=0)

        # R2 computed on the masked zone only
        try:
            if np.var(y_true[m0:m1]) > 1e-6:
                r2 = r2_score(y_true[m0:m1], y_pred[m0:m1])
            else:
                r2 = float('nan')
        except Exception:
            r2 = float('nan')

        if np.isnan(r2):
            txt = "R2=n/a"
            r2_c = 'white'
        else:
            r2_c = 'lime' if r2 > 0.7 else ('orange' if r2 > 0.3 else 'red')
            txt = f"R2={r2:.3f}"
        ax.text(0.985, 0.92, txt, transform=ax.transAxes,
                ha='right', va='top', color=r2_c,
                fontsize=11, fontweight='bold')

        ax.set_ylabel(name)
        ax.legend(loc='upper left', fontsize=8, framealpha=0.4)
        ax.grid(alpha=0.18)

    axes[-1].set_xlabel(f'Sample index (window = {T} frames ~ {T / SAMPLE_RATE_HZ:.1f}s)')
    fig.suptitle(title, fontsize=11, color='deepskyblue')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(save_path, dpi=110, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    if not os.path.exists(META_PATH):
        raise RuntimeError(f"Sidecar not found: {META_PATH}")
    with open(META_PATH, encoding='utf-8') as fh:
        meta = json.load(fh)
    mean = np.array(meta['mean'], dtype=np.float32)
    std = np.array(meta['std'], dtype=np.float32)
    threshold = float(meta.get('threshold', 0.5))
    print(f"Meta threshold: {threshold:.2f}  |  Checkpoint: {MODEL_PATH}")

    needed = list({'lap_id', 'circuit', 'driver', 'Brake',
                   *RAW_FEATURES, *CONTEXT_FEATURES})
    df = pd.read_parquet(DATA_PATH, columns=needed)
    df = df[df['circuit'] == HOLDOUT_CIRCUIT].reset_index(drop=True)
    df['Brake'] = (df['Brake'].astype(np.float32) > 0).astype(np.float32)
    print(f"Val ({HOLDOUT_CIRCUIT}): {df['lap_id'].nunique()} laps")

    model = F1Transformer(n_features=len(FEATURES), n_maskable=N_MASKABLE,
                          d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                          dropout=DROPOUT).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    rng = np.random.default_rng(42)
    lap_ids_all = df['lap_id'].unique()
    # Filter laps long enough for a SEQ_LEN window
    valid_ids = []
    for lid in lap_ids_all:
        if (df['lap_id'] == lid).sum() >= SEQ_LEN + 4:
            valid_ids.append(lid)
    valid_ids = np.array(valid_ids)
    selected = rng.choice(valid_ids, size=min(N_LAPS, len(valid_ids)), replace=False)

    mask_len = int(SEQ_LEN * MASK_RATIO)
    mask_start = (SEQ_LEN - mask_len) // 2

    for i, lap_id in enumerate(selected):
        sub = df[df['lap_id'] == lap_id].reset_index(drop=True)
        if len(sub) < SEQ_LEN:
            continue

        # Center the window on a braking onset if possible.
        center = find_brake_event_center(sub)
        win_start = max(0, center - SEQ_LEN // 2)
        win_end = win_start + SEQ_LEN
        if win_end > len(sub):
            win_end = len(sub)
            win_start = win_end - SEQ_LEN

        window_df = sub.iloc[win_start:win_end].reset_index(drop=True)
        X_norm, _ = prepare_lap_input(window_df, mean, std)

        # Blackout mask on the maskable sensors (not the context).
        mask_win = np.zeros((SEQ_LEN, len(FEATURES)), dtype=np.float32)
        mask_win[mask_start:mask_start + mask_len, :N_MASKABLE] = 1.0

        p_brake_win, recon_win = run_window(model, X_norm, mask_win)

        drv = window_df['driver'].iloc[0] if 'driver' in window_df.columns else '?'
        title = (f"{HOLDOUT_CIRCUIT} | {drv} | lap_id {lap_id} | "
                 f"blackout masking on frames {mask_start}-{mask_start + mask_len} "
                 f"({100 * MASK_RATIO:.0f}% of the window)")
        save = os.path.join(OUT_DIR, f"recon_{i:02d}_{drv}.png")
        plot_recon(window_df, p_brake_win, recon_win, mean, std,
                   mask_start, mask_len, title, save)
        print(f"  Recon plot: {save}")

    print(f"\nAll plots in: {OUT_DIR}")


if __name__ == '__main__':
    main()
