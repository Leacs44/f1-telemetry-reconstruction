"""
Measures the RECONSTRUCTION ACCURACY of the MAE on the OOD val (Dutch GP).
Two regimes, on a 38-frame gap (like the viz_recon graphs):
  - single-sensor failure (the others stay available) -> realistic case
  - total blackout (all cut)                            -> hardest case
Reports R2 and MAE in real units per sensor.
"""
import os, json
import numpy as np
import torch
from evaluate import build_val_loader, load_model, load_meta
from train import BASE_DIR, MAX_LAPS_VAL, RAW_TO_DERIV, device, SEQ_LEN

CKPT = os.environ.get("MASCAGE_CKPT", os.path.join(BASE_DIR, "ia_f1_cpu_v5.pth"))
META = CKPT.replace(".pth", ".meta.json")
SEG0, SEGL = 45, 38
FEATS = [(0, "Speed", "km/h"), (1, "RPM", "rpm"), (2, "nGear", "gear"),
         (3, "Throttle", "%"), (4, "DRS", "")]


def collect(model, loader, std, feat_idx, blackout):
    P, T = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            mask = torch.zeros_like(x)
            if blackout:
                mask[:, SEG0:SEG0 + SEGL, :8] = 1.0
            else:
                mask[:, SEG0:SEG0 + SEGL, feat_idx] = 1.0
                d = RAW_TO_DERIV.get(feat_idx)
                if d is not None:
                    mask[:, SEG0:SEG0 + SEGL, d] = 1.0
            _, recon = model(x, mask, return_recon=True)
            sel = mask[..., feat_idx] > 0
            P.append(recon[..., feat_idx][sel].cpu().numpy())
            T.append(x[..., feat_idx][sel].cpu().numpy())
    p, t = np.concatenate(P), np.concatenate(T)
    mae = np.mean(np.abs(p - t)) * std[feat_idx]
    rmse = np.sqrt(np.mean((p - t) ** 2)) * std[feat_idx]
    ss_res = np.sum((p - t) ** 2); ss_tot = np.sum((t - t.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return r2, mae, rmse


def main():
    meta = load_meta(META)
    mean = np.array(meta["mean"], np.float32); std = np.array(meta["std"], np.float32)
    loader = build_val_loader(mean, std, MAX_LAPS_VAL)
    model = load_model(CKPT)
    print(f"val: {len(loader.dataset)} windows | gap = {SEGL} frames\n")

    for blackout in (False, True):
        title = "TOTAL BLACKOUT (all sensors cut)" if blackout else "SINGLE-SENSOR FAILURE (others available)"
        print(f"=== {title} ===")
        print(f"{'sensor':<10} {'R2':>7} {'MAE':>10} {'RMSE':>10}  unit")
        for fi, name, unit in FEATS:
            r2, mae, rmse = collect(model, loader, std, fi, blackout)
            print(f"{name:<10} {r2:>7.3f} {mae:>10.2f} {rmse:>10.2f}  {unit}")
        print()


if __name__ == "__main__":
    main()
