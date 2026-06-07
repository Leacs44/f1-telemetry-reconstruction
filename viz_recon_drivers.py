"""
PER-DRIVER reconstruction grid, on the never-seen circuit (Dutch GP, OOD).
One panel per driver: real signal vs reconstructed by the AI on a masked zone,
real error (MAE) annotated. English.
Output: viz/reconstruction_drivers.png

Available drivers (27): RUS NOR VER HAM LEC ALO BOT SAI STR OCO GAS PER TSU MAG
ALB ZHO RIC HUL PIA SAR LAT MSC VET DEV LAW BEA COL
(Antonelli/Hadjar = 2025 rookies, absent from the dataset.)
"""
import os, sys, json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from train import (
    F1Transformer, FEATURES, RAW_FEATURES, CONTEXT_FEATURES, N_MASKABLE,
    SEQ_LEN, D_MODEL, N_HEADS, N_LAYERS, DROPOUT, HOLDOUT_CIRCUIT,
    DATA_PATH, BASE_DIR, prepare_lap_input, RAW_TO_DERIV,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT = os.environ.get("MASCAGE_CKPT", os.path.join(BASE_DIR, "ia_f1_cpu_v5.pth"))
META = CKPT.replace(".pth", ".meta.json")
# Target circuit (default = Dutch GP = holdout). Ex: python viz_recon_drivers.py "Italian Grand Prix"
CIRCUIT = sys.argv[1] if len(sys.argv) > 1 else HOLDOUT_CIRCUIT
SLUG = CIRCUIT.replace(" Grand Prix", "").replace(" ", "_").lower()
OUT = os.path.join(BASE_DIR, "viz", f"reconstruction_drivers_{SLUG}.png")
MASK0, MASKL = 45, 38
RAWIDX = {"Speed": 0, "RPM": 1, "nGear": 2, "Throttle": 3, "DRS": 4}
UNITS = {"Speed": "km/h", "RPM": "rpm", "nGear": "", "Throttle": "%", "DRS": ""}

# (driver code, displayed name, raw mask, displayed feature, color, failure label)
PANELS = [
    ("HAM", "Lewis Hamilton",   [0],            "Speed",    "#ff5a3c", "Speed sensor lost"),
    ("LEC", "Charles Leclerc",  [3],            "Throttle", "#3ad06a", "Throttle sensor lost"),
    ("VER", "Max Verstappen",   [1],            "RPM",      "#ff8a00", "RPM sensor lost"),
    ("TSU", "Yuki Tsunoda",     [2],            "nGear",    "#36c5d6", "Gear sensor lost"),
    ("RUS", "George Russell",   [0, 1],         "Speed",    "#ff5a3c", "Speed + RPM lost"),
    ("PIA", "Oscar Piastri",    [3],            "Throttle", "#3ad06a", "Throttle sensor lost"),
]


def expand(raw):
    out = list(raw)
    for i in raw:
        d = RAW_TO_DERIV.get(i)
        if d is not None and d not in out:
            out.append(d)
    return out


def brake_center(sub):
    b = (sub["Brake"].values > 0.5).astype(int)
    on = np.where(np.diff(np.concatenate([[0], b])) == 1)[0]
    return int(on[len(on) // 2]) if len(on) else len(sub) // 2


def main():
    meta = json.load(open(META, encoding="utf-8"))
    mean = np.array(meta["mean"], np.float32); std = np.array(meta["std"], np.float32)
    needed = list({"lap_id", "circuit", "driver", "Brake", *RAW_FEATURES, *CONTEXT_FEATURES})
    df = pd.read_parquet(DATA_PATH, columns=needed)
    df = df[df["circuit"] == CIRCUIT].reset_index(drop=True)
    df["Brake"] = (df["Brake"].astype(np.float32) > 0).astype(np.float32)
    unseen = (CIRCUIT == HOLDOUT_CIRCUIT)

    model = F1Transformer(n_features=len(FEATURES), n_maskable=N_MASKABLE,
                          d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                          dropout=DROPOUT).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device)); model.eval()

    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 2, figsize=(15, 9))
    axes = axes.ravel()
    rng = np.random.default_rng(11)

    for ax, (code, name, raw, feat, color, label) in zip(axes, PANELS):
        d = df[df["driver"] == code]
        ids = [l for l in d["lap_id"].unique() if (d["lap_id"] == l).sum() >= SEQ_LEN + 4]
        if not ids:
            ax.text(0.5, 0.5, f"{name}\n(no lap available)", transform=ax.transAxes,
                    ha="center", va="center", color="#888"); ax.axis("off"); continue
        lap = rng.choice(ids)
        sub = d[d["lap_id"] == lap].reset_index(drop=True)
        c = brake_center(sub)
        s = min(max(0, c - SEQ_LEN // 2), len(sub) - SEQ_LEN)
        win = sub.iloc[s:s + SEQ_LEN].reset_index(drop=True)
        Xn, _ = prepare_lap_input(win, mean, std)

        mask = np.zeros((SEQ_LEN, len(FEATURES)), np.float32)
        for fi in expand(raw):
            mask[MASK0:MASK0 + MASKL, fi] = 1.0
        xb = torch.from_numpy(Xn[None]).float().to(device)
        mb = torch.from_numpy(mask[None]).float().to(device)
        with torch.no_grad():
            _, recon = model(xb, mb, return_recon=True)
        recon = recon.cpu().numpy()[0]

        idx = RAWIDX[feat]
        ytrue = win[feat].values.astype(np.float32)
        ypred = recon[:, idx] * std[idx] + mean[idx]
        if feat == "nGear":
            ypred = np.round(ypred)                 # the gear is an integer -> staircase
        ds = "steps-mid" if feat == "nGear" else "default"
        t = np.arange(SEQ_LEN); m0, m1 = MASK0, MASK0 + MASKL
        mae = float(np.mean(np.abs(ypred[m0:m1] - ytrue[m0:m1])))

        ax.plot(t, ytrue, color=color, lw=2.3, label="Real", drawstyle=ds)
        ax.plot(t[:m0], ypred[:m0], color="white", lw=0.8, ls=":", alpha=0.5, drawstyle=ds)
        ax.plot(t[m1:], ypred[m1:], color="white", lw=0.8, ls=":", alpha=0.5, drawstyle=ds)
        ax.plot(t[m0:m1], ypred[m0:m1], color="white", lw=2.0, ls="--", label="AI (reconstructed)", drawstyle=ds)
        ax.axvspan(m0, m1, color="red", alpha=0.16, lw=0)

        ax.set_title(f"{name} ({code})  —  {label}", fontsize=10.5, color="#dbe2ec", pad=6)
        u = UNITS[feat]
        ax.text(0.985, 0.06, f"MAE  ±{mae:.1f} {u}".strip(), transform=ax.transAxes,
                ha="right", va="bottom", color=color, fontsize=12, fontweight="bold")
        ax.set_ylabel(feat, fontsize=9)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.3)
        ax.grid(alpha=0.15); ax.tick_params(labelsize=8)

    tag = "circuit NEVER seen in training" if unseen else "TRAINING circuit — in-distribution"
    fig.suptitle(f"Telemetry reconstruction per driver — {CIRCUIT.replace(' Grand Prix','')} GP ({tag})",
                 fontsize=13, color=("#36c5d6" if unseen else "#ffb14d"), y=0.995)
    fig.text(0.5, 0.005,
             "Solid line = real signal · white dashed = AI reconstruction inside the masked region (red, ~1.9 s gap).",
             ha="center", color="#8b94a3", fontsize=9)
    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    plt.savefig(OUT, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig); print("written", OUT)


if __name__ == "__main__":
    main()
