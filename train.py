import os
import json
import math
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import f1_score, matthews_corrcoef

# ------------------------- Config -------------------------
# 'quick'   : sanity check, mini model, ~150 laps (mins)
# 'cpu_big' : serious CPU run, medium model, ~6000 laps (hours, launch overnight)
# 'full'    : full GPU run, full model, entire dataset (CUDA strongly recommended)
MODE = os.environ.get('MASCAGE_MODE', 'cpu_big')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "f1_massive_dataset.parquet")

RAW_FEATURES = ['Speed', 'RPM', 'nGear', 'Throttle', 'DRS']
DERIV_FEATURES = ['dSpeed', 'dRPM', 'dThrottle']
# Context features (abs position, tyre, weather): always available, never masked.
CONTEXT_FEATURES = ['Distance', 'X', 'Y', 'Compound', 'TyreLife', 'LapNumber',
                    'TrackTemp', 'AirTemp', 'Rainfall']
FEATURES = RAW_FEATURES + DERIV_FEATURES + CONTEXT_FEATURES
N_MASKABLE = len(RAW_FEATURES) + len(DERIV_FEATURES)  # = 8

# "no-leak" indices: Speed, RPM, Throttle + their derivatives (dSpeed, dRPM, dThrottle).
# Cut together, they remove ALL direct anti-signal from Brake (Throttle~=1-Brake,
# dSpeed<0 <=> braking). What remains: nGear(2), DRS(4) + all the context (geometry
# X/Y/Distance, tyre, weather). Masking this block = forcing true prediction, not detection.
NOLEAK_IDX = [0, 1, 3, 5, 6, 7]
# Proportion of training windows where we cut the whole no-leak block over the entire
# window: prediction curriculum. Without this, the model never sees this regime.
NOLEAK_MASK_PROB = 0.12

# Stable hyperparams (shared across modes)
INPUT_NOISE_STD = 0.05
LOW_SPEED_BOOST = 1.3
LOW_SPEED_THRESHOLD = 100.0
HIGH_SPEED_BOOST = 1.3
HIGH_SPEED_THRESHOLD = 260.0
MAE_WEIGHT = 0.4
# Reconstruction weight per maskable feature (indices 0..7).
# Order: Speed,RPM,nGear,Throttle,DRS,dSpeed,dRPM,dThrottle.
# RPM/dRPM are the hardest to reconstruct (most erratic signal) -> boosted.
# Throttle also under-invested. Stays neutral elsewhere.
RECON_FEAT_WEIGHTS = torch.tensor([1.0, 2.0, 1.0, 1.5, 1.0, 1.0, 2.0, 1.3])
# Huber/Smooth-L1 on the recon: robust to RPM spikes that blow up the MSE
# (otherwise the model "gives up" on these zones). beta in normalized space (std~1).
RECON_HUBER_BETA = 1.0
# Boost around 0->1 transitions (braking onset): what really matters in a race.
ONSET_BOOST = 3.0
ONSET_RADIUS = 5     # frames on each side (at 20 Hz, +/-5 frames = +/-250 ms)
# Threshold grid swept at each epoch to calibrate the post-processing.
THRESHOLD_GRID = np.arange(0.30, 0.86, 0.02)

if MODE == 'quick':
    MODEL_PATH = os.path.join(BASE_DIR, "ia_f1_quick.pth")
    WARMSTART_PATH = None
    SEQ_LEN = 96
    STRIDE = 100
    BATCH_SIZE = 64
    D_MODEL = 128
    N_HEADS = 4
    N_LAYERS = 3
    DROPOUT = 0.20
    LR = 4e-4
    WEIGHT_DECAY = 3e-4
    EPOCHS = 8
    WARMUP_RATIO = 0.10
    COSINE_MIN_RATIO = 0.10
    EMA_DECAY = 0.99
    MAX_LAPS_TRAIN = 150
    MAX_LAPS_VAL = 30
elif MODE == 'cpu_big':
    # Medium model + ~20% of laps + 20 epochs: CPU compromise.
    # If your CPU is slow or RAM is tight, lower MAX_LAPS_TRAIN to 3000.
    MODEL_PATH = os.environ.get('MASCAGE_MODEL_PATH',
                                os.path.join(BASE_DIR, "ia_f1_cpu_v6.pth"))
    # V6 = warm-start V5 + recon levers (aligned masking, weighted Huber loss).
    # Writing to v6 keeps v5 intact; selection on brake = guaranteed v5 floor.
    # MASCAGE_WARMSTART='none' -> training from scratch (e.g. different holdout).
    _ws = os.environ.get('MASCAGE_WARMSTART',
                         os.path.join(BASE_DIR, "ia_f1_cpu_v5.pth"))
    WARMSTART_PATH = None if _ws.lower() == 'none' else _ws
    SEQ_LEN = 128
    STRIDE = 64
    BATCH_SIZE = 64
    D_MODEL = 192            # 192/4 = 48 dim/head, attention stays cheap
    N_HEADS = 4
    N_LAYERS = 4
    DROPOUT = 0.18
    LR = 3e-4
    WEIGHT_DECAY = 4e-4
    EPOCHS = int(os.environ.get('MASCAGE_EPOCHS', 8))
    WARMUP_RATIO = 0.05
    COSINE_MIN_RATIO = 0.05
    EMA_DECAY = 0.999
    MAX_LAPS_TRAIN = 1200
    MAX_LAPS_VAL = 200
elif MODE == 'full':
    MODEL_PATH = os.path.join(BASE_DIR, "ia_f1_universelle.pth")
    WARMSTART_PATH = None
    SEQ_LEN = 200
    STRIDE = 50
    BATCH_SIZE = 32
    D_MODEL = 256
    N_HEADS = 8
    N_LAYERS = 6
    DROPOUT = 0.25
    LR = 2e-4
    WEIGHT_DECAY = 5e-4
    EPOCHS = 50
    WARMUP_RATIO = 0.05
    COSINE_MIN_RATIO = 0.05
    EMA_DECAY = 0.999
    MAX_LAPS_TRAIN = None
    MAX_LAPS_VAL = None
else:
    raise ValueError(f"Unknown MODE: {MODE!r} (expected: quick/cpu_big/full)")

HOLDOUT_CIRCUIT = os.environ.get('MASCAGE_HOLDOUT', 'Dutch Grand Prix')

MASK_SEG_MIN = 10
MASK_SEG_MAX = 50
# Selection weight per feature for biased masking.
# We soften the over-masking of Throttle (was 2.5 -> too strong, the model stopped
# using it entirely and Throttle-only dropped to F1=0.43).
# FEATURES = ['Speed','RPM','nGear','Throttle','DRS','dSpeed','dRPM','dThrottle']
FEAT_MASK_WEIGHTS = torch.tensor([1.0, 1.0, 1.0, 1.6, 0.3, 1.0, 1.0, 1.4])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------- Model -------------------------
class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class F1Transformer(nn.Module):
    """
    Conv1D stem -> Transformer encoder (BERT-style).
    Input = masked features + mask indicators.
    Main output = Brake logits. Auxiliary output = feature reconstruction
    (MAE-style) to force the model to build a world-model of the telemetry.
    """

    def __init__(self, n_features=17, n_maskable=8, d_model=256, n_heads=8, n_layers=6, dropout=0.15):
        super().__init__()
        self.n_features = n_features
        self.n_maskable = n_maskable
        # The mask is as wide as x (zeros on the context features)
        # so the concat stays regular.
        input_dim = n_features * 2  # features + mask indicator

        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.pos = SinusoidalPE(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)

        self.head_brake = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        # Auxiliary reconstruction head (MAE): predicts only the maskable features
        # (context features are never broken, no need to reconstruct them).
        self.head_recon = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_maskable),
        )

    def forward(self, x, mask, return_recon=False):
        # x: (B, T, F), mask: (B, T, F) with 1 = sensor cut
        masked_x = x * (1.0 - mask)
        inp = torch.cat([masked_x, mask], dim=-1)           # (B, T, 2F)
        h = self.stem(inp.transpose(1, 2)).transpose(1, 2)  # (B, T, d_model)
        h = self.pos(h)
        h = self.transformer(h)
        logits = self.head_brake(h).squeeze(-1)              # (B, T)
        if return_recon:
            recon = self.head_recon(h)                       # (B, T, F)
            return logits, recon
        return logits


# ------------------------- EMA -------------------------
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items() if v.dtype.is_floating_point}
        self.non_float = {k: v.detach().clone()
                          for k, v in model.state_dict().items() if not v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)
            else:
                self.non_float[k] = v.detach().clone()

    def state_dict(self):
        out = {}
        out.update({k: v.clone() for k, v in self.shadow.items()})
        out.update({k: v.clone() for k, v in self.non_float.items()})
        return out


# ------------------------- Masking -------------------------
def structured_mask(shape, device):
    """
    35% no mask
    12% no-leak: Speed+RPM+Throttle(+derivatives) block cut over the entire window
        -> prediction curriculum (the model must infer braking from context alone)
    8%  short total blackout (all features cut for 10-30 samples)
    ~27% 1 sensor cut over a segment
    ~18% 2 sensors cut
    Biased sensor selection (over-masks Throttle, under-masks DRS).
    """
    B, T, F_total = shape
    n_mask = N_MASKABLE  # only sensors (+ their derivatives) can fail
    mask = torch.zeros(B, T, F_total, device=device)
    weights = FEAT_MASK_WEIGHTS.to(device)
    r = torch.rand(B)
    for b in range(B):
        if r[b] < 0.35:
            continue
        if r[b] < 0.35 + NOLEAK_MASK_PROB:  # no-leak full-window (pure prediction)
            for f in NOLEAK_IDX:
                mask[b, :, f] = 1.0
            continue
        if r[b] < 0.55:  # total blackout (only on the sensors)
            # 20-48 frames: covers the eval regime (blackout 30% of 128 = 38 frames),
            # otherwise reconstructing a long gap is pure OOD.
            seg_len = int(torch.randint(20, 49, (1,)).item())
            start = int(torch.randint(0, max(1, T - seg_len), (1,)).item())
            mask[b, start:start + seg_len, :n_mask] = 1.0
            continue
        n_sensors = 1 if r[b] < 0.82 else 2
        feats = torch.multinomial(weights, min(n_sensors, n_mask), replacement=False).tolist()
        for f in feats:
            seg_len = int(torch.randint(MASK_SEG_MIN, MASK_SEG_MAX + 1, (1,)).item())
            start = int(torch.randint(0, max(1, T - seg_len), (1,)).item())
            mask[b, start:start + seg_len, f] = 1.0
    return mask


# ------------------------- Dataset -------------------------
def compute_derivatives_raw(df_lap):
    """Computes dSpeed, dRPM, dThrottle over a lap (finite differences)."""
    d_speed = np.diff(df_lap['Speed'].values, prepend=df_lap['Speed'].values[0])
    d_rpm = np.diff(df_lap['RPM'].values, prepend=df_lap['RPM'].values[0])
    d_thr = np.diff(df_lap['Throttle'].values, prepend=df_lap['Throttle'].values[0])
    return np.stack([d_speed, d_rpm, d_thr], axis=1).astype(np.float32)


# Mapping: when a raw sensor dies, its derivative dies too.
# Index in FEATURES = ['Speed','RPM','nGear','Throttle','DRS','dSpeed','dRPM','dThrottle']
RAW_TO_DERIV = {0: 5, 1: 6, 2: None, 3: 7, 4: None}


def expand_mask_indices(raw_indices):
    """Expands [Speed] into [Speed, dSpeed] to simulate a real sensor failure."""
    out = list(raw_indices)
    for idx in raw_indices:
        d = RAW_TO_DERIV.get(idx)
        if d is not None and d not in out:
            out.append(d)
    return out


def prepare_lap_input(sub_df, mean, std):
    """
    Inference helper: takes a sub-DF of a full lap and returns
    (X_norm (T, len(FEATURES)), y (T,)).
    """
    raw = sub_df[RAW_FEATURES].values.astype(np.float32)
    derivs = compute_derivatives_raw(sub_df)
    ctx = sub_df[CONTEXT_FEATURES].values.astype(np.float32)
    X = np.concatenate([raw, derivs, ctx], axis=1)
    X_norm = (X - mean) / std
    y = sub_df['Brake'].astype(np.float32).values
    return X_norm, y


def compute_train_stats(train_df):
    """Recomputes mean/std (over all features) from train_df, for the inference scripts."""
    pieces = []
    for _, sub in train_df.groupby('lap_id', sort=False):
        if len(sub) < 2:
            continue
        raw = sub[RAW_FEATURES].values.astype(np.float32)
        derivs = compute_derivatives_raw(sub)
        ctx = sub[CONTEXT_FEATURES].values.astype(np.float32)
        pieces.append(np.concatenate([raw, derivs, ctx], axis=1))
    full = np.concatenate(pieces, axis=0)
    return full.mean(axis=0), full.std(axis=0) + 1e-6


class F1LapDataset(Dataset):
    """
    Intra-lap windows. Adds 3 derivatives (dSpeed, dRPM, dThrottle).
    Also keeps raw Speed per window to weight the loss at high speed.
    """

    def __init__(self, df, seq_len=200, stride=50, mean=None, std=None):
        self.seq_len = seq_len

        # Lap-by-lap pre-build: concatenates raw + derivs
        per_lap_X = []
        per_lap_y = []
        per_lap_speed = []
        for _, sub in df.groupby('lap_id', sort=False):
            if len(sub) < seq_len:
                continue
            raw = sub[RAW_FEATURES].values.astype(np.float32)
            derivs = compute_derivatives_raw(sub)
            ctx = sub[CONTEXT_FEATURES].values.astype(np.float32)
            X = np.concatenate([raw, derivs, ctx], axis=1)
            per_lap_X.append(X)
            per_lap_y.append(sub['Brake'].values.astype(np.float32))
            per_lap_speed.append(sub['Speed'].values.astype(np.float32))

        if not per_lap_X:
            raise RuntimeError("Not enough data to form windows.")

        if mean is None or std is None:
            full = np.concatenate(per_lap_X, axis=0)
            self.mean = full.mean(axis=0)
            self.std = full.std(axis=0) + 1e-6
        else:
            self.mean = mean
            self.std = std

        self.samples = []
        for X, y, s in zip(per_lap_X, per_lap_y, per_lap_speed):
            X_norm = (X - self.mean) / self.std
            for i in range(0, len(X_norm) - seq_len + 1, stride):
                self.samples.append((X_norm, y, s, i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        X, y, speed, s = self.samples[i]
        e = s + self.seq_len
        return (
            torch.from_numpy(X[s:e]),
            torch.from_numpy(y[s:e]),
            torch.from_numpy(speed[s:e]),
        )


# ------------------------- Metrics -------------------------
def braking_onset_error(y_true_seq, y_pred_seq, threshold=0.5):
    errors = []
    yt_bin = (y_true_seq > 0.5).astype(np.int32)
    yp_bin = (y_pred_seq > threshold).astype(np.int32)
    for i in range(len(yt_bin)):
        if yt_bin[i].any() and yp_bin[i].any():
            errors.append(abs(int(np.argmax(yt_bin[i])) - int(np.argmax(yp_bin[i]))))
    return float(np.mean(errors)) if errors else float('nan')


def predict(model, loader, device, criterion, forced_mask_features=None):
    """Returns (yt, yp_prob, mean_loss) — no thresholding, so it can be
    tuned afterwards on the same set of predictions."""
    model.eval()
    losses, win_true, win_prob = [], [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            mask = torch.zeros_like(x)
            if forced_mask_features:
                for f in forced_mask_features:
                    mask[:, :, f] = 1.0
            with autocast(enabled=(device.type == 'cuda')):
                logits = model(x, mask)
                loss = criterion(logits, y)
            losses.append(loss.item())
            win_prob.append(torch.sigmoid(logits).float().cpu().numpy())
            win_true.append(y.cpu().numpy())
    yt = np.concatenate(win_true, axis=0)
    yp = np.concatenate(win_prob, axis=0)
    return yt, yp, float(np.mean(losses))


def metrics_at_threshold(yt, yp_prob, threshold):
    yt_flat = (yt.flatten() > 0.5).astype(np.int32)
    yp_flat = (yp_prob.flatten() > threshold).astype(np.int32)
    f1 = f1_score(yt_flat, yp_flat, zero_division=0)
    mcc = matthews_corrcoef(yt_flat, yp_flat) if len(np.unique(yt_flat)) > 1 else float('nan')
    onset = braking_onset_error(yt, yp_prob, threshold=threshold)
    fp_rate = float(((yp_flat == 1) & (yt_flat == 0)).sum() / max((yt_flat == 0).sum(), 1))
    return {'f1': f1, 'mcc': mcc, 'onset_err': onset, 'false_brake_rate': fp_rate}


def best_threshold(yt, yp_prob, grid=THRESHOLD_GRID):
    """Searches the threshold that maximizes F1 on the grid. Returns (best_t, best_f1)."""
    yt_flat = (yt.flatten() > 0.5).astype(np.int32)
    yp_flat_prob = yp_prob.flatten()
    best_f1, best_t = -1.0, 0.5
    for t in grid:
        yp_flat = (yp_flat_prob > t).astype(np.int32)
        f = f1_score(yt_flat, yp_flat, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, float(t)
    return best_t, float(best_f1)


def evaluate(model, loader, device, criterion, forced_mask_features=None, threshold=0.5):
    yt, yp, mean_loss = predict(model, loader, device, criterion, forced_mask_features)
    m = metrics_at_threshold(yt, yp, threshold)
    m['loss'] = mean_loss
    return m


def recon_r2(model, loader, device, blackout_frac=0.30):
    """Reconstruction R2 per maskable feature, on a fixed central blackout
    (same regime as viz_recon: 30% of the middle of the window, all sensors cut).
    Honest measure: R2 is computed ONLY on the masked zone, target = clean signal."""
    model.eval()
    ys, ps, ms = [], [], []
    with torch.no_grad():
        for x, _, _ in loader:
            x = x.to(device)
            T = x.shape[1]
            ml = int(T * blackout_frac)
            s0 = (T - ml) // 2
            mask = torch.zeros_like(x)
            mask[:, s0:s0 + ml, :N_MASKABLE] = 1.0
            with autocast(enabled=(device.type == 'cuda')):
                _, recon = model(x, mask, return_recon=True)
            ys.append(x[..., :N_MASKABLE].float().cpu().numpy())
            ps.append(recon.float().cpu().numpy())
            ms.append(mask[..., :N_MASKABLE].cpu().numpy() > 0.5)
    yt = np.concatenate(ys)
    yp = np.concatenate(ps)
    mm = np.concatenate(ms)
    out = {}
    for f in range(N_MASKABLE):
        t = yt[..., f][mm[..., f]]
        p = yp[..., f][mm[..., f]]
        if len(t) > 1:
            ss_res = float(((t - p) ** 2).sum())
            ss_tot = float(((t - t.mean()) ** 2).sum())
            out[f] = 1.0 - ss_res / max(ss_tot, 1e-9)
    return out


# ------------------------- LR schedule -------------------------
def make_warmup_cosine(optimizer, total_steps, warmup_ratio, min_ratio):
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ------------------------- Train -------------------------
def train():
    print(f"=== Mode: {MODE.upper()} | Device: {device} ===")
    print(f"    seq_len={SEQ_LEN} stride={STRIDE} batch={BATCH_SIZE} "
          f"d_model={D_MODEL} layers={N_LAYERS} epochs={EPOCHS}")
    print(f"    checkpoint -> {MODEL_PATH}")
    df = pd.read_parquet(DATA_PATH)

    required = {'lap_id', 'circuit', 'Brake', *RAW_FEATURES, *CONTEXT_FEATURES}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(
            f"Missing columns in the parquet: {missing}. Re-run debut.py."
        )

    df['Brake'] = (df['Brake'].astype(np.float32) > 0).astype(np.float32)

    if HOLDOUT_CIRCUIT not in df['circuit'].unique():
        raise RuntimeError(f"Circuit '{HOLDOUT_CIRCUIT}' not found.")

    train_df = df[df['circuit'] != HOLDOUT_CIRCUIT].reset_index(drop=True)
    val_df = df[df['circuit'] == HOLDOUT_CIRCUIT].reset_index(drop=True)

    # Sub-sampling of laps when MAX_LAPS_* is defined (quick / cpu_big modes)
    rng = np.random.default_rng(42)
    if MAX_LAPS_TRAIN is not None:
        train_lap_ids = train_df['lap_id'].unique()
        if len(train_lap_ids) > MAX_LAPS_TRAIN:
            kept = rng.choice(train_lap_ids, size=MAX_LAPS_TRAIN, replace=False)
            train_df = train_df[train_df['lap_id'].isin(kept)].reset_index(drop=True)
            print(f"[cap] train sub-sampling: {len(train_lap_ids)} -> {MAX_LAPS_TRAIN} laps")
    if MAX_LAPS_VAL is not None:
        val_lap_ids = val_df['lap_id'].unique()
        if len(val_lap_ids) > MAX_LAPS_VAL:
            kept = rng.choice(val_lap_ids, size=MAX_LAPS_VAL, replace=False)
            val_df = val_df[val_df['lap_id'].isin(kept)].reset_index(drop=True)
            print(f"[cap] val sub-sampling: {len(val_lap_ids)} -> {MAX_LAPS_VAL} laps")

    print(
        f"Train: {len(train_df):,} pts / {train_df['lap_id'].nunique()} laps / "
        f"circuits {sorted(train_df['circuit'].unique())}"
    )
    print(
        f"Val (OOD {HOLDOUT_CIRCUIT}): {len(val_df):,} pts / {val_df['lap_id'].nunique()} laps"
    )

    train_ds = F1LapDataset(train_df, SEQ_LEN, STRIDE)
    val_ds = F1LapDataset(val_df, SEQ_LEN, STRIDE, mean=train_ds.mean, std=train_ds.std)
    print(f"Train windows: {len(train_ds)} | val: {len(val_ds)}")

    pin = (device.type == 'cuda')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=pin)

    model = F1Transformer(n_features=len(FEATURES), n_maskable=N_MASKABLE,
                          d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                          dropout=DROPOUT).to(device)

    # Resume if the target checkpoint exists, otherwise warm-start from the indicated model.
    resume_path = MODEL_PATH if os.path.exists(MODEL_PATH) else WARMSTART_PATH
    if resume_path and os.path.exists(resume_path):
        try:
            model.load_state_dict(torch.load(resume_path, map_location=device))
            tag = "Checkpoint loaded" if resume_path == MODEL_PATH else f"Warm-start from {os.path.basename(resume_path)}"
            print(tag + ".")
        except Exception as e:
            print(f"Incompatible checkpoint ({e}) -> starting from scratch.")

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
    total_steps = EPOCHS * max(1, len(train_loader))
    scheduler = make_warmup_cosine(optimizer, total_steps, WARMUP_RATIO, COSINE_MIN_RATIO)

    brake_rate = float(train_df['Brake'].mean())
    pos_weight = torch.tensor([(1.0 - brake_rate) / max(brake_rate, 1e-6)], device=device)
    # reduction='none' to allow weighting by speed
    criterion_brake_none = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
    criterion_brake_mean = nn.BCEWithLogitsLoss(pos_weight=pos_weight)  # for eval
    print(f"Brake rate train: {brake_rate:.3f} -> pos_weight={pos_weight.item():.2f}")

    scaler = GradScaler(enabled=(device.type == 'cuda'))
    ema = EMA(model, decay=EMA_DECAY)

    best_f1 = 0.0
    step = 0
    for epoch in range(EPOCHS):
        model.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")
        for x, y, speed in loop:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            speed = speed.to(device, non_blocking=True)
            mask = structured_mask(x.shape, device=device)

            # Data augmentation: gaussian noise on the features (regularization).
            # Applied before masking so the masked zones are not
            # noise, but actually zeros.
            if INPUT_NOISE_STD > 0:
                x_aug = x + torch.randn_like(x) * INPUT_NOISE_STD
            else:
                x_aug = x

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(device.type == 'cuda')):
                logits, recon = model(x_aug, mask, return_recon=True)

                # Brake loss weighted by speed regime:
                # balanced boost at both extremes (rare and critical braking),
                # neutral at the mid regime (most represented, already well learned).
                brake_loss_el = criterion_brake_none(logits, y)
                speed_w = torch.ones_like(speed)
                speed_w = torch.where(speed > HIGH_SPEED_THRESHOLD,
                                      torch.full_like(speed, HIGH_SPEED_BOOST), speed_w)
                speed_w = torch.where(speed < LOW_SPEED_THRESHOLD,
                                      torch.full_like(speed, LOW_SPEED_BOOST), speed_w)

                # Onset boost: detects 0->1 transitions in y and dilates by
                # +-ONSET_RADIUS frames. Errors around the onsets are what
                # really matters in a race (exact braking point).
                y_shift = torch.zeros_like(y)
                y_shift[:, 1:] = y[:, :-1]
                onset_starts = ((y > 0.5) & (y_shift < 0.5)).float().unsqueeze(1)  # (B, 1, T)
                onset_dilated = torch.nn.functional.max_pool1d(
                    onset_starts,
                    kernel_size=2 * ONSET_RADIUS + 1, stride=1, padding=ONSET_RADIUS,
                ).squeeze(1)  # (B, T)
                onset_w = torch.where(
                    onset_dilated > 0.5,
                    torch.full_like(speed, ONSET_BOOST), torch.ones_like(speed),
                )

                brake_loss = (brake_loss_el * speed_w * onset_w).mean()

                # MAE loss: reconstruct the masked values (target = clean x, not x_aug).
                # We reconstruct only the maskable portion (sensors + derivatives).
                # Huber (robust to RPM spikes) + per-feature weighting (boost RPM/Throttle).
                mask_m = mask[..., :N_MASKABLE]
                rw = RECON_FEAT_WEIGHTS.to(device)
                recon_err = torch.nn.functional.smooth_l1_loss(
                    recon, x[..., :N_MASKABLE], reduction='none', beta=RECON_HUBER_BETA)
                mae_loss = (recon_err * rw * mask_m).sum() / (mask_m * rw).sum().clamp(min=1.0)

                loss = brake_loss + MAE_WEIGHT * mae_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)
            step += 1
            loop.set_postfix(
                loss=f"{loss.item():.4f}",
                brk=f"{brake_loss.item():.3f}",
                mae=f"{mae_loss.item():.3f}",
                lr=f"{scheduler.get_last_lr()[0]:.1e}",
            )

        # Evaluation with the EMA weights (more stable)
        eval_model = copy.deepcopy(model)
        eval_model.load_state_dict(ema.state_dict())

        # Clean val predictions (single pass, we tune the threshold on it).
        yt_c, yp_c, loss_c = predict(eval_model, val_loader, device, criterion_brake_mean)
        best_t, _ = best_threshold(yt_c, yp_c)
        m = metrics_at_threshold(yt_c, yp_c, best_t)
        m['loss'] = loss_c

        # Resilience scenarios — same threshold as clean (production-realistic).
        r_thr = evaluate(eval_model, val_loader, device, criterion_brake_mean,
                         forced_mask_features=expand_mask_indices([3]), threshold=best_t)
        r_spd = evaluate(eval_model, val_loader, device, criterion_brake_mean,
                         forced_mask_features=expand_mask_indices([0]), threshold=best_t)
        r_both = evaluate(eval_model, val_loader, device, criterion_brake_mean,
                          forced_mask_features=expand_mask_indices([0, 1]), threshold=best_t)

        # No-leak = the TRUE prediction measure (no direct anti-signal left to the model).
        # We tune its own threshold: it's its intrinsic capacity we want to measure.
        yt_nl, yp_nl, loss_nl = predict(eval_model, val_loader, device,
                                        criterion_brake_mean, forced_mask_features=NOLEAK_IDX)
        t_nl, f1_nl = best_threshold(yt_nl, yp_nl)
        m_nl = metrics_at_threshold(yt_nl, yp_nl, t_nl)

        # Selection score: we favor honest prediction (No-leak) while
        # keeping clean solid. This is the explicit objective -> "above all the most true".
        sel_score = 0.4 * m['f1'] + 0.6 * f1_nl

        print(
            f"EMA Val | loss={m['loss']:.4f} F1={m['f1']:.4f} MCC={m['mcc']:.4f} "
            f"onset={m['onset_err']:.1f} FP={m['false_brake_rate']:.3f} | threshold={best_t:.2f}"
        )
        print(
            f"Resilience | Throttle=0 F1={r_thr['f1']:.3f}  "
            f"Speed=0 F1={r_spd['f1']:.3f}  Speed+RPM=0 F1={r_both['f1']:.3f}"
        )
        print(
            f"  >> No-leak (true prediction) F1={f1_nl:.4f} MCC={m_nl['mcc']:.3f} "
            f"onset={m_nl['onset_err']:.1f} (threshold={t_nl:.2f}) | sel-score={sel_score:.4f}"
        )
        r2 = recon_r2(eval_model, val_loader, device)
        print(
            f"  >> Recon R2 (blackout 30%) | Speed={r2.get(0, float('nan')):.2f} "
            f"RPM={r2.get(1, float('nan')):.2f} Throttle={r2.get(3, float('nan')):.2f} "
            f"nGear={r2.get(2, float('nan')):.2f}"
        )

        if sel_score > best_f1:
            best_f1 = sel_score
            torch.save(ema.state_dict(), MODEL_PATH)
            # Sidecar: threshold + normalization stats, required for inference.
            # We also keep the no-leak threshold to be able to switch to total-failure mode.
            meta = {
                'threshold': best_t,
                'threshold_noleak': t_nl,
                'mean': train_ds.mean.tolist(),
                'std': train_ds.std.tolist(),
                'features': FEATURES,
                'n_maskable': N_MASKABLE,
                'val_f1_clean': m['f1'],
                'val_f1_noleak': f1_nl,
                'sel_score': sel_score,
            }
            meta_path = MODEL_PATH.replace('.pth', '.meta.json')
            with open(meta_path, 'w', encoding='utf-8') as fh:
                json.dump(meta, fh, indent=2)
            print(
                f"New best sel-score (EMA): {sel_score:.4f} "
                f"[clean={m['f1']:.4f} noleak={f1_nl:.4f}] -> saved"
            )

        del eval_model


if __name__ == "__main__":
    train()
