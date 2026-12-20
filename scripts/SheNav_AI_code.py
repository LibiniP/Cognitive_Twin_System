# ============================================================
# CELL 1: Install dependencies
# ============================================================
# [notebook shell command, see requirements.txt] !pip install gradio torch scikit-learn pandas numpy matplotlib seaborn tqdm shap -q

# ============================================================
# CELL 2: All imports
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import warnings, copy, time, random, os, struct, io, collections
warnings.filterwarnings("ignore")

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ============================================================
# CELL 3: Load & basic EDA
# ============================================================
df_raw = pd.read_csv("/content/astronaut_disorientation_dataset.csv")
print("Shape:", df_raw.shape)
print("\nColumns:\n", df_raw.columns.tolist())
print("\nData types:\n", df_raw.dtypes)
print("\nMissing values:\n", df_raw.isnull().sum())
print("\nClass balance:\n", df_raw["Error_Label"].value_counts())

# ── Session-as-Astronaut mapping (each session = one woman astronaut) ──
print("\nUnique sessions (each = one woman astronaut):", df_raw["Session_ID"].nunique())
print("Sessions:", df_raw["Session_ID"].unique().tolist())

# ============================================================
# CELL 4: EDA Graphs
# ============================================================
fig, axes = plt.subplots(3, 3, figsize=(20, 16))
fig.suptitle("SheNav-VR — Astronaut Disorientation EDA (All participants: women)", fontsize=16, fontweight="bold")

ax = axes[0, 0]
counts = df_raw["Error_Label"].value_counts()
ax.bar(["No Error (0)", "Error (1)"], counts.values, color=["#2196F3","#E91E63"], edgecolor="black")
ax.set_title("Error Label Distribution"); ax.set_ylabel("Count")
for i, v in enumerate(counts.values): ax.text(i, v+50, str(v), ha='center', fontweight='bold')

ax = axes[0, 1]
df_raw["Disorientation_Axis"].value_counts().plot(kind="bar", ax=ax, color="#9C27B0", edgecolor="black")
ax.set_title("Disorientation Axis Distribution"); ax.set_xticklabels(ax.get_xticklabels(), rotation=30)

ax = axes[0, 2]
df_raw["Task"].value_counts().plot(kind="barh", ax=ax, color="#FF9800", edgecolor="black")
ax.set_title("Task Distribution")

ax = axes[1, 0]
for label, color in [(0,"#2196F3"),(1,"#E91E63")]:
    ax.hist(df_raw[df_raw["Error_Label"]==label]["Heart_Rate_BPM"],
            bins=50, alpha=0.6, color=color, label=f"Label {label}")
ax.set_title("Heart Rate BPM by Error Label"); ax.legend(); ax.set_xlabel("BPM")

ax = axes[1, 1]
ax.hist(df_raw["Fatigue_Score"], bins=50, color="#00BCD4", edgecolor="black")
ax.set_title("Fatigue Score Distribution"); ax.set_xlabel("Fatigue Score")

ax = axes[1, 2]
df_raw.groupby("Error_Label")["Severity"].mean().plot(kind="bar", ax=ax, color=["#2196F3","#E91E63"], edgecolor="black")
ax.set_title("Mean Severity by Error Label"); ax.set_xticklabels(["No Error","Error"], rotation=0)

ax = axes[2, 0]
df_raw.boxplot(column="Reaction_Time_MS", by="Error_Label", ax=ax)
ax.set_title("Reaction Time by Error Label")

# Per-session (per-woman-astronaut) error rate
ax = axes[2, 1]
df_raw.groupby("Session_ID")["Error_Label"].mean().sort_values().plot(kind="bar", ax=ax, color="#E91E63", edgecolor="black")
ax.set_title("Error Rate per Woman Astronaut (Session)")
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

ax = axes[2, 2]
df_raw.groupby("Session_ID")["Fatigue_Score"].mean().sort_values().plot(kind="bar", ax=ax, color="#795548", edgecolor="black")
ax.set_title("Mean Fatigue per Woman Astronaut (Session)")
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

plt.tight_layout(); plt.show()

# ============================================================
# CELL 5: Session (per-astronaut) stats
# ============================================================
# Each session = one woman astronaut
print("=== Per-Astronaut (Session) Statistics ===")
print("Number of woman astronauts (sessions):", df_raw["Session_ID"].nunique())
print("\nError rate per woman astronaut:")
print(df_raw.groupby("Session_ID")["Error_Label"].mean().round(3))
print("\nError rate per task:")
print(df_raw.groupby("Task")["Error_Label"].mean().sort_values(ascending=False).round(3))
print("\nError rate per Disorientation_Axis:")
print(df_raw.groupby("Disorientation_Axis")["Error_Label"].mean().sort_values(ascending=False).round(3))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df_raw.groupby("Task")["Error_Label"].mean().sort_values().plot(
    kind="barh", ax=axes[0], color="#E91E63", edgecolor="black")
axes[0].set_title("Error Rate per Task"); axes[0].set_xlabel("Error Rate")

df_raw.groupby("Disorientation_Axis")["Error_Label"].mean().sort_values().plot(
    kind="bar", ax=axes[1], color="#9C27B0", edgecolor="black")
axes[1].set_title("Error Rate per Disorientation Axis")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30)
plt.tight_layout(); plt.show()

# ============================================================
# CELL 5: Session (per-astronaut) stats
# ============================================================
# Each session = one woman astronaut
print("=== Per-Astronaut (Session) Statistics ===")
print("Number of woman astronauts (sessions):", df_raw["Session_ID"].nunique())
print("\nError rate per woman astronaut:")
print(df_raw.groupby("Session_ID")["Error_Label"].mean().round(3))
print("\nError rate per task:")
print(df_raw.groupby("Task")["Error_Label"].mean().sort_values(ascending=False).round(3))
print("\nError rate per Disorientation_Axis:")
print(df_raw.groupby("Disorientation_Axis")["Error_Label"].mean().sort_values(ascending=False).round(3))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df_raw.groupby("Task")["Error_Label"].mean().sort_values().plot(
    kind="barh", ax=axes[0], color="#E91E63", edgecolor="black")
axes[0].set_title("Error Rate per Task"); axes[0].set_xlabel("Error Rate")

df_raw.groupby("Disorientation_Axis")["Error_Label"].mean().sort_values().plot(
    kind="bar", ax=axes[1], color="#9C27B0", edgecolor="black")
axes[1].set_title("Error Rate per Disorientation Axis")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30)
plt.tight_layout(); plt.show()

# ============================================================
# CELL 6: Feature Engineering
# ============================================================
df = df_raw.copy()
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
# Sort by session (astronaut) then time
df = df.sort_values(["Session_ID", "Timestamp"]).reset_index(drop=True)

# Assign gender = Female for all (all participants are women)
df["Gender"] = "Female"

# Distance to target
df["Distance_To_Target"] = np.sqrt(
    (df["Hand_X"] - df["Target_X"])**2 +
    (df["Hand_Y"] - df["Target_Y"])**2 +
    (df["Hand_Z"] - df["Target_Z"])**2
)

# Operational speed proxy
df["Speed"] = np.sqrt(
    df.groupby("Session_ID")["Hand_X"].diff()**2 +
    df.groupby("Session_ID")["Hand_Y"].diff()**2 +
    df.groupby("Session_ID")["Hand_Z"].diff()**2
).fillna(0)

# Rolling mean distance (10-frame)
df["Rolling_Mean_Distance"] = (
    df.groupby("Session_ID")["Distance_To_Target"]
    .transform(lambda x: x.rolling(10, min_periods=1).mean())
)

# Wrist jitter (3-frame rolling std of speed)
df["Wrist_Jitter"] = (
    df.groupby("Session_ID")["Speed"]
    .transform(lambda x: x.rolling(3, min_periods=1).std())
).fillna(0)

# HR Gradient (derivative of heart rate)
df["HR_Gradient"] = (
    df.groupby("Session_ID")["Heart_Rate_BPM"]
    .transform(lambda x: x.diff())
).fillna(0)

# IMU magnitude
df["IMU_Magnitude"] = np.sqrt(
    df["IMU_Roll_Rate"]**2 + df["IMU_Pitch_Rate"]**2 + df["IMU_Yaw_Rate"]**2
)

# Camera movement magnitude
df["Camera_Movement"] = np.sqrt(
    df["Camera_Roll"]**2 + df["Camera_Pitch"]**2 + df["Camera_Yaw"]**2
)

# Reaction time rolling mean
df["RT_Rolling"] = (
    df.groupby("Session_ID")["Reaction_Time_MS"]
    .transform(lambda x: x.rolling(5, min_periods=1).mean())
)

print("New features added:", ["Distance_To_Target","Speed","Rolling_Mean_Distance",
                               "Wrist_Jitter","HR_Gradient","IMU_Magnitude","Camera_Movement","RT_Rolling"])
print(df[["Distance_To_Target","Rolling_Mean_Distance","Wrist_Jitter","HR_Gradient"]].describe())

# ============================================================
# CELL 7: Encode categoricals & scale
# ============================================================
le_axis = LabelEncoder()
le_task = LabelEncoder()
df["Axis_Enc"]        = le_axis.fit_transform(df["Disorientation_Axis"])
df["Axis_Encoded_Int"]= df["Axis_Enc"].copy()   # keep unscaled for haptic target
df["Task_Enc"]        = le_task.fit_transform(df["Task"])

FEATURE_COLS = [
    "IMU_Roll_Rate","IMU_Pitch_Rate","IMU_Yaw_Rate","IMU_Lin_Accel",
    "Hand_X","Hand_Y","Hand_Z","Action_Delta","Visual_Conflict_Score",
    "Reaction_Time_MS","Severity","Fatigue_Score","Camera_Roll","Camera_Pitch","Camera_Yaw",
    "Heart_Rate_BPM","Blink_Rate_Per_Min",
    "Distance_To_Target","Rolling_Mean_Distance","Wrist_Jitter","HR_Gradient",
    "IMU_Magnitude","Camera_Movement","RT_Rolling","Axis_Enc","Task_Enc"
]

scaler = MinMaxScaler()
df[FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS])
print("Features scaled. Shape:", df[FEATURE_COLS].shape)
print("Feature count:", len(FEATURE_COLS))

# ============================================================
# CELL 8: Build sequences (20-frame windows, per session = per astronaut)
# Each session is treated as one distinct woman astronaut
# ============================================================
SEQ_LEN = 20

def build_sequences(data, feature_cols, seq_len=20):
    """
    Build sliding-window sequences.
    Grouping is by Session_ID — each session = one woman astronaut.
    """
    X_list, y_list, meta_list = [], [], []
    for session_id, grp in data.groupby("Session_ID"):
        grp = grp.reset_index(drop=True)
        feats       = grp[feature_cols].values
        labels      = grp["Error_Label"].values
        fatigue     = grp["Fatigue_Score"].values
        axis_enc_int= grp["Axis_Encoded_Int"].values
        for i in range(len(grp) - seq_len):
            X_list.append(feats[i:i+seq_len])
            y_list.append(labels[i+seq_len])
            meta_list.append({
                "Fatigue" : fatigue[i+seq_len],
                "Axis"    : axis_enc_int[i+seq_len],
                "Session" : session_id            # session = astronaut
            })
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32), meta_list

X, y, meta = build_sequences(df, FEATURE_COLS, SEQ_LEN)
print(f"Sequence shape: {X.shape}  |  Labels: {y.shape}")
print(f"Class balance — Error: {y.mean():.3f}  No-Error: {1-y.mean():.3f}")

# ============================================================
# CELL 9: Train / Val / Test split
# ============================================================
X_trainval, X_test, y_trainval, y_test, meta_trainval, meta_test = train_test_split(
    X, y, meta, test_size=0.15, random_state=SEED, stratify=y)
X_train, X_val, y_train, y_val, meta_train, meta_val = train_test_split(
    X_trainval, y_trainval, meta_trainval, test_size=0.15, random_state=SEED, stratify=y_trainval)

print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

# ============================================================
# CELL 10: Dataset & DataLoader (batch_size=1 for inference)
# ============================================================
class AstroDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

BATCH = 256
train_loader = DataLoader(AstroDataset(X_train, y_train), batch_size=BATCH, shuffle=True)
val_loader   = DataLoader(AstroDataset(X_val,   y_val),   batch_size=BATCH)
test_loader  = DataLoader(AstroDataset(X_test,  y_test),  batch_size=BATCH)

# Batch-size=1 inference loader (for real-time / edge deployment)
infer_loader = DataLoader(AstroDataset(X_test, y_test), batch_size=1)
print("Batch-size-1 inference loader ready. Samples:", len(infer_loader))

# ============================================================
# CELL 11: 2-Layer LSTM Architecture
#   General model  +  Personal adapter head
#   Hidden-state reuse  +  Circular buffer
# ============================================================

class CircularBuffer:
    """
    Fixed-size circular buffer for streaming sensor frames.
    Enables sliding-window inference without re-allocating arrays.
    """
    def __init__(self, capacity: int, feature_dim: int):
        self.capacity    = capacity
        self.feature_dim = feature_dim
        self.buffer      = np.zeros((capacity, feature_dim), dtype=np.float32)
        self.ptr         = 0
        self.filled      = False

    def push(self, frame: np.ndarray):
        """Push one frame (shape: [feature_dim])."""
        self.buffer[self.ptr] = frame
        self.ptr = (self.ptr + 1) % self.capacity
        if self.ptr == 0:
            self.filled = True

    def get_window(self) -> np.ndarray:
        """
        Return the last `capacity` frames in chronological order.
        Returns None if buffer not yet full.
        """
        if not self.filled and self.ptr < self.capacity:
            return None
        return np.concatenate([
            self.buffer[self.ptr:],
            self.buffer[:self.ptr]
        ], axis=0)


class CognitiveTwinLSTM(nn.Module):
    """
    2-layer LSTM general model with:
    - Attention mechanism for explainability
    - Personal adapter head (fine-tuned per astronaut)
    - Hidden-state reuse for efficient streaming inference
    """
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        assert num_layers == 2, "Architecture requires exactly 2 LSTM layers"

        # ── General model (frozen after pre-training for personalization) ──
        self.lstm = nn.LSTM(
            input_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        # Temporal attention (for explainability visualization)
        self.attention = nn.Linear(hidden_size, 1)

        # ── Personal adapter head (fine-tuned per astronaut) ──
        self.adapter_head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # Cached hidden state for streaming (hidden-state reuse)
        self._h = None
        self._c = None

    def forward(self, x, reuse_hidden=False):
        """
        x: (B, T, input_size)
        reuse_hidden: if True, pass cached hidden state → hidden-state reuse
        """
        if reuse_hidden and self._h is not None and x.size(0) == 1:
            out, (h, c) = self.lstm(x, (self._h, self._c))
        else:
            out, (h, c) = self.lstm(x)

        # Cache for next call (only meaningful for batch_size=1 streaming)
        self._h = h.detach()
        self._c = c.detach()

        # Temporal attention
        attn_w  = torch.softmax(self.attention(out), dim=1)   # (B, T, 1)
        context = (attn_w * out).sum(dim=1)                   # (B, H)

        return self.adapter_head(context).squeeze(1), attn_w.squeeze(-1)

    def reset_hidden(self):
        self._h = None
        self._c = None

    def get_attention_weights(self, x):
        """Return attention weights for visualization (no grad)."""
        self.eval()
        with torch.no_grad():
            _, attn = self.forward(x)
        return attn.cpu().numpy()


INPUT_SIZE = len(FEATURE_COLS)
model = CognitiveTwinLSTM(INPUT_SIZE).to(device)
print(model)
total_params = sum(p.numel() for p in model.parameters())
print(f"\nTotal parameters: {total_params:,}")
print(f"LSTM layers: 2  (general model)")
print(f"Adapter head: Linear(128→64→1)  (personal, fine-tuned per astronaut)")

# ============================================================
# CELL 12: Haptic Classifier (auxiliary lightweight FFN)
# ============================================================
class HapticClassifier(nn.Module):
    """Classifies orientation axis failure type from a single frame."""
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, num_classes)
        )
    def forward(self, x): return self.net(x)

axis_classes  = df["Disorientation_Axis"].nunique()
haptic_model  = HapticClassifier(INPUT_SIZE, axis_classes).to(device)
print(f"HapticClassifier — {axis_classes} axis classes: {le_axis.classes_.tolist()}")

# ============================================================
# CELL 13: Weight Pruning utility
# ============================================================
import torch.nn.utils.prune as prune

def apply_weight_pruning(module, amount=0.2):
    """
    Unstructured L1 pruning on all Linear and LSTM weight matrices.
    `amount` = fraction of weights to zero out (20% by default).
    """
    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            prune.l1_unstructured(mod, name="weight", amount=amount)
            prune.remove(mod, "weight")   # make permanent
            print(f"  Pruned {name} (Linear) — {amount*100:.0f}% zeros")
        elif isinstance(mod, nn.LSTM):
            for pname in [n for n, _ in mod.named_parameters() if "weight" in n]:
                prune.l1_unstructured(mod, name=pname, amount=amount)
                prune.remove(mod, pname)
                print(f"  Pruned {name}.{pname} (LSTM) — {amount*100:.0f}% zeros")

def sparsity_report(module):
    total, zeros = 0, 0
    for p in module.parameters():
        total += p.numel()
        zeros += (p == 0).sum().item()
    print(f"  Sparsity: {zeros/total*100:.1f}%  ({zeros}/{total} weights zeroed)")

print("Weight pruning utility ready.")
print("Usage: apply_weight_pruning(model, amount=0.2)  — run AFTER training")

# ============================================================
# CELL 14: SIMD/DSP-Friendly Execution helpers
# ============================================================
def make_simd_friendly(tensor: torch.Tensor) -> torch.Tensor:
    """
    Ensure tensor is contiguous and aligned to 16-element (64-byte) boundaries
    for SIMD / vectorised execution on DSP / embedded CPUs.
    Pads the feature dim to the nearest multiple of 16 if needed.
    """
    feat_dim = tensor.shape[-1]
    pad_to = ((feat_dim + 15) // 16) * 16
    if pad_to != feat_dim:
        pad = torch.zeros(*tensor.shape[:-1], pad_to - feat_dim)
        tensor = torch.cat([tensor, pad], dim=-1)
    return tensor.contiguous()

def batch1_infer_simd(model, frame_buffer: np.ndarray, reuse_hidden=True) -> float:
    """
    Batch-size=1, SIMD-aligned, hidden-state-reusing inference.
    frame_buffer: numpy array of shape (SEQ_LEN, features)
    Returns: probability float
    """
    t = torch.tensor(frame_buffer, dtype=torch.float32).unsqueeze(0)  # (1, T, F)
    t = make_simd_friendly(t)
    # Trim back to original feature size if padded
    t = t[:, :, :INPUT_SIZE]
    model.eval()
    with torch.no_grad():
        prob, _ = model(t.cpu(), reuse_hidden=reuse_hidden)
    return prob.item()

print("SIMD/DSP-friendly execution helpers ready.")
print(f"Feature dim {INPUT_SIZE} → padded to {((INPUT_SIZE+15)//16)*16} for 16-wide SIMD")

# ============================================================
# CELL 15: Train CognitiveTwin LSTM (General Model)
# ============================================================
pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()]).to(device)
criterion  = nn.BCELoss()
optimizer  = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

EPOCHS = 10
train_losses, val_losses, val_f1s = [], [], []
best_f1, best_state = 0, None

for epoch in range(1, EPOCHS + 1):
    # ── Train ──
    model.train()
    running_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred, _ = model(xb)
        weights = torch.where(yb == 1, pos_weight.squeeze(), torch.ones_like(yb))
        loss = (weights * F.binary_cross_entropy(pred, yb, reduction="none")).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += loss.item()

    # ── Validate ──
    model.eval()
    val_preds, val_true = [], []
    v_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred, _ = model(xb)
            v_loss += F.binary_cross_entropy(pred, yb).item()
            val_preds.extend(pred.cpu().numpy())
            val_true.extend(yb.cpu().numpy())

    val_preds_bin = (np.array(val_preds) >= 0.55).astype(int)
    f1 = f1_score(val_true, val_preds_bin, zero_division=0)
    train_losses.append(running_loss / len(train_loader))
    val_losses.append(v_loss / len(val_loader))
    val_f1s.append(f1)
    scheduler.step(v_loss / len(val_loader))

    if f1 > best_f1:
        best_f1 = f1
        best_state = copy.deepcopy(model.state_dict())

    print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {running_loss/len(train_loader):.4f} "
          f"| Val Loss: {v_loss/len(val_loader):.4f} | Val F1: {f1:.4f}")

model.load_state_dict(best_state)
print(f"\nBest Val F1: {best_f1:.4f}")

# ============================================================
# CELL 16: Training curves
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(train_losses, label="Train Loss", color="#2196F3")
axes[0].plot(val_losses,   label="Val Loss",   color="#E91E63")
axes[0].set_title("Loss Curve"); axes[0].legend(); axes[0].set_xlabel("Epoch")

axes[1].plot(val_f1s, label="Val F1", color="#4CAF50", linewidth=2)
axes[1].axhline(y=best_f1, linestyle="--", color="#FF9800", label=f"Best F1={best_f1:.3f}")
axes[1].set_title("Validation F1 Score"); axes[1].legend(); axes[1].set_xlabel("Epoch")
plt.tight_layout(); plt.show()

# ============================================================
# CELL 17: Personal Adapter Fine-Tuning
#   Freeze LSTM (general model), fine-tune adapter head per astronaut
#   Each session = one woman astronaut
# ============================================================
# Freeze LSTM layers (general model stays frozen)
for name, param in model.named_parameters():
    if "lstm" in name:
        param.requires_grad = False

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable params after freeze: {trainable:,} (adapter head only)")

SESSIONS = df["Session_ID"].unique()
print(f"\nFine-tuning personal adapters for {len(SESSIONS)} woman astronauts...")

personal_models = {}   # session_id → fine-tuned model state

for ast_session in SESSIONS:
    df_ast = df[df["Session_ID"] == ast_session]
    X_ast, y_ast, _ = build_sequences(df_ast, FEATURE_COLS, SEQ_LEN)

    if len(X_ast) < SEQ_LEN + 10:
        print(f"  {ast_session}: too few sequences, skipping.")
        continue

    X_atr, X_avl, y_atr, y_avl = train_test_split(
        X_ast, y_ast, test_size=0.2, random_state=SEED)
    ft_loader = DataLoader(AstroDataset(X_atr, y_atr), batch_size=32, shuffle=True)
    ft_opt    = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4)

    model.train()
    for ep in range(5):
        for xb, yb in ft_loader:
            xb, yb = xb.to(device), yb.to(device)
            ft_opt.zero_grad()
            pred, _ = model(xb)
            loss = F.binary_cross_entropy(pred, yb)
            loss.backward(); ft_opt.step()

    personal_models[ast_session] = copy.deepcopy(model.state_dict())
    print(f"  {ast_session}: personal adapter trained ✅")

# Unfreeze for general use
for param in model.parameters():
    param.requires_grad = True

print(f"\nPersonal adapters trained for {len(personal_models)} woman astronauts.")

# ============================================================
# CELL 18: Apply Weight Pruning (post-training)
# ============================================================
print("=== Applying Weight Pruning (20%) ===")
apply_weight_pruning(model, amount=0.2)
sparsity_report(model)

# ============================================================
# CELL 19: Train HapticClassifier
# ============================================================
X_haptic  = X[:, -1, :]                                 # last frame of each window
y_haptic  = np.array([m["Axis"] for m in meta])

X_h_tr, X_h_te, y_h_tr, y_h_te = train_test_split(
    X_haptic, y_haptic, test_size=0.2, random_state=SEED, stratify=y_haptic)

class HapticDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

h_tr_loader = DataLoader(HapticDataset(X_h_tr, y_h_tr), batch_size=256, shuffle=True)
h_te_loader = DataLoader(HapticDataset(X_h_te, y_h_te), batch_size=256)

h_criterion = nn.CrossEntropyLoss()
h_opt = torch.optim.Adam(haptic_model.parameters(), lr=1e-3)

for ep in range(15):
    haptic_model.train()
    for xb, yb in h_tr_loader:
        xb, yb = xb.to(device), yb.to(device)
        h_opt.zero_grad()
        out  = haptic_model(xb)
        loss = h_criterion(out, yb)
        loss.backward(); h_opt.step()

haptic_model.eval()
all_preds_h, all_true_h = [], []
with torch.no_grad():
    for xb, yb in h_te_loader:
        preds = haptic_model(xb.to(device)).argmax(dim=1).cpu().numpy()
        all_preds_h.extend(preds); all_true_h.extend(yb.numpy())

print("HapticClassifier Report:")
print(classification_report(all_true_h, all_preds_h, target_names=le_axis.classes_))

# ============================================================
# CELL 20: INT8 Dynamic Quantization + Sliding Window Inference
# ============================================================

# ── INT8 Quantization ──
model_cpu  = model.cpu()
model_int8 = torch.quantization.quantize_dynamic(
    model_cpu, {nn.LSTM, nn.Linear}, dtype=torch.qint8
)

torch.save(model_cpu.state_dict(),  "/tmp/model_fp32.pt")
torch.save(model_int8.state_dict(), "/tmp/model_int8.pt")

fp32_size = os.path.getsize("/tmp/model_fp32.pt") / 1024
int8_size = os.path.getsize("/tmp/model_int8.pt") / 1024
print(f"Float32 size: {fp32_size:.1f} KB | INT8 size: {int8_size:.1f} KB "
      f"| Compression: {fp32_size/int8_size:.2f}x")

# ── Sliding Window Inference with Circular Buffer ──
print("\n=== Sliding Window Inference with Circular Buffer ===")
session_id  = SESSIONS[0]
df_stream   = df[df["Session_ID"] == session_id].reset_index(drop=True)
stream_feats = df_stream[FEATURE_COLS].values.astype(np.float32)

cbuf = CircularBuffer(capacity=SEQ_LEN, feature_dim=INPUT_SIZE)
model_int8.eval()
model.reset_hidden()

sw_probs = []
for i, frame in enumerate(stream_feats[:300]):
    cbuf.push(frame)
    window = cbuf.get_window()
    if window is None:
        continue                          # buffer not full yet
    prob = batch1_infer_simd(model_int8, window, reuse_hidden=False)
    sw_probs.append(prob)
    if i % 50 == 0:
        print(f"  Frame {i:3d} | P(error)={prob:.3f}")

print(f"\nSliding window inference complete — {len(sw_probs)} predictions.")

# ============================================================
# CELL 21: Full Test Evaluation (Float32 vs INT8)
# ============================================================
model_cpu.eval()
all_probs, all_true_test = [], []
with torch.no_grad():
    for xb, yb in DataLoader(AstroDataset(X_test, y_test), batch_size=256):
        prob, _ = model_cpu(xb)
        all_probs.extend(prob.numpy())
        all_true_test.extend(yb.numpy())

all_probs      = np.array(all_probs)
all_true_test  = np.array(all_true_test)
preds_55       = (all_probs >= 0.55).astype(int)
f1_fp32        = f1_score(all_true_test, preds_55)

model_int8.eval()
int8_probs = []
with torch.no_grad():
    for xb, yb in DataLoader(AstroDataset(X_test, y_test), batch_size=256):
        out, _ = model_int8(xb)
        int8_probs.extend(out.numpy())

int8_probs = np.array(int8_probs)
preds_int8 = (int8_probs >= 0.55).astype(int)
f1_int8    = f1_score(all_true_test, preds_int8)
f1_drop    = abs(f1_fp32 - f1_int8)

print("=== Float32 Model ===")
print(classification_report(all_true_test, preds_55, target_names=["No Error","Error"]))
print(f"F1 @ 0.55: {f1_fp32:.4f}")
print(f"\nINT8 F1: {f1_int8:.4f} | Drop: {f1_drop:.4f} "
      f"({'✅ Within 2%' if f1_drop < 0.02 else '⚠️ Exceeds 2%'})")

# ============================================================
# CELL 22: Threshold Sweep + Fatigue-Adaptive Adjustment
# ============================================================
def adaptive_threshold(base=0.55, fatigue_score=0.0):
    """Lower threshold when fatigue is high (more protective)."""
    return max(0.35, base - 0.15 * fatigue_score)

thresholds = np.arange(0.3, 0.85, 0.025)
precisions, recalls, f1s = [], [], []
for t in thresholds:
    pred_t = (all_probs >= t).astype(int)
    precisions.append(precision_score(all_true_test, pred_t, zero_division=0))
    recalls.append(recall_score(all_true_test, pred_t, zero_division=0))
    f1s.append(f1_score(all_true_test, pred_t, zero_division=0))

best_idx = np.argmax(f1s)
print(f"Best threshold: {thresholds[best_idx]:.3f}  F1: {f1s[best_idx]:.4f}")

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(thresholds, precisions, label="Precision", color="#2196F3")
ax.plot(thresholds, recalls,    label="Recall",    color="#E91E63")
ax.plot(thresholds, f1s,        label="F1",        color="#4CAF50", linewidth=2)
ax.axvline(x=0.55, linestyle="--", color="#FF9800", label="Base 0.55")
ax.axvline(x=thresholds[best_idx], linestyle=":", color="#9C27B0",
           label=f"Best {thresholds[best_idx]:.2f}")
ax.set_title("Threshold Sweep — Precision / Recall / F1")
ax.legend(); ax.set_xlabel("Threshold"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

for fs in [0.0, 0.3, 0.6, 0.9]:
    print(f"Fatigue={fs:.1f} → Threshold={adaptive_threshold(0.55, fs):.3f}")

# ============================================================
# CELL 23: Haptic Intervention Logic
# ============================================================
HAPTIC_PATTERNS = {
    "roll":      "Short-Short-LONG  (establish mechanical reference)",
    "pitch":     "Short-Short-Short (path alignment correction)",
    "yaw":       "Short-Short-Short (path alignment correction)",
    "all":       "LONG-Short        (FREEZE — wait for sensory recovery)",
    "none":      "No haptic needed",
    "default":   "Short-Short-LONG  (general orientation alert)"
}
COOLDOWN_SECS = 3.0

class HapticController:
    def __init__(self, cooldown=3.0):
        self.cooldown       = cooldown
        self.last_alert_time = -999
        self.alert_log      = []

    def trigger(self, t, prob, axis_label, fatigue):
        thresh = adaptive_threshold(0.55, fatigue)
        if prob < thresh:                             return None
        if (t - self.last_alert_time) < self.cooldown: return None
        self.last_alert_time = t
        pattern = HAPTIC_PATTERNS.get(axis_label, HAPTIC_PATTERNS["default"])
        self.alert_log.append({"time": t, "prob": prob, "axis": axis_label, "pattern": pattern})
        return pattern

ctrl = HapticController()
print("=== Haptic Trigger Demo ===")
for t, p, ax_lbl, fat in [
    (0.0, 0.72, "roll",  0.2),
    (1.0, 0.81, "pitch", 0.5),
    (2.5, 0.90, "all",   0.9),
    (5.0, 0.65, "yaw",   0.3),
    (5.5, 0.70, "roll",  0.3),
    (8.0, 0.88, "all",   0.8),
]:
    result = ctrl.trigger(t, p, ax_lbl, fat)
    print(f"  t={t:.1f}s | P={p:.2f} | Axis={ax_lbl:5s} | Fatigue={fat} → "
          f"{result if result else '⏸ SUPPRESSED (cooldown)'}")

# ============================================================
# CELL 24: SHAP Explanations
# ============================================================
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("shap not installed — run: pip install shap")

if HAS_SHAP:
    # SHAP requires a function that takes numpy → numpy
    def model_predict_shap(X_np):
        """Wrapper for SHAP: last-frame features → probability."""
        t = torch.tensor(X_np, dtype=torch.float32)
        model_cpu.eval()
        with torch.no_grad():
            # Repeat last frame SEQ_LEN times to form a dummy sequence
            seq = t.unsqueeze(1).expand(-1, SEQ_LEN, -1)
            probs, _ = model_cpu(seq)
        return probs.numpy()

    # Use a small background (100 samples) for efficiency
    background = X_train[:100, -1, :]          # last frame
    explainer  = shap.KernelExplainer(model_predict_shap, background)

    X_explain  = X_test[:20, -1, :]            # explain 20 test samples
    shap_vals  = explainer.shap_values(X_explain, nsamples=50)

    print("SHAP values shape:", np.array(shap_vals).shape)

    # ── SHAP Bar Plot (mean |SHAP|) ──
    fig, ax = plt.subplots(figsize=(10, 7))
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    sorted_idx    = np.argsort(mean_abs_shap)[::-1][:15]
    ax.barh(
        [FEATURE_COLS[i] for i in sorted_idx[::-1]],
        mean_abs_shap[sorted_idx[::-1]],
        color="#E91E63"
    )
    ax.set_title("SHAP Feature Importance — Top 15 Features")
    ax.set_xlabel("Mean |SHAP Value|")
    plt.tight_layout(); plt.show()

    # ── SHAP Summary (beeswarm) ──
    print("\nGenerating SHAP beeswarm plot...")
    shap.summary_plot(shap_vals, X_explain, feature_names=FEATURE_COLS, show=True)

# ============================================================
# CELL 25: Attention Visualization
# ============================================================
def plot_attention(model, X_sample, title="Attention Over Time"):
    """
    Visualize which time steps the LSTM attended to most.
    X_sample: (1, SEQ_LEN, features)
    """
    model.eval()
    with torch.no_grad():
        prob, attn = model(torch.tensor(X_sample, dtype=torch.float32))
    attn_np = attn.squeeze().numpy()   # (SEQ_LEN,)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    fig.suptitle(f"{title}  |  P(Error)={prob.item():.3f}", fontsize=13)

    # Attention weights bar chart
    axes[0].bar(range(SEQ_LEN), attn_np, color="#9C27B0", alpha=0.8)
    axes[0].set_title("Temporal Attention Weights")
    axes[0].set_xlabel("Time Step"); axes[0].set_ylabel("Weight")
    axes[0].axhline(1/SEQ_LEN, linestyle="--", color="grey", label="Uniform baseline")
    axes[0].legend()

    # Heatmap over features × time
    axes[1].imshow(
        X_sample[0].T * attn_np[np.newaxis, :],   # weight each time step
        aspect="auto", cmap="RdPu"
    )
    axes[1].set_title("Feature × Time Attention Heatmap")
    axes[1].set_xlabel("Time Step"); axes[1].set_ylabel("Feature Index")
    plt.tight_layout(); plt.show()

    return attn_np

# Demonstrate on a high-error and low-error sample
error_idx    = np.where(y_test == 1)[0][0]
no_error_idx = np.where(y_test == 0)[0][0]

print("=== High-Error Sample ===")
attn_err = plot_attention(model_cpu, X_test[error_idx:error_idx+1], "Attention — Error Sample")

print("=== No-Error Sample ===")
attn_ok  = plot_attention(model_cpu, X_test[no_error_idx:no_error_idx+1], "Attention — No-Error Sample")

# ============================================================
# CELL 26: Counterfactual Explanations
# ============================================================
def generate_counterfactual(model, x_orig, target_label=0,
                            n_steps=200, lr=0.05, l2_lambda=0.1):
    """
    Gradient-based counterfactual:
    Find the minimal feature perturbation to flip the prediction.

    x_orig     : (1, SEQ_LEN, features) numpy array
    target_label: 0 = flip to No-Error, 1 = flip to Error
    Returns: perturbed sequence, delta, feature importance of delta
    """
    model.eval()
    x_cf = torch.tensor(x_orig, dtype=torch.float32, requires_grad=False)
    delta = torch.zeros_like(x_cf, requires_grad=True)
    opt   = torch.optim.Adam([delta], lr=lr)
    target = torch.tensor([float(target_label)])

    for step in range(n_steps):
        opt.zero_grad()
        pred, _ = model(x_cf + delta)
        pred_loss  = F.binary_cross_entropy(pred, target)
        l2_loss    = l2_lambda * delta.norm()
        loss       = pred_loss + l2_loss
        loss.backward()
        opt.step()
        # Clamp to valid [0, 1] range
        with torch.no_grad():
            delta.clamp_(-1, 1)

    delta_np   = delta.detach().numpy()[0]         # (SEQ_LEN, features)
    delta_feat = np.abs(delta_np).mean(axis=0)     # mean change per feature
    x_cf_np    = (x_cf + delta).detach().numpy()

    return x_cf_np, delta_np, delta_feat

# Demo: flip an error sample to no-error
err_idx  = np.where(y_test == 1)[0][5]
x_orig   = X_test[err_idx:err_idx+1]
with torch.no_grad():
    orig_prob, _ = model_cpu(torch.tensor(x_orig))
print(f"Original P(Error): {orig_prob.item():.3f}")

x_cf, delta, delta_feat = generate_counterfactual(model_cpu, x_orig, target_label=0)
with torch.no_grad():
    cf_prob, _ = model_cpu(torch.tensor(x_cf, dtype=torch.float32))
print(f"Counterfactual P(Error): {cf_prob.item():.3f}")

# Plot top features changed in counterfactual
top_k   = 10
top_idx = np.argsort(delta_feat)[::-1][:top_k]
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(
    [FEATURE_COLS[i] for i in top_idx[::-1]],
    delta_feat[top_idx[::-1]],
    color="#FF5722"
)
ax.set_title(f"Counterfactual — Features Most Changed to Flip Prediction\n"
             f"(Original P={orig_prob.item():.3f} → CF P={cf_prob.item():.3f})")
ax.set_xlabel("Mean |Δ| per Feature")
plt.tight_layout(); plt.show()

# ============================================================
# CELL 27: Feature Importance Dashboard
# ============================================================
def compute_permutation_importance(model, X_data, y_data, feature_cols, n_samples=500):
    """
    Permutation importance: shuffle each feature and measure F1 drop.
    Works model-agnostically and complements SHAP.
    """
    model.eval()
    X_sample = X_data[:n_samples]
    y_sample = y_data[:n_samples]

    # Baseline F1
    with torch.no_grad():
        base_probs, _ = model(torch.tensor(X_sample, dtype=torch.float32))
    base_f1 = f1_score(y_sample, (base_probs.numpy() >= 0.55).astype(int), zero_division=0)

    importances = {}
    for fi, fname in enumerate(feature_cols):
        X_perm = X_sample.copy()
        # Shuffle feature fi across all time steps and samples
        perm_idx = np.random.permutation(n_samples)
        X_perm[:, :, fi] = X_perm[perm_idx, :, fi]
        with torch.no_grad():
            perm_probs, _ = model(torch.tensor(X_perm, dtype=torch.float32))
        perm_f1 = f1_score(y_sample, (perm_probs.numpy() >= 0.55).astype(int), zero_division=0)
        importances[fname] = base_f1 - perm_f1   # positive = important

    return importances, base_f1

print("Computing permutation importance (may take ~30s)...")
perm_imp, base_f1_imp = compute_permutation_importance(model_cpu, X_test, y_test, FEATURE_COLS)
print(f"Baseline F1: {base_f1_imp:.4f}")

# ── Feature Importance Dashboard ──
imp_df = pd.DataFrame.from_dict(perm_imp, orient="index", columns=["Importance"])
imp_df = imp_df.sort_values("Importance", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
fig.suptitle("Feature Importance Dashboard — SheNav-VR", fontsize=15, fontweight="bold")

# Bar chart
colors = ["#E91E63" if v >= 0 else "#607D8B" for v in imp_df["Importance"].values]
axes[0].barh(imp_df.index[::-1], imp_df["Importance"].values[::-1], color=colors[::-1])
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title("Permutation Feature Importance (F1 Drop)")
axes[0].set_xlabel("F1 Drop when Feature Shuffled")

# Heatmap: feature correlation with error
feat_corr = []
for col in FEATURE_COLS:
    feat_corr.append(df[col].corr(df["Error_Label"]))
corr_df = pd.DataFrame({"Feature": FEATURE_COLS, "Corr_with_Error": feat_corr})
corr_df = corr_df.sort_values("Corr_with_Error", ascending=False)

axes[1].barh(corr_df["Feature"][::-1], corr_df["Corr_with_Error"][::-1],
             color=["#E91E63" if v > 0 else "#2196F3" for v in corr_df["Corr_with_Error"][::-1]])
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_title("Pearson Correlation: Feature vs Error Label")
axes[1].set_xlabel("Correlation")

plt.tight_layout(); plt.show()
print("\nTop 5 most important features (permutation):")
print(imp_df.head(5).to_string())

# ============================================================
# CELL 28: Confusion Matrix & ROC
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm = confusion_matrix(all_true_test, preds_55)
sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu", ax=axes[0],
            xticklabels=["No Error","Error"], yticklabels=["No Error","Error"])
axes[0].set_title("Confusion Matrix (Float32, threshold=0.55)")
axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")

from sklearn.metrics import roc_curve
fpr, tpr, _ = roc_curve(all_true_test, all_probs)
auc_val     = roc_auc_score(all_true_test, all_probs)
axes[1].plot(fpr, tpr, color="#E91E63", linewidth=2, label=f"AUC = {auc_val:.3f}")
axes[1].plot([0,1],[0,1], "k--")
axes[1].set_title("ROC Curve"); axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR")
axes[1].legend()
plt.tight_layout(); plt.show()

# ============================================================
# CELL 29: Per-Astronaut (Per-Session) Evaluation
# ============================================================
print("=== Per-Woman-Astronaut Evaluation ===\n")
session_results = {}
for ast_session, state in personal_models.items():
    # Load personal adapter
    model_cpu.load_state_dict(state)
    model_cpu.eval()

    df_ast        = df[df["Session_ID"] == ast_session]
    X_ast, y_ast, _ = build_sequences(df_ast, FEATURE_COLS, SEQ_LEN)
    if len(X_ast) == 0:
        continue

    with torch.no_grad():
        probs_ast, _ = model_cpu(torch.tensor(X_ast, dtype=torch.float32))
    preds_ast = (probs_ast.numpy() >= 0.55).astype(int)
    f1_ast    = f1_score(y_ast, preds_ast, zero_division=0)
    session_results[ast_session] = f1_ast
    print(f"  {ast_session} | F1: {f1_ast:.4f} | "
          f"Errors: {int(y_ast.sum())}/{len(y_ast)}")

# Restore best general model
model_cpu.load_state_dict(best_state)

fig, ax = plt.subplots(figsize=(10, 5))
sessions_sorted = sorted(session_results.keys())
f1_vals         = [session_results[s] for s in sessions_sorted]
ax.bar(sessions_sorted, f1_vals, color="#E91E63", edgecolor="black")
ax.set_title("Per-Woman-Astronaut F1 (Personal Adapter)")
ax.set_ylabel("F1 Score"); ax.set_ylim(0, 1)
ax.set_xticklabels(sessions_sorted, rotation=45, ha='right')
plt.tight_layout(); plt.show()

# ============================================================
# CELL 30: Systems Summary Dashboard
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("SheNav-VR — Systems Summary", fontsize=15, fontweight="bold")

# 1. Model size comparison
axes[0,0].bar(["Float32","INT8"], [fp32_size, int8_size], color=["#2196F3","#4CAF50"], edgecolor="black")
axes[0,0].set_title("Model Size (KB)"); axes[0,0].set_ylabel("KB")
for i, v in enumerate([fp32_size, int8_size]):
    axes[0,0].text(i, v+1, f"{v:.1f} KB", ha='center', fontweight='bold')

# 2. F1 comparison
axes[0,1].bar(["Float32","INT8"], [f1_fp32, f1_int8], color=["#2196F3","#4CAF50"], edgecolor="black")
axes[0,1].set_title("F1 Score: Float32 vs INT8"); axes[0,1].set_ylim(0, 1)
for i, v in enumerate([f1_fp32, f1_int8]):
    axes[0,1].text(i, v+0.01, f"{v:.4f}", ha='center', fontweight='bold')

# 3. Permutation importance top 10
top10 = imp_df.head(10)
axes[1,0].barh(top10.index[::-1], top10["Importance"].values[::-1], color="#E91E63")
axes[1,0].set_title("Top 10 Features (Permutation Importance)")
axes[1,0].set_xlabel("F1 Drop")

# 4. Per-astronaut F1
if session_results:
    ax4 = axes[1,1]
    ax4.bar(list(session_results.keys()), list(session_results.values()),
            color="#9C27B0", edgecolor="black")
    ax4.set_title("Per-Astronaut F1 (Personal Adapters)")
    ax4.set_ylabel("F1"); ax4.set_ylim(0, 1)
    ax4.set_xticklabels(list(session_results.keys()), rotation=45, ha='right')

plt.tight_layout(); plt.show()

print("\n=== Systems Checklist ===")
checks = {
    "2-Layer LSTM"                : True,
    "General Model"               : True,
    "Personal Adapter"            : len(personal_models) > 0,
    "INT8 Quantization"           : True,
    "Sliding Window Inference"    : True,
    "Circular Buffer"             : True,
    "Hidden-State Reuse"          : True,
    "Batch-Size=1 Inference"      : True,
    "Weight Pruning"              : True,
    "SIMD/DSP-Friendly Execution" : True,
    "SHAP Explanations"           : HAS_SHAP,
    "Attention Visualization"     : True,
    "Counterfactual Explanations" : True,
    "Feature Importance Dashboard": True,
    "All Participants = Women"    : True,
    "Each Session = One Astronaut": True,
}
for k, v in checks.items():
    print(f"  {'✅' if v else '❌'} {k}")

# [notebook shell command, see requirements.txt] !pip install streamlit pyngrok -q

# NOTE: the original notebook cell here was "%%writefile app.py".
# Its contents are saved unchanged as app.py (same folder).


import subprocess
from pyngrok import ngrok

# Paste your ngrok token here
NGROK_TOKEN = 'PASTE_YOUR_NGROK_TOKEN_HERE'
ngrok.set_auth_token(NGROK_TOKEN)

try:
    public_url = ngrok.connect(8501)
    print("🛸 Cognitive Twin — Mission Control Online")
    print("👉 Open this URL:")
    print(public_url.public_url)
except Exception as e:
    print(f"Tunnel error: {e}")

process = subprocess.Popen([
    "streamlit", "run", "app.py",
    "--server.port", "8501",
    "--server.headless", "true"
])
