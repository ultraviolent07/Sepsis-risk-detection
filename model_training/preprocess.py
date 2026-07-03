"""
preprocess.py — Sepsis Early Warning System
PhysioNet Sepsis Challenge 2019 Dataset
"""

import os
import pickle
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ── Config ────────────────────────────────────────────────────────────────────

RAW_PATH    = "data/raw/Dataset.csv"
OUT_DIR     = "data/processed"
LOOKAHEAD   = 6
WINDOW      = 6
MAX_SEQ     = 48
RANDOM_SEED = 42

VITALS  = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LABS    = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
           "AST", "BUN", "Alkalinephos", "Calcium", "Chloride",
           "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
           "Magnesium", "Phosphate", "Potassium", "Bilirubin_total",
           "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
STATIC  = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
ALL_FEATURES = VITALS + LABS + STATIC

os.makedirs(OUT_DIR, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────

print("Loading dataset...")
df = pd.read_csv(RAW_PATH)
df = df.drop(columns=["Unnamed: 0"], errors="ignore")
df = df.sort_values(["Patient_ID", "Hour"]).reset_index(drop=True)
print(f"  Rows: {len(df):,}  |  Patients: {df['Patient_ID'].nunique():,}")
print(f"  Sepsis prevalence: {df.groupby('Patient_ID')['SepsisLabel'].max().mean():.2%}")

# ── Missingness report ────────────────────────────────────────────────────────

print("\nMissingness (top 10):")
miss = df[VITALS + LABS].isnull().mean().sort_values(ascending=False).head(10)
for col, pct in miss.items():
    print(f"  {col:<25} {pct:.1%}")

# Save pre-imputation missingness mask (used as features — clinically meaningful)
miss_mask = df[VITALS + LABS].isnull().astype(np.float32)
miss_mask.columns = [f"{c}_miss" for c in miss_mask.columns]

# ── Imputation ────────────────────────────────────────────────────────────────

print("\nImputing missing values...")
global_medians = df[ALL_FEATURES].median()
df[VITALS + LABS] = (
    df.groupby("Patient_ID")[VITALS + LABS]
    .transform(lambda x: x.ffill().bfill())
)
df[ALL_FEATURES] = df[ALL_FEATURES].fillna(global_medians)

# ── Derived features ──────────────────────────────────────────────────────────

print("Engineering derived features...")
df["ShockIndex"]   = df["HR"] / df["SBP"].replace(0, np.nan)
df["PulsePress"]   = df["SBP"] - df["DBP"]
df["RespOxyRatio"] = df["O2Sat"] / df["Resp"].replace(0, np.nan)
df["TempAnomaly"]  = (df["Temp"] - 37.0).abs()
DERIVED = ["ShockIndex", "PulsePress", "RespOxyRatio", "TempAnomaly"]
df[DERIVED] = df[DERIVED].fillna(df[DERIVED].median())

ROLL_COLS = VITALS + DERIVED

# ── Lookahead label ───────────────────────────────────────────────────────────

print(f"Creating {LOOKAHEAD}h lookahead labels...")
onset = (
    df[df["SepsisLabel"] == 1]
    .groupby("Patient_ID")["Hour"]
    .min()
    .rename("OnsetHour")
)
df = df.join(onset, on="Patient_ID")
df["LookaheadLabel"] = 0
has_onset = df["OnsetHour"].notna()
df.loc[has_onset & (df["Hour"] >= df["OnsetHour"] - LOOKAHEAD), "LookaheadLabel"] = 1
df = df.drop(columns=["OnsetHour"])
print(f"  Lookahead label prevalence: {df['LookaheadLabel'].mean():.2%}")

# ── Vectorized rolling features ───────────────────────────────────────────────

print(f"Computing {WINDOW}h rolling features (vectorized)...")

# All rolling ops done on the flat df — groupby+rolling then reset MultiIndex
parts = {"Patient_ID": df["Patient_ID"].values,
         "Hour":       df["Hour"].values,
         "Label":      df["LookaheadLabel"].values}

for col in STATIC:
    parts[col] = df[col].values

grp = df.groupby("Patient_ID", sort=False)

for col in ROLL_COLS:
    s = df[col]
    r = grp[col].rolling(WINDOW, min_periods=1)
    parts[f"{col}_mean"]  = r.mean().reset_index(level=0, drop=True).reindex(df.index).values
    parts[f"{col}_std"]   = r.std().fillna(0).reset_index(level=0, drop=True).reindex(df.index).values
    parts[f"{col}_min"]   = r.min().reset_index(level=0, drop=True).reindex(df.index).values
    parts[f"{col}_max"]   = r.max().reset_index(level=0, drop=True).reindex(df.index).values
    # trend = current - value WINDOW steps ago within patient
    shifted = grp[col].shift(WINDOW - 1).values
    parts[f"{col}_trend"] = np.where(np.isnan(shifted), 0.0, df[col].values - shifted)

# Add rolling missingness rate from pre-imputation mask
miss_mask = miss_mask.reset_index(drop=True)
df_miss = pd.concat([df[["Patient_ID"]], miss_mask], axis=1)
for col in VITALS:
    mcol = f"{col}_miss"
    r_miss = df_miss.groupby("Patient_ID", sort=False)[mcol].rolling(WINDOW, min_periods=1)
    parts[mcol] = r_miss.mean().reset_index(level=0, drop=True).reindex(df.index).values

xgb_df = pd.DataFrame(parts)
xgb_df = xgb_df.fillna(xgb_df.median(numeric_only=True))
print(f"  XGBoost feature matrix: {xgb_df.shape}")

# ── Patient-level splits ──────────────────────────────────────────────────────

print("Splitting patients (70/15/15)...")
all_patients = df["Patient_ID"].unique()
train_pids, temp_pids = train_test_split(all_patients, test_size=0.30, random_state=RANDOM_SEED)
val_pids,   test_pids = train_test_split(temp_pids,    test_size=0.50, random_state=RANDOM_SEED)
splits = {"train": train_pids, "val": val_pids, "test": test_pids}
print(f"  Train: {len(train_pids):,} | Val: {len(val_pids):,} | Test: {len(test_pids):,}")

# ── Save XGBoost CSVs ─────────────────────────────────────────────────────────

xgb_df[xgb_df["Patient_ID"].isin(train_pids)].to_csv(f"{OUT_DIR}/xgb_train.csv", index=False)
xgb_df[xgb_df["Patient_ID"].isin(val_pids)  ].to_csv(f"{OUT_DIR}/xgb_val.csv",   index=False)
xgb_df[xgb_df["Patient_ID"].isin(test_pids) ].to_csv(f"{OUT_DIR}/xgb_test.csv",  index=False)
print(f"Saved XGBoost CSVs → {OUT_DIR}/")

# ── LSTM sequences ────────────────────────────────────────────────────────────

print(f"Building LSTM sequences (max_len={MAX_SEQ})...")
SEQ_FEATURES = VITALS + DERIVED
scaler = StandardScaler()
scaler.fit(df[SEQ_FEATURES].values)

def build_sequences(patient_ids):
    X_list, y_list = [], []
    sub = df[df["Patient_ID"].isin(set(patient_ids))]
    for pid, group in sub.groupby("Patient_ID"):
        group = group.sort_values("Hour")
        vals  = scaler.transform(group[SEQ_FEATURES].values)
        label = int(group["LookaheadLabel"].max())
        if len(vals) >= MAX_SEQ:
            seq = vals[-MAX_SEQ:]
        else:
            pad = np.zeros((MAX_SEQ - len(vals), len(SEQ_FEATURES)))
            seq = np.vstack([pad, vals])
        X_list.append(seq)
        y_list.append(label)
    X = torch.tensor(np.array(X_list), dtype=torch.float32)
    y = torch.tensor(np.array(y_list), dtype=torch.float32)
    return X, y

X_train, y_train = build_sequences(train_pids)
X_val,   y_val   = build_sequences(val_pids)
X_test,  y_test  = build_sequences(test_pids)

torch.save({"X": X_train, "y": y_train}, f"{OUT_DIR}/lstm_train.pt")
torch.save({"X": X_val,   "y": y_val},   f"{OUT_DIR}/lstm_val.pt")
torch.save({"X": X_test,  "y": y_test},  f"{OUT_DIR}/lstm_test.pt")
print(f"Saved LSTM tensors → {OUT_DIR}/")
print(f"  Train: {X_train.shape} | pos={y_train.mean():.2%}")
print(f"  Val:   {X_val.shape}   | pos={y_val.mean():.2%}")
print(f"  Test:  {X_test.shape}  | pos={y_test.mean():.2%}")

# ── Save splits + scaler ──────────────────────────────────────────────────────

with open(f"{OUT_DIR}/patient_splits.pkl", "wb") as f:
    pickle.dump(splits, f)
with open(f"{OUT_DIR}/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print(f"\n✅ Done. Outputs in {OUT_DIR}/")
