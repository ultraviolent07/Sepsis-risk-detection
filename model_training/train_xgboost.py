"""
train_xgboost.py — Sepsis Early Warning System
Patient-level aggregation: one feature vector per patient
"""

import os
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import optuna
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             classification_report, confusion_matrix,
                             roc_curve)

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR  = "data/processed"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

EXCLUDE_COLS = ["Patient_ID", "Hour", "Label", "HospAdmTime", "LOS"]
N_TRIALS     = 40
EARLY_STOP   = 50

# ── Load + aggregate to patient level ────────────────────────────────────────

print("Loading and aggregating to patient level...")

def load_and_aggregate(path):
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    stat_cols    = [c for c in feature_cols if c not in ["Gender", "Unit1", "Unit2", "Age"]]
    static_cols  = [c for c in ["Age", "Gender", "Unit1", "Unit2"] if c in df.columns]

    grp = df.groupby("Patient_ID")

    # Label: 1 if patient ever develops sepsis
    labels = grp["Label"].max().rename("Label")

    # For each rolling feature: take mean, max, min across all hours
    # This captures "worst point" and "average burden" over the stay
    agg_mean = grp[stat_cols].mean().add_suffix("_pmean")
    agg_max  = grp[stat_cols].max().add_suffix("_pmax")
    agg_min  = grp[stat_cols].min().add_suffix("_pmin")
    agg_std  = grp[stat_cols].std().fillna(0).add_suffix("_pstd")

    # Static features (take first value — same for all rows per patient)
    agg_static = grp[static_cols].first() if static_cols else pd.DataFrame()

    # ICU length of stay (number of hours)
    los = grp["Hour"].max().rename("LOS")

    patient_df = pd.concat([labels, agg_mean, agg_max, agg_min, agg_std,
                            agg_static, los], axis=1).reset_index()
    return patient_df

train_df = load_and_aggregate(f"{DATA_DIR}/xgb_train.csv")
val_df   = load_and_aggregate(f"{DATA_DIR}/xgb_val.csv")
test_df  = load_and_aggregate(f"{DATA_DIR}/xgb_test.csv")

print(f"  Train patients: {len(train_df):,} | Sepsis rate: {train_df['Label'].mean():.2%}")
print(f"  Val patients:   {len(val_df):,}   | Sepsis rate: {val_df['Label'].mean():.2%}")
print(f"  Test patients:  {len(test_df):,}  | Sepsis rate: {test_df['Label'].mean():.2%}")

FEATURE_COLS = [c for c in train_df.columns if c not in ["Patient_ID", "Label"]]
print(f"  Features: {len(FEATURE_COLS)}")

X_train, y_train = train_df[FEATURE_COLS].values, train_df["Label"].values
X_val,   y_val   = val_df[FEATURE_COLS].values,   val_df["Label"].values
X_test,  y_test  = test_df[FEATURE_COLS].values,  test_df["Label"].values

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
scale_pos_weight = neg / pos
print(f"  scale_pos_weight: {scale_pos_weight:.1f}")

dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=FEATURE_COLS)
dval   = xgb.DMatrix(X_val,   label=y_val,   feature_names=FEATURE_COLS)
dtest  = xgb.DMatrix(X_test,  label=y_test,  feature_names=FEATURE_COLS)

# ── Optuna ────────────────────────────────────────────────────────────────────

print(f"\nRunning Optuna ({N_TRIALS} trials)...")

def objective(trial):
    params = {
        "objective":        "binary:logistic",
        "eval_metric":      "aucpr",        # optimize AUPRC — better for imbalance
        "scale_pos_weight": scale_pos_weight,
        "verbosity":        0,
        "seed":             42,
        "max_depth":        trial.suggest_int("max_depth", 3, 8),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators":     trial.suggest_int("n_estimators", 100, 800),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "gamma":            trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }
    n_est = params.pop("n_estimators")
    model = xgb.train(
        params, dtrain,
        num_boost_round=n_est,
        evals=[(dval, "val")],
        early_stopping_rounds=EARLY_STOP,
        verbose_eval=False,
    )
    preds = model.predict(dval)
    return roc_auc_score(y_val, preds)

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

best_params = study.best_params
best_params.update({
    "objective":        "binary:logistic",
    "eval_metric":      "aucpr",
    "scale_pos_weight": scale_pos_weight,
    "verbosity":        0,
    "seed":             42,
})
n_est = best_params.pop("n_estimators")
print(f"  Best AUROC (val): {study.best_value:.4f}")

# ── Final training ────────────────────────────────────────────────────────────

print("\nTraining final model...")
final_model = xgb.train(
    best_params, dtrain,
    num_boost_round=n_est,
    evals=[(dtrain, "train"), (dval, "val")],
    early_stopping_rounds=EARLY_STOP,
    verbose_eval=50,
)

# ── Evaluation ────────────────────────────────────────────────────────────────

print("\n── Test Set Evaluation ─────────────────────────────────────")
test_probs = final_model.predict(dtest)

auroc = roc_auc_score(y_test, test_probs)
auprc = average_precision_score(y_test, test_probs)
print(f"  AUROC:  {auroc:.4f}")
print(f"  AUPRC:  {auprc:.4f}")

fpr, tpr, thresholds = roc_curve(y_test, test_probs)
idx       = np.argmin(np.abs(tpr - 0.90))
thresh_90 = thresholds[idx]
spec_90   = 1 - fpr[idx]
print(f"\n  At 90% sensitivity → threshold={thresh_90:.3f}, specificity={spec_90:.3f}")

y_pred = (test_probs >= thresh_90).astype(int)
print(f"\n{classification_report(y_test, y_pred, target_names=['No Sepsis','Sepsis'])}")
print(f"  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

# ── SHAP ─────────────────────────────────────────────────────────────────────

print("\nComputing SHAP values...")
explainer = shap.TreeExplainer(final_model)
shap_vals = explainer.shap_values(dtest)

plt.figure()
shap.summary_plot(shap_vals, X_test, feature_names=FEATURE_COLS,
                  max_display=20, show=False)
plt.tight_layout()
plt.savefig(f"{MODEL_DIR}/shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

mean_shap    = np.abs(shap_vals).mean(axis=0)
top_features = sorted(zip(FEATURE_COLS, mean_shap), key=lambda x: x[1], reverse=True)[:15]
print("\n  Top 15 features:")
for feat, val in top_features:
    print(f"    {feat:<35} {val:.4f}")

# ── Save ─────────────────────────────────────────────────────────────────────

final_model.save_model(f"{MODEL_DIR}/xgb_model.json")
artifacts = {
    "feature_cols":      FEATURE_COLS,
    "threshold_90":      float(thresh_90),
    "scale_pos_weight":  scale_pos_weight,
    "best_params":       best_params,
    "auroc":             auroc,
    "auprc":             auprc,
    "top_features":      top_features[:10],
}
with open(f"{MODEL_DIR}/xgb_artifacts.pkl", "wb") as f:
    pickle.dump(artifacts, f)

print(f"\n✅ Done.")
print(f"   models/xgb_model.json    — model")
print(f"   models/xgb_artifacts.pkl — metadata + threshold")
print(f"   models/shap_summary.png  — SHAP plot")
