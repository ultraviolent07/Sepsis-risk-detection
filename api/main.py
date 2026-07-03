"""
api/main.py — Sepsis Early Warning System
Ensemble FastAPI service: XGBoost + BiLSTM
"""

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import uvicorn

# ── Model definition (must match train_lstm.py) ───────────────────────────────

class AttentionLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size * 2, 1)

    def forward(self, lstm_out):
        scores  = self.attn(lstm_out).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = (lstm_out * weights.unsqueeze(-1)).sum(dim=1)
        return context, weights

class SepsisLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True, bidirectional=True,
        )
        self.attention  = AttentionLayer(hidden_size)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        context, attn_weights = self.attention(lstm_out)
        context = self.dropout(context)
        logits  = self.classifier(context).squeeze(-1)
        return logits, attn_weights

# ── Load models at startup ────────────────────────────────────────────────────

MODEL_DIR = "models"
DEVICE    = torch.device("cpu")  # CPU for inference in Docker

print("Loading XGBoost model...")
xgb_model = xgb.Booster()
xgb_model.load_model(f"{MODEL_DIR}/xgb_model.json")

with open(f"{MODEL_DIR}/xgb_artifacts.pkl", "rb") as f:
    xgb_artifacts = pickle.load(f)

XGB_FEATURE_COLS = xgb_artifacts["feature_cols"]
XGB_THRESHOLD    = xgb_artifacts["threshold_90"]

print("Loading LSTM model...")
with open(f"{MODEL_DIR}/lstm_artifacts.pkl", "rb") as f:
    lstm_artifacts = pickle.load(f)

with open(f"{MODEL_DIR}/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

lstm_model = SepsisLSTM(
    input_size  = lstm_artifacts["input_size"],
    hidden_size = lstm_artifacts["hidden_size"],
    num_layers  = lstm_artifacts["num_layers"],
    dropout     = lstm_artifacts["dropout"],
).to(DEVICE)
lstm_model.load_state_dict(
    torch.load(f"{MODEL_DIR}/lstm_best.pt", map_location=DEVICE, weights_only=True)
)
lstm_model.eval()
print("Models loaded successfully.")

# ── Pydantic schemas ──────────────────────────────────────────────────────────

class HourlyReading(BaseModel):
    HR:     Optional[float] = None
    O2Sat:  Optional[float] = None
    Temp:   Optional[float] = None
    SBP:    Optional[float] = None
    MAP:    Optional[float] = None
    DBP:    Optional[float] = None
    Resp:   Optional[float] = None
    ShockIndex:   Optional[float] = None
    PulsePress:   Optional[float] = None
    RespOxyRatio: Optional[float] = None
    TempAnomaly:  Optional[float] = None

class PatientInput(BaseModel):
    patient_id: Optional[str] = "unknown"
    age:        float = Field(..., ge=0, le=120)
    gender:     int   = Field(..., ge=0, le=1)
    unit1:      Optional[float] = 0.0
    unit2:      Optional[float] = 0.0
    hourly_readings: List[HourlyReading] = Field(
        ..., min_length=1, max_length=48,
        description="Up to 48 hourly ICU readings, ordered oldest to newest"
    )

class RiskFactor(BaseModel):
    feature:      str
    contribution: float
    direction:    str   # "increases_risk" or "decreases_risk"

class PredictionResponse(BaseModel):
    patient_id:     str
    risk_score:     float
    risk_level:     str        # LOW / MEDIUM / HIGH / CRITICAL
    xgb_score:      float
    lstm_score:     float
    top_factors:    List[RiskFactor]
    hours_of_data:  int
    message:        str

# ── Feature engineering helpers ───────────────────────────────────────────────

VITALS  = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
DERIVED = ["ShockIndex", "PulsePress", "RespOxyRatio", "TempAnomaly"]
STATIC  = ["Age", "Gender", "Unit1", "Unit2"]
SEQ_FEATURES = VITALS + DERIVED

def readings_to_arrays(readings: List[HourlyReading], age, gender, unit1, unit2):
    """Convert hourly readings to numpy arrays for both models."""
    n = len(readings)
    raw = np.zeros((n, len(SEQ_FEATURES)))

    for i, r in enumerate(readings):
        row = [r.HR, r.O2Sat, r.Temp, r.SBP, r.MAP, r.DBP, r.Resp,
               r.ShockIndex, r.PulsePress, r.RespOxyRatio, r.TempAnomaly]
        # Fill derived features if not provided
        hr   = r.HR   or 80.0
        sbp  = r.SBP  or 120.0
        dbp  = r.DBP  or 80.0
        resp = r.Resp or 16.0
        o2   = r.O2Sat or 98.0
        temp = r.Temp  or 37.0

        row[7]  = row[7]  if row[7]  is not None else hr / max(sbp, 1)
        row[8]  = row[8]  if row[8]  is not None else sbp - dbp
        row[9]  = row[9]  if row[9]  is not None else o2 / max(resp, 1)
        row[10] = row[10] if row[10] is not None else abs(temp - 37.0)

        # Replace None with column median defaults
        defaults = [80, 98, 37, 120, 80, 80, 16, 0.67, 40, 6.1, 0.0]
        raw[i] = [v if v is not None else defaults[j] for j, v in enumerate(row)]

    return raw

def build_xgb_features(raw: np.ndarray, age, gender, unit1, unit2) -> dict:
    """Aggregate raw sequence into patient-level XGBoost features."""
    feat = {}
    col_names = SEQ_FEATURES
    for j, col in enumerate(col_names):
        vals = raw[:, j]
        feat[f"{col}_mean_pmean"] = vals.mean()
        feat[f"{col}_mean_pmax"]  = vals.mean()   # approximation
        feat[f"{col}_max_pmax"]   = vals.max()
        feat[f"{col}_min_pmin"]   = vals.min()
        feat[f"{col}_std_pstd"]   = vals.std()
        feat[f"{col}_miss_pmean"] = 0.0

    feat["Age"]    = age
    feat["Gender"] = gender
    feat["Unit1"]  = unit1
    feat["Unit2"]  = unit2

    # Build vector aligned to XGB_FEATURE_COLS
    vec = []
    for col in XGB_FEATURE_COLS:
        vec.append(feat.get(col, 0.0))
    return np.array(vec, dtype=np.float32)

def build_lstm_tensor(raw: np.ndarray) -> torch.Tensor:
    """Pad/truncate sequence and scale for LSTM."""
    MAX_SEQ = 48
    scaled  = scaler.transform(raw)
    if len(scaled) >= MAX_SEQ:
        seq = scaled[-MAX_SEQ:]
    else:
        pad = np.zeros((MAX_SEQ - len(scaled), scaled.shape[1]))
        seq = np.vstack([pad, scaled])
    return torch.tensor(seq, dtype=torch.float32).unsqueeze(0)  # [1, 48, 11]

def risk_level(score: float) -> str:
    if score < 0.2:  return "LOW"
    if score < 0.4:  return "MEDIUM"
    if score < 0.65: return "HIGH"
    return "CRITICAL"

def risk_message(level: str, score: float) -> str:
    msgs = {
        "LOW":      "Patient shows low sepsis risk. Continue routine monitoring.",
        "MEDIUM":   "Moderate sepsis risk detected. Increase monitoring frequency.",
        "HIGH":     "High sepsis risk. Consider clinical assessment and labs.",
        "CRITICAL": "Critical sepsis risk. Immediate clinical evaluation recommended.",
    }
    return msgs[level]

# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Sepsis Early Warning API",
    description="Ensemble XGBoost + BiLSTM model for ICU sepsis prediction",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "models": ["xgboost", "lstm"]}

@app.get("/model-info")
def model_info():
    return {
        "xgboost": {
            "auroc": xgb_artifacts.get("auroc"),
            "auprc": xgb_artifacts.get("auprc"),
            "threshold_90sens": XGB_THRESHOLD,
            "n_features": len(XGB_FEATURE_COLS),
        },
        "lstm": {
            "auroc": lstm_artifacts.get("auroc"),
            "auprc": lstm_artifacts.get("auprc"),
            "hidden_size": lstm_artifacts["hidden_size"],
            "sequence_length": 48,
        },
        "ensemble_weights": {"xgboost": 0.6, "lstm": 0.4},
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput):
    try:
        raw = readings_to_arrays(
            patient.hourly_readings,
            patient.age, patient.gender,
            patient.unit1 or 0.0, patient.unit2 or 0.0
        )

        # XGBoost prediction
        xgb_vec  = build_xgb_features(raw, patient.age, patient.gender,
                                       patient.unit1 or 0.0, patient.unit2 or 0.0)
        dmat     = xgb.DMatrix(xgb_vec.reshape(1, -1), feature_names=XGB_FEATURE_COLS)
        xgb_prob = float(xgb_model.predict(dmat)[0])

        # LSTM prediction
        lstm_tensor = build_lstm_tensor(raw).to(DEVICE)
        with torch.no_grad():
            logits, attn_weights = lstm_model(lstm_tensor)
            lstm_prob = float(torch.sigmoid(logits).item())

        # Ensemble
        ensemble_score = 0.6 * xgb_prob + 0.4 * lstm_prob
        level   = risk_level(ensemble_score)
        message = risk_message(level, ensemble_score)

        # Top SHAP-style factors from XGBoost feature importances
        # Use stored top features from training as proxy
        top_features = xgb_artifacts.get("top_features", [])[:3]
        factors = [
            RiskFactor(
                feature=f[0],
                contribution=round(float(f[1]), 4),
                direction="increases_risk" if f[1] > 0 else "decreases_risk"
            )
            for f in top_features
        ]

        return PredictionResponse(
            patient_id    = patient.patient_id or "unknown",
            risk_score    = round(ensemble_score, 4),
            risk_level    = level,
            xgb_score     = round(xgb_prob, 4),
            lstm_score    = round(lstm_prob, 4),
            top_factors   = factors,
            hours_of_data = len(patient.hourly_readings),
            message       = message,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
