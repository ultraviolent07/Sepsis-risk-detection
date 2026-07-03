"""
Example FastAPI Application for Sepsis Detection
This is a reference implementation. Adapt to your actual model setup.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime
import pickle
import numpy as np
import json
from typing import List, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Sepsis Detection API",
    description="XGBoost + LSTM ensemble model for early sepsis detection",
    version="1.0.0"
)

# ============ MODELS ============

class PatientData(BaseModel):
    """Patient data for prediction"""
    patient_id: str
    age: int
    gender: str
    heart_rate: float
    respiratory_rate: float
    temperature: float
    systolic_bp: float
    diastolic_bp: float
    wbc: float
    lactate: float
    creatinine: float
    timestamp: Optional[str] = None

class PredictionResponse(BaseModel):
    """API response format"""
    patient_id: str
    xgboost_prediction: float
    lstm_prediction: float
    ensemble_prediction: float
    confidence: float
    risk_level: str
    timestamp: str

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    models_loaded: bool
    timestamp: str

# ============ GLOBAL STATE ============

# Load models (implement based on your setup)
XGBOOST_MODEL = None
LSTM_MODEL = None
MODELS_LOADED = False
PREDICTION_HISTORY = []

def load_models():
    """Load pre-trained models"""
    global XGBOOST_MODEL, LSTM_MODEL, MODELS_LOADED
    try:
        # Example: Load XGBoost model
        # import xgboost as xgb
        # XGBOOST_MODEL = xgb.Booster()
        # XGBOOST_MODEL.load_model('/app/models/xgboost_model.pkl')
        
        # Example: Load LSTM model
        # from tensorflow.keras.models import load_model
        # LSTM_MODEL = load_model('/app/models/lstm_model.h5')
        
        logger.info("Models loaded successfully")
        MODELS_LOADED = True
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        MODELS_LOADED = False

def prepare_features(patient_data: PatientData) -> np.ndarray:
    """Convert patient data to feature vector"""
    # Adjust based on your model's expected input features
    features = np.array([
        patient_data.age,
        patient_data.heart_rate,
        patient_data.respiratory_rate,
        patient_data.temperature,
        patient_data.systolic_bp,
        patient_data.diastolic_bp,
        patient_data.wbc,
        patient_data.lactate,
        patient_data.creatinine,
        1 if patient_data.gender == "Male" else 0
    ]).reshape(1, -1)
    
    return features

def predict_xgboost(features: np.ndarray) -> float:
    """XGBoost prediction"""
    if XGBOOST_MODEL is None:
        return 0.5  # Fallback value
    try:
        # Implement based on your model
        # prediction = XGBOOST_MODEL.predict(features)[0]
        prediction = 0.3  # Placeholder
        return float(prediction)
    except Exception as e:
        logger.error(f"XGBoost prediction error: {str(e)}")
        return 0.5

def predict_lstm(features: np.ndarray) -> float:
    """LSTM prediction"""
    if LSTM_MODEL is None:
        return 0.5  # Fallback value
    try:
        # Reshape for LSTM if needed
        # prediction = LSTM_MODEL.predict(features)[0][0]
        prediction = 0.35  # Placeholder
        return float(prediction)
    except Exception as e:
        logger.error(f"LSTM prediction error: {str(e)}")
        return 0.5

def ensemble_prediction(xgb_pred: float, lstm_pred: float) -> tuple:
    """Combine predictions from both models"""
    # Weighted average: 70% XGBoost, 30% LSTM
    ensemble = (0.7 * xgb_pred) + (0.3 * lstm_pred)
    
    # Confidence: higher when both models agree
    agreement = 1 - abs(xgb_pred - lstm_pred)
    confidence = (ensemble * agreement + agreement) / 2
    
    return ensemble, confidence

def get_risk_level(prediction: float) -> str:
    """Classify risk level"""
    if prediction >= 0.7:
        return "HIGH"
    elif prediction >= 0.4:
        return "MEDIUM"
    else:
        return "LOW"

# ============ ENDPOINTS ============

@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    load_models()

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if MODELS_LOADED else "degraded",
        version="1.0.0",
        models_loaded=MODELS_LOADED,
        timestamp=datetime.now().isoformat()
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(patient_data: PatientData):
    """
    Make sepsis prediction for a patient
    
    Parameters:
    - patient_id: Unique patient identifier
    - age: Patient age in years
    - gender: Male or Female
    - heart_rate: Beats per minute
    - respiratory_rate: Breaths per minute
    - temperature: Body temperature in Celsius
    - systolic_bp: Systolic blood pressure in mmHg
    - diastolic_bp: Diastolic blood pressure in mmHg
    - wbc: White blood cell count in 10³/µL
    - lactate: Lactate level in mmol/L
    - creatinine: Serum creatinine in mg/dL
    
    Returns:
    - xgboost_prediction: XGBoost model prediction (0-1)
    - lstm_prediction: LSTM model prediction (0-1)
    - ensemble_prediction: Combined prediction (0-1)
    - confidence: Model confidence score (0-1)
    - risk_level: HIGH, MEDIUM, or LOW
    """
    
    if not MODELS_LOADED:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. System is initializing."
        )
    
    try:
        # Prepare features
        features = prepare_features(patient_data)
        
        # Get predictions from both models
        xgb_pred = predict_xgboost(features)
        lstm_pred = predict_lstm(features)
        
        # Ensemble prediction
        ensemble_pred, confidence = ensemble_prediction(xgb_pred, lstm_pred)
        
        # Determine risk level
        risk_level = get_risk_level(ensemble_pred)
        
        # Create response
        response = PredictionResponse(
            patient_id=patient_data.patient_id,
            xgboost_prediction=round(xgb_pred, 4),
            lstm_prediction=round(lstm_pred, 4),
            ensemble_prediction=round(ensemble_pred, 4),
            confidence=round(confidence, 4),
            risk_level=risk_level,
            timestamp=datetime.now().isoformat()
        )
        
        # Store in history
        PREDICTION_HISTORY.append(response.dict())
        
        # Keep only last 1000 predictions in memory
        if len(PREDICTION_HISTORY) > 1000:
            PREDICTION_HISTORY.pop(0)
        
        logger.info(f"Prediction for {patient_data.patient_id}: {risk_level}")
        
        return response
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@app.get("/history")
async def get_history(limit: int = 10):
    """Get recent prediction history"""
    return PREDICTION_HISTORY[-limit:]

@app.get("/stats")
async def get_statistics():
    """Get prediction statistics"""
    if not PREDICTION_HISTORY:
        return {"message": "No predictions yet"}
    
    predictions = [p["ensemble_prediction"] for p in PREDICTION_HISTORY]
    
    return {
        "total_predictions": len(PREDICTION_HISTORY),
        "high_risk_count": sum(1 for p in predictions if p >= 0.7),
        "medium_risk_count": sum(1 for p in predictions if 0.4 <= p < 0.7),
        "low_risk_count": sum(1 for p in predictions if p < 0.4),
        "average_risk": round(np.mean(predictions), 4),
        "max_risk": round(max(predictions), 4),
        "min_risk": round(min(predictions), 4)
    }

# ============ ERROR HANDLING ============

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return {
        "error": exc.detail,
        "status_code": exc.status_code,
        "timestamp": datetime.now().isoformat()
    }

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler"""
    logger.error(f"Unhandled exception: {str(exc)}")
    return {
        "error": "Internal server error",
        "status_code": 500,
        "timestamp": datetime.now().isoformat()
    }

# ============ ROOT ENDPOINT ============

@app.get("/")
async def root():
    """API information"""
    return {
        "name": "Sepsis Detection API",
        "version": "1.0.0",
        "status": "running",
        "models_loaded": MODELS_LOADED,
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "history": "/history",
            "stats": "/stats",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
