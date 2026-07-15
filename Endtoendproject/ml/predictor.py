"""
Prediction helper — loads saved artefacts and exposes a single predict() call.
"""

import json
from pathlib import Path

import numpy as np
import joblib

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

_model = None
_scaler = None
_encoders = None
_meta = None


def _load():
    global _model, _scaler, _encoders, _meta
    if _model is None:
        _model = joblib.load(MODEL_DIR / "best_model.joblib")
        _scaler = joblib.load(MODEL_DIR / "scaler.joblib")
        _encoders = joblib.load(MODEL_DIR / "label_encoders.joblib")
        _meta = json.loads((MODEL_DIR / "model_meta.json").read_text())


def get_meta() -> dict:
    _load()
    return _meta


CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERICAL_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def _encode_input(data: dict) -> np.ndarray:
    """
    data: dict with raw string / numeric values from the form.
    Returns scaled feature array ready for model.predict_proba().
    """
    _load()
    row = []

    # Categorical
    for col in CATEGORICAL_FEATURES:
        le = _encoders[col]
        val = str(data.get(col, "No"))
        # Handle unseen labels gracefully
        if val in le.classes_:
            row.append(le.transform([val])[0])
        else:
            row.append(0)

    # Numerical
    for col in NUMERICAL_FEATURES:
        row.append(float(data.get(col, 0)))

    X = np.array(row).reshape(1, -1)
    return _scaler.transform(X)


def predict(data: dict) -> dict:
    """
    Returns a dict with keys:
        prediction   – "Yes" / "No"
        probability  – float 0-100 (churn probability %)
        risk_level   – "Low" / "Medium" / "High"
        confidence   – float 0-100
    """
    _load()
    X = _encode_input(data)
    prob = float(_model.predict_proba(X)[0][1])  # P(churn)

    prediction = "Yes" if prob >= 0.5 else "No"

    if prob < 0.35:
        risk_level = "Low"
    elif prob < 0.65:
        risk_level = "Medium"
    else:
        risk_level = "High"

    confidence = prob * 100 if prediction == "Yes" else (1 - prob) * 100

    return {
        "prediction": prediction,
        "probability": round(prob * 100, 2),
        "risk_level": risk_level,
        "confidence": round(confidence, 2),
    }
