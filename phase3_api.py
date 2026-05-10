# ============================================================
# PHASE 3: FastAPI — Fraud Detection + SHAP Explanations
# ============================================================
# This API accepts transaction data, returns a fraud prediction
# AND a SHAP explanation for why that decision was made.
#
# HOW TO RUN:
#   uvicorn phase3_api:app --reload
#
# Then open your browser at:
#   http://127.0.0.1:8000/docs  ← interactive API testing UI
# ============================================================

import joblib
import shap
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# ── Step 1: Load model & feature names on startup ────────────
# These load ONCE when the API starts, not on every request
print("🔍 Loading model...")
model         = joblib.load("fraud_model/model.joblib")
feature_names = joblib.load("fraud_model/feature_names.joblib")
explainer     = shap.TreeExplainer(model)
print("✅ Model and explainer ready!\n")

# ── Step 2: Create the FastAPI app ───────────────────────────
app = FastAPI(
    title="Fraud Detection API with XAI",
    description="""
    ## Fraud Detection API
    This API predicts whether a transaction is fraudulent and explains 
    **why** using SHAP (Explainable AI).
    
    - **POST /predict** → get prediction + SHAP explanation
    - **GET /health**   → check if API is running
    - **GET /features** → see what features the model expects
    """,
    version="1.0.0"
)

# ── Step 3: Define the input data shape ──────────────────────
# Pydantic automatically validates that all fields are present
# and are numbers — it will reject bad input automatically
class Transaction(BaseModel):
    transaction_amount:       float
    transaction_frequency:    float
    account_age_days:         float
    num_failed_attempts:      float
    avg_daily_spend:          float
    distance_from_home_km:    float
    is_foreign_transaction:   float
    time_since_last_txn_hrs:  float
    num_cards_used:           float
    credit_score_normalized:  float

    # Example data shown in the /docs UI
    class Config:
        json_schema_extra = {
            "example": {
                "transaction_amount":      2.747,
                "transaction_frequency":   1.838,
                "account_age_days":        2.764,
                "num_failed_attempts":     0.479,
                "avg_daily_spend":        -1.389,
                "distance_from_home_km":   1.226,
                "is_foreign_transaction":  0.013,
                "time_since_last_txn_hrs": 0.304,
                "num_cards_used":         -6.030,
                "credit_score_normalized": -3.283
            }
        }

# ── Step 4: Health check endpoint ────────────────────────────
@app.get("/health", tags=["Utility"])
def health_check():
    """Check if the API is running correctly."""
    return {
        "status": "healthy",
        "model": "Random Forest Fraud Detector",
        "xai": "SHAP TreeExplainer"
    }

# ── Step 5: Features endpoint ─────────────────────────────────
@app.get("/features", tags=["Utility"])
def get_features():
    """Returns the list of features the model expects."""
    return {
        "features": feature_names,
        "count": len(feature_names)
    }

# ── Step 6: Main prediction endpoint ─────────────────────────
@app.post("/predict", tags=["Prediction"])
def predict(transaction: Transaction):
    """
    Accepts a transaction and returns:
    - **prediction**: FRAUD or LEGIT
    - **fraud_probability**: confidence score (0 to 1)
    - **risk_level**: LOW / MEDIUM / HIGH
    - **shap_explanation**: how much each feature contributed
    - **top_fraud_drivers**: top 3 features pushing toward fraud
    - **top_legit_drivers**: top 3 features pushing toward legit
    """

    # Convert input to a DataFrame (model expects this format)
    input_data = pd.DataFrame([transaction.dict()], columns=feature_names)

    # ── Prediction ────────────────────────────────────────────
    prediction_raw  = model.predict(input_data)[0]          # 0 or 1
    probabilities   = model.predict_proba(input_data)[0]    # [legit_prob, fraud_prob]
    fraud_prob      = float(probabilities[1])
    legit_prob      = float(probabilities[0])

    # Human-readable prediction label
    prediction_label = "FRAUD" if prediction_raw == 1 else "LEGIT"

    # Risk level based on fraud probability
    if fraud_prob >= 0.7:
        risk_level = "HIGH"
    elif fraud_prob >= 0.4:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    # ── SHAP Explanation ──────────────────────────────────────
    shap_values      = explainer.shap_values(input_data)
    fraud_shap       = shap_values[0, :, 1]   # SHAP values for FRAUD class

    # Build a dictionary of feature → SHAP value
    shap_explanation = {
        name: round(float(val), 4)
        for name, val in zip(feature_names, fraud_shap)
    }

    # Sort features by SHAP value
    sorted_shap = sorted(shap_explanation.items(), key=lambda x: x[1], reverse=True)

    # Top 3 features pushing TOWARD fraud (positive SHAP)
    top_fraud_drivers = [
        {"feature": k, "shap_value": v, "impact": "pushes toward FRAUD"}
        for k, v in sorted_shap if v > 0
    ][:3]

    # Top 3 features pushing TOWARD legit (negative SHAP)
    top_legit_drivers = [
        {"feature": k, "shap_value": v, "impact": "pushes toward LEGIT"}
        for k, v in sorted_shap if v < 0
    ][-3:]

    # ── Return full response ───────────────────────────────────
    return {
        "prediction":       prediction_label,
        "fraud_probability": round(fraud_prob, 4),
        "legit_probability": round(legit_prob, 4),
        "risk_level":        risk_level,
        "shap_explanation":  shap_explanation,
        "top_fraud_drivers": top_fraud_drivers,
        "top_legit_drivers": top_legit_drivers,
        "explanation_summary": (
            f"This transaction was classified as {prediction_label} "
            f"with {round(fraud_prob*100, 1)}% fraud probability. "
            f"The strongest fraud signal was '{sorted_shap[0][0]}' "
            f"(SHAP={sorted_shap[0][1]:+.4f})."
        )
    }
