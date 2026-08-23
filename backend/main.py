import sys
from pathlib import Path

import joblib
import pandas as pd
import shap

from fastapi import FastAPI
from pydantic import BaseModel


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.append(
    str(PROJECT_ROOT / "src")
)

from feature_engineering import create_features


# --------------------------------------------------
# Load model
# --------------------------------------------------

MODEL_PATH = (
    PROJECT_ROOT /
    "models" /
    "credit_risk_xgboost.joblib"
)

FEATURE_PATH = (
    PROJECT_ROOT /
    "models" /
    "model_features.joblib"
)

model = joblib.load(MODEL_PATH)

feature_names = joblib.load(
    FEATURE_PATH
)

explainer = shap.TreeExplainer(model)


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="FinCred AI",
    description=(
        "AI-powered dynamic credit risk "
        "assessment API"
    ),
    version="1.0.0"
)


# --------------------------------------------------
# Request model
# --------------------------------------------------

class CreditApplication(BaseModel):

    credit_limit: float

    repay_status_sep: float
    repay_status_aug: float
    repay_status_jul: float
    repay_status_jun: float
    repay_status_may: float
    repay_status_apr: float

    bill_sep: float
    bill_aug: float
    bill_jul: float
    bill_jun: float
    bill_may: float
    bill_apr: float

    payment_sep: float
    payment_aug: float
    payment_jul: float
    payment_jun: float
    payment_may: float
    payment_apr: float


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/api/v1/health")
def health():

    return {
        "status": "healthy",
        "model": "XGBoost",
        "model_version": "1.0"
    }


# --------------------------------------------------
# Risk assessment
# --------------------------------------------------

@app.post("/api/v1/assessment")
def assess_credit_risk(
    application: CreditApplication
):

    # Convert request to DataFrame

    input_data = pd.DataFrame(
        [application.model_dump()]
    )

    # Generate engineered features

    engineered_data = create_features(
        input_data
    )

    # Keep only model features

    X = engineered_data[
        feature_names
    ]

    # Predict probability

    probability = float(
        model.predict_proba(X)[0][1]
    )

    # Risk score

    risk_score = int(
        300 +
        (1 - probability) * 600
    )

    # Risk level

    if probability < 0.20:

        risk_level = "LOW"

    elif probability < 0.40:

        risk_level = "MEDIUM"

    else:

        risk_level = "HIGH"

    # Recommendation

    if probability < 0.20:

        recommendation = "APPROVE"

    elif probability < 0.40:

        recommendation = "MANUAL_REVIEW"

    else:

        recommendation = "HIGH_RISK_REVIEW"

    # --------------------------------------------------
    # SHAP explanation
    # --------------------------------------------------

    shap_values = explainer.shap_values(X)

    customer_shap = shap_values[0]

    explanations = []

    for feature, value, impact in zip(
        feature_names,
        X.iloc[0].values,
        customer_shap
    ):

        explanations.append({
            "feature": feature,
            "value": float(value),
            "impact": float(impact)
        })

    explanations.sort(
        key=lambda item: abs(item["impact"]),
        reverse=True
    )

    top_explanations = explanations[:8]

    return {
        "risk_score": risk_score,
        "probability_of_default": round(
            probability,
            4
        ),
        "risk_level": risk_level,
        "recommendation": recommendation,
        "top_factors": top_explanations
    }

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://fincred-ai-1.onrender.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)