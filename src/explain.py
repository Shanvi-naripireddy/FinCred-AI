import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from data_loader import load_credit_data
from feature_engineering import create_features


# --------------------------------------------------
# 1. Load model
# --------------------------------------------------

print("Loading trained model...")

model = joblib.load(
    "models/credit_risk_xgboost.joblib"
)

feature_names = joblib.load(
    "models/model_features.joblib"
)

print("Model loaded successfully!")


# --------------------------------------------------
# 2. Load and prepare data
# --------------------------------------------------

data = load_credit_data()

data = create_features(data)

X = data[feature_names]

print("\nFeature matrix shape:")
print(X.shape)


# --------------------------------------------------
# 3. Create SHAP explainer
# --------------------------------------------------

print("\nCreating SHAP explainer...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X)

print("SHAP values calculated!")


# --------------------------------------------------
# 4. Global feature importance
# --------------------------------------------------

print("\n========================================")
print("TOP FEATURES")
print("========================================")

importance = pd.DataFrame({
    "feature": feature_names,
    "importance": abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print(
    importance.head(15).to_string(
        index=False
    )
)


# --------------------------------------------------
# 5. Create feature importance chart
# --------------------------------------------------

os.makedirs(
    "models/explanations",
    exist_ok=True
)

plt.figure()

shap.summary_plot(
    shap_values,
    X,
    show=False
)

plt.tight_layout()

plt.savefig(
    "models/explanations/shap_summary.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print(
    "\nSaved:"
    "\nmodels/explanations/shap_summary.png"
)


# --------------------------------------------------
# 6. Explain one customer
# --------------------------------------------------

customer_index = 0

customer = X.iloc[[customer_index]]

customer_shap = shap_values[
    customer_index
]

customer_explanation = pd.DataFrame({
    "feature": feature_names,
    "value": customer.iloc[0].values,
    "impact": customer_shap
})

customer_explanation["absolute_impact"] = (
    customer_explanation["impact"].abs()
)

customer_explanation = (
    customer_explanation
    .sort_values(
        "absolute_impact",
        ascending=False
    )
)

print("\n========================================")
print("CUSTOMER EXPLANATION")
print("========================================")

print(
    customer_explanation
    .head(10)
    .to_string(index=False)
)


# --------------------------------------------------
# 7. Customer prediction
# --------------------------------------------------

probability = model.predict_proba(
    customer
)[0][1]

print("\n========================================")
print("CUSTOMER RISK")
print("========================================")

print(
    f"Probability of Default: "
    f"{probability:.4f}"
)

# Risk score: higher = safer
risk_score = int(
    300 + (1 - probability) * 600
)

print(
    f"Risk Score: {risk_score}"
)


# --------------------------------------------------
# 8. Risk category
# --------------------------------------------------

if probability < 0.20:

    risk_level = "LOW"

elif probability < 0.40:

    risk_level = "MEDIUM"

else:

    risk_level = "HIGH"


print(
    f"Risk Level: {risk_level}"
)