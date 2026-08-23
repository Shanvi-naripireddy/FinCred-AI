import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier

from data_loader import load_credit_data
from feature_engineering import create_features


# --------------------------------------------------
# 1. Load and prepare data
# --------------------------------------------------

print("Loading dataset...")

data = load_credit_data()

data = create_features(data)

print("\nData prepared for training.")
print("Shape:", data.shape)


# --------------------------------------------------
# 2. Separate features and target
# --------------------------------------------------

target = "default_next_month"

X = data.drop(columns=[target])
y = data[target]


# --------------------------------------------------
# 3. Remove demographic variables from
#    the primary decision model
# --------------------------------------------------

audit_columns = [
    "gender",
    "education",
    "marital_status",
    "age"
]

X_model = X.drop(columns=audit_columns)


print("\nFeatures used by the risk model:")
print(X_model.columns.tolist())

print("\nNumber of model features:", X_model.shape[1])


# --------------------------------------------------
# 4. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_model,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 5. Handle class imbalance
# --------------------------------------------------

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nClass distribution:")
print("Non-default:", negative_count)
print("Default:", positive_count)

print(
    f"Scale positive weight: "
    f"{scale_pos_weight:.2f}"
)


# --------------------------------------------------
# 6. Create XGBoost model
# --------------------------------------------------

model = XGBClassifier(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="auc",
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# 7. Train
# --------------------------------------------------

print("\nTraining XGBoost model...")

model.fit(
    X_train,
    y_train
)

print("Training completed!")


# --------------------------------------------------
# 8. Predictions
# --------------------------------------------------

y_probability = model.predict_proba(X_test)[:, 1]

# Default classification threshold
threshold = 0.50

y_prediction = (
    y_probability >= threshold
).astype(int)


# --------------------------------------------------
# 9. Evaluation
# --------------------------------------------------

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

precision = precision_score(
    y_test,
    y_prediction
)

recall = recall_score(
    y_test,
    y_prediction
)

f1 = f1_score(
    y_test,
    y_prediction
)

print("\n========================================")
print("MODEL PERFORMANCE")
print("========================================")

print(f"ROC-AUC   : {roc_auc:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")


# --------------------------------------------------
# 10. Classification report
# --------------------------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_prediction,
        target_names=[
            "No Default",
            "Default"
        ]
    )
)


# --------------------------------------------------
# 11. Confusion matrix
# --------------------------------------------------

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_prediction
    )
)


# --------------------------------------------------
# 12. Save model
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

model_path = "models/credit_risk_xgboost.joblib"

joblib.dump(
    model,
    model_path
)

print("\nModel saved successfully:")
print(model_path)


# --------------------------------------------------
# 13. Save feature names
# --------------------------------------------------

feature_path = "models/model_features.joblib"

joblib.dump(
    list(X_model.columns),
    feature_path
)

print("Feature list saved successfully:")
print(feature_path)