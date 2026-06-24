import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             classification_report, confusion_matrix)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import os
import pickle

# Load features
X = np.load("../data/X_features.npy")
y = np.load("../data/y_labels.npy")
print(f"Loaded X: {X.shape}, y: {y.shape}")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# Fix class imbalance with SMOTE
print("Applying SMOTE...")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print(f"After SMOTE - Train: {X_train_res.shape}")
print(f"Class distribution: {np.bincount(y_train_res)}")

# Train XGBoost
print("\nTraining XGBoost...")
model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42
)
model.fit(X_train_res, y_train_res)

# Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n── Model Performance ──────────────────")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
os.makedirs("../models", exist_ok=True)
with open("../models/dti_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("\nModel saved to models/dti_model.pkl")

# SHAP explanation
print("\nComputing SHAP values (sample of 500)...")
X_sample = X_test[:500]
explainer = shap.Explainer(model, X_sample)
shap_values = explainer(X_sample)

os.makedirs("../data", exist_ok=True)
shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
plt.tight_layout()
plt.savefig("../data/shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("SHAP plot saved to data/shap_summary.png")
