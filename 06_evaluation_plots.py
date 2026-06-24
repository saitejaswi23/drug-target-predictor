import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve, auc, precision_recall_curve,
                             average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split

# Load data and model
X = np.load("../data/X_features.npy")
y = np.load("../data/y_labels.npy")

with open("../models/dti_model.pkl", "rb") as f:
    model = pickle.load(f)

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Drug-Target Interaction Predictor — Model Evaluation", 
             fontsize=14, fontweight="bold")

# ── ROC Curve ─────────────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

axes[0].plot(fpr, tpr, color="#2196F3", lw=2,
             label=f"ROC curve (AUC = {roc_auc:.4f})")
axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
axes[0].fill_between(fpr, tpr, alpha=0.1, color="#2196F3")
axes[0].set_xlim([0, 1])
axes[0].set_ylim([0, 1.02])
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curve")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

# ── Precision-Recall Curve ────────────────────────────────────────────────────
precision, recall, _ = precision_recall_curve(y_test, y_prob)
ap = average_precision_score(y_test, y_prob)

axes[1].plot(recall, precision, color="#4CAF50", lw=2,
             label=f"PR curve (AP = {ap:.4f})")
axes[1].fill_between(recall, precision, alpha=0.1, color="#4CAF50")
axes[1].set_xlim([0, 1])
axes[1].set_ylim([0, 1.02])
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curve")
axes[1].legend(loc="lower left")
axes[1].grid(alpha=0.3)

# ── Confusion Matrix ──────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=["Inactive", "Active"])
disp.plot(ax=axes[2], colorbar=False, cmap="Blues")
axes[2].set_title("Confusion Matrix")

plt.tight_layout()
plt.savefig("../data/evaluation_plots.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved to data/evaluation_plots.png")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"Average Precision: {ap:.4f}")