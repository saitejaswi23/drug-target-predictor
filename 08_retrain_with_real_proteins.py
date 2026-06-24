import numpy as np
import pandas as pd
import pickle
import json
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import os

# Load cleaned data
df = pd.read_csv("../data/cleaned_bioactivity.csv")
print(f"Loaded {len(df)} records")

# Load real protein features from UniProt
with open("../data/protein_features.json", "r") as f:
    protein_data = json.load(f)

print("\nReal protein features loaded:")
for name, data in protein_data.items():
    print(f"  {name}: {len(data['features'])} features "
          f"(seq len: {data['sequence_length']} aa)")

# Drug feature extraction
def compute_drug_features(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=512)
        fp_arr = np.array(fp)
        descriptors = np.array([
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.TPSA(mol),
            Descriptors.RingCount(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
        ])
        return np.concatenate([fp_arr, descriptors])
    except:
        return None

print("\nComputing drug features...")
drug_features = []
valid_indices = []

for idx, row in df.iterrows():
    feat = compute_drug_features(row["canonical_smiles"])
    if feat is not None:
        drug_features.append(feat)
        valid_indices.append(idx)

df = df.loc[valid_indices].reset_index(drop=True)
drug_array = np.array(drug_features)
print(f"Drug features shape: {drug_array.shape}")

# Real protein features
protein_array = np.array([
    protein_data[name]["features"] for name in df["target_name"]
])
print(f"Protein features shape: {protein_array.shape}")

# Combine
X = np.concatenate([drug_array, protein_array], axis=1)
y = df["label"].values
print(f"Final feature matrix: {X.shape}")

# Save updated features
np.save("../data/X_features_v2.npy", X)
np.save("../data/y_labels_v2.npy", y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# SMOTE
print("\nApplying SMOTE...")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print(f"After SMOTE: {X_train_res.shape}")

# Train XGBoost
print("Training XGBoost with real protein features...")
model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)
model.fit(X_train_res, y_train_res)

# Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n── Model Performance (Real Protein Features) ───────────")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save updated model
with open("../models/dti_model_v2.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model saved to models/dti_model_v2.pkl")

# SHAP
print("\nComputing SHAP values...")
X_sample = X_test[:500]
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
plt.tight_layout()
plt.savefig("../data/shap_summary_v2.png", dpi=150, bbox_inches="tight")
plt.close()
print("SHAP plot saved to data/shap_summary_v2.png")