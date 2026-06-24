import pandas as pd
import numpy as np
import os

# Load raw data
df = pd.read_csv("../data/raw_bioactivity.csv")
print(f"Raw records: {len(df)}")

# Step 1: Drop missing values
df = df.dropna(subset=["canonical_smiles", "standard_value"])
print(f"After dropping nulls: {len(df)}")

# Step 2: Keep only nM units
df = df[df["standard_units"] == "nM"]
print(f"After unit filter: {len(df)}")

# Step 3: Convert IC50 to float
df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
df = df.dropna(subset=["standard_value"])

# Step 4: Remove outliers (IC50 between 0.01 and 100000 nM)
df = df[(df["standard_value"] >= 0.01) & (df["standard_value"] <= 100000)]
print(f"After outlier removal: {len(df)}")

# Step 5: Label active/inactive
# IC50 <= 1000 nM = active (1), else inactive (0)
df["label"] = (df["standard_value"] <= 1000).astype(int)
print(f"\nClass distribution:")
print(df["label"].value_counts())
print(f"\nPer target:")
print(df.groupby("target_name")["label"].value_counts())

# Step 6: Remove duplicate SMILES per target
df = df.drop_duplicates(subset=["canonical_smiles", "target_name"])
print(f"\nAfter deduplication: {len(df)}")

# Save
os.makedirs("../data", exist_ok=True)
df.to_csv("../data/cleaned_bioactivity.csv", index=False)
print("\nSaved to data/cleaned_bioactivity.csv")