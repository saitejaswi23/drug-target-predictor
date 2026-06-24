from chembl_webresource_client.new_client import new_client
import pandas as pd
import os

# 4 clinical targets
targets = {
    "EGFR":  "CHEMBL203",
    "VEGFR2": "CHEMBL279",
    "BRAF":  "CHEMBL5145",
    "HER2":  "CHEMBL1824"
}

activity = new_client.activity
os.makedirs("../data", exist_ok=True)

all_data = []

for name, chembl_id in targets.items():
    print(f"Fetching {name}...")
    res = activity.filter(
        target_chembl_id=chembl_id,
        standard_type="IC50",
        relation="=",
        assay_type="B"
    ).only([
        "molecule_chembl_id",
        "canonical_smiles",
        "standard_value",
        "standard_units",
        "target_chembl_id"
    ])
    
    df = pd.DataFrame.from_records(res)
    df["target_name"] = name
    all_data.append(df)
    print(f"{name}: {len(df)} records fetched")

final_df = pd.concat(all_data, ignore_index=True)
final_df.to_csv("../data/raw_bioactivity.csv", index=False)
print(f"\nDone. Total records: {len(final_df)}")
print("Saved to data/raw_bioactivity.csv")