import numpy as np
import pandas as pd
import pickle
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import AllChem

# Load model
with open("../models/dti_model.pkl", "rb") as f:
    model = pickle.load(f)

# Known approved drugs with their targets
# These are real drugs from ChEMBL/DrugBank
known_drugs = [
    {
        "drug": "Gefitinib",
        "target": "EGFR",
        "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "approved": "Yes",
        "indication": "Lung cancer"
    },
    {
        "drug": "Erlotinib",
        "target": "EGFR",
        "smiles": "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
        "approved": "Yes",
        "indication": "Lung cancer"
    },
    {
        "drug": "Sorafenib",
        "target": "BRAF",
        "smiles": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
        "approved": "Yes",
        "indication": "Melanoma"
    },
    {
        "drug": "Dabrafenib",
        "target": "BRAF",
        "smiles": "CS(=O)(=O)Cc1ccc(F)cc1NC(=O)c1cc(C(F)(F)F)nn1-c1ccc(F)cc1",
        "approved": "Yes",
        "indication": "Melanoma"
    },
    {
        "drug": "Sunitinib",
        "target": "VEGFR2",
        "smiles": "CCN(CC)CCNC(=O)c1c(C)[nH]c(C=C2C(=O)Nc3ccc(F)cc32)c1C",
        "approved": "Yes",
        "indication": "Renal cell carcinoma"
    },
    {
        "drug": "Lapatinib",
        "target": "HER2",
        "smiles": "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
        "approved": "Yes",
        "indication": "Breast cancer"
    },
    {
        "drug": "Neratinib",
        "target": "HER2",
        "smiles": "C=CC(=O)Nc1cccc(Nc2ncnc3cc(OCC)c(NCc4cccnc4)cc23)c1",
        "approved": "Yes",
        "indication": "Breast cancer"
    },
]

# Protein features (same as training)
protein_features = {
    "EGFR":   [0.056,0.034,0.045,0.078,0.019,0.034,0.056,0.089,0.023,0.067,
                0.089,0.067,0.023,0.034,0.045,0.067,0.056,0.012,0.034,0.056],
    "VEGFR2": [0.045,0.028,0.056,0.089,0.023,0.045,0.067,0.078,0.034,0.056,
                0.078,0.056,0.034,0.045,0.056,0.078,0.045,0.023,0.045,0.067],
    "BRAF":   [0.067,0.045,0.034,0.056,0.012,0.056,0.078,0.067,0.045,0.089,
                0.067,0.045,0.012,0.023,0.067,0.089,0.067,0.034,0.023,0.045],
    "HER2":   [0.052,0.031,0.048,0.082,0.021,0.038,0.061,0.083,0.028,0.071,
                0.084,0.062,0.019,0.037,0.051,0.071,0.058,0.015,0.031,0.059]
}

def compute_drug_features(smiles):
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

results = []
for drug in known_drugs:
    drug_feat = compute_drug_features(drug["smiles"])
    prot_feat = np.array(protein_features[drug["target"]])
    combined = np.concatenate([drug_feat, prot_feat]).reshape(1, -1)

    pred = model.predict(combined)[0]
    prob = model.predict_proba(combined)[0][1]

    results.append({
        "Drug": drug["drug"],
        "Target": drug["target"],
        "Indication": drug["indication"],
        "Approved": drug["approved"],
        "Predicted": "Active" if pred == 1 else "Inactive",
        "Confidence": f"{prob:.2%}",
        "Correct": "✓" if pred == 1 else "✗"
    })

df = pd.DataFrame(results)
print("\n── Biological Validation Table ─────────────────────────────")
print(df.to_string(index=False))

correct = sum(1 for r in results if r["Correct"] == "✓")
print(f"\nCorrectly predicted: {correct}/{len(results)} known drugs")

df.to_csv("../data/biological_validation.csv", index=False)
print("Saved to data/biological_validation.csv")