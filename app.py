import streamlit as st
import numpy as np
import pickle
import json
import shap
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
from rdkit.Chem import Draw
import pandas as pd

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Drug-Target Interaction Predictor",
    page_icon="💊",
    layout="wide"
)

# ── Load model and protein features ──────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("../models/dti_model_v2.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_protein_features():
    with open("../data/protein_features.json", "r") as f:
        return json.load(f)

model = load_model()
protein_data = load_protein_features()

target_options = {
    "EGFR (Lung cancer)":    "EGFR",
    "VEGFR2 (Angiogenesis)": "VEGFR2",
    "BRAF (Melanoma)":       "BRAF",
    "HER2 (Breast cancer)":  "HER2"
}

# ── Drug feature extraction ───────────────────────────────────────────────────
def compute_drug_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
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
    return np.concatenate([fp_arr, descriptors]), mol

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("💊 Drug-Target Interaction Predictor")
st.markdown("Predict whether a drug molecule will interact with a clinical target protein.")
st.markdown("**Protein features fetched live from UniProt API** — real amino acid composition + physicochemical descriptors.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Input")
    target_label = st.selectbox("Select target protein:", list(target_options.keys()))
    target_key = target_options[target_label]

    # Show real protein info
    pdata = protein_data[target_key]
    st.info(f"**{target_key}** | UniProt: {pdata['uniprot_id']} | "
            f"Length: {pdata['sequence_length']} aa | "
            f"MW: {pdata['physicochemical'][0]} kDa | "
            f"pI: {pdata['physicochemical'][1]}")

    example_smiles = {
        "Gefitinib":  "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "Erlotinib":  "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
        "Sorafenib":  "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
        "Lapatinib":  "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
        "Custom":     ""
    }
    example = st.selectbox("Load example drug:", list(example_smiles.keys()))
    smiles_input = st.text_area(
        "SMILES string:",
        value=example_smiles[example],
        height=100
    )
    predict_btn = st.button("🔬 Predict Interaction", type="primary")

with col2:
    st.subheader("Molecule Structure")
    if smiles_input:
        mol = Chem.MolFromSmiles(smiles_input)
        if mol:
            img = Draw.MolToImage(mol, size=(300, 250))
            st.image(img, caption="Input molecule structure")
        else:
            st.error("Invalid SMILES string")

# ── Prediction ────────────────────────────────────────────────────────────────
if predict_btn and smiles_input:
    drug_feat, mol = compute_drug_features(smiles_input)
    if drug_feat is None:
        st.error("Could not parse SMILES. Please check the input.")
    else:
        prot_feat = np.array(protein_data[target_key]["features"])
        combined = np.concatenate([drug_feat, prot_feat]).reshape(1, -1)

        pred = model.predict(combined)[0]
        prob = model.predict_proba(combined)[0][1]

        st.divider()
        st.subheader("Prediction Result")

        r1, r2, r3 = st.columns(3)
        with r1:
            if pred == 1:
                st.success("✅ ACTIVE")
            else:
                st.error("❌ INACTIVE")
        with r2:
            st.metric("Confidence", f"{prob:.2%}")
        with r3:
            st.metric("Target", target_key)

        # Protein info
        st.subheader("Protein Features Used")
        pc = pdata["physicochemical"]
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Sequence length", f"{pdata['sequence_length']} aa")
        p2.metric("Molecular weight", f"{pc[0]} kDa")
        p3.metric("Isoelectric point", f"{pc[1]}")
        p4.metric("GRAVY score", f"{pc[2]}")

        # Molecular descriptors
        st.subheader("Drug Molecular Descriptors")
        desc_names = ["MolWt","LogP","H-Donors","H-Acceptors",
                      "TPSA","Rings","RotBonds","AromaticRings"]
        desc_vals = drug_feat[512:520]
        desc_df = pd.DataFrame({"Descriptor": desc_names, "Value": desc_vals})
        st.dataframe(desc_df, use_container_width=True)

# ── Biological validation ─────────────────────────────────────────────────────
st.divider()
st.subheader("📋 Biological Validation — Known Approved Drugs")
val_df = pd.read_csv("../data/biological_validation.csv")
st.dataframe(val_df, use_container_width=True)

# ── SHAP ──────────────────────────────────────────────────────────────────────
st.divider()
st.subheader("🔍 SHAP Feature Importance")
st.image("../data/shap_summary_v2.png",
         caption="Top 20 features driving predictions")

# ── Evaluation plots ──────────────────────────────────────────────────────────
st.divider()
st.subheader("📈 Model Evaluation")
st.image("../data/evaluation_plots.png",
         caption="ROC Curve | Precision-Recall | Confusion Matrix")