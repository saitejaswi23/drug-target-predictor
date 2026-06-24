# Drug-Target Interaction Predictor

A machine learning pipeline to predict drug-target interactions using molecular fingerprints and protein features, trained on ChEMBL bioactivity data.

## Features
- Fetches bioactivity data from ChEMBL API
- Computes Morgan fingerprints using RDKit
- Trains XGBoost classifier to predict active/inactive interactions
- SHAP-based model explainability
- Interactive Streamlit web app for predictions

## Project Structure
drug-target-predictor/

├── app/            # Streamlit web app

├── data/           # Raw and processed datasets

├── models/         # Trained model files

├── notebooks/      # Data pipeline scripts

└── requirements.txt

## Tech Stack
Python, RDKit, XGBoost, SHAP, Streamlit, ChEMBL API, Scikit-learn

## How to Run
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Results
- Model: XGBoost Classifier
- Features: Morgan Fingerprints + Protein Descriptors
- Explainability: SHAP summary plots included
