import requests
import numpy as np
import json
import os

# UniProt IDs for our 4 targets
uniprot_ids = {
    "EGFR":   "P00533",
    "VEGFR2": "P35968",
    "BRAF":   "P15056",
    "HER2":   "P04626"
}

def fetch_sequence(uniprot_id):
    """Fetch protein sequence from UniProt API"""
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    response = requests.get(url)
    if response.status_code == 200:
        lines = response.text.strip().split("\n")
        sequence = "".join(lines[1:])
        return sequence
    return None

def compute_aa_composition(sequence):
    """Compute amino acid composition (20 features)"""
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    total = len(sequence)
    composition = []
    for aa in amino_acids:
        freq = sequence.count(aa) / total
        composition.append(round(freq, 4))
    return composition

def compute_physicochemical(sequence):
    """Basic physicochemical properties from sequence"""
    # Molecular weight (approximate)
    mw_table = {
        'A':89,'R':174,'N':132,'D':133,'C':121,'E':147,'Q':146,
        'G':75,'H':155,'I':131,'L':131,'K':146,'M':149,'F':165,
        'P':115,'S':105,'T':119,'W':204,'Y':181,'V':117
    }
    mw = sum(mw_table.get(aa, 110) for aa in sequence) / 1000

    # Isoelectric point approximation
    positive = sequence.count('R') + sequence.count('K') + sequence.count('H')
    negative = sequence.count('D') + sequence.count('E')
    pi = 7.0 + 0.5 * (positive - negative) / len(sequence) * 100

    # GRAVY score (hydrophobicity)
    gravy_table = {
        'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'E':-3.5,
        'Q':-3.5,'G':-0.4,'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,
        'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,
        'Y':-1.3,'V':4.2
    }
    gravy = sum(gravy_table.get(aa, 0) for aa in sequence) / len(sequence)

    # Aromaticity
    aromatic = sequence.count('F') + sequence.count('W') + sequence.count('Y')
    aromaticity = aromatic / len(sequence)

    return [round(mw, 4), round(pi, 4), round(gravy, 4), round(aromaticity, 4)]

# Fetch and compute
print("Fetching protein sequences from UniProt...\n")
protein_data = {}

for name, uid in uniprot_ids.items():
    print(f"Fetching {name} ({uid})...")
    seq = fetch_sequence(uid)
    if seq:
        print(f"  Sequence length: {len(seq)} aa")
        aa_comp = compute_aa_composition(seq)
        physico  = compute_physicochemical(seq)
        features = aa_comp + physico  # 24 features total
        protein_data[name] = {
            "uniprot_id": uid,
            "sequence_length": len(seq),
            "aa_composition": aa_comp,
            "physicochemical": physico,
            "features": features
        }
        print(f"  Features: {len(features)} (20 AA comp + 4 physicochemical)")
    else:
        print(f"  Failed to fetch {name}")

# Save
os.makedirs("../data", exist_ok=True)
with open("../data/protein_features.json", "w") as f:
    json.dump(protein_data, f, indent=2)

print("\n── Protein Feature Summary ─────────────────────────────")
for name, data in protein_data.items():
    print(f"\n{name} ({data['uniprot_id']})")
    print(f"  Length:      {data['sequence_length']} aa")
    print(f"  MW:          {data['physicochemical'][0]} kDa")
    print(f"  pI:          {data['physicochemical'][1]}")
    print(f"  GRAVY:       {data['physicochemical'][2]}")
    print(f"  Aromaticity: {data['physicochemical'][3]}")

print("\nSaved to data/protein_features.json")