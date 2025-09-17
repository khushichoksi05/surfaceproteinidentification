import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt

def calculate_gravy(seq):
    
    """calculating the gravy score for each protein sequence/     Ignores unknown amino acids (e.g., 'X', 'B', 'Z').

    Returns:
        float: gravy score
    """
    kyte_vals = {
    "A": 1.80, 
    "C": 2.50,
    "D": -3.50,
    "E": -3.50,
    "F": 2.80,
    "G": -0.40,
    "H": -3.20,
    "I": 4.50,
    "K": -3.90,
    "L": 3.80,
    "M": 1.90,
    "N": -3.50,
    "P": -1.60, 
    "Q": -3.50,
    "R": -4.50,
    "S": -0.80,
    "T": -0.70,
    "V": 4.20,
    "W": -0.90,
    "Y": -1.30}

    total = 0
    count = 0
    for aa in seq:
        if aa in kyte_vals:
            total += kyte_vals[aa]
            count += 1
        else:
            continue  # skip unknown/invalid residues
    return total if count > 0 else None

# calculating the gravy score
uniprot_database = pd.read_excel("transmembrane_all.xlsx")
uniprot_database["GRAVY Score"] = uniprot_database["Sequence"].apply(calculate_gravy)
uniprot_database = uniprot_database.drop_duplicates()

# load the traning_data.csv dataset
training_data = pd.read_csv("train_data.csv")
uniprot_database.columns = uniprot_database.columns.str.strip()
training_data.columns = training_data.columns.str.strip()

# Drop rows with invalid GRAVY values
uniprot_database = uniprot_database[uniprot_database['GRAVY Score'] != 'NULL']
uniprot_database = uniprot_database.dropna(subset=['GRAVY Score'])

uniprot_database['GRAVY Score'] = pd.to_numeric(uniprot_database['GRAVY Score'], errors='coerce')
uniprot_database = uniprot_database.dropna(subset=['GRAVY Score'])
# Total Gravy score
gravy_scores = (
    uniprot_database
    .groupby("Protein ID")["GRAVY Score"]
    .mean()
    .dropna()
    .reset_index() 
)
# mean the gravy score
# gravy_scores = (
#     uniprot_database
#     .groupby("Protein ID")["GRAVY Score"]
#     .mean()
#     .dropna()
#     .reset_index() 
# )
# take the last transmembrane Gravy value
# gravy_scores = (
#     uniprot_database
#     .sort_values(['Protein ID', 'Transmembrane Start'])
#     .groupby('Protein ID')
#     .tail(1)
#     .reset_index() 
# )
# largest hydrophobicity value
# gravy_scores = (
#     uniprot_database
#     .sort_values(['Protein ID', 'GRAVY Score'])
#     .groupby('Protein ID')
#     .tail(1)
#     .reset_index() 
# )
# # longest chain
# uniprot_database['Transmembrane Length'] = uniprot_database['Transmembrane End'] - uniprot_database['Transmembrane Start']
# uniprot_database['Transmembrane Length'] = pd.to_numeric(uniprot_database['Transmembrane Length'], errors='coerce')

# gravy_scores = (
#     uniprot_database
#     .sort_values(['Protein ID', 'Transmembrane Length'])
#     .groupby('Protein ID')
#     .tail(1)
#     .reset_index()
# )
# Assuming 'name' in training_data_df corresponds to 'Protein ID'
training_data["name"] = training_data["name"].astype(str).str.strip()
gravy_scores["Protein ID"] = gravy_scores["Protein ID"].astype(str).str.strip()

# Step 4: Merge, keeping all columns from training_data
merged_df = pd.merge(training_data, gravy_scores, left_on="name", right_on="Protein ID", how="left")

# Step 5: Drop 'Protein ID' column from gravy_scores if not needed
merged_df.drop(columns=["Protein ID"], inplace=True)
# Get the index of the 'surface' column
surface_idx = merged_df.columns.get_loc("surface")

# Move 'GRAVY Score' column to just before 'surface'
# First, pop it out, then insert it at the desired position
gravy_col = merged_df.pop("GRAVY Score")
merged_df.insert(surface_idx, "GRAVY Score", gravy_col)
merged_df['GRAVY Score'] = pd.to_numeric(merged_df['GRAVY Score'], errors='coerce')
merged_df = merged_df.dropna(subset=["GRAVY Score"])
merged_df.to_csv("total_absolute.csv")