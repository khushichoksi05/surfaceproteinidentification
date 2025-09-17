import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
##Identification of amino acids with sensitive nanoporous MoS2: towards machine learning-based prediction (values below in pA)
def ionic_current(seq):
    
    """calculating the gravy score for each protein sequence

    Returns:
        float: gravy score
    """
    amino_acid = {
    "A": 283.97, 
    "C": 256.68,
    "D": 127.59,
    "E": 49.87,
    "F": 9.91,
    "G": 227.14,
    "H": 113.2,
    "I": 25.11,
    "K": 70.33,
    "L": 32.72,
    "M": -18.21,
    "N": 97.28,
    "P": 19.92, 
    "Q": 58.65,
    "R": 81.86,
    "S": 198.12,
    "T": 175.5,
    "V": 13.02,
    "W": 1.80,
    "Y": 6.11 }

    total = 0
    count = 0
    for aa in seq:
        if aa in amino_acid:
            total += amino_acid[aa]
            count += 1
    return total / count if count > 0 else None

# calculating the gravy score
uniprot_database = pd.read_excel("transmembrane_all.xlsx")
uniprot_database["Ionic Score"] = uniprot_database["Sequence"].apply(ionic_current)
uniprot_database = uniprot_database.drop_duplicates()

# load the traning_data.csv dataset
training_data = pd.read_csv("train_data.csv")
uniprot_database.columns = uniprot_database.columns.str.strip()
training_data.columns = training_data.columns.str.strip()

# Drop rows with invalid GRionic current score values
uniprot_database = uniprot_database[uniprot_database['Ionic Score'] != 'NULL']
uniprot_database = uniprot_database.dropna(subset=['Ionic Score'])

uniprot_database['Ionic Score'] = pd.to_numeric(uniprot_database['Ionic Score'], errors='coerce')
uniprot_database = uniprot_database.dropna(subset=['Ionic Score'])
# mean the ionic current score across all regions in type 2
# ionic_score = (
#     uniprot_database
#     .groupby("Protein ID")["Ionic Score"]
#     .mean()
#     .dropna()
#     .reset_index() 
# )
# take the last transmembrane Ionic value
# ionic_score = (
#     uniprot_database
#     .sort_values(['Protein ID', 'Transmembrane Start'])
#     .groupby('Protein ID')
#     .tail(1)
#     .reset_index() 
# )
# largest Ionic value
# ionic_score = (
#     uniprot_database
#     .sort_values(['Protein ID', 'Ionic Score'])
#     .groupby('Protein ID')
#     .tail(1)
#     .reset_index() 
# )
# longest chain
uniprot_database['Transmembrane Length'] = uniprot_database['Transmembrane End'] - uniprot_database['Transmembrane Start']
uniprot_database['Transmembrane Length'] = pd.to_numeric(uniprot_database['Transmembrane Length'], errors='coerce')

ionic_score = (
    uniprot_database
    .sort_values(['Protein ID', 'Transmembrane Length'])
    .groupby('Protein ID')
    .tail(1)
    .reset_index()
)
# Assuming 'name' in training_data_df corresponds to 'Protein ID'
training_data["name"] = training_data["name"].astype(str).str.strip()
ionic_score["Protein ID"] = ionic_score["Protein ID"].astype(str).str.strip()

# Step 4: Merge, keeping all columns from training_data
merged_df = pd.merge(training_data, ionic_score, left_on="name", right_on="Protein ID", how="left")

# Step 5: Drop 'Protein ID' column from gravy_scores if not needed
merged_df.drop(columns=["Protein ID"], inplace=True)
# Get the index of the 'surface' column
surface_idx = merged_df.columns.get_loc("surface")

# Move 'GRAVY Score' column to just before 'surface'
# First, pop it out, then insert it at the desired position
gravy_col = merged_df.pop("Ionic Score")
merged_df.insert(surface_idx, "Ionic Score", gravy_col)
merged_df['Ionic Score'] = pd.to_numeric(merged_df['Ionic Score'], errors='coerce')
merged_df = merged_df.dropna(subset=["Ionic Score"])
merged_df.to_csv("ionic_largest_chain.csv")