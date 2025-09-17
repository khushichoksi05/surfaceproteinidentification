# Type 1 vs Type 2 vs Surface

#in the train data set, the last column says 0 for non-surface, 1 for suface
# now we are going to change this by referencing the uniprot_results_2.csv.
# if it surface is 1, then referecing the uniprot_results_2.csv -> If the third column has 
# multiple tuples in the list then it is type 2 surface. If the third column has only one
# value in the list (only one tupple) then it is type 1. 
# If there is an empty list and it is 1 -> then change it to NULL
# if the surface column says 0 then leave it be. 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ast
import seaborn as sns
from scipy.stats import f_oneway


# Load the datasets
#training_data = pd.read_csv("train1.csv")
training_data = pd.read_csv('last_tm_absolute.csv')
annotation_data = pd.read_excel("uniprot_results_2.xlsx")

# Convert the third column to real Python lists of tuples
annotation_data['transmembrane_regions'] = annotation_data['transmembrane_regions'].apply(
    lambda x: ast.literal_eval(x) if pd.notnull(x) and x.strip() != "" else []
)

# Ensure the ID column is used to match with training_data['name']
annotation_data = annotation_data.set_index('id')

# Iterate over the training data and update surface column
for idx, row in training_data.iterrows():
    surface_val = row['surface']
    
    # If surface is 0, skip
    if pd.to_numeric(surface_val, errors='coerce') == 0:
        continue

    # Get the matching protein name
    protein_name = row['name']
    
    # If not found in annotation data, mark as NULL
    if protein_name not in annotation_data.index:
        training_data.at[idx, 'surface'] = "NULL"
        continue

    # Get transmembrane regions list
    tm_regions = annotation_data.at[protein_name, 'transmembrane_regions']

    # Assign based on number of regions
    if len(tm_regions) == 0:
        training_data.at[idx, 'surface'] = "NULL"
    elif len(tm_regions) == 1:
        training_data.at[idx, 'surface'] = 1  # Type 1
    else:
        training_data.at[idx, 'surface'] = 2  # Type 2
        
training_data = training_data.dropna(subset=["surface"])
# training_data.drop(training_data.columns[0], axis=1, inplace=True)
#Save updated training data
training_data.to_csv("last_tm_absolute.csv", index=False)


# # Ensure 'surface' is numeric
# training_data['surface'] = pd.to_numeric(training_data['surface'], errors='coerce')

# # Drop NULL or NaN values
# df = training_data.dropna(subset=['surface', 'GRAVY Score'])

# # Separate groups
# group_0 = df[df['surface'] == 0]['GRAVY Score']
# group_1 = df[df['surface'] == 1]['GRAVY Score']
# group_2 = df[df['surface'] == 2]['GRAVY Score']

# # Determine global bin range
# min_val = min(group_0.min(), group_1.min(), group_2.min())
# max_val = max(group_0.max(), group_1.max(), group_2.max())
# bins = np.linspace(min_val, max_val, 30)

# # Plot histograms
# plt.figure(figsize=(12, 6))
# sns.histplot(group_0, bins=bins, color='gray', kde=True, label='Non-Surface (0)', stat='density')
# sns.histplot(group_1, bins=bins, color='blue', kde=True, label='Type 1 Surface (1)', stat='density')
# sns.histplot(group_2, bins=bins, color='green', kde=True, label='Type 2 Surface (2)', stat='density')
# plt.title("GRAVY Current Distribution by Surface Type")
# plt.xlabel("Mean GRAVY Current (pA)")
# plt.ylabel("Density")
# plt.legend()
# plt.tight_layout()
# plt.show()

# # === 1. Perform ANOVA ===
# anova_result = f_oneway(group_0, group_1, group_2)
# print(f"ANOVA F-statistic: {anova_result.statistic:.4f}")
# print(f"ANOVA p-value:     {anova_result.pvalue:.4e}")

# # === 2. Optional: Post-hoc pairwise test if ANOVA is significant ===
# if anova_result.pvalue < 0.05:
#     print("\nANOVA is significant (p < 0.05). Consider running Tukey's HSD test for pairwise comparisons.")

# # === 3. Boxplot for Visualization ===
# plt.figure(figsize=(8, 6))
# sns.boxplot(data=df, x='surface', y='GRAVY Score')
# plt.xticks([0, 1, 2], ['Non-Surface (0)', 'Type 1 (1)', 'Type 2 (2)'])
# plt.title("GRAVY Current Distribution by Surface Type")
# plt.ylabel("Mean GRAVY Current (pA)")
# plt.xlabel("Surface Classification")
# plt.tight_layout()
# plt.show()