import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import requests
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
# The aim is to separate into different body part groups for the training data (I would want 200 trained positive values for each positive and negative value)

def calculate_gravy(seq):
    """calculating the gravy score for each protein sequence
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
    "Y": -1.30
    }

    total = 0
    count = 0
    for aa in seq:
        if aa in kyte_vals:
            total += kyte_vals[aa]
            count += 1
        else:
            continue
    return total if count > 0 else 0


# Load training data
training_data_file = pd.read_excel("training_files.xlsx")
protein_names = training_data_file["Protein"]
is_surface = training_data_file["Surface"]

# Get list of reference files
files = os.listdir("referencefiles")

# Iterate through reference files
for file_name in tqdm(files, desc="Processing Files"):
    file_path = os.path.join("referencefiles", file_name)
    
    # Load reference file
    reference_file = pd.read_csv(file_path)

    # Create a list to store output rows
    output_rows = []

    # Iterate through training proteins
    for i in tqdm(range(len(protein_names)), desc=f"Processing proteins in {file_name}", leave=False):
        protein = protein_names[i]
        surface_label = is_surface[i]

        match = reference_file[reference_file["Protein"] == protein]

        if not match.empty:
            # Extract necessary columns
            name = match["Name"].values[0] if "Name" in match else np.nan
            nxst = match["NxST_frequency"].values[0] if "NxST_frequency" in match else np.nan
            ncd_cys = match["ncd_cys_frequency"].values[0] if "ncd_cys_frequency" in match else np.nan
            tmd = match["tmd_count"].values[0] if "tmd_count" in match else np.nan
            gravy = match["GRAVY"].values[0] if "GRAVY" in match else np.nan
        else:
            #print(f"{protein} not found in {file_name}")
            ############################################################
            # -------- Could insert API call here if needed ------- #
            ############################################################
            # First get the sequence from uniprot
            base_url = "https://rest.uniprot.org/uniprotkb/"
            headers = {
                "accept": "application/json"
            }
            response = requests.get(base_url + protein, headers=headers)
            if not response.ok:
                print(f"Failed to fetch {protein}: HTTP {response.status_code}")
            # Parse response
            data = response.json()

            # Extract sequence and other features if available
            sequence = data.get("sequence", {}).get("value", "")
            if not sequence:
                print(f"No sequence found for {protein}")
                continue  

            # Extract the protein name
            name = data.get("protein", {}).get("recommendedName", {}).get("fullName", "Unknown")
            # Defaults
            nxst = 0
            ncd_cys = 0
            tmd = 0
            gravy = 0

            # Look for membrane subcellular location
            is_membrane = False
            for comment in data.get("comments", []):
                if comment.get("commentType") == "SUBCELLULAR LOCATION":
                    for loc in comment.get("subcellularLocations", []):
                        location = loc.get("location", {}).get("value", "").lower()
                        if "membrane" in location:
                            is_membrane = True
                            break
                if is_membrane:
                    break

            if is_membrane:
                # Calculate NXST frequency
                abs_n_glyco = 0
                for i in range(len(sequence) - 2):
                    if sequence[i] == 'N' and sequence[i+1] != 'P' and sequence[i+2] in ['S', 'T', 'C']:
                        abs_n_glyco += 1
                nxst = abs_n_glyco / len(sequence) if len(sequence) > 0 else 0

                # Calculate ncd_cys frequency
                cysteines = sequence.count('C')
                ncd_cys = cysteines / len(sequence) if len(sequence) > 0 else 0

                # GRAVY
                gravy = calculate_gravy(sequence)
                
        output_rows.append([protein, name, nxst, ncd_cys, tmd, gravy, surface_label])
            
    # Create output DataFrame
    output_df = pd.DataFrame(output_rows, columns=["Protein", "Name", "NXST Frequency", "ncd_cys_frequency", "tmd count", "GRAVY", "Surface"])

    # Save to CSV
    output_path = os.path.join("outputs", file_name)
    output_df.to_csv(output_path, index=False)