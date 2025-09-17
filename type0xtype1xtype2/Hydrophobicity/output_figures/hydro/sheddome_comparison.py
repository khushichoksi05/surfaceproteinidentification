import numpy as np
import os
import pandas as pd

sheddome_value = pd.read_excel("sheddome_database.xlsx")
extract_sheddome = set(sheddome_value["Sheddome"])
files = os.listdir("false_values")

# Only files (excluding directories)
file_names = [f for f in files if os.path.isfile(os.path.join("false_values", f))]
surface_false_counter = 0
new_surface_counter = 0
mismatch_counter = 0
name_protein = []
for file_val in file_names:
    comparator = pd.read_csv(f"false_values/{file_val}")
    print(f"{file_val[:-4]}\n")
    match = []
    count = 0
    
    for i, val in enumerate(comparator["accession"]):
        surface = comparator.loc[i, "surface"]
        predicted = comparator.loc[i, "predicted"]
        if (surface != 0 and predicted == 0):
            name_protein.append(val)
        
        if val in extract_sheddome:
            match.append(1)
            # Checking number of proteins that are categorised as non surface proteins but are surface proteins
            if (surface != 0 and predicted == 0):
                surface_false_counter += 1
            # new surface proteins identified
            if (surface == 0 and predicted != 0):
                new_surface_counter += 1
            count += 1
            mismatch_counter += 1
        else:
            match.append(0)
    # export to csv
    print(f"{count} out of {len(match)} match with sheddome")
    comparator["Sheddome Match"] = match
    comparator = pd.DataFrame(comparator)
    comparator.to_csv(f"sheddome_updates/{file_val[:-4]}_update.csv")
    
pd.DataFrame(list(set(name_protein))).to_csv("non_surface_mismatch.csv")

print(f"average amounts of mismatches from the uniprot database training set: {mismatch_counter/len(file_names)}")
print(f"average number of proteins that are labeled as non surface but are surface according to uniprot: {surface_false_counter/len(file_names)}")
print(f"average number of proteins that are labeled as surface but are non-surface according to uniprot: {new_surface_counter/len(file_names)}")