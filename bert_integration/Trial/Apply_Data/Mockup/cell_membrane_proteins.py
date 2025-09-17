import matplotlib as plt
import numpy as np
import pandas as pd
import os
from non_cytoplasmic import *
from sequence_region import *
from glycosylation_identification import *
from tqdm import tqdm
from hydrophobicity_calculations import *

# this is the list of proteins for which we will be running the program.
protein_file = pd.read_excel("additional_proteins.xlsx")
protein_name = protein_file['Entry']
protein_length = protein_file['Length']
protein_sequence = protein_file['Sequence']
protein_entry = protein_file['Entry Name']
len_noncyto = []
seq_dictionaries = {}
results = []

for num in tqdm(range(len(protein_name)), desc="Processing proteins"):
    values = protein_name[num]
    protein_entry_val = protein_entry[num]
# ##### Function 1: ######
# # Determine the length of the non- cytoplastic region, This would be transmembrane length and the extracelular region
#     length, region, tm_len, ec_len = non_cyto_len(values, protein_length[num])
#     len_noncyto.append(length)
    len_noncyto.append(protein_length[num])

##### Function 2: ######
# in this table we already have the full length and the full sequence of the protein
# give the sequence regions
# now we will find only the transmembrane lengths of the protein using the uniprot api
# now we will find only the extra cellular lengths using the uniprot api. 
# if the extracekkylar not given and only transmembrane alternate such that the first part is extracellular then transmembrane then extra-cellular again... etc
    if len_noncyto[-1] == 0:
        continue
    # seq_dictionaries[values] = all_region_dict(values, region, protein_sequence[num])
    seq_dictionaries[values] = {
        "Transmembrane": [],
        "Extracellular": [protein_sequence[num]],
        "Total Transmembrane": 0,
        "Total Extracellular": protein_sequence[num]
    }

###### Function 3: #######
# N - Glycosylation
# now that the sequences are extracted, now determine the number of times NXST/NXC (except X - being proline (P) is found in the extracellular region - this is what Ill call absolute)
# if none found then absolute value will be zero
    n_glycosylation = n_glyco(seq_dictionaries[values])

###### Function 4: #######
# C- Glycosylation
# now in the extra cellular region find the sequence WxxW
# if none found, the absolute value will be zero
    c_glycosylation = c_glyco(seq_dictionaries[values])

###### Function 5: #######
# Cysteine Residues
# Now determine the number of cysteines in the extra cellular region.
# If none found then zero. 
    cysteines = cysteine_residues(seq_dictionaries[values])

###### Function 6: #######
# Now detemine the number of transmebrane domains. 
    number_tm_domains = 0

###### Function 7: #######
# Now determine the number of NC domains (this is just ectra cellular domains)
    number_ec_domains = 0
    total_nc_domains = number_ec_domains + number_tm_domains

###### Function 8: #######
# now detemrine the hydrophobicity using the gravy score - use all four metrics fro this. 

    gravy = mem_dictionary_gravy(protein_sequence[num])
    
    result_row = {
            "Protein": values,
            "Name": protein_entry_val,
            "Length": protein_length[num],
            "Transmembrane Length": 0,
            "Extracellular Length": 0,
            "Non Cytoplasmic Length": len_noncyto[num],
            "NC Regions": total_nc_domains,
            "TM Regions": number_tm_domains,
            "EC Regions": number_ec_domains,
            "NXST/NXC Sites": n_glycosylation * 0.75,
            "WXXW Sites": c_glycosylation * 0.75,
            "Cysteines": cysteines * 0.75,
            "Total Gravy": gravy.get("Total Gravy", 0) * 0.75,
            "Mean Gravy": gravy.get("Mean Gravy", 0) * 0.75,
            "Last TM Gravy": gravy.get("Last Transmembrane", 0) * 0.75,
            "Max Hydrophobicity": gravy.get("Largest Hydrophobicity", 0) * 0.75,
            "Longest TM Gravy": gravy.get("Longest Chain", 0) * 0.75
        }

    results.append(result_row)

df = pd.DataFrame(results)
df.to_csv("protein_summary_new_membrane_proteins.csv", index=False)
print("Summary written to protein_summary.csv")
