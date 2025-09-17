import numpy as np
import pandas as pd


protein_file = open("surface_database.csv", "r")
protein_data = pd.read_csv(protein_file)
protein_file.close()

def find_common_proteins(column_name_comparator, main_column_name = "Surfy", protein_data = protein_data):
    """
    Function to find common proteins in the protein data.
    """
    # comparing the colulm called surfy and the column called enrichment data
    main_column_name_val = protein_data[f"{main_column_name}_uniprot"]
    column_name_comparator_val = protein_data[f"{column_name_comparator}_uniprot"]
    # find the unique number of proteins from the column_name_comparator
    unique_proteins_comparator = set(column_name_comparator_val)
    print(f"Unique {column_name_comparator} proteins:", len(unique_proteins_comparator))
    print("______________________")
    # find the common values in both columns
    common_proteins = set(main_column_name_val).intersection(set(column_name_comparator_val))
    # convert to a numpy array
    common_proteins = np.array(list(common_proteins))
    # print(f"Common surfy and {column_name_comparator} as numpy array:", common_proteins)
    # add a headers to the numpy array
    # save the common surfy and enrichment data to a file csv
    return common_proteins

# delete every second column
protein_data = protein_data.iloc[:, ::2]
# find the total number of unique proteins (cumulative across all columns)
unique_proteins = set()
for col in protein_data.columns:
    unique_proteins.update(set(protein_data[col]))
# convert to a list and sort it
unique_proteins = np.array(list(unique_proteins))
print("Total Number of Unique proteins:", len(unique_proteins))

# find the total number of unique proteins from the last 5 columns
last_five_columns = protein_data.iloc[:, -5:]
unique_proteins_last_five = set()
for col in last_five_columns.columns:
    unique_proteins_last_five.update(set(last_five_columns[col]))
# convert to a list and sort it
unique_proteins_last_five = np.array(list(unique_proteins_last_five))
print("Total Number of Unique proteins from the last 5 columns:", len(unique_proteins_last_five))

# find the common values in all the columns
common_proteins = set(protein_data.iloc[:, 0])
for col in protein_data.columns[1:]:
    common_proteins.intersection_update(set(protein_data[col]))
# convert to a list and sort it
common_proteins = sorted(list(common_proteins))
# convert to a numpy array
common_proteins = np.array(common_proteins)
print("Common proteins as numpy array:", common_proteins)
# save the common proteins to a file csv
np.savetxt("common_proteins.csv", common_proteins, delimiter=",", fmt="%s")

print("_____________________")

enrich = find_common_proteins("EnrichmentDatabase")
print("EnrichmentDatabase common proteins Length:", len(enrich))
excesp = find_common_proteins("EXCESP")
print("EXCESP common proteins Length:", len(excesp))
massspec = find_common_proteins("MassSpecDatabase")
print("MassSpecDatabase common proteins Length:", len(massspec))
yloc = find_common_proteins("YLoc")
print("YLoc common proteins Length:", len(yloc))
surfy_two = find_common_proteins("Surfy2")
print("Surfy2 common proteins Length:", len(surfy_two))

# Combine into a dictionary for pandas
common_proteins_dict = {
    "EnrichmentDatabase": enrich,
    "EXCESP": excesp,
    "MassSpecDatabase": massspec,
    "YLoc": yloc,
    "Surfy2": surfy_two
}
# Convert to DataFrame — pandas automatically aligns columns of different lengths
df = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in common_proteins_dict.items()]))

# Save to CSV
df.to_csv("common.csv", index=False)

# find the common values in all the columns
common_proteins_new = set(df.iloc[:, 0])
for col in df.columns[1:]:
    common_proteins_new.intersection_update(set(df[col]))
# convert to a list and sort it
common_proteins_new = sorted(list(common_proteins_new))
# convert to a numpy array
common_proteins_new = np.array(common_proteins_new)
print("Common proteins in all databases as numpy array:", len(common_proteins_new))