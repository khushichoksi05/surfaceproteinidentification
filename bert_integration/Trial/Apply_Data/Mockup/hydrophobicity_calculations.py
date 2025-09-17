import pandas as pd
import matplotlib.pyplot as plt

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
    "Y": -1.30}

    total = 0
    count = 0
    for aa in seq:
        if aa in kyte_vals:
            total += kyte_vals[aa]
            count += 1
        else:
            continue  # skip unknown/invalid residues
    return total if count > 0 else 0


def dictionary_gravy(sequences = dict):
    """
    This will output a dictionary of gravy values: total gravy, mean gravy, last tm gravy, largest hydro gravy, longest chain gravy

    Args:
        sequences (dict): sequence dictionary
    
    Returns:
        gravy_dict: dictionary of gravy values (floats)
    """
    total_transmem = sequences.get("Total Transmembrane", "")
    total_gravy = calculate_gravy(total_transmem)

    list_transmembrane = sequences.get("Transmembrane", [])
    gravy_values = [calculate_gravy(seq) for seq in list_transmembrane if seq]
    length_values = [len(seq) for seq in list_transmembrane if seq]

    mean_gravy = sum(gravy_values) / len(gravy_values) if gravy_values else 0
    lasttm_gravy = gravy_values[-1] if gravy_values else 0
    largesthydro_gravy = max(gravy_values) if gravy_values else 0
    longestchain_gravy = (
        gravy_values[length_values.index(max(length_values))] if length_values else 0
    )

    gravy_dict = {
        "Total Gravy": total_gravy,
        "Mean Gravy": mean_gravy,
        "Last Transmembrane": lasttm_gravy,
        "Largest Hydrophobicity": largesthydro_gravy,
        "Longest Chain": longestchain_gravy
    }

    return gravy_dict

def mem_dictionary_gravy(sequences):
    """
    This will output a dictionary of gravy values: total gravy, mean gravy, last tm gravy, largest hydro gravy, longest chain gravy

    Args:
        sequences (dict): sequence dictionary
    
    Returns:
        gravy_dict: dictionary of gravy values (floats)
    """
    total_gravy = calculate_gravy(sequences)

    gravy_dict = {
        "Total Gravy": total_gravy,
        "Mean Gravy": total_gravy,
        "Last Transmembrane": total_gravy,
        "Largest Hydrophobicity": total_gravy,
        "Longest Chain": total_gravy
    }

    return gravy_dict