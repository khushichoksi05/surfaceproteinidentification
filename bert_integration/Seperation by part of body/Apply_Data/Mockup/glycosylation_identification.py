def n_glyco(sequence = dict):
    """
    Determines the absolute value of number of N glycoylation patterns (NXS/T or NXC) found in the the protein sequence of the extracellular region

    Args:
        sequence (dict): this will give a list of sequences
    
    Returns:
        abs_n_glyco (int): number of n glycolyslation patterns
    """
    extracell_seq = sequence.get("Extracellular", [])
    abs_n_glyco = 0
    for seq_values in extracell_seq:
        for i in range(len(seq_values) - 2):
            if seq_values[i] == 'N' and seq_values[i+1] != 'P' and seq_values[i+2] in ['S', 'T', 'C']:
                abs_n_glyco += 1

            
    return abs_n_glyco
            
def c_glyco(sequence = dict):
    """
    Determines the absolute value of number of C glycoylation patterns (WXXW) found in the the protein sequence of the extracellular region

    Args:
        sequence (dict): this will give a list of sequences
    
    Returns:
        abs_c_glyco (int): number of c glycolyslation patterns
    """
    
    extracell_seq = sequence.get("Extracellular", [])
    abs_c_glyco = 0
    for seq_values in extracell_seq:
        for i in range(len(seq_values) - 3):
            if seq_values[i] == 'W' and seq_values[i+1] != 'P' and seq_values[i+2] != 'P' and  seq_values[i+3] == 'W':
                abs_c_glyco += 1

    return abs_c_glyco


def cysteine_residues(sequence = dict):
    """
    Counts the number of times cysteines are present in the extracellular matrix

    Args:
        sequence (dict): this will give a list of sequences
    
    Returns:
        cysteines (int): number of Cysteines
    """
    
    extracell_seq = sequence.get("Total Extracellular")
    cysteines = 0
    for values in extracell_seq:
       if values == "C":
           cysteines += 1

    return cysteines

