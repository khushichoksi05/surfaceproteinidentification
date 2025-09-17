def all_region_dict(protein: str, length: dict, sequence: str):
    """
    Extract transmembrane and extracellular region sequences using start-end positions and a raw sequence string.

    Args:
        protein (str): UniProt ID.
        length (dict): e.g., length["Transmembrane"] = [[start, end], ...]
        sequence (str): Full protein sequence

    Returns:
        Dict: {
            'Transmembrane': List[str],
            'Extracellular': List[str],
            'Total Transmembrane': str,
            'Total Extracellular': str
        }
    """
    transmem_regions = length.get("Transmembrane", [])
    extracel_regions = length.get("Extracellular", [])

    tm_seqs = []
    ec_seqs = []

    for start, end in transmem_regions:
        if start < 1 or end > len(sequence):
            print(f"Skipping invalid TM region [{start}-{end}] for {protein}")
            continue
        tm_seqs.append(sequence[start - 1:end])  # 0-based slicing

    for start, end in extracel_regions:
        if start < 1 or end > len(sequence):
            print(f"Skipping invalid EC region [{start}-{end}] for {protein}")
            continue
        ec_seqs.append(sequence[start - 1:end])  # 0-based slicing

    return {
        "Transmembrane": tm_seqs,
        "Extracellular": ec_seqs,
        "Total Transmembrane": "".join(tm_seqs),
        "Total Extracellular": "".join(ec_seqs)
    }
