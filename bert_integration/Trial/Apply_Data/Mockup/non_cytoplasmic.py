import requests

# this will get the total length of the non-cytopasmic region of the protein (transmembrane length and the extra cellular region)
# now if there is only transmembrane region annotated and the length of the protein is greater than the annotated region, then we wil start alternating
# so eg if sequence `10-22 and 120-192` is annotated as transmembrane region and the length of the protein is 200 for example.... then 0-9 and 193 - 200 is extracellular and 23 - 119 is cystoplasmic region 
def non_cyto_len(protein_name = str, prot_length = int):
    """
    Calculate the total length of the non-cytoplasmic regions (transmembrane + extracellular)
    for a given protein from UniProt.

    If only transmembrane regions are annotated, the function infers extracellular and cytoplasmic
    regions by alternating based on transmembrane segments.

    Args:
        protein_name (str): UniProt accession ID or entry name.
        prot_length (int): Total length of the protein sequence.

    Returns:
        int: Total length of non-cytoplasmic regions (transmembrane + extracellular).
        dictionary: the list of start and end values of transmembrane regions and extra cellular regions
    """
    # API base and headers
    base_url = "https://rest.uniprot.org/uniprotkb/"
    headers = {
        "accept": "application/json"
    }
    response = requests.get(base_url + protein_name, headers=headers)
    if not response.ok:
        print(f"Failed to fetch {protein_name}: HTTP {response.status_code}")
        return 0, {}

    # Parse response
    data = response.json()
    
    transmem_regions = []
    non_cytoplasmic_regions = []
    
    for feature in data.get("features", []):
        if feature["type"] == "Transmembrane":
            begin = int(feature["location"]["start"]["value"])
            end = int(feature["location"]["end"]["value"])
            transmem_regions.append([begin, end])
        elif feature["type"] == "Topological domain":
            description = feature.get("description", "").lower()
            if "cytoplasmic" in description:
                begin = int(feature["location"]["start"]["value"])
                end = int(feature["location"]["end"]["value"])
                non_cytoplasmic_regions.append([begin, end])

    transmemlen = 0
    # nested lists [[start, end], [start, end]]
    # subtract end - start + 1
    for indicies in transmem_regions:
        transmemlen += indicies[1] - indicies[0] + 1
    
    noncytoplaslen = 0
    # nested lists [[start, end], [start, end]]
    # subtract end - start + 1
    for indicies in non_cytoplasmic_regions:
        noncytoplaslen += indicies[1] - indicies[0] + 1
    
    regions = {}
    regions["Transmembrane"] = transmem_regions
    # Handle unannotated regions: infer extracellular from gaps if only transmembrane is known
    if transmem_regions and not (non_cytoplasmic_regions):
        transmem_regions.sort()
        inferred_regions = []
         # Before first TM
        if transmem_regions[0][0] > 1:
            inferred_start = 1
            inferred_end = min(transmem_regions[0][0] - 1, prot_length)
            if inferred_start <= inferred_end:
                inferred_regions.append([inferred_start, inferred_end])
        # Between TMs
        for i in range(len(transmem_regions) - 1):
            start = transmem_regions[i][1] + 1
            end = transmem_regions[i + 1][0] - 1
            if start <= end and start <= prot_length:
                inferred_regions.append([start, min(end, prot_length)])
        # After last TM
        if transmem_regions[-1][1] < prot_length:
            inferred_regions.append([transmem_regions[-1][1] + 1, prot_length])
        
        # Alternate regions as extracellular/cytoplasmic
        # start with extracellular
        extra_regions = inferred_regions[::2]  
        extra_length = sum(end - start + 1 for start, end in extra_regions)
        regions["Extracellular"] = extra_regions
        return transmemlen + extra_length, regions, transmemlen, extra_length
    
    regions["Extracellular"] = non_cytoplasmic_regions
    return transmemlen + (prot_length - transmemlen - noncytoplaslen), regions, transmemlen, (prot_length - transmemlen - noncytoplaslen)