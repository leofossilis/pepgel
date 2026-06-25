U_ID = 0
LINEAGE_VAULT = {}

PROTEIN_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
NATURAL_AAS = [aa for aa in PROTEIN_ALPHABET]

# Id maps
AA_TO_ID = {aa: i for i, aa in enumerate(NATURAL_AAS)}
ID_TO_AA = {i: aa for i, aa in enumerate(NATURAL_AAS)}
GAP_CHAR = '-'
GAP_ID = 20