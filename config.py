#-- Sequence space --#
PROTEIN_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
NATURAL_AAS = [aa for aa in PROTEIN_ALPHABET]

# Id maps
AA_TO_ID = {aa: i for i, aa in enumerate(NATURAL_AAS)}
ID_TO_AA = {i: aa for i, aa in enumerate(NATURAL_AAS)}


# Let's designate ID 20 as an 'EMPTY/GAP' 
# slot to simulate dynamic length shifts
GAP_CHAR = '-'
GAP_ID = 20

AA_TO_ID[GAP_CHAR] = GAP_ID
ID_TO_AA[GAP_ID] = GAP_CHAR

# -- Mutation Weights -- #
#BLOSUM62 = substitution_matrices.load("BLOSUM62")

with open("PSSM.json", "r") as f:
    PSSM_MATRIX = json.load(f)

# Example definition of rates 
#(these should sum to 1.0 if you want mutually exclusive events)
MUTATION_RATES = {
    'insert': 0.30,       # 20% of mutations will be insertions
    'delete': 0.15,       # 15% of mutations will be deletions
    'substitution': 0.65  # 65% of mutations will be BLOSUM point mutations
}

# Overall probability that a single sequence undergoes mutation at all
P_MUTATION = 0.55


# -- Tango --#
TANGO_CACHE = {}
NTERM = "N"
CTERM = "N"
PH = 7.4

# -- Seed Population -- # 
DATABASE = 'amyloid.db'
TABLE ='cpad_3_6_26'
TOPK = 800

# -- Selection Pressure --#
MIN_LEN = 3                                        
GENERATIONS = 50


# DEP
TARGET_LEN = 8
GAMMA = 0.8

# -- Log --#
LOG_FILE = "Evolution.txt"

CROSSOVER_CACHE = {}
MUTATION_CACHE = {}

MATING_SELECTION = {}
PEDIGREE = {}
DIVERSITY = {'gen':[],
             'unique_sequence_ratio':[],
             'aa_position_diversity':[]}