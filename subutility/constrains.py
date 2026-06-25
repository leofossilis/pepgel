# constrains
TARGET_LEN = 8
MIN_LEN = 3
GAMMA = 0.8 # penalty decay

# Example definition of rates 
#(these should sum to 1.0 if you want mutually exclusive events)
MUTATION_RATES = {
    'insert': 0.30,       # 20% of mutations will be insertions
    'delete': 0.15,       # 15% of mutations will be deletions
    'substitution': 0.65  # 65% of mutations will be BLOSUM point mutations
}

# Overall probability that a single sequence undergoes mutation at all
P_MUTATION = 0.55