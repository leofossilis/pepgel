# mutation utils #
from Bio.Align import substitution_matrices, PairwiseAligner
from subutility.id_maps import *
from subutility.constrains import *
from Bio.Seq import Seq
from Bio import motifs
import json
import random

BLOSUM62 = substitution_matrices.load("BLOSUM62")

with open("PSSM.json", "r") as f:
    PSSM_MATRIX = json.load(f)


def perform_MSA(sequences):
    '''
    Helper function: Automatically performs MSA for generating PSSM
    '''
    # align against longest/reference sequence
    aligner = PairwiseAligner()
    reference = sequences[1]   
    
    aligned_strings = []
    for seq in sequences:
        if seq == reference: # remove the reference from 
            aligned_strings.append(seq)
            continue
            
        # Align the shorter sequence to the reference sequence layout
        alignments = aligner.align(reference, seq)
        best_alignment = alignments[0]
        
        # Extract the target sequence with structural gaps inserted ("-")
        aligned_seq = best_alignment.target
        aligned_strings.append(str(aligned_seq))

    instances = [Seq(s) for s in aligned_strings] # create instances
    
    return motifs.create(instances, alphabet=PROTEIN_ALPHABET)


def generate_pssm(sequences, save = True):
    
    """
    Generates PSSM from the list of sequences
    """

    motif = perform_MSA(sequences) # helper function

    # create motif objecty from sequence instances
    print("--- 1. Alignment Matrix (Raw Instances) ---")
    print(motif)
    
    #Generate the Position Frequency Matrix (PFM)
    print("\n--- 2. Position Counts Matrix (PFM) ---")
    print(motif.counts)

    # Generate the Position Probability Matrix (PPM)
    # Adds pseudocounts to avoid zero-probabilities (which lead to log-of-zero errors)
    # Default background assumes uniform distribution (0.25 for DNA, 0.05 for 20 Amino Acids)
    pwm = motif.counts.normalize(pseudocounts=0.5)
    print("\n--- 3. Position Weight Matrix / Probabilities (PPM/PWM) ---")
    print(pwm)

    # Generate the final Position-Specific Scoring Matrix (PSSM)
    # This computes log-odds ratios: log2( observed_probability / background_probability )
    pssm = pwm.log_odds()
    print("\n--- 4. Position-Specific Scoring Matrix (PSSM - Log Odds) ---")
    print(pssm)

    # Extract the exact sorting sequence Biopython uses internally
    biopython_alphabet = list(pssm.alphabet)
    print(f"Biopython default internal column indexing: {biopython_alphabet}")
    
    # Python dictionary comprehension mapping positions to lists
    pssm_dict_native = {
        pos_idx: [pssm[letter][pos_idx] for letter in biopython_alphabet]
        for pos_idx in range(pssm.length)
    }
    
    if save:
        with open("PSSM.json", "w") as f:
            json.dump(pssm_dict_native, f, indent=4)

    return pssm_dict_native


def get_blosum_id_substitution(current_id):
    """Translates the current ID to AA, gets BLOSUM62 weights, returns new ID."""
    if current_id == GAP_ID:
        return random.choice(list(range(20))) # Turn a gap into a random AA
        
    current_aa = ID_TO_AA[current_id]
    weights = []
    
    for target_aa in NATURAL_AAS:
        if (current_aa, target_aa) in BLOSUM62:
            score = BLOSUM62[(current_aa, target_aa)]
        else:
            score = BLOSUM62[(target_aa, current_aa)]
        weights.append(max(0.1, score + 5))
        
    return random.choices(list(range(20)), weights=weights, k=1)[0]
  

def get_pssm_weights_at_position(position_idx, warning=False):
    """obtains PSSM weights for choosing new amino acid insertion"""
    # Explicitly cast to native Python integer to ensure exact dictionary lookup matching
    clean_idx = int(position_idx) 
    
    if clean_idx not in PSSM_MATRIX:
        # Fallback safeguard: If index is entirely out of bounds, default to a uniform weight matrix row
        return [1.0] * 20  # Assuming 20 natural amino acids
        if warning:
            print(f"Warning: position {clean_idx} not found in PSSM matrix. Using default weights.")
        
    raw_scores = PSSM_MATRIX[clean_idx]
    adjusted_weights = [max(0.1, score + 10) for score in raw_scores]
    return adjusted_weights

