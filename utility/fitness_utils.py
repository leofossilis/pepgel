# fitness utils #
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from subutility.id_maps import *
from subutility.constrains import *
import numpy as np
import subprocess
import re

# cache
TANGO_CACHE = {}


def tango_output(sequence):

    result = subprocess.run(f'./tango nt="N" ct="N" ph="7.4" te="303" io="0.05" tf="0" stab=”-10” seq="{sequence}"',
                        shell=True, capture_output=True, text=True)
    # Use regular expressions to find all feature-value pairs
    pattern = r"([A-Z]+)\s+([0-9.]+)"
    matches = re.findall(pattern, result.stdout)
    
    # Convert matches into a clean dictionary with float values
    data = {metric: float(value) for metric, value in matches}
    return data

def dynamic_exp_penalty(score, length, target_len=10, penalty_decay=0.8):
    """
    Applies an exponential penalty only if the peptide length exceeds the target length.
    If length is less than or equal to target_len, the raw score is preserved.
    """
    # Convert inputs to native Python ints for speed and safety
    length = int(length)
    target_len = int(target_len)
    
    # Only penalize if the peptide is longer than the target layout threshold
    if length > target_len:
        # FIX 1: Changed '^' to '**' for true mathematical exponentiation
        # FIX 2: Ensured the exponent is strictly positive (length - target_len)
        penalty_factor = penalty_decay ** (length - target_len)
        #return float(score * penalty_factor)
    
    # If it's shorter or equal to the target_len, no penalty is applied
    return float(score)

def fitness_func(ga_instance, solution, solution_idx):
    """Converts the numerical solution to text, checks validation and scores."""
    # Filter out GAP tokens to construct the real structural string
    amino_acids_ids = [int(gene) for gene in solution if gene != GAP_ID]
    peptide_str = "".join([ID_TO_AA[i] for i in amino_acids_ids])
    
    # Validation filters
    if not (MIN_LEN <= len(peptide_str) <= TARGET_LEN):
        return 0.0
    if "KKKK" in peptide_str or "RRRR" in peptide_str:
        return 0.0

    # Memoization cache lookup
    if peptide_str in TANGO_CACHE:
        return TANGO_CACHE[peptide_str]

    # Call TANGO 
    tango_data = tango_output(peptide_str)

    # Get pI penalty
    #pI_score = pI_penalty(peptide_str)

    # Extract the raw AGG score (defaulting to 0.0 if key doesn't exist)
    raw_agg = tango_data.get('AGG', 0.0)
    
    # Minimize aggregation objective
    #fitness = 1.0 / (tango_data['AGG'] + 1.0)
    
    # aggregation should be maximized
    fitness = dynamic_exp_penalty(raw_agg, len(peptide_str), 
                                  target_len= TARGET_LEN, 
                                  penalty_decay=GAMMA)
    #print([fitness, pI_score])
    # Store in cache
    TANGO_CACHE[peptide_str] = fitness
    
    #return [fitness, pI_score]
    return fitness

def multi_fitness_func(ga_instance, solution, solution_idx):
    """Converts the numerical solution to text, checks validation and scores."""
    
    amino_acids_ids = [int(gene) for gene in solution if gene != GAP_ID]
    peptide_str = "".join([ID_TO_AA[i] for i in amino_acids_ids])
    
    # -----------------------------------------------------------------
    # FIXED VALIDATION FILTERS: Must return a 2-element list [0.0, 0.0]
    # -----------------------------------------------------------------
    if not (MIN_LEN <= len(peptide_str) <= TARGET_LEN):
        return [0.0, 0.0]
    if "KKKK" in peptide_str or "RRRR" in peptide_str:
        return [0.0, 0.0]

    # -----------------------------------------------------------------
    # FIXED MEMOIZATION CACHE: Ensure cache values are also 2-element lists
    # -----------------------------------------------------------------
    if peptide_str in TANGO_CACHE:
        cached_val = TANGO_CACHE[peptide_str]
        # If your older cache stored a single float, convert it dynamically here
        if isinstance(cached_val, (list, tuple, np.ndarray)):
            return list(cached_val)
        return [float(cached_val), 0.0]

    # Call TANGO 
    tango_data = tango_output(peptide_str)

    # Extract the raw AGG score (defaulting to 0.0 if key doesn't exist)
    raw_agg = tango_data.get('AGG', 0.0)
    fitness = dynamic_exp_penalty(raw_agg, len(peptide_str), 
                                  target_len=TARGET_LEN, 
                                  penalty_decay=GAMMA)
    # get the gravy component
    sigma = 0.3
    target_gravy= -0.8
    allowed_radius = 0.5
    seq_analysed = ProteinAnalysis(peptide_str)
    #gravy =  seq_analysed.gravy()
    charge = seq_analysed.charge_at_pH(7.4)
    #distance_from_plateau = max(0.0, abs(gravy - target_gravy) - allowed_radius)
    #gravy_fitness = 100 *  np.exp(-(distance_from_plateau**2) / (2*(sigma**2)))

    final_objectives = [float(fitness), float(charge)]

    # Store the full multi-objective pair in the cache for future generations
    TANGO_CACHE[peptide_str] = fitness
    
    return final_objectives

