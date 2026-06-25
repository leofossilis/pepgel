# Engine utils #
import hashlib
import sqlite3
import json
import pandas as pd
import numpy as np
from subutility.id_maps import *
#from utility.sequence_utils import calculate_sequence_id

# cache
from subutility.caches import CROSSOVER_CACHE, MUTATION_CACHE
PEDIGREE = {}
DIVERSITY = {'gen':[],
             'unique_sequence_ratio':[],
             'aa_position_diversity':[]}


def calculate_sequence_id(seq_arr):
    """Calculates a deterministic unique integer ID from a raw chromosome array."""
    # Convert array elements into a standardized, immutable string representation
    clean_genes = [int(gene) for gene in seq_arr if gene != GAP_ID]
    gene_string = ",".join(map(str, clean_genes))
    
    # Generate an MD5 hash digest and convert it into an integer
    hash_object = hashlib.md5(gene_string.encode('utf-8'))
    unique_int_id = int(hash_object.hexdigest(), 16) % (10**8) # Keep it to a clean 8-digit ID
    return unique_int_id

def register_new_sequence(sequence, origin_type, parent_ids=None, mutation_type=None):
    """Registers a sequence in the master database and returns its unique ID."""
    global U_ID
    current_id = U_ID
    U_ID += 1
    
    LINEAGE_VAULT[current_id] = {
        "id": current_id,
        "sequence": sequence,  # Store raw values
        "origin": origin_type,                 # 'initial_pop', 'crossover', or 'elite'
        "parents": parent_ids if parent_ids else [],
        "mutations_undergone": [],             # Keeps a list of historical modifications
        "fitness_history": {}                  # e.g., {generation_num: [tango, pI]}
    }
    return current_id

def select_P0(database_path='amyloid.db',
              table_name='cpad_3_6_26',
              top_k=50):
    """
    Select seed population from 
    """
    P_0 = []
    conn = sqlite3.connect('amyloid.db')

    query = f"""
    SELECT Seq, AGG
    FROM {table_name}
    WHERE AGG >= 50
    ORDER BY AGG DESC
    LIMIT {top_k};
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    MAX_LEN = df['Seq'].str.len().max()
    for s in df.Seq:
        p = [AA_TO_ID[aa] for aa in s]
        while len(p) < MAX_LEN:
            p.append(GAP_ID)
        P_0.append(p.copy())
    
    return P_0

def set_reproducibility_seed(seed_value=42):
    """
    Forces consistent random state environments across all relevant libraries
    to ensure identical genetic algorithm execution runs.
    """
    # 1. Seed native Python 'random' (used in custom mutation selection)
    random.seed(seed_value)
    
    # 2. Seed NumPy (used internally by PyGAD for array manipulations)
    np.random.seed(seed_value)
    
    # 3. Inform PyGAD to use this specific seed for internal operations
    # (Like parent tournament selections or built-in single_point crossovers)
    return seed_value

def get_generation_history(history):
    generations_data = []
    
    # Open the file and parse it line-by-line
    with open(history, 'r', encoding='utf-8') as f:
        for line in f:
            # Strip empty spaces/newlines and skip blank lines
            line = line.strip()
            if not line:
                continue
                
            # Decode each line individually as its own JSON object
            generation_dict = json.loads(line)
            generations_data.append(generation_dict)
    
    return generations_data

def load_pedigree_history(file_path="ga_pedigree_history.json", as_dataframe=False):
    """
    Reads the GA pedigree history JSON file, sanitizes string keys back to integers,
    and optionally parses it into a structural Pandas DataFrame.
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        # Re-map string keys back to clean integer IDs for downstream network analysis
        sanitized_pedigree = {int(str_id): data for str_id, data in raw_data.items()}
        print(f"Successfully loaded {len(sanitized_pedigree)} unique sequence profiles.")
        
        if as_dataframe:
            # Flatten the dictionary entries directly into a structured table
            df = pd.DataFrame.from_dict(sanitized_pedigree, orient='index')
            # Ensure the index name matches your structural ID schema
            df.index.name = 'sequence_id'
            return df
            
        return sanitized_pedigree

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return None
    except json.JSONDecodeError:
        print(f"Error: '{file_path}' contains malformed or corrupted JSON data.")
        return None

def log_outputs(ga_instance):
    """
    Callback function executed automatically by PyGAD at the end of every generation.
    Maintains the global PEDIGREE tracking database and prints the best individual's metrics.
    """
    # 1. Capture the structural timeline markers
    gen_num = int(ga_instance.generations_completed)
    current_population = ga_instance.population
    current_fitnesses = ga_instance.last_generation_fitness

    # diversity calculation:
    total_individuals = len(current_population)
    DIVERSITY['gen'].append(gen_num)
    
        # Use the unique sequence deduction logic
    unique_individuals = len(set(tuple(ind) for ind in current_population))
    
        # Calculate the Unique Sequence Ratio
    unique_ratio = unique_individuals / total_individuals
    DIVERSITY['unique_sequence_ratio'].append(unique_ratio)

        # amino acid position diversity
    max_len = max(len(ind) for ind in current_population)
    padded_pop = np.array([list(ind) + [0]*(max_len - len(ind)) for ind in current_population])
    
    aa_position_sd = np.std(padded_pop, axis=0)
    mean_position_diversity = np.mean(aa_position_sd)
    DIVERSITY['aa_position_diversity'].append(mean_position_diversity)

    
    # 2. Iterate through each sequence in the active population matrix
    for idx, sequence in enumerate(current_population):
        # Calculate unique hash ID based on the chromosome array configuration
        seq_idx = calculate_sequence_id(sequence)
        
        # Evaluate 'sequence' explicitly 
        amino_acids_ids = [int(gene) for gene in sequence if int(gene) != GAP_ID]
        peptide_str = "".join([ID_TO_AA[i] for i in amino_acids_ids])
        
        # Sanitize fitness metrics into clean standard Python structures
        raw_fitness = current_fitnesses[idx]
        if hasattr(raw_fitness, "__iter__"):
            fitness_scores = [float(f) for f in raw_fitness]
        else:
            fitness_scores = float(raw_fitness)
            
        # 3. Handle Dictionary Entry Initialization (Guards against KeyErrors)
        if seq_idx not in PEDIGREE:
            PEDIGREE[seq_idx] = {
                "id": int(seq_idx),
                "sequence_text": peptide_str,
                "origin": "elite_or_initial",  
                "parents": [],
                "mutation_history": [],
                "fitness_history": {}
            }
        else:
            PEDIGREE[seq_idx]["sequence_text"] = peptide_str

        # 4. Extract and resolve ancestral lineages from crossover cache
        if seq_idx in CROSSOVER_CACHE:
            parent_ids = CROSSOVER_CACHE[seq_idx]['parents']
            PEDIGREE[seq_idx]['parents'] = [int(pid) for pid in parent_ids]
            PEDIGREE[seq_idx]['origin'] = "crossover"
            
        # 5. Extract and safely append mutation events
        if seq_idx in MUTATION_CACHE:
            if PEDIGREE[seq_idx]["origin"] == "elite_or_initial" and seq_idx not in CROSSOVER_CACHE:
                PEDIGREE[seq_idx]["origin"] = "mutation"
            new_mutations = MUTATION_CACHE[seq_idx]
            
            for mut in new_mutations:
                clean_mut_record = {
                    "generation": int(mut["generation"]),
                    "type": str(mut["type"]),
                    "pos": int(mut["pos"]),
                    "old": int(mut["old"]),
                    "new": int(mut["new"])
                }
                if clean_mut_record not in PEDIGREE[seq_idx]['mutation_history']:
                    PEDIGREE[seq_idx]['mutation_history'].append(clean_mut_record)

        # 6. Log or overwrite the fitness coordinates for the current timeline checkpoint
        PEDIGREE[seq_idx]['fitness_history'][str(gen_num)] = fitness_scores

    # =================================================================
    # NEW FEATURE: EXTRACT & DISPLAY THE BEST SEQUENCE OF THIS GENERATION
    # =================================================================
    # Use PyGAD's optimized query engine to isolate the top variant
    best_sol, best_fit, best_sol_idx = ga_instance.best_solution(pop_fitness=current_fitnesses)
    
    # Translate the best solution's chromosome array to string format
    best_aa_ids = [int(gene) for gene in best_sol if int(gene) != GAP_ID]
    best_peptide_str = "".join([ID_TO_AA[i] for i in best_aa_ids])
    best_seq_id = calculate_sequence_id(best_sol)
    
    # Handle both Single-Objective (float) and Multi-Objective (list/tuple) fitness displays gracefully
    if hasattr(best_fit, "__iter__"):
        fitness_display = ", ".join([f"{float(f):.4f}" for f in best_fit])
    else:
        fitness_display = f"{float(best_fit):.4f}"
        
    print(f"\n--- GENERATION {gen_num} SUMMARY ---")
    print(f"  Best Sequence ID : {best_seq_id}")
    print(f"  Peptide Sequence : {best_peptide_str} (Len: {len(best_peptide_str)})")
    print(f"  Fitness Score    : [{fitness_display}]")
    print(f"  Lineage Origin   : {PEDIGREE[best_seq_id]['origin']}")
    print(f"------------------------------------\n")
    # =================================================================

    # FIX 3: Clear temporary caches so they don't leak into the next generation loop
    CROSSOVER_CACHE.clear()
    MUTATION_CACHE.clear()
