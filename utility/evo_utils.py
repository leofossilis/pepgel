# Evo utils #
import random
import numpy as np
from utility.engine_utils import calculate_sequence_id
from utility.mutation_utility import get_pssm_weights_at_position, get_blosum_id_substitution
from subutility.id_maps import *
from subutility.constrains import *
from subutility.caches import *


def deterministic_nsga2_selection(fitness, num_parents, ga_instance):
    """
    Custom deterministic multi-objective selection operator for PyGAD.
    Expects ga_instance.last_generation_fitness to be a 2D array of objectives
    or broken down deterministically.
    """
    population = ga_instance.population
    pop_size = population.shape[0]
    
    # 1. Ensure fitness is a 2D array of shape (pop_size, num_objectives)
    # If you are returning a single scalarized fitness from your function,
    # we can reconstruct the objective vectors or use individual metrics.
    fitness_matrix = np.array(fitness)
    if fitness_matrix.ndim == 1:
        # If passed as 1D, fallback safely to standard sorting using population index as stable tie-breaker
        scores = fitness_matrix
        # Ascending sort order by score, broken strictly by original population index
        stable_indices = np.lexsort((np.arange(pop_size), -scores))
        return population[stable_indices[:num_parents]], stable_indices[:num_parents]

    # 2. Multi-Objective Non-Dominated Sorting Loop
    # Assumes fitness_matrix holds values where HIGHER IS BETTER for all columns
    num_objectives = fitness_matrix.shape[1]
    domination_counts = np.zeros(pop_size, dtype=int)
    dominated_sets = [[] for _ in range(pop_size)]
    fronts = [[]]

    for p in range(pop_size):
        for q in range(pop_size):
            # Check if p dominates q
            # p dominates q if it's better or equal in all, and strictly better in at least one
            p_better_or_equal = np.all(fitness_matrix[p] >= fitness_matrix[q])
            p_strictly_better = np.any(fitness_matrix[p] > fitness_matrix[q])
            
            q_better_or_equal = np.all(fitness_matrix[q] >= fitness_matrix[p])
            q_strictly_better = np.any(fitness_matrix[q] > fitness_matrix[p])

            if p_better_or_equal and p_strictly_better:
                dominated_sets[p].append(q)
            elif q_better_or_equal and q_strictly_better:
                domination_counts[p] += 1
                
        if domination_counts[p] == 0:
            fronts[0].append(p)

    # 3. Identify subsequent fronts
    i = 0
    while len(fronts[i]) > 0:
        next_front = []
        for p in fronts[i]:
            for q in dominated_sets[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    # 4. Fill the mating pool front-by-front deterministically
    selected_indices = []
    for front in fronts:
        if len(selected_indices) + len(front) <= num_parents:
            # Complete front fits inside the pool allocation limit
            selected_indices.extend(front)
        else:
            # Boundary Front Layer: Truncation is required!
            remainder_needed = num_parents - len(selected_indices)
            
            # --- THE DETERMINISTIC SHIELD ---
            # Instead of unseeded crowding distance, sort the tied candidates 
            # by primary objective (TANGO), broken strictly by original array index location.
            front_fitness = fitness_matrix[front]
            
            # lexsort sorts by the last key first: 
            # 1. front index array (guarantees order-based determinism)
            # 2. negative primary objective (highest TANGO first)
            tie_breaker_sort = np.lexsort((np.array(front), -front_fitness[:, 0]))
            
            sorted_front_indices = [front[idx] for idx in tie_breaker_sort]
            selected_indices.extend(sorted_front_indices[:remainder_needed])
            break

    selected_indices = np.array(selected_indices)
    parents = population[selected_indices]
    
    return parents, selected_indices

def pedigree_crossover(parents, offspring_size, ga_instance):
    
    offspring = [] # init offspring array
    idx = 0 # init offspring counter

    # track the generation
    gen_num = int(ga_instance.generations_completed)

    while len(offspring)!=offspring_size[0]:
        p1 = parents[idx % parents.shape[0], :].copy()
        p2 = parents[(idx + 1) % parents.shape[0], :].copy()

        p1_id = int(p1[-1])
        # Define all available splitting index options (0 to width-1)
        num_aa = offspring_size[1]
        index_options = np.arange(num_aa)
        
        # Calculate the exact mathematical midpoint of the sequence length
        midpoint = (num_aa - 1) / 2.0
        
        # Define a standard deviation (spread). Smaller = tighter cluster around the middle.
        # num_genes / 6 gives a balanced curve that covers the sequence boundaries nicely.
        std_dev = num_aa / 6.0
        
        # Calculate Gaussian (normal) weights based on distance from the midpoint
        weights = np.exp(-0.5 * ((index_options - midpoint) / std_dev) ** 2)
        
        # CRITICAL STEP: Normalize weights so they add up to exactly 1.0 (valid probabilities)
        probabilities = weights / np.sum(weights)

        #obtaining the crossover point
        random_split_point = np.random.choice(index_options,p=probabilities)

        # init child sequence
        child = p1.copy()
        
        # create offsprings by splicing at crossover point
        child[random_split_point:] = p2[random_split_point:]

        # Decode integer IDs into amino acid strings
        child_ids = [int(gene) for gene in child if gene != GAP_ID]
        p1_ids = [int(gene) for gene in p1 if gene != GAP_ID]
        p2_ids = [int(gene) for gene in p2 if gene != GAP_ID]

        child_str = "".join([ID_TO_AA[i] for i in child_ids])
        p1_str = "".join([ID_TO_AA[i] for i in p1_ids])
        p2_str = "".join([ID_TO_AA[i] for i in p2_ids])

        seq_u_id = calculate_sequence_id(child)
        p1_u_id = calculate_sequence_id(p1)
        p2_u_id = calculate_sequence_id(p2)

        CROSSOVER_CACHE[seq_u_id]={
                "offspring":child_str,
                "parents": [p1_u_id, p2_u_id],
                "generation": gen_num
            }


        #append the offspring array for the GA loop
        offspring.append(child)
        idx += 1 
    
    return np.array(offspring)

def point_mutation(offspring, ga_instance):
    """
    Custom mutation callback matching your structural operators:
    Insertion, Deletion, and BLOSUM Point Mutations.
    """

    # Unpack rates for cleaner syntax
    ops = list(MUTATION_RATES.keys())
    rates = list(MUTATION_RATES.values())
    
    for aa_idx in range(offspring.shape[0]):
        if random.random() > P_MUTATION:
            continue #skip the mutation for this individual
            
        # Extract the current sequence array
        seq_arr = offspring[aa_idx].copy()
        aa_ids = [int(gene) for gene in seq_arr if gene != GAP_ID]
        
        original_str = "".join([ID_TO_AA[i] for i in aa_ids])

        origin_sequence_id = calculate_sequence_id(seq_arr)
        
        # Identify active amino acids vs gaps
        active_indices = np.where(seq_arr != GAP_ID)[0]
        gap_indices = np.where(seq_arr == GAP_ID)[0]

        # choose the mutation operation based on mutation rates
        op = random.choices(['ins', 'del', 'sub'], weights=rates, k=1)[0]
        mutation_happened = False
        gen_num = int(ga_instance.generations_completed)
        log_entry = {"generation": gen_num, "type": op}
        
        # OPERATOR 1: Insertion (Turn a gap into an amino acid)
        if op == 'ins'  and len(gap_indices) > 0: #and len(active_indices) < TARGET_LEN
            target_gap = random.choice(gap_indices)
            # Retrieve the distinct PSSM evolutionary profile for THIS specific index
            pssm_weights = get_pssm_weights_at_position(target_gap)
            new_aa = random.choices(list(range(20)),weights=pssm_weights, k=1)[0]
            # log 
            log_entry.update({"pos": int(target_gap), "old": int(GAP_ID), "new": int(new_aa)})
            seq_arr[target_gap] = new_aa
            mutation_happened = True
            
        # OPERATOR 2: Deletion (Turn an amino acid into a gap)
        elif op == 'del' and len(active_indices) > MIN_LEN:
            target_active = random.choice(active_indices)
            old_aa = int(seq_arr[target_active])
            if old_aa == GAP_ID:
                continue
            # log
            log_entry.update({"pos": int(target_active), "old": int(old_aa), "new": int(GAP_ID)})           
            seq_arr[target_active] = old_aa
            mutation_happened = True
            
        # OPERATOR 3: Substitution (BLOSUM62 Guided)
        elif op == 'sub' and len(active_indices) > 0:
            target_active = random.choice(active_indices)
            current_id = seq_arr[target_active]
            new_sub_id = get_blosum_id_substitution(current_id)
            # log
            if current_id != new_sub_id:
                log_entry.update({"pos": int(target_active), "old": int(current_id), "new": int(new_sub_id)})
                seq_arr[target_active] = new_sub_id
                mutation_happened = True

        
        mutated_str = "".join([ID_TO_AA[i] for i in aa_ids])
        #print(f'{original_str}-->{mutated_str}|log: {log_entry}')   
        if mutation_happened:
            resulting_sequence_id = calculate_sequence_id(seq_arr)
            if origin_sequence_id in CROSSOVER_CACHE:
                # replace the new u_id with the old one for heritage
                CROSSOVER_CACHE[resulting_sequence_id] = CROSSOVER_CACHE[origin_sequence_id]

                # remove the old ids to remove ghost entries
                del CROSSOVER_CACHE[origin_sequence_id]
            
            # store the mutation in the cache
            if resulting_sequence_id not in MUTATION_CACHE:
                MUTATION_CACHE[resulting_sequence_id] = []
                
            MUTATION_CACHE[resulting_sequence_id].append(log_entry)
            offspring[aa_idx] = seq_arr
        
    return offspring
