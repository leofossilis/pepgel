# Analysis utils #
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from collections import defaultdict

def calculate_pareto_front2(history_dict, tango_cache, gravy_cache):
    """
    Extracts sequence length and TANGO scores from the pedigree history
    and identifies the non-dominated Pareto front variants.
    """
    # 1. Collect objective values for all unique sequences
    data_records = []
    seen_seqs = set()
    
    for seq_id, data in history_dict.items():
        seq_text = data['sequence_text']
        if seq_text in seen_seqs:
            continue
        seen_seqs.add(seq_text)
        
        # Calculate objectives
        gravy_score = gravy_cache.get(seq_text, 0.0)
        tango_score = tango_cache.get(seq_text, 0.0)
        #print(tango_score)
        
        data_records.append({
            'id': seq_id,
            'sequence': seq_text,
            'gravy': gravy_score,
            'tango': tango_score
        })
        
    df = pd.DataFrame(data_records)
    
    # 2. Vectorized Pareto Dominance Filter (Minimizing both objectives)
    # A point dominates another if it is better or equal in all objectives and strictly better in at least one.
    gravys = df['gravy'].values
    tango_inverted = -df['tango'].values
    scores = np.column_stack((gravys, tango_inverted))
    is_pareto = np.ones(scores.shape[0], dtype=bool)
    
    for i, c in enumerate(scores):
        if is_pareto[i]:
            # Keep points that are not dominated by the current point 'c'
            # (i.e., they are better than 'c' in at least one metric)
            is_pareto[is_pareto] = np.any(scores[is_pareto] < c, axis=1)
            # Re-verify the current point itself stays true unless dominated by something else
            is_pareto[i] = not np.any(np.all(scores < c, axis=1))

    df['is_pareto'] = is_pareto
    return df

def extract_strict_direct_lineage(file_path, target_sequence):
    """
    Parses the history log and strictly traces BACKWARDS from the target sequence
    to its immediate ancestors, ignoring side branches, cousins, or unrelated families.
    """
    
    with open(file_path, "r") as f:
        history_dict = json.load(f)   
    
    generation_map = defaultdict(list)
    nodes_metadata = {}
    
    # Pre-index basic informations
    for seq_id, data in history_dict.items():
        s_id = str(seq_id) # global sequence id
        seq_text = data['sequence_text'] # actual sequence
        active_gens = [int(g) for g in data['fitness_history'].keys()] # survived generations
        first_gen = min(active_gens) if active_gens else 0 # generation in which it first appeared
        
        generation_map[first_gen].append({'id': s_id, 'sequence': seq_text})

        # add the lineage node metadata
        if seq_text not in nodes_metadata:
            nodes_metadata[seq_text] = {
                'ids': [s_id], 'origin': data['origin'], 'generations': active_gens, 'first_gen': first_gen
            }
            
    # Trace backwards strictly starting from our Target
    # breadth first search against the target sequence
    # iteratively look into sequences and investigate the lineages
    strict_lineage_nodes = {target_sequence}
    strict_edges = []
    
    queue = [target_sequence] # starts with the target sequence
    visited = set() # tracks the nodes/sequences already visited, using a `set` to deduplicate

    while queue: # checks the queue
        current_seq = queue.pop(0) # pulls out the first sequence in the queue
        if current_seq in visited: # if already visited don't investigate
            continue
        visited.add(current_seq) # mark as visited
        
        # investigate the lineage of the current sequence
        matching_ids = nodes_metadata.get(current_seq, {}).get('ids', [])
        for m_id in matching_ids:
            data = history_dict.get(m_id)
            parents_raw = data.get('parents', [])
            
            # Case A: Crossover Parents (Add only the immediate parent sequences)
            if len(parents_raw) > 0:
                for p_id in parents_raw:
                    p_id_str = str(p_id)
                    if p_id_str in history_dict:
                        p_seq = history_dict[p_id_str]['sequence_text']
                        strict_lineage_nodes.add(p_seq)
                        strict_edges.append((p_seq, current_seq, 'crossover'))
                        queue.append(p_seq)
                        
            # Case B: Point Mutation template lookup
            elif data['origin'] == 'mutation' and len(data.get('mutation_history', [])) > 0:
                mutation_gen = int(data['mutation_history'][0]['generation'])
                ancestor_pool = generation_map.get(mutation_gen, [])
                if ancestor_pool:
                    best_match = min(
                        ancestor_pool,
                        key=lambda x: sum(1 for a, b in zip(x['sequence'], current_seq) if a != b) + abs(len(x['sequence'])-len(current_seq))
                    )
                    p_seq = best_match['sequence']
                    strict_lineage_nodes.add(p_seq)
                    strict_edges.append((p_seq, current_seq, 'mutation'))
                    queue.append(p_seq)

    # Return only the nodes and edges that are strictly part of the backbone path
    filtered_nodes = {seq: meta for seq, meta in nodes_metadata.items() if seq in strict_lineage_nodes}
    
    print(f"-> Strict Pruning Complete: Isolated {len(filtered_nodes)} backbone lineage nodes and {len(strict_edges)} edges.")
    return filtered_nodes, strict_edges, strict_lineage_nodes