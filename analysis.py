import json
from sklearn.manifold import TSNE

from utility.engine_utils import *
from utility.analysis_utils import *
from utility.sequence_utils import *
from utility.fitness_utils import *

tango_cache = {}
gravy_cache = {}
target_sequence = 'WWCWFCWK'
file_path="ga_pedigree_history.json"

with open("config.toml", 'rb') as f:
    config = tomllib.load(f)

if __name__ == "__main__":

    #load history
    history_dict = load_pedigree_history(file_path)

    filtered_nodes, strict_edges, strict_lineage_nodes = extract_strict_direct_lineage(file_path, target_sequence)

    # 1. Re-organize sequences by their  generations
    generation_map = defaultdict(list)
    all_unique_sequences = set()

    for seq_id, data in history_dict.items():
        seq_text = data['sequence_text'] # get the sequence
        all_unique_sequences.add(seq_text) # load it into the initialized sequence set 

        # Map the sequence to every generation it was actively scored in
        for gen_num in data['fitness_history'].keys():
            generation_map[int(gen_num)].append(seq_text)


    # 2. Calculate TANGO scores and store them in the dictionary
    for s in tqdm(all_unique_sequences, 
                total=len(all_unique_sequences), 
                desc='calculating TANGO'):
        try:
            tango_cache[s] = tango_output(s)['AGG']
            
        # if unable to calculate tango assign 0
        except (KeyError, TypeError):
            tango_cache[s] = 0.0

    # 3. Calculate GRAVY scores and store them in the dictionary
    for s in tqdm(all_unique_sequences, 
                total=len(all_unique_sequences), 
                desc='calculating GRAVY'):
                s_ana = ProteinAnalysis(s)
                gravy = s_ana.gravy()
                gravy_cache[s] = gravy

    # 4. Generate all embeddings in a single pass
    unique_seq_list = list(all_unique_sequences)
    raw_embs = generate_embeddings(unique_seq_list, encoder=encoder, tokenizer=tokenizer)
    embedding_cache = {seq: emb.float().cpu().numpy() for seq, emb in zip(unique_seq_list, raw_embs)}

    # clear heavy variables to save cuda memory
    del tokenizer, encoder
    torch.cuda.empty_cache()

    # 5. calculate t-SNE components of the sequence embeddings
    print("Computing global t-SNE coordinate landscape...")
    X_all_high_dim = np.stack([embedding_cache[s] for s in unique_seq_list])
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca')
    X_tsne_global = tsne.fit_transform(X_all_high_dim)

    # a master dictionary for coordinate lookup
    coord_lookup = {seq: X_tsne_global[idx] for idx, seq in enumerate(unique_seq_list)}


    # import plotting utils
    from utility.vis_utils import plot_pareto, plot_lineage

    # lineage track
    #plot_lineage(generation_map, filtered_nodes, strict_edges, strict_lineage_nodes, coord_lookup, tango_cache, X_tsne_global, target_sequence)

    df_objectives = calculate_pareto_front2(history_dict, tango_cache, gravy_cache)

    # Separate Pareto front variants from dominated variants
    pareto_front = df_objectives[df_objectives['is_pareto']].sort_values(by='tango')
    pareto_front.to_csv(f'output/pareto_front_mut_{P_MUTATION}.csv', index=False)
    dominated = df_objectives[~df_objectives['is_pareto']]
    print("\n--- ELITE PARETO FRONT CANDIDATES ---")
    print(pareto_front[['id', 'gravy', 'tango', 'sequence']].to_string(index=False))
    
    plot_pareto(dominated,pareto_front)

