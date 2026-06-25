

from utility.mutation_utility import *
from utility.engine_utils import *
from utility.fitness_utils import multi_fitness_func
from utility.evo_utils import *

import os
import tomllib
import pygad
import faulthandler


faulthandler.enable()

with open("config.toml", 'rb') as f:
    config = tomllib.load(f)

output_filename = config['evolution_run']['output_path']
TOPK = config['seed_population']['size']
GENERATIONS = config['evolution_run']['generations']

if __name__ == "__main__":

    # Initialize seed population
    initial_population = select_P0(top_k=TOPK)
    
    for idx, seqs in enumerate(initial_population):
        u_id =  register_new_sequence(seqs, origin_type='P0')
        #print(u_id)

    # create PSSM.json if it is not present
    if not os.path.exists('PSSM.json'):
        conn = sqlite3.connect('amyloid.db')
        query = """
            SELECT Seq, AGG
            FROM cpad_3_6_26
            WHERE AGG >= 5
            ORDER BY LENGTH(Seq) DESC
            """
        df = pd.read_sql_query(query, conn)
        conn.close()
        sequences = list(df.Seq)
        del df
        generate_pssm(sequences, save = True)


    # Initialize the log file with headers if it doesn't exist yet
    #if not os.path.exists(LOG_FILE):
    #    with open(LOG_FILE, "w") as f:
     #       f.write("Generation,Sequence,Length,Fitness\n")
     
    # Initialize PyGAD
    ga_instance = pygad.GA(
        num_generations=GENERATIONS,
        num_parents_mating=5,
        fitness_func= multi_fitness_func, #fitness_func,
        initial_population=initial_population,
        gene_space=list(range(21)),        # 0-19: AAs, 20: GAP
        mutation_type=point_mutation,
        crossover_type= pedigree_crossover,#"single_point", #tracking_crossover_test, # Uses PyGAD's standard single-point crossover
        mutation_percent_genes=20,
        keep_elitism=1,                     # Keeps top 2 solutions unchanged
        parent_selection_type= deterministic_nsga2_selection,      # 'nsga2' for multiobjective
        on_generation=log_outputs,
        random_seed = 42
    )

    #print(initial_population)  
    # Run evolution
    ga_instance.run()
    
    # Results Processing
    solution, solution_fitness, solution_idx = ga_instance.best_solution()
    final_ids = [int(gene) for gene in solution if gene != GAP_ID]
    final_seq = "".join([ID_TO_AA[i] for i in final_ids])
    
    print("\n--- EVOLUTION COMPLETED ---")
    print(f"Optimal Sequence Found : {final_seq}")
    print(f"Sequence Length        : {len(final_ids)}")
    #print(f"Engine Fitness Score   : {solution_fitness:.4f}")

    # Dump the master dictionary to a file
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(PEDIGREE, f, indent=4, sort_keys=True)

    # visualize #
    from utility.vis_utils import *
    diversity_data = pd.DataFrame(DIVERSITY)
    plot_diversity(diversity_data)