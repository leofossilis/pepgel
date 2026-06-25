import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def plot_diversity(diversity_data):
    col_1 = '#1f77b4'
    col_2 = '#d62728'

    fig, ax1 = plt.subplots(figsize=(9, 5), dpi=120)

    ax1.plot(diversity_data.gen,
            diversity_data.aa_position_diversity,
            linestyle='--', marker='s', markersize=4,color=col_2)

    ax1.tick_params(axis='y', labelcolor=col_2)


    ax2 = ax1.twinx()  
    ax2.plot(diversity_data.gen,
            diversity_data.unique_sequence_ratio, 
            marker='o', markersize=4,color=col_1)
    ax2.tick_params(axis='y', labelcolor=col_1)
    ax2.set_ylim(0, 1.05)


    ax1.set_xticks(diversity_data.gen)
    ax1.grid(True, linestyle=':', alpha=0.6)
    #plt.savefig("figures/diversity.png", dpi=300, bbox_inches='tight')
    plt.show()

    DIVERSITY = {'gen':[],
                'unique_sequence_ratio':[],
                'aa_position_diversity':[]}

def plot_pareto(dominated, pareto_front):
    
    # Render Trade-off Scatter Plot
    plt.figure(figsize=(9, 6), dpi=120)

    # Plot dominated sequence space
    plt.scatter(dominated['gravy'], dominated['tango'], 
                c='gainsboro', s=25, alpha=0.6, label='Dominated Variants', edgecolor='silver', linewidth=0.3)

    # Plot the Pareto front elite variants
    plt.scatter(pareto_front['gravy'], pareto_front['tango'], 
                c='#d62728', s=55, marker='*', zorder=3, label='Pareto Optimal Front', edgecolor='black', linewidth=0.5)

    # Draw a step-line to clearly bound the trade-off envelope
    plt.step(pareto_front['gravy'], pareto_front['tango'], 
            where='post', color='#d62728', linestyle='--', alpha=0.7, linewidth=1.5)

    # Formatting Layout
    #plt.title("Multi-Objective Optimization Landscape\nPeptide Length vs. TANGO Aggregation Propensity", fontsize=12, fontweight='bold', pad=15)
    plt.xlabel("Gravy [Goal: near 0]", fontsize=10, fontweight='bold')
    plt.ylabel("TANGO AGG Score [Goal: Maximize]", fontsize=10, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='none')

    plt.tight_layout()
    #plt.savefig("figures/multi_objective_pareto_front.png", dpi=300, bbox_inches='tight')
    plt.show()

def plot_lineage(generation_map, filtered_nodes, 
    strict_edges, strict_lineage_nodes, 
    coord_lookup, tango_cache, X_tsne_global, target_sequence):
    # Actual plotting of Generation stack
    fig = plt.figure(figsize=(12, 9), dpi=130)
    ax = fig.add_subplot(111, projection='3d')

    # sort the generations in the generation map
    sorted_generations = sorted(generation_map.keys())
    final_sc = None

    # =================================================================
    # LINEAGE TRACK THREAD WEAVER
    # =================================================================
    print("Weaving direct ancestor threads across planes...")
    for parent_seq, child_seq, event_type in strict_edges:
        if parent_seq in coord_lookup and child_seq in coord_lookup:
            p_coord = coord_lookup[parent_seq]
            c_coord = coord_lookup[child_seq]
            
            # Pull generation coordinates directly from nodes metadata tracking records
            p_gen = filtered_nodes[parent_seq]['first_gen']
            c_gen = filtered_nodes[child_seq]['first_gen']
            
            # Color coding: Crimson for point mutations, orange-red for crossovers
            line_color = '#D32F2F' if event_type == 'mutation' else '#d69d32'
            
            ax.plot(
                [p_coord[0], c_coord[0]], 
                [p_coord[1], c_coord[1]], 
                [p_gen, c_gen], 
                color=line_color, linestyle='--', linewidth=2.5, 
                alpha=0.95, zorder=999
            )

    # =================================================================
    # GENERATIONAL LAYER GENERATOR
    # =================================================================
    for gen in sorted_generations:
        gen_sequences = list(set(generation_map[gen]))
        if not gen_sequences:
            continue
        
        # Isolate global coordinates and target values 
        X_gen = np.array([coord_lookup[s] for s in gen_sequences])
        y_gen = np.array([tango_cache.get(s, 0.0) for s in gen_sequences])
        
        # Enforce flat planes: pins every sequence in this generation to a uniform Z height layer
        z_plane_heights = np.full(len(gen_sequences), gen)
        
        # for coloring the generation planes
        colors = plt.cm.plasma(np.linspace(1, 0, max(25, len(sorted_generations))))
        
        # Draw a transparent background boundary surface for visual clarity
        x_min, x_max = X_tsne_global[:, 0].min(), X_tsne_global[:, 0].max()
        y_min, y_max = X_tsne_global[:, 1].min(), X_tsne_global[:, 1].max()
        bx, by = np.meshgrid([x_min, x_max], [y_min, y_max])
        bz = np.full(bx.shape, gen)
        ax.plot_surface(bx, by, bz, 
                        color=colors[gen % len(colors)], 
                        alpha=0.03, rstride=1, cstride=1, 
                        zorder=gen-1,
                        edgecolor='none')
        
        # 2. independent wireframe for generation edges
        ax.plot_wireframe(
            bx, by, bz,
            rstride=1, cstride=1,
            color='black',         
            alpha=0.2,             # Explicitly set your edge line visibility here
            linestyle='--',
            linewidth=1.0,
            zorder=gen
        )
        
        # Dynamic styling arrays to cleanly isolate our target tree nodes from general background noise
        sizes = []
        edge_colors = []
        #alphas = []
        
        for s in gen_sequences:
            if s == target_sequence:
                sizes.append(160)
                edge_colors.append('#0000FF')  # Bold blue tracking boundary
                #alphas.append(1.0)
            elif s in strict_lineage_nodes:
                sizes.append(45)
                edge_colors.append('#d108c4')  # Hard black outline for ancestral nodes
                #alphas.append(0.95)
            else:
                sizes.append(20)               # Reduced size for background dots to reduce clutter
                edge_colors.append('none')
                #alphas.append(0.20)            # Highly transparent background trajectories
        
        # Individual 2D t-SNEs for each generation inside the 3D volume container
        final_sc = ax.scatter(
            X_gen[:, 0],             # t-SNE Dim 1 (Horizontal Axis X)
            X_gen[:, 1],             # t-SNE Dim 2 (Horizontal Axis Y)
            z_plane_heights,         # Evolution Timeline (Vertical Axis Z)
            c=y_gen,                 # Continuous structural aggregation liability
            cmap='viridis',          # Clear high-contrast colorbar scheme
            s=sizes,                 # Custom scaled vector sizing
            edgecolor=edge_colors, 
            linewidth=0.8, 
            #alpha=alphas,
            zorder=gen + 2           # Dictates rendering layout above the reference grid plane
        )

        # generation plane text labels
        ax.text(
            x=x_max + (x_max * 0.05), 
            y=y_max,                  
            z=gen,                    
            s=f"Gen {gen}", 
            color='black',  
            fontsize=9,
            fontweight='bold',
            va='center',      
            ha='left',                
            zdir='x',                 
            #rotation=15
        )

    # 3D Viewport Angle Tuning 
    ax.view_init(elev=22, azim=-55)

    # REMOVE ALL GRID, PANES, AND AXES
    ax.grid(False)             
    ax.axis('off')             

    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

    # Axis Label Corrections matching your actual tracking data topology
    ax.set_xlabel("t-SNE Dimension 1", labelpad=12, fontweight='bold')
    ax.set_ylabel("t-SNE Dimension 2", labelpad=12, fontweight='bold')
    ax.set_zlabel("Evolution Timeline (Generations)", labelpad=12, fontweight='bold')
    ax.set_title(f"Volumetric Pedigree Stacking Trajectory\nTarget: {target_sequence}", fontsize=13, fontweight='bold', pad=15)

    # Unified continuous scale colorbar
    if final_sc is not None:
        cbar = fig.colorbar(final_sc, ax=ax, shrink=0.55, aspect=18, pad=0.08)
        cbar.set_label('Structural Aggregation Liability (TANGO AGG Score)', rotation=270, labelpad=20, fontweight='bold')

    # Add lineage guide legend overlay
    custom_lines = [
        plt.Line2D([0], [0], color='#D32F2F', lw=2.5, label='Direct Mutation Link'),
        plt.Line2D([0], [0], color='#FF5722', lw=2.5, label='Direct Crossover Link'),
        plt.Line2D([0], [0], marker='o', color='none', markerfacecolor='none', markeredgecolor='black', markersize=8, label='Backbone Ancestor Node'),
        plt.Line2D([0], [0], marker='o', color='none', markerfacecolor='none', markeredgecolor='blue', markersize=10, label='Target Trajectory Leaf')
    ]
    ax.legend(handles=custom_lines, loc="upper left")

    plt.tight_layout()
    #plt.savefig(f"figures/{target_sequence}_evolution_trajectory.png", dpi=300, bbox_inches='tight')
    plt.show()
