import os
import random
import numpy as np
import matplotlib.pyplot as plt
from ga_rl_rcpsp import parse_compact_rcp, run_ga_with_rl, plot_rl_dynamics

def main():
    CAMPAIGN = {
        "J30": ("j30_ins", 500),
        "J60": ("j60_ins", 500),
        "J120": ("j120_ins", 300),
    }
    REPRESENTATIVE_SEED = 42

    for set_name, (folder, max_gens) in CAMPAIGN.items():
        if not os.path.isdir(folder):
            print(f"Skipping {set_name}: folder '{folder}' not found.")
            continue
            
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".rcp"))
        if not files:
            continue
            
        inst = files[0] # Choose the first instance
        
        print(f"Generating plots for {set_name} (Instance: {inst}, Seed: {REPRESENTATIVE_SEED})...")
        random.seed(REPRESENTATIVE_SEED)
        np.random.seed(REPRESENTATIVE_SEED)
        
        # Run just this one instance
        prob = parse_compact_rcp(os.path.join(folder, inst))
        res = run_ga_with_rl(prob, generations=max_gens, control_mode="joint", verbose=False)
        
        # Figure 3: Full dynamics (4-panel)
        plot_rl_dynamics(res, rl_interval=5, save_path=f"fig3_{set_name}_dynamics.png")
        
        # Figures 1 & 2: Rates and Diversity
        if res.get("mu_list"):
            gens = np.arange(1, len(res["mu_list"]) + 1) * 5
            
            # Figure 1: Rates
            fig1, ax1 = plt.subplots(figsize=(8, 4))
            ax1.step(gens, res["mu_list"], where="post", label="mutation rate mu")
            ax1.step(gens, res["cr_list"], where="post", label="crossover rate cr")
            ax1.set_xlabel("generation")
            ax1.legend()
            ax1.grid(True)
            ax1.set_title(f"{set_name} {inst}: rate trajectories at decision points")
            fig1.savefig(f"fig1_{set_name}_rates.png", dpi=150, bbox_inches="tight")
            plt.close(fig1)
            
            # Figure 2: Diversity
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            ax2.step(gens, res["div_list"], where="post", color="firebrick")
            ax2.set_xlabel("generation")
            ax2.set_ylabel("Kendall diversity")
            ax2.grid(True)
            ax2.set_title(f"{set_name} {inst}: population diversity at decision points")
            fig2.savefig(f"fig2_{set_name}_diversity.png", dpi=150, bbox_inches="tight")
            plt.close(fig2)
            
            print(f"  -> Saved fig1_{set_name}_rates.png, fig2_{set_name}_diversity.png, and fig3_{set_name}_dynamics.png")

if __name__ == "__main__":
    main()
