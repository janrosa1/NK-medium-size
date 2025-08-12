# NK_batch_runner.py

from NK_solution_seed import solve_and_generate_irf
from NK_saving_plotting import plot_irf_with_bands  # ensure this is defined there or import from separate file

def main():
    num_seeds = 100
    shock_z0 = -0.007

    # --- Step 1: Run simulations for each seed ---
    for seed in range(num_seeds):
        print(f"\n🔁 Running torch seed {seed}")
        solve_and_generate_irf(seed, shock_z0=shock_z0)

    # --- Step 2: Plot results across seeds ---
    variables = ["k", "v", "y", "c", "g1", "pi","l"]
    plot_irf_with_bands(
        folder="IRF_files/",
        pattern="IRF_seed_*.csv",
        variables=variables,
        savefig=True,
        name = "seed_torch_exp_1007"
    )

    plot_irf_with_bands(
        folder="IRF_files/",
        pattern="IRF_noisy_seed_*.csv",
        variables=variables,
        savefig=True,
        name = "seed_torch_exp_noisy_1007"
    )

if __name__ == "__main__":
    main()
