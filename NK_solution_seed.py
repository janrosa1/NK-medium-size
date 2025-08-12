#Packages
import numpy as np  # NumPy for arrays
import torch  # PyTorch for tensors
import torch.nn as nn  # Neural network module
from torch.utils.data import DataLoader, TensorDataset  # Data loading utilities
import torch.optim as optim
import matplotlib.pyplot as plt  # For plotting
from matplotlib import cm  # Colormap for plots
import torch.optim.lr_scheduler as lr_scheduler
import pandas as pd
import torch.nn.init as init

from params import params, ss, stch_params


from NK_simulations import simulate_grid_tensor, re_sampling_n_sim_from_z0, re_sampling_n_sim
from NK_NN_architecture import NN_l, NN_k, NN_lambda, NN_Pi, NN_g1
from NK_residuals import equilibrium_loss_full_batch, compute_residuals, compute_residuals_stoch, equilibrium_loss_full_batch_stoch, compute_residuals_stoch_diag, validate_on_trajectory_stoch
from NK_saving_plotting import IRF_plot, IRF_generation, save_irf_to_csv_wide


def solve_and_generate_irf(seed_torch:int, shock_z0: float = -0.007, filename: str | None = None):
    """
    Runs full solution pipeline with given seed: initializes models, trains, computes IRF, and saves output.

    Parameters:
    - seed: int – seed for reproducibility
    - shock_z0: float – shock used for IRF generation
    - filename: str – optional CSV output path

    Returns:
    - paths: IRFPaths – namedtuple with IRF paths
    """


    torch.manual_seed(seed_torch)

    # First step: constract an initial  grid based on log-linearize model
    # we want many short simulations aroung staedy state 
    sample = simulate_grid_tensor(N= 12*12, T=4, k0=0.00, v0=-0.000, z0=0.0, sigma_start =0,seed=seed_torch)
    sample = sample.reshape(-1,4) #keep sample in the (4*N_sim, 4) size


    # Second step: construct neural net
    # Define neural net model
    # Define neural net model
    l_hat      = NN_l(global_model_seed=seed_torch)
    k_hat      = NN_k(global_model_seed=seed_torch)
    lambda_hat = NN_lambda(global_model_seed=seed_torch)
    Pi_hat     = NN_Pi(global_model_seed=seed_torch)
    g1_hat     = NN_g1(global_model_seed=seed_torch)

    # Collect all parameters for training
    all_params = list(
        l_hat.parameters()
    ) + list(
        k_hat.parameters()
    ) + list(
        lambda_hat.parameters()
    ) + list(
        Pi_hat.parameters()
    ) + list(
        g1_hat.parameters()
    )


    # Third step: pr-training: solve the non-linear deterministic model  
    # Define optimizer and scheduler for pre-training
    optimizer = torch.optim.RAdam(all_params, lr=3e-4)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)
    num_epochs_pt = 200
    batch_size = 64 #optimal so far batch size
    #define training
    train_dataset = TensorDataset(sample)
    train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle= False)
    for epoch in range(num_epochs_pt):
        for batch in train_loader:  
            optimizer.zero_grad()
            state = batch[0]

            loss = equilibrium_loss_full_batch(state, 4,  l_hat, k_hat, lambda_hat, Pi_hat, g1_hat) #compute loss

            # Backpropagation and optimizer step
            loss.backward()

            optimizer.step()
        if epoch == num_epochs_pt-1: #we can also add validation but it's not very informative

            res_1, res_2, res_3, res_4 , res_6= compute_residuals(state,  l_hat, k_hat, lambda_hat, Pi_hat, g1_hat)

            loss_1 = res_1.pow(2).mean()
            loss_2 = res_2.pow(2).mean()
            loss_3 = res_3.pow(2).mean()
            loss_4 = res_4.pow(2).mean()
            loss_6 = res_6.pow(2).mean()
            print(f'Pre-training losses:, Loss_1: {loss_1.item():.8f}, Loss_2: {loss_2.item():.8f}, Loss_3: {loss_3.item():.8f}, Loss_4: {loss_4.item():.8f},Loss_6: {loss_6.item():.8f}')

    # Replace `seed_torch` if needed
    l_hat_pt      = NN_l(global_model_seed=seed_torch)
    k_hat_pt      = NN_k(global_model_seed=seed_torch)
    lambda_hat_pt = NN_lambda(global_model_seed=seed_torch)
    Pi_hat_pt     = NN_Pi(global_model_seed=seed_torch)
    g1_hat_pt     = NN_g1(global_model_seed=seed_torch)

    # Load trained weights
    l_hat_pt.load_state_dict(l_hat.state_dict())
    k_hat_pt.load_state_dict(k_hat.state_dict())
    lambda_hat_pt.load_state_dict(lambda_hat.state_dict())
    Pi_hat_pt.load_state_dict(Pi_hat.state_dict())
    g1_hat_pt.load_state_dict(g1_hat.state_dict())   
    #Step 4: resample grid for the main training: use the simulated paths from pre-training
    sample = re_sampling_n_sim_from_z0(
                    z0=torch.zeros(40),
                    T_dgp=4,
                    k_hat=k_hat_pt,
                    Pi_hat=Pi_hat_pt,
                    noise_std=0.00,
                    shocks =True,
                ).detach().view(-1,4)
    mean = sample.mean(dim=0, keepdim=True)
    centered_sample = sample - mean
    cov_matrix = centered_sample.T @ centered_sample / (sample.shape[0] - 1)  # shape (4,4)

    #Step 5: Main training
    epoch_resampled = 0
    optimizer = torch.optim.RAdam(all_params, lr=3e-4)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)
    num_epochs = 1000
    pts_per_round = 160 #128/4 points create - its total number of 1-dim points to create! 
    σ_z= params.σ_z
    for epoch in range(num_epochs):
        for batch in train_loader:  
            optimizer.zero_grad()
            state = batch[0]

            # Compute residuals and loss
            loss = equilibrium_loss_full_batch_stoch(state, 4, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat)

            # Backpropagation and optimizer step
            loss.backward()

            optimizer.step()

        # Validation step every epoch
        with torch.no_grad(): 
            val = re_sampling_n_sim(128, k_hat, Pi_hat, n_sim=1, noise_std=0.00).detach()
            val_2 = re_sampling_n_sim(64, k_hat, Pi_hat, n_sim=1, noise_std=0.00).detach()

            val_metrics = validate_on_trajectory_stoch(val_2, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat)
            val_state = val.view(-1, 4)[127, :]
            val_start = val.view(-1, 4)[1, :]
            k_val = ss['k_ss'] * (1.0 + val_state[0])
            val_check = abs((k_val.item() - ss['k_ss']) / ss['k_ss'])
            if val_metrics["total_loss"] < 1e-6 and val_check<1e-5 and loss <5e-5 and (epoch - epoch_resampled)>100:
                print(f"Epoch [{epoch+1}/{num_epochs}], Validation Losses:",
                    ", ".join(f"{k}: {v:.8f}" for k, v in val_metrics.items()))
                break
            #restarting
            if val_check>1e-2 and epoch -epoch_resampled >100:
                sample = re_sampling_n_sim_from_z0(
                    z0=torch.zeros(40),
                    T_dgp=4,
                    k_hat=k_hat_pt,
                    Pi_hat=Pi_hat_pt,
                    noise_std=0.00,
                    shocks =True,
                ).detach().view(-1,4)
                epoch_resampled=epoch    
                print("resampling")
        scheduler.step() 
        # Periodic add adaptive sampling -  add points where we got worse residuals 
        if ((epoch + 1) % 100 == 0):
            print("add to data")
            with torch.no_grad():
                err = compute_residuals_stoch_diag(sample, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat).abs().max(dim=1).values
            worst_idx = torch.topk(err, k=min(pts_per_round//4, len(sample))).indices
            centres   = sample[worst_idx]                           # hotspots
        
            # ---- 3d. sprinkle new points around largest errors -------------
            #   draw N(0,σ²) noise, shrink σ each round this is a paramnter that can be tuned for better results
            scale = σ_z * (0.6 ** (epoch / 100))
            cov_scaled = cov_matrix * (scale ** 2)

            # Cholesky decomposition for efficient sampling
            L = torch.linalg.cholesky(cov_scaled + 1e-8 * torch.eye(4))  # small jitter for stability

            # draw noise for each centre
            noise = torch.randn_like(centres) @ L.T  # shape: (n_centres, 4)
            new_pts = centres + noise

            # add to sample
            sample = torch.unique(torch.vstack([sample, new_pts]), dim=0)
            train_dataset = TensorDataset(sample.view(-1, 4))
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

            
        # Logging every 100 epochs
        if (epoch + 1) % 100 == 0:
            res_1, res_2, res_3, res_4 , res_6= compute_residuals_stoch(state, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat)

            loss_1 = res_1.pow(2).mean()
            loss_2 = res_2.pow(2).mean()
            loss_3 = res_3.pow(2).mean()
            loss_4 = res_4.pow(2).mean()
            loss_6 = res_6.pow(2).mean()
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss_1: {loss_1.item():.8f}, Loss_2: {loss_2.item():.8f}, Loss_3: {loss_3.item():.8f}, Loss_4: {loss_4.item():.8f},Loss_6: {loss_6.item():.8f}')

    print(f"Epoch [{epoch+1}/{num_epochs}], Validation Losses:",
                  ", ".join(f"{k}: {v:.8f}" for k, v in val_metrics.items()))
    #Lastly, plot results

    paths = IRF_generation( l_hat, k_hat, lambda_hat, Pi_hat, g1_hat, shock_z0=shock_z0, shock_m0 =0.0)
    #NN are computed, this seed set is to have just the same shocks 
    torch.manual_seed(123)
    paths2 = IRF_generation( l_hat, k_hat, lambda_hat, Pi_hat, g1_hat, shock_z0=shock_z0, shock_m0 =0.0, shocks =True, T_test= 50)

    if filename is None:
        filename = f"IRF_files/IRF_seed_{seed_torch}.csv"
    save_irf_to_csv_wide(paths, filename)

    filename2 = f"IRF_files/IRF_noisy_seed_{seed_torch}.csv"
    save_irf_to_csv_wide(paths2, filename2)
