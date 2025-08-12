
#Packages
import numpy as np  # NumPy for arrays
import torch  # PyTorch for tensors
import torch.nn as nn  # Neural network module
from torch.utils.data import DataLoader, TensorDataset  # Data loading utilities
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn.init as init


from params import params, ss, stch_params
from NK_utils import Pi_star, MC, quad_weight

def compute_residuals(state, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat):

    #unpack params
    σ_z, σ_m, scale, beta, delta, epsilon, rho, gamma_pi, gamma_y, alpha, theta, eta, mu,Pi_ss = (
        params.σ_z, params.σ_m, params.scale, params.beta, params.delta,
        params.epsilon, params.rho, params.gamma_pi, params.gamma_y,
        params.alpha, params.theta, params.eta, params.mu, params.Pi_ss
    )
    # Unpack state
    k = ss["k_ss"] * (1 + state[:, [0]])
    v = ss["v_ss"] * (1 + state[:, [1]])
    z = scale * σ_z * state[:, [2]]
    epsilon_m = scale * σ_m *state[:, [3]]

    # Policy functions
    l = l_hat(state)
    k_prime = k_hat(state)
    g_1 = g1_hat(state)
    g_2 = (1/mu) * g_1
    Π = Pi_hat(state)

    # Intertemporal equations
    λ = lambda_hat(state)
    c= 1.0/λ 
    Π_star = Pi_star(Π)
    v_prime = theta * v * (Π ** epsilon) + (1 - theta) * (Π_star ** (-epsilon))
    y = (1.0 / v_prime) * torch.exp(z) * (k ** alpha) * (l ** (1 - alpha))

 
    w = ss["psi"] * (l ** eta) * (1.0 / λ)
    r = (alpha / (1 - alpha)) * l * (1.0 / k) * w
    mc = MC(z, w, r)
    R =  torch.clamp(((Π / Pi_ss) ** gamma_pi) * ((y / ss["y_ss"]) ** gamma_y) * ss["R_ss"] * torch.exp(epsilon_m), min = 0.99999999999999)

    # Next-period state
    state_k_prime = (1.0 / ss["k_ss"]) * (k_prime - ss["k_ss"])
    state_v_prime = (1.0 / ss["v_ss"]) * (v_prime - ss["v_ss"])
    state_zeta_prime = (rho * z) / (scale * σ_z)
    epsilon_m_tp1 = torch.zeros_like(epsilon_m)
    state_prime = torch.cat((state_k_prime, state_v_prime, state_zeta_prime, epsilon_m_tp1), dim=1)

    # Next-period variables
    λ_prime = lambda_hat(state_prime)
    Π_prime = Pi_hat(state_prime)
    l_prime = l_hat(state_prime)
    w_prime = ss["psi"] * (1.0 / λ_prime) * (l_prime ** eta)
    r_prime = (alpha / (1 - alpha)) * l_prime * w_prime * (1.0 / k_prime)

    g_1_prime = g1_hat(state_prime)
    g_2_prime = (1/mu) * g_1_prime
    Π_star_prime = Pi_star(Π_prime)

    # Residuals (unchanged logic)
    res_1 = 1.0 - ((1.0 / λ) * beta * (R * λ_prime / Π_prime))                    # HH.3
    res_2 = 1.0 - ((1.0 / λ) * beta * (λ_prime * (1.0 + r_prime - delta)))       # HH.4
    res_3 = 1.0 - ((1.0 / g_1) * (λ * mc * y + (beta * theta * (Π_prime ** epsilon) * g_1_prime)))  # F.3
    res_4 = 1.0 - ((1.0 / g_2) * (λ * Π_star * y + (beta * theta * (Π_prime ** (epsilon - 1)) * (Π_star / Π_star_prime) * g_2_prime)))  # F.4
    res_6 = 1.0 - ((1.0 / c) * (y + (1 - delta) * k - k_prime))                  # MC.2

    return res_1, res_2, res_3, res_4, res_6




def equilibrium_loss_full_batch(states, L_sim: int , l_hat, k_hat, lambda_hat, Pi_hat, g1_hat, β=0.99):
    """
    states : (⋯, 4)   – any layout that `compute_residuals` understands
    L_sim  : int      – length of each mini-simulation  (episodes repeat every L_sim)
    β      : float    – discount factor (default 0.99): 

    The discount sequence 1, β, β², … restarts every L_sim steps.
    Idea is simple: put more weights to the points with steady state k and z shock
    """

    res_list = compute_residuals(states, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat)          # e.g. (B , T , 1) or (T , 1) …

    # --- build weights -------------------------------------------------------
    R0   = res_list[0]                            # pick one residual to see the shape
    T    = R0.shape[-2]                           # “second-last” dim is always time
    idx  = torch.arange(T, dtype=R0.dtype, device=R0.device) % L_sim
    w1d  = (β ** idx) / (β ** idx).mean()         # mean weight = 1 over a full path

    # reshape to broadcast over every dimension except the time dim (−2)
    w_shape = (1,) * (R0.dim() - 2) + (T, 1)      # …… (1, 1, …, T, 1)
    w      = w1d.view(w_shape)                    # now w has same ndims as R

    # --- aggregate loss ------------------------------------------------------
    loss = 0.0
    for R in res_list:
        loss += (w * R.pow(2)).mean()

    return loss

def validate_on_trajectory(val_trajectory, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat):
    """
    Evaluate average residual loss on the whole validation trajectory in one shot.
    """
    val_flat = val_trajectory.view(-1, 4)  # shape = (T * n_sim, 4)
    res_1, res_2, res_3, res_4 , res_5= compute_residuals(val_flat, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat)

    loss_1 = res_1.pow(2).mean()
    loss_2 = res_2.pow(2).mean()
    loss_3 = res_3.pow(2).mean()
    loss_4 = res_4.pow(2).mean()
    loss_5 = res_5.pow(2).mean()
    total_loss = loss_1 + loss_2 + loss_3 + loss_4 +loss_5 

    return {
        "total_loss": total_loss.item(),
        "loss_1": loss_1.item(),
        "loss_2": loss_2.item(),
        "loss_3": loss_3.item(),
        "loss_4": loss_4.item(),
        "loss_5": loss_5.item(),
    }


########################################################################
# Stochastic residuals


def compute_residuals_stoch(state, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat):

    #upack params:
    σ_z, σ_m, scale, beta, delta, epsilon, rho, gamma_pi, gamma_y, alpha, theta, eta, mu,Pi_ss = (
        params.σ_z, params.σ_m, params.scale, params.beta, params.delta,
        params.epsilon, params.rho, params.gamma_pi, params.gamma_y,
        params.alpha, params.theta, params.eta, params.mu, params.Pi_ss
    )
    eps_z_flat, eps_m_flat, Nquad = (stch_params.eps_z_flat, stch_params.eps_m_flat, stch_params.Nquad)
    # Unpack state
    k = ss["k_ss"] * (1 + state[:, [0]])
    v = ss["v_ss"] * (1 + state[:, [1]])
    z = scale * σ_z * state[:, [2]]
    epsilon_m = scale * σ_m *state[:, [3]]

    # Policy functions
    l = l_hat(state)
    k_prime = k_hat(state)
    g_1 = g1_hat(state)
    g_2 = (1/mu) * g_1
    Π = Pi_hat(state)

    # Intertemporal equations
    λ = lambda_hat(state)
    c= 1.0/λ 
    Π_star = Pi_star(Π)
    v_prime = theta * v * (Π ** epsilon) + (1 - theta) * (Π_star ** (-epsilon))
    y = (1.0 / v_prime) * torch.exp(z) * (k ** alpha) * (l ** (1 - alpha))

 
    w = ss["psi"] * (l ** eta) * (1.0 / λ)
    r = (alpha / (1 - alpha)) * l * (1.0 / k) * w
    mc = MC(z, w, r)
    R =  torch.clamp(((Π / Pi_ss) ** gamma_pi) * ((y / ss["y_ss"]) ** gamma_y) * ss["R_ss"] * torch.exp(epsilon_m), 0.99999999999999)

    # ===============================================================
    #   EXPECTATIONS  E₁ … E₄   (vectorised over all quadrature nodes)
    # ===============================================================
    B = state.shape[0]                          # mini-batch size

    # broadcast shocks to the batch
    eps_z_b  = eps_z_flat.unsqueeze(0)             # (1, Nquad)
    eps_m_b  = eps_m_flat.unsqueeze(0)             # (1, Nquad)
        
    z_prime      = rho * z + eps_z_b               # (B, Nquad)
    eps_m_tp1    = eps_m_b.expand(B, -1)           # (B, Nquad)
    eps_m_tilde_tp1 = eps_m_tp1/ (scale * σ_m)
    ζ_prime      =  z_prime / (scale * σ_z)     # (B, Nquad)

    state_kp = (k_prime - ss["k_ss"]) / ss["k_ss"]          # (B,1)
    state_vp = (v_prime - ss["v_ss"]) / ss["v_ss"]      # (B,1)
    # deterministic parts (still 2-D)
    k_state = state_kp.expand(-1, Nquad)           # (B, Nquad)
    v_state = state_vp.expand(-1, Nquad)           # (B, Nquad)


    # stack → (B, Nquad, 4) then flatten → (B*Nquad, 4)
    state_prime = torch.stack(
            (k_state, v_state, ζ_prime, eps_m_tilde_tp1),    # every tensor (B,Nquad)
            dim=2                                      # stack along 3rd axis
     ).reshape(-1, 4)                               # flatten to (B*Nquad,4)

    # ---------------- policy functions at t+1 -----------------------
    λ_p   =  lambda_hat(state_prime).view(B, Nquad, 1)
    Π_p   =  Pi_hat(state_prime).view(B, Nquad, 1)
    l_p   =  l_hat(state_prime).view(B, Nquad, 1)
    g1_p  =  g1_hat(state_prime).view(B, Nquad, 1)
    g2_p = (1/mu) * g1_p
    Πs_p  =  Pi_star(Π_p)

    w_p   = ss["psi"] * l_p.pow(eta) / λ_p
    r_p   = (alpha / (1 - alpha)) * l_p * w_p / k_prime.unsqueeze(1)

    # ---------------- quadrature expectations -----------------------
    Π_star_exp = Π_star.unsqueeze(1)            # (B,1)→(B,Nq,1) broadcast

    E_1 = quad_weight( λ_p * (1.0 + r_p - delta) )
    E_2 = quad_weight( λ_p / Π_p )
    E_3 = quad_weight( Π_p.pow(epsilon) * g1_p )
    E_4 = quad_weight( Π_p.pow(epsilon - 1)
                           * (Π_star_exp / Πs_p) * g2_p )


    # Residuals (unchanged logic)
    res_1 = 1.0 - ((1.0 / λ) * beta * (R *E_2))                    # HH.3
    res_2 = 1.0 - ((1.0 / λ) * beta * E_1)       # HH.4
    res_3 = 1*(1.0 - ((1.0 / g_1) * (λ * mc * y + beta * theta * E_3)))  # F.3
    res_4 = 1*(1.0 - ((1.0 / g_2) * (λ * Π_star * y + beta * theta * E_4)) ) # F.4
    res_6 = 1.0 - ((1.0 / c) * (y + (1 - delta) * k - k_prime))                  # MC.2

    return res_1, res_2, res_3, res_4, res_6


def compute_residuals_stoch_diag(state, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat):
    #upack params:
    σ_z, σ_m, scale, beta, delta, epsilon, rho, gamma_pi, gamma_y, alpha, theta, eta, mu,Pi_ss = (
        params.σ_z, params.σ_m, params.scale, params.beta, params.delta,
        params.epsilon, params.rho, params.gamma_pi, params.gamma_y,
        params.alpha, params.theta, params.eta, params.mu, params.Pi_ss
    )
    eps_z_flat, eps_m_flat, Nquad = (stch_params.eps_z_flat, stch_params.eps_m_flat, stch_params.Nquad)

    # Unpack state
    k = ss["k_ss"] * (1 + state[:, [0]])
    v = ss["v_ss"] * (1 + state[:, [1]])
    z = scale * σ_z * state[:, [2]]
    epsilon_m = scale * σ_m * state[:, [3]]

    # Policy functions
    l = l_hat(state)
    k_prime = k_hat(state)
    g_1 = g1_hat(state)
    g_2 = (1/mu) * g_1
    Π = Pi_hat(state)

    # Intertemporal equations
    λ = lambda_hat(state)
    c= 1.0/λ 
    Π_star = Pi_star(Π)
    v_prime = theta * v * (Π ** epsilon) + (1 - theta) * (Π_star ** (-epsilon))
    y = (1.0 / v_prime) * torch.exp(z) * (k ** alpha) * (l ** (1 - alpha))

 
    w = ss["psi"] * (l ** eta) * (1.0 / λ)
    r = (alpha / (1 - alpha)) * l * (1.0 / k) * w
    mc = MC(z, w, r)
    R =  torch.clamp(((Π / Pi_ss) ** gamma_pi) * ((y / ss["y_ss"]) ** gamma_y) * ss["R_ss"] * torch.exp(epsilon_m), 0.99999999999999)

    # ===============================================================
    #   EXPECTATIONS  E₁ … E₄   (vectorised over all quadrature nodes)
    # ===============================================================
    B = state.shape[0]                          # mini-batch size

    # broadcast shocks to the batch
    eps_z_b  = eps_z_flat.unsqueeze(0)             # (1, Nquad)
    eps_m_b  = eps_m_flat.unsqueeze(0)             # (1, Nquad)
        
    z_prime      = rho * z + eps_z_b               # (B, Nquad)
    eps_m_tp1    = eps_m_b.expand(B, -1)           # (B, Nquad)
    eps_m_tilde_tp1 = eps_m_tp1/ (scale * σ_m)
    ζ_prime      = z_prime / (scale * σ_z)     # (B, Nquad)

    state_kp = (k_prime - ss["k_ss"]) / ss["k_ss"]          # (B,1)
    state_vp = (v_prime - ss["v_ss"]) / ss["v_ss"]      # (B,1)
    # deterministic parts (still 2-D)
    k_state = state_kp.expand(-1, Nquad)           # (B, Nquad)
    v_state = state_vp.expand(-1, Nquad)           # (B, Nquad)


    # stack → (B, Nquad, 4) then flatten → (B*Nquad, 4)
    state_prime = torch.stack(
            (k_state, v_state, ζ_prime, eps_m_tilde_tp1),    # every tensor (B,Nquad)
            dim=2                                      # stack along 3rd axis
     ).reshape(-1, 4)                               # flatten to (B*Nquad,4)

    # ---------------- policy functions at t+1 -----------------------
    λ_p   =  lambda_hat(state_prime).view(B, Nquad, 1)
    Π_p   =  Pi_hat(state_prime).view(B, Nquad, 1)
    l_p   =  l_hat(state_prime).view(B, Nquad, 1)
    g1_p  =  g1_hat(state_prime).view(B, Nquad, 1)
    g2_p = (1/mu) * g1_p
    Πs_p  =  Pi_star(Π_p)

    w_p   = ss["psi"] * l_p.pow(eta) / λ_p
    r_p   = (alpha / (1 - alpha)) * l_p * w_p / k_prime.unsqueeze(1)

    # ---------------- quadrature expectations -----------------------
    Π_star_exp = Π_star.unsqueeze(1)            # (B,1)→(B,Nq,1) broadcast

    E_1 = quad_weight( λ_p * (1.0 + r_p - delta) )
    E_2 = quad_weight( λ_p / Π_p )
    E_3 = quad_weight( Π_p.pow(epsilon) * g1_p )
    E_4 = quad_weight( Π_p.pow(epsilon - 1)
                           * (Π_star_exp / Πs_p) * g2_p )


    # Residuals (unchanged logic)
    res_1 = 1.0 - ((1.0 / λ) * beta * (R *E_2))                    # HH.3
    res_2 = 1.0 - ((1.0 / λ) * beta * E_1)       # HH.4
    res_3 = 1.0 - ((1.0 / g_1) * (λ * mc * y + beta * theta * E_3))  # F.3
    res_4 = 1.0 - ((1.0 / g_2) * (λ * Π_star * y + beta * theta * E_4))  # F.4
    res_6 = 1.0 - ((1.0 / c) * (y + (1 - delta) * k - k_prime))                  # MC.2
    loss  = res_1 + res_2 + res_3 + res_4 + res_6
    return loss

def equilibrium_loss_full_batch_stoch(states, L_sim, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat, β =0.999):
    """
    states : (⋯, 4)   – any layout that `compute_residuals` understands
    L_sim  : int      – length of each mini-simulation  (episodes repeat every L_sim)
    β      : float    – discount factor (default 0.99)

    The discount sequence 1, β, β², … restarts every L_sim steps.
    """

    res_list = compute_residuals_stoch(states, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat)          # e.g. (B , T , 1) or (T , 1) …

    # --- build weights -------------------------------------------------------
    R0   = res_list[0]                            # pick one residual to see the shape
 

    T    = R0.shape[-2]                           # “second-last” dim is always time
    idx  = torch.arange(T, dtype=R0.dtype, device=R0.device) % L_sim
    w1d  = (β ** idx) / (β ** idx).mean()         # mean weight = 1 over a full path

    # reshape to broadcast over every dimension except the time dim (−2)
    w_shape = (1,) * (R0.dim() - 2) + (T, 1)      # …… (1, 1, …, T, 1)
    w      = w1d.view(w_shape)                    # now w has same ndims as R

    # --- aggregate loss ------------------------------------------------------
    loss = 0.0
    for R in res_list:
        loss += (w * R.pow(2)).mean()

    return loss



def validate_on_trajectory_stoch(val_trajectory, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat):
    
    val_flat = val_trajectory.view(-1, 4)  # shape = (T * n_sim, 4)
    res_1, res_2, res_3, res_4 , res_5= compute_residuals_stoch(val_flat, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat)

    loss_1 = res_1.pow(2).mean()
    loss_2 = res_2.pow(2).mean()
    loss_3 = res_3.pow(2).mean()
    loss_4 = res_4.pow(2).mean()
    loss_5 = res_5.pow(2).mean()
    total_loss = loss_1 + loss_2 + loss_3 + loss_4 +loss_5 


    return {
        "total_loss": total_loss.item(),
        "loss_1": loss_1.item(),
        "loss_2": loss_2.item(),
        "loss_3": loss_3.item(),
        "loss_4": loss_4.item(),
        "loss_5": loss_5.item(),
    }
