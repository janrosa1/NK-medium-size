import torch
import numpy as np 
from params import params, ss
from NK_utils import Pi_star, MC 



def simulate_grid_tensor(
    N, T,
    k0, v0, z0,
    sigma_start=0.0,
    shock_z = True,
    shock_m = True, 
    seed=None,
    device="cpu",
    dtype=torch.float64,
):
    """
    Simulate a grid of (k, v, z/(3σ_z), ε_m) over T periods and N simulations.

    Returns
    -------
    sim_data : torch.Tensor, shape = (N, T, 4)
        Columns: k, v, z_scaled = z/(3σ_z), ε_m
    """
    if seed is not None:
        np.random.seed(seed)


    σ_z, σ_m, scale, beta, delta, epsilon, rho, gamma_pi, gamma_y, alpha, theta, eta, mu = (
        params.σ_z, params.σ_m, params.scale, params.beta, params.delta,
        params.epsilon, params.rho, params.gamma_pi, params.gamma_y,
        params.alpha, params.theta, params.eta, params.mu
    )

    # — linear transition system in (k, v, z) —
    A = np.array([
        [ 0.948092, -0.017105,  0.134771],
        [-0.045589,  0.902927, -0.257260],
        [ 0.000000,  0.000000,  0.950000],
    ])
    B = np.array([
        [ 0.141864, -0.179882],
        [-0.270800, -0.020730],
        [ 1.000000,  0.000000],
    ])

    A_t = torch.tensor(A, dtype=dtype, device=device)
    B_t = torch.tensor(B, dtype=dtype, device=device)

    sim_data = torch.zeros((N, T, 4), dtype=dtype, device=device)
 
    for n in range(N):
        # initial state with small noise
        x = torch.tensor([
            k0 ,
            v0 ,
            0.0 + np.random.normal(0, sigma_start),
        ], dtype=dtype, device=device)

        for t in range(T):
            if t ==0:
                e_z = z0
            else:
                if shock_z == True:
                    e_z = 0.0 + np.random.normal(0, σ_z)
                else:
                    e_z = 0.0


            if shock_m == True:
                e_m = 0.0 + np.random.normal(0, σ_m)
            else:
                e_m =0.0
            shock = torch.tensor([e_z, e_m], dtype=dtype, device=device)

            # one-step update in (k, v, z)
            x = A_t @ x + B_t @ shock
            value_k = ss['k_ss']*torch.exp(x[0])
            value_v = ss['v_ss']*torch.exp(x[1])
            
            sim_data[n, t, 0] = (value_k - ss['k_ss'] )/(ss['k_ss'])             # k
            sim_data[n, t, 1] = (value_v - ss['v_ss'] )/(ss['v_ss'])                   # v
            sim_data[n, t, 2] = x[2]/ (scale * σ_z)      # z_scaled
            sim_data[n, t, 3] = e_m / (scale * σ_m)                    # ε_m

    return sim_data



def re_sampling_n_sim(
        T_dgp: int,
        k_hat,                # NN:  (B,4) → (B,)
        Pi_hat,               # NN:  (B,4) → (B,)
        n_sim: int = 1,       # number of parallel paths
        epsilon_m_dgp: torch.Tensor | None = None,  # shape (T_dgp,)
        start_z = -0.007,
        start_m = 0.00,

        noise_std: float | None = None,             # optional iid noise σ for all four state vars
        device: torch.device | None = None,

):
    """
    Create the sample from magic -0.007 shock

    Returns
    -------
    sample : (T_dgp, n_sim, 4)  ɸ-scaled states; column order = (k̃, ṽ, ζ, ε_m).
    """

    σ_z, σ_m, scale, beta, delta, epsilon, rho, gamma_pi, gamma_y, alpha, theta, eta, mu = (
        params.σ_z, params.σ_m, params.scale, params.beta, params.delta,
        params.epsilon, params.rho, params.gamma_pi, params.gamma_y,
        params.alpha, params.theta, params.eta, params.mu
    )
    dtype = torch.float64
    if device is None:
        device = torch.device("cpu")

    # ---------- allocate output tensor ---------------------------------------
    sample = torch.zeros((T_dgp, n_sim, 4), dtype=dtype, device=device)

    # ---------- initial state s₀ ---------------------------------------------
    if noise_std is not None:
        z0_start = 1 / (scale * σ_z) * (start_z + noise_std * torch.randn(n_sim, 1, dtype=dtype, device=device))
    else:
        z0_start = torch.full((n_sim, 1), start_z / (scale * σ_z), dtype=dtype, device=device)

    eps0 = torch.full((n_sim, 1), start_m / (scale * σ_m), dtype=dtype, device=device)

    sample[0] = torch.cat((
        torch.zeros((n_sim, 1), dtype=dtype, device=device),   # k̃₀
        torch.zeros((n_sim, 1), dtype=dtype, device=device),   # ṽ₀
        z0_start,                                              # ζ₀
        eps0                                                   # εₘ₀
    ), dim=1)

    # ---------- recurrent simulation ----------------------------------------
    for t in range(T_dgp - 1):
        s_t = sample[t]  # (n_sim, 4)
        k_t = ss["k_ss"] * (1 + s_t[:, 0])
        v_t = ss["v_ss"] * (1 + s_t[:, 1])
        z_t = s_t[:, 2] * scale * σ_z

        # NN predictions
        k_tp1 = k_hat(s_t).squeeze(-1)
        Pi_t = Pi_hat(s_t).squeeze(-1)
        Pi_star_t = Pi_star(Pi_t).squeeze(-1)

        v_tp1 = theta * v_t * Pi_t.pow(epsilon) + (1 - theta) * Pi_star_t.pow(-epsilon)
        z_tp1 = rho * z_t

        k_tilde_tp1 = (k_tp1 - ss["k_ss"]) / ss["k_ss"]
        v_tilde_tp1 = (v_tp1 - ss["v_ss"]) / ss["v_ss"]
        zeta_tp1 = z_tp1 / (scale * σ_z)

        # ε_m path
        if epsilon_m_dgp is not None:
            eps_tp1 = epsilon_m_dgp[t + 1]
            eps_tp1 = eps_tp1.expand(n_sim) if torch.is_tensor(eps_tp1) and eps_tp1.ndim == 0 else eps_tp1
        else:
            eps_tp1 = torch.zeros(n_sim, dtype=dtype, device=device)

        sample[t + 1] = torch.stack(
            (k_tilde_tp1,
             v_tilde_tp1,
             zeta_tp1,
             eps_tp1),
            dim=1
        )

    return sample


def re_sampling_n_sim_from_z0(
        z0: torch.Tensor,            # shape (n_sim,)
        T_dgp: int,
        k_hat,                       # NN:  (B,4) → (B,)
        Pi_hat,                      # NN:  (B,4) → (B,)
        eps_m0: float | None = None,
        noise_std: float | None = None,
        device: torch.device | None = None,
        shocks = False,
):
    """
    Simulates parallel paths starting from a batch of initial z₀ values.

    Parameters
    ----------
    z0 : torch.Tensor
        Initial z values, shape (n_sim,)
    T_dgp : int
        Number of time steps
    k_hat, Pi_hat : callable
        Neural network approximators
    eps_m0 : same starting value for  epsilon_m 
    noise_std : float | None
        Optional iid noise for state initialization
    device : torch.device | None
        Torch device

    Returns
    -------
    sample : (T_dgp, n_sim, 4)
        Simulated (k̃, ṽ, ζ, εₘ)
    """
    dtype = torch.float64

    σ_z, σ_m, scale, beta, delta, epsilon, rho, gamma_pi, gamma_y, alpha, theta, eta, mu = (
        params.σ_z, params.σ_m, params.scale, params.beta, params.delta,
        params.epsilon, params.rho, params.gamma_pi, params.gamma_y,
        params.alpha, params.theta, params.eta, params.mu
    )

    if device is None:
        device = torch.device("cpu")

    z0 = z0.to(dtype=dtype, device=device)
    n_sim = z0.size(0)

    # ---------- allocate output tensor ---------------------------------------
    sample = torch.zeros((T_dgp, n_sim, 4), dtype=dtype, device=device)

    # ---------- initial state s₀ ---------------------------------------------
    k0 = torch.full((n_sim,), -0.0, dtype=dtype, device=device)
    v0 = torch.full((n_sim,), -0.0, dtype=dtype, device=device)
    z0_scaled = z0 / (scale * σ_z)

    if eps_m0 is None:
        eps0 = torch.zeros_like(z0) 
    else:
        eps_m0 = eps_m0*torch.ones_like(z0)

    s0 = torch.stack((k0, v0, z0_scaled, eps0), dim=1)  # shape (n_sim, 4)

   
    sample[0] = s0

    # ---------- recurrent simulation ----------------------------------------
    for t in range(T_dgp - 1):
        s_t = sample[t]                     # (n_sim, 4)
        k_t = ss["k_ss"] * (1 + s_t[:, 0])  # (n_sim,)
        v_t = ss["v_ss"] * (1 + s_t[:, 1])
        z_t = s_t[:, 2] * scale * σ_z

        # NN predictions (vectorised)
        k_tp1 = k_hat(s_t).squeeze(-1)            # (n_sim,)
        Pi_t = Pi_hat(s_t).squeeze(-1)            # (n_sim,)
        Pi_star_t = Pi_star(Pi_t).squeeze(-1)

        v_tp1 = theta * v_t * Pi_t.pow(epsilon) + (1 - theta) * Pi_star_t.pow(-epsilon)
        z_tp1 = rho * z_t
        eps_tp1 = torch.zeros_like(z_tp1)
        if shocks ==True:
            z_tp1 = rho * z_t + torch.normal(mean=0.0, std=σ_z, size=(n_sim,), dtype=dtype, device=device)
            eps_tp1 = torch.normal(mean=0.0, std=σ_m, size=(n_sim,), dtype=dtype, device=device)
        # back to normalized coordinates
        k_tilde_tp1 = (k_tp1 - ss["k_ss"]) / ss["k_ss"]
        v_tilde_tp1 = (v_tp1 - ss["v_ss"]) / ss["v_ss"]
        zeta_tp1 = z_tp1 / (scale * σ_z)
        eps_tp1 = eps_tp1/ (scale * σ_m)

        # assemble next state
        sample[t + 1] = torch.stack(
            (k_tilde_tp1, v_tilde_tp1, zeta_tp1, eps_tp1), dim=1
        )

    return sample  # shape (T_dgp, n_sim, 4)
