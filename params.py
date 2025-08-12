import torch
import numpy as np


def NK_SS(Π, β, δ, θ, ϵ, α):
    R_ss = Π / β
    r_ss = (1 / β) + δ - 1

    Pi_star_ss = ((1 - θ * Π ** (ϵ - 1)) / (1 - θ)) ** (1 / (1 - ϵ))
    v_ss = ((1 - θ) * Pi_star_ss ** (-ϵ)) / (1 - θ * Π ** ϵ)

    mc_ss = ((ϵ - 1) / ϵ) * (Pi_star_ss * (1 - β * θ * Π ** ϵ)) / (1 - β * θ * Π ** (ϵ - 1))

    w_base = ((r_ss ** α) / mc_ss) * ((1 / (1 - α)) ** (1 - α)) * ((1 / α) ** α)
    w_exponent = 1 / (α - 1)
    w_ss = w_base ** w_exponent

    k_ss = (α / (1 - α)) * (w_ss / r_ss)
    y_ss = (1 / v_ss) * (k_ss ** α)
    c_ss = y_ss - δ * k_ss

    ψ = w_ss / c_ss
    lambda_ss = 1 / c_ss

    g_1_ss = lambda_ss * mc_ss * y_ss / (1 - β * θ * Π ** ϵ)
    g_2_ss = lambda_ss * Pi_star_ss * y_ss / (1 - β * θ * Π ** (ϵ - 1))

    return {
        "R_ss": R_ss,
        "r_ss": r_ss,
        "Pi_star_ss": Pi_star_ss,
        "v_ss": v_ss,
        "mc_ss": mc_ss,
        "w_ss": w_ss,
        "k_ss": k_ss,
        "y_ss": y_ss,
        "c_ss": c_ss,
        "lambda_ss": lambda_ss,
        "g_1_ss": g_1_ss,
        "g_2_ss": g_2_ss,
        "psi": ψ,
    }


class Params:
    def __init__(self):
        # model parameters
        self.Pi_ss   = 1.005
        self.beta    = 0.99
        self.delta   = 0.025
        self.theta   = 0.8
        self.epsilon = 10.0
        self.alpha   = 0.33

        self.eta      = 1.0
        self.gamma_pi = 2.0
        self.gamma_y  = 0.5
        self.rho      = 0.95
        self.σ_z      = 0.007
        self.scale    = 100
        self.σ_m      = 0.001

        self.mu = (self.epsilon-1.0)/self.epsilon


class SS:
    def __init__(self, p: Params):
        self._dict = NK_SS(p.Pi_ss, p.beta, p.delta, p.theta, p.epsilon, p.alpha)

        for key, val in self._dict.items():
            setattr(self, key, val)

    def __getitem__(self, key):
        return self._dict[key]

    def keys(self):
        return self._dict.keys()

    def items(self):
        return self._dict.items()

    def __repr__(self):
        return repr(self._dict)

class Stoch_params:
    def __init__(self, p: Params):
        # model parameters
        self.sterch_coeff   = 4.0 #sterching coefficients for 
        self.sterch_coeff_g    = 1.0
        self.num_quad_nodes_eps_z =7
        self.num_quad_nodes_eps_m = 5
        σ_z, σ_m = (p.σ_z, p.σ_m)
        nu_nodes_np, nu_weights_np = np.polynomial.hermite.hermgauss(self.num_quad_nodes_eps_z)
        nu_weights_z = torch.tensor(nu_weights_np / np.sqrt(np.pi), dtype=torch.float64)
        nu_nodes_z = torch.tensor(nu_nodes_np * np.sqrt(2)*σ_z , dtype=torch.float64)


        nu_nodes_np, nu_weights_np = np.polynomial.hermite.hermgauss(self.num_quad_nodes_eps_m)
        nu_weights_m = torch.tensor(nu_weights_np / np.sqrt(np.pi), dtype=torch.float64)
        nu_nodes_m = torch.tensor(nu_nodes_np * np.sqrt(2)*σ_m , dtype=torch.float64)
        # --- device / dtype -----------------------------------------------------
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype  = torch.float64                     # the model already uses double


        # --- quadrature nodes and weights --------------------------------------
        #     Building the joint grid just once speeds up every training step.
        eps_z_grid, eps_m_grid = torch.meshgrid(
            nu_nodes_z.to(device, dtype),
            nu_nodes_m.to(device, dtype),
            indexing="ij"                          # PyTorch ≥ 1.10
        )                                          #  →  (Nz, Nm)

        self.eps_z_flat  = eps_z_grid.reshape(-1)       # (Nquad,)
        self.eps_m_flat  = eps_m_grid.reshape(-1)       # (Nquad,)
        self. Nquad       = self.eps_z_flat.numel()

        w_flat = (nu_weights_z[:, None] * nu_weights_m[None, :]).reshape(-1)
        self.w_flat = w_flat.to(device, dtype).unsqueeze(0)   # (1, Nquad) for broadcasting





params = Params()
ss = SS(params)
stch_params = Stoch_params(params)
