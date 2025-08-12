
import torch
from params import params, ss, stch_params
import numpy as np


def Pi_star(Pi):

    epsilon , theta  = (params.epsilon, params.theta )
    Pi_max = (1 / theta) ** (1 / (epsilon - 1))
    Pi_clipped = torch.clamp(Pi, max=Pi_max * (1 - 1e-6))  # hard clip
    inner = (1 - theta * Pi_clipped.pow(epsilon - 1)) / (1 - theta)
    # guarantees inner>0
    return inner.pow(1 / (1 - epsilon))


def MC(z,w,r):
    alpha  = (params.alpha)
    coeff_1 = (1/(1-alpha))**(1-alpha)
    coeff_2 = (1/alpha)**alpha
    return coeff_1*coeff_2*torch.exp(-z)*( w**(1-alpha) )*( r**alpha ) 


def quad_weight(x):
    """Sum over quadrature nodes with pre-broadcast weights."""
    w_flat = stch_params.w_flat
    return torch.sum(w_flat * x.squeeze(-1), dim=1, keepdim=True)


def l_lin(s):
    k = ss["k_ss"] * (1 + s[:, [0]])
    v = ss["v_ss"] * (1 + s[:, [1]])
    z = params.scale * params.σ_z * s[:, [2]]
    epsilon_m =params.scale * params.σ_m * s[:, [3]]

    k_lin = torch.log(k/ss['k_ss'])
    v_lin = torch.log(v/ss['v_ss'])
    return torch.exp(
        -0.086239 * k_lin +
         0.647883 * v_lin +
         1.559388 * z
    ).view(-1, 1)  # keep shape (B, 1)

def k_lin(s):
    k = ss["k_ss"] * (1 + s[:, [0]])
    v = ss["v_ss"] * (1 + s[:, [1]])
    z = params.scale * params.σ_z * s[:, [2]]
    epsilon_m = params.scale * params.σ_m *s[:, [3]]
    k_lin = torch.log(k/ss['k_ss'])
    v_lin = torch.log(v/ss['v_ss'])

    return torch.exp(
         0.948092 * k_lin -
         0.017105 * v_lin +
         0.141864 * z
    ).mul(ss["k_ss"]).view(-1, 1)

def g1_lin(s):
    k = ss["k_ss"] * (1 + s[:, [0]])
    v = ss["v_ss"] * (1 + s[:, [1]])
    z = params.scale * params.σ_z * s[:, [2]]
    epsilon_m = params.scale * params.σ_m *s[:, [3]]

    k_lin = torch.log(k/ss['k_ss'])
    v_lin = torch.log(v/ss['v_ss'])

    return torch.exp(
        -8.676626 * k_lin +
         8.191029 * v_lin -
         54.597558 * z
    ).mul(ss["g_1_ss"]).view(-1, 1)

def Pi_lin(s):
    k = ss["k_ss"] * (1 + s[:, [0]])
    v = ss["v_ss"] * (1 + s[:, [1]])
    z = params.scale * params.σ_z * s[:, [2]]
    epsilon_m = params.scale * params.σ_m *s[:, [3]]

    k_lin = torch.log(k/ss['k_ss'])
    v_lin = torch.log(v/ss['v_ss'])

    return torch.exp(
        -0.177916 * k_lin +
         0.242020 * v_lin-
         1.056830 * z
    ).mul(params.Pi_ss).view(-1, 1)

def lambda_lin(s):
    k = ss["k_ss"] * (1 + s[:, [0]])
    v = ss["v_ss"] * (1 + s[:, [1]])
    z = params.scale * params.σ_z * s[:, [2]]
    epsilon_m = params.scale * params.σ_m *s[:, [3]]

    k_lin = torch.log(k/ss['k_ss'])
    v_lin = torch.log(v/ss['v_ss'])

    return torch.exp(
        -0.692552 * k_lin +
         0.410961 * v_lin -
         1.412684 * z
    ).mul(ss["lambda_ss"]).view(-1, 1)