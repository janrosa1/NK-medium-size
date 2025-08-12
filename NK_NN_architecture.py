import torch
import torch.nn as nn
from typing import Callable
from params import ss, params, stch_params
# ------------------------------------------------------------------------------
# Centered MLP that guarantees net(0) = 0
# ------------------------------------------------------------------------------
class _CenteredMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = 4,
        out_dim: int = 1,
        dim_hidden: int = 256,
        num_hidden_layers: int = 4,
        hidden_activation: Callable = nn.SiLU,
        output_activation: Callable | None = nn.Tanh,
        seed: int = 0,
    ):
        super().__init__()
        torch.manual_seed(seed)

        layers = []
        # Input layer
        layers.append(nn.Linear(in_dim, dim_hidden, bias=True))
        layers.append(hidden_activation())

        # Hidden layers
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(dim_hidden, dim_hidden, bias=True))
            layers.append(hidden_activation())

        # Output layer
        layers.append(nn.Linear(dim_hidden, out_dim, bias=True))
        if output_activation is not None:
            layers.append(output_activation())

        self.net = nn.Sequential(*layers).double()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_raw = self.net(x)
        y0 = self.net(torch.zeros(1, x.shape[-1], dtype=x.dtype, device=x.device))
        return y_raw - y0


# ------------------------------------------------------------------------------
# Shared base class for policy networks
# ------------------------------------------------------------------------------
class BasePolicyNet(nn.Module):
    def __init__(self, ss_value: float, sterch_coeff: float, mlp_kwargs: dict):
        super().__init__()
        self.core = _CenteredMLP(**mlp_kwargs)
        self.ss_val = torch.tensor(ss_value, dtype=torch.float64)
        self.sterch_coeff = sterch_coeff

    def forward(self, x):
        x_scaled = self.sterch_coeff * x.double()
        delta = self.core(x_scaled)
        return self.ss_val * (1.0 + delta)




class NN_l(BasePolicyNet):
    def __init__(self, global_model_seed=0):
        super().__init__(
            ss_value=1.0,
            sterch_coeff=stch_params.sterch_coeff,
            mlp_kwargs=dict(
                dim_hidden=128,
                num_hidden_layers=3,
                hidden_activation=nn.SiLU,
                output_activation=nn.Tanh,
                seed=global_model_seed
            )
        )


class NN_k(BasePolicyNet):
    def __init__(self, global_model_seed=0):
        super().__init__(
            ss_value=ss["k_ss"],
            sterch_coeff=stch_params.sterch_coeff,
            mlp_kwargs=dict(
                dim_hidden=200,
                num_hidden_layers=4,
                hidden_activation=nn.SiLU,
                output_activation=nn.Tanh,
                seed=global_model_seed
            )
        )


class NN_lambda(BasePolicyNet):
    def __init__(self, global_model_seed=0):
        super().__init__(
            ss_value=ss["lambda_ss"],
            sterch_coeff=stch_params.sterch_coeff,
            mlp_kwargs=dict(
                dim_hidden=128,
                num_hidden_layers=3,
                hidden_activation=nn.SiLU,
                output_activation=nn.Tanh,
                seed=global_model_seed
            )
        )


class NN_Pi(BasePolicyNet):
    def __init__(self, global_model_seed=0):
        super().__init__(
            ss_value=params.Pi_ss,
            sterch_coeff=stch_params.sterch_coeff,
            mlp_kwargs=dict(
                dim_hidden=200,
                num_hidden_layers=4,
                hidden_activation=nn.SiLU,
                output_activation=nn.Tanh,
                seed=global_model_seed
            )
        )


class NN_g1(BasePolicyNet):
    def __init__(self, global_model_seed=0):
        super().__init__(
            ss_value=ss["g_1_ss"],
            sterch_coeff=stch_params.sterch_coeff_g,
            mlp_kwargs=dict(
                dim_hidden=200,
                num_hidden_layers=4,
                hidden_activation=nn.SiLU,
                output_activation=None,
                seed=global_model_seed
            )
        )

