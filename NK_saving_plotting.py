import matplotlib.pyplot as plt  # For plotting
from matplotlib import cm  # Colormap for plotsimport torch
import numpy as np
import torch

from params import params, ss, stch_params
from NK_utils import Pi_star, l_lin, k_lin, lambda_lin, Pi_lin, g1_lin
from NK_residuals import compute_residuals_stoch_diag
from collections import namedtuple
import glob
import os

IRFPaths = namedtuple("IRFPaths", [
    "k", "v", "z", "l", "y", "c", "g1", "pi",
    "k_lin", "v_lin", "l_lin", "pi_lin", 'ER', 'ER_lin', 'eps_m'
])
import pandas as pd



def IRF_generation(l_hat, k_hat, lambda_hat, Pi_hat, g1_hat, shock_z0, shock_m0, dtype = torch.float64, device ='cpu', shocks= False, T_test=200):
    
    σ_z, σ_m, scale, beta, delta, epsilon, rho, gamma_pi, gamma_y, alpha, theta, eta, mu,Pi_ss = (
        params.σ_z, params.σ_m, params.scale, params.beta, params.delta,
        params.epsilon, params.rho, params.gamma_pi, params.gamma_y,
        params.alpha, params.theta, params.eta, params.mu, params.Pi_ss
    )
    
    k_0 = ss["k_ss"]
    zeta_0 = shock_z0/(scale*σ_z)
    v_0 = ss["v_ss"]
    s_k_0 = 0
    s_zeta_0 = zeta_0
    s_v_0 = 0

    # initilize paths 
    k_path = torch.zeros(T_test+1)
    k_path[0] = k_0
    k_path_lin = torch.zeros(T_test+1)
    k_path_lin[0] = k_0

    v_path = torch.zeros(T_test+1)
    v_path[0] = v_0
    v_path_lin = torch.zeros(T_test+1)
    v_path_lin[0] = v_0
    y_path  = torch.zeros(T_test)
    y_path[0] = ss['y_ss']
    z_path  = torch.zeros(T_test+1)
    z_path[0] = shock_z0
    e_m = shock_m0

    lambda_path = torch.zeros(T_test)
    c_path = torch.zeros(T_test)
    eps_m_path = torch.zeros(T_test+1)
    eps_m_path[0] = e_m
    g1_path = torch.zeros(T_test)
    l_path = torch.zeros(T_test)
    Π_path = torch.zeros(T_test)


    # initialize the first state
    s_0 = torch.tensor([s_k_0,s_v_0,s_zeta_0,e_m/(scale*σ_m)])
    s = torch.zeros([T_test+1,4]) #initialize state path
    s[0,:] = s_0
    l_path[0] = l_hat(s[0,:])
    Π_path[0] = Pi_hat(s[0,:])
    lambda_path[0] = lambda_hat(s[0,:])


    #initialize log-linear solution
    x = torch.tensor([
            s[0,0] ,
            s[0,1] ,
            s[0,2]*scale*σ_z ,
        ], dtype=torch.float64)

    #define matrices for log-liearization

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


    A_t = torch.tensor(A, dtype=torch.float64)
    B_t = torch.tensor(B, dtype=torch.float64)

    l_path_lin = torch.zeros(T_test)
    Pi_path_lin = torch.zeros(T_test)
    s_lin = torch.zeros([T_test+1,4]) #initialize state path
    s_lin[0,0] = x[0]
    s_lin[0,1] = x[1]
    s_lin[0,2] = x[2]

    for t in range(T_test):
        k_t = ss["k_ss"]*(1+s[t,0])
        v_t = ss["v_ss"]*(1+s[t,1])
    #compute the state and control functions


        z_t = (s[t,2])*scale*σ_z

        z_path[t] = z_t
        l_t = l_hat(s[t,:])
        Π_t = Pi_hat(s[t,:])
        Π_star_t = Pi_star(Π_t)
        v_tp1 = ( theta*v_t*(Π_t**epsilon) ) + ( (1-theta)* ( Π_star_t**(-epsilon) ) )
        y_t = (1.0/v_tp1)*(torch.exp(z_t))*(k_t**alpha)*(l_t**(1-alpha)) #MC.1
        
        y_path[t] =y_t
        lambda_path[t] = lambda_hat(s[t,:])
        l_path[t] = l_t
        g1_path[t] = g1_hat(s[t,:])
        Π_path[t] = Π_t

    # compute next period
        k_tp1 =  k_hat(s[t,:]) 
        c_t = y_t + (1-params.delta)*k_t - k_tp1
        c_path[t] = c_t
        if shocks ==True:
            e_z = torch.normal(mean=0.0, std=σ_z, size=(1,), dtype=dtype, device=device).item()
            z_tp1 = rho*z_t + e_z
            e_mpt1 = torch.normal(mean=0.0, std=σ_m, size=(1,), dtype=dtype, device=device).item()
        else:
            e_z= 0.0      
            z_tp1 = rho*z_t
            e_mpt1 = 0.0
        eps_m_path[t+1] = e_mpt1 

        k_path[t+1] = k_tp1
        v_path[t+1] = v_tp1

        #next state
        s_k_tp1 = (k_tp1- ss["k_ss"])/ss["k_ss"]
        s_v_tp1 = (v_tp1- ss["v_ss"])/ss["v_ss"]
        zeta_tp1 = (z_tp1)/(scale*σ_z)
        e_m_norm = e_mpt1 / (scale*σ_m)
        s[t+1,:] = torch.tensor([s_k_tp1,s_v_tp1,zeta_tp1,e_m_norm])

        x_s = torch.tensor([e_z, e_m], dtype=dtype, device=device)
    # linear case:
        l_path_lin[t] = torch.exp(  -0.086239*x[0] +0.647883*x[1] + 1.559388*x[2])
        Pi_path_lin[t] = torch.exp(  -0.177916*x[0] +0.24202*x[1] -1.05683*x[2])*Pi_ss
        x = A_t @ x + B_t @ x_s
        k_path_lin[t+1] = np.exp(x[0])* ss['k_ss']
        v_path_lin[t+1] = np.exp(x[1])*ss['v_ss']
        
        s_lin[t,0] = x[0]
        s_lin[t,1] = x[1]
        s_lin[t,2] = x[2]

    #compute c


    ER_path = compute_residuals_stoch_diag(s, l_hat, k_hat, lambda_hat, Pi_hat, g1_hat)
    ER_path_lin = compute_residuals_stoch_diag(s, l_lin, k_lin, lambda_lin, Pi_lin, g1_lin)

    return IRFPaths(k_path, v_path, z_path, l_path, y_path, c_path, g1_path, Π_path,
                k_path_lin, v_path_lin, l_path_lin, Pi_path_lin, ER_path, ER_path_lin, eps_m_path)


def IRF_plot(k_path, v_path, z_path, l_path, y_path, c_path, g1_path, Π_path, k_path_lin, v_path_lin, l_path_lin, Pi_path_lin, ER_path, ER_path_lin, eps_m_path):

    σ_z, σ_m, scale, beta, delta, epsilon, rho, gamma_pi, gamma_y, alpha, theta, eta, mu,Pi_ss = (
        params.σ_z, params.σ_m, params.scale, params.beta, params.delta,
        params.epsilon, params.rho, params.gamma_pi, params.gamma_y,
        params.alpha, params.theta, params.eta, params.mu, params.Pi_ss
    )

    fig, axes = plt.subplots(5, 2, figsize=(12, 8))

    
    axes[0, 0].plot(z_path.detach(), color='k')
    axes[0, 0].axhline(y=0, color='k', linestyle='--', label='Steady state')
    axes[0, 0].set_title("Z Shock")
    axes[0, 0].set_xlabel("time")
    axes[0, 0].set_ylabel("$z$")
    axes[0, 0].legend()
    plt.tight_layout()

    axes[0, 1].plot(eps_m_path.detach(), color='k')
    axes[0, 1].axhline(y=0, color='k', linestyle='--', label='Steady state')
    axes[0, 1].set_title("Monetary Shock")
    axes[0, 1].set_xlabel("time")
    axes[0, 1].set_ylabel("$\epsilon_m$")
    axes[0, 1].legend()
    plt.tight_layout()

    axes[1, 0].plot(k_path.detach(), color='k')
    #axes[1, 0].plot(k_path_lin.detach(), color='r', linestyle='--', label = 'log-linear version')
    axes[1, 0].axhline(y=ss["k_ss"], color='k', linestyle='--', label='Steady state')
    axes[1, 0].set_title("Capital")
    axes[1, 0].set_xlabel("time")
    axes[1, 0].set_ylabel("$k$")
    axes[1, 0].legend()
    plt.tight_layout()

    axes[1, 1].plot(Π_path.detach()-1, color='b')
    #axes[1, 0].plot(Pi_path_lin.detach()-1, color='r', linestyle='--')
    axes[1, 1].axhline(y=Pi_ss-1, color='b', linestyle='--', label='Steady state')
    axes[1, 1].set_title("Inflation rate")
    axes[1, 1].set_xlabel("time")
    axes[1, 1].set_ylabel("$\\Pi$")
    axes[1, 1].legend()
    plt.tight_layout()


    axes[2, 0].plot(y_path.detach(), color='b')
    axes[2, 0].axhline(y=ss['y_ss'], color='b', linestyle='--', label='Steady state')
    axes[2, 0].set_title("output")
    axes[2, 0].set_xlabel("time")
    axes[2, 0].set_ylabel("$y$")
    axes[2, 0].legend()
    plt.tight_layout()



    axes[2, 1].plot(v_path.detach(), color='r')
    axes[2, 1].axhline(y=ss["v_ss"], color='r', linestyle='--', label='Steady state')
    axes[2, 1].set_title("Inefficiency")
    axes[2, 1].set_xlabel("time")
    axes[2, 1].set_ylabel("$v$")
    axes[2, 1].legend()
    plt.tight_layout()




    axes[3, 0].plot(l_path.detach(), color='c')
    axes[3, 0].plot(l_path_lin.detach(), color='r', linestyle='--')
    axes[3, 0].axhline(y=1, color='c', linestyle='--', label='Steady state')
    axes[3, 0].set_title("Labour")
    axes[3, 0].set_xlabel("time")
    axes[3, 0].set_ylabel("$l$")
    axes[3, 0].legend()

    axes[3, 1].plot(g1_path.detach(), color='g')
    axes[3, 1].axhline(y=ss["g_1_ss"], color='g', linestyle='--', label='Steady state')
    axes[3, 1].set_title("Expected discounted mariginal cost")
    axes[3, 1].set_xlabel("time")
    axes[3, 1].set_ylabel("$g^{(1)}$")
    axes[3, 1].legend()

    axes[4, 0].plot(c_path.detach(), color='c')
    axes[4, 0].axhline(y=ss["c_ss"], color='c', linestyle='--', label='Steady state')
    axes[4, 0].set_title("Consumption")
    axes[4, 0].set_xlabel("time")
    axes[4, 0].set_ylabel("$c$")
    axes[4, 0].legend()

    axes[4, 1].plot(ER_path.detach(), color='c')
    axes[4, 1].set_title("Erorr")
    axes[4, 1].set_xlabel("time")
    axes[4, 1].set_ylabel("$e$")
    axes[4, 1].legend()
    plt.tight_layout()
    plt.tight_layout()
    plt.savefig('IRF_plots/IRF_plot.png')

def save_irf_to_csv_wide(paths, filename="irf_output.csv"):
    """
    Save IRF results in wide format: columns = [t, k_path, y_path, ...].
    Truncates all paths to the length of the shortest one.

    Parameters
    ----------
    paths : namedtuple
        A namedtuple containing multiple 1D tensors of equal or varying lengths.
    filename : str
        File path to save the CSV.
    """
    # Ensure namedtuple
    if not hasattr(paths, "_asdict"):
        raise TypeError("Expected a namedtuple for `paths`")

    path_dict = paths._asdict()
    min_len = min(len(v) for v in path_dict.values())

    data = {"t": list(range(min_len))}
    for name, path in path_dict.items():
        data[name] = [v.item() for v in path[:min_len]]  # convert tensor to float

    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
    print(f"✅ IRF saved to {filename} (T = {min_len})")


#plots experiments for differnt seeds
def plot_irf_with_bands(folder="IRF_plots", pattern="IRF_seed_*.csv", variables=None, savefig=False, name = None):
    """
    Plot average IRFs with percentile bands across seeds.

    Parameters
    ----------
    folder : str
        Folder where IRF CSVs are stored.
    pattern : str
        Glob pattern for matching IRF files.
    variables : list of str
        List of variable names to plot (must be columns in CSV).
    savefig : bool
        Whether to save the figure as a PNG.
    """
    # Load all files
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    if not files:
        raise FileNotFoundError("No IRF files found.")

    # Read all into one list of DataFrames
    dfs = [pd.read_csv(f) for f in files]

    # Auto-detect variables if not specified
    if variables is None:
        variables = [col for col in dfs[0].columns if col != "t"]

    # Stack data for each variable
    T = dfs[0].shape[0]
    fig, axs = plt.subplots(len(variables), 1, figsize=(6, 2.5 * len(variables)), sharex=True)

    if len(variables) == 1:
        axs = [axs]

    for ax, var in zip(axs, variables):
        data_stack = pd.DataFrame({
            f"run_{i}": df[var][:T] for i, df in enumerate(dfs)
        })

        mean = data_stack.mean(axis=1)
        p10 = data_stack.quantile(0.10, axis=1)
        p90 = data_stack.quantile(0.90, axis=1)

        t = dfs[0]["t"]

        ax.plot(t, mean, label=f"{var}", color="black")
        ax.fill_between(t, p10, p90, color="gray", alpha=0.3, label="10–90 pct")
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_title(var)
        # Set y-limits to min/max across p10 and p90
        ymin = p10.min()
        ymax = p90.max()
        margin = 0.05 * (ymax - ymin)
        ax.set_ylim(ymin - margin, ymax + margin)
    axs[-1].set_xlabel("t")
    fig.tight_layout()

    if savefig:
        if name ==None:
            plt.savefig(os.path.join("IRF_plots", "IRF_summary.png"), dpi=300)
            print(f"✅ Saved summary plot to {folder}/IRF_summary.png")
        else:
            plt.savefig(os.path.join("IRF_plots", name), dpi=300)
            print(f"✅ Saved summary plot to {folder} / {name}.png")

    plt.show()
