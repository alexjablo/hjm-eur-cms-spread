from typing import Any, Callable, List, Literal, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hjm_bootstrapping import _save_plot, set_style_hjm
from hjm_mc_pricing import price_analytical_cms_spread, run_hjm_mc


def run_hjm_monte_carlo_paths(
    kappa,
    sigma,
    T_expiry,
    T_10Y_cashflows,
    tau_10Y,
    T_2Y_cashflows,
    tau_2Y,
    P_0_func,
    f_0_func,
    strike,
    num_paths: int = 100_000,
    num_steps: int = 100,
    discount_method="trapezoidal",
    seed=42,
):
    """
    Prices a 10Y-2Y CMS Spread Option and returns the full time-series 
    paths of the forward spread to analyze dynamic variance expansion.
    """
    rng = np.random.default_rng(seed)

    kappa = np.asarray(kappa, dtype=float).reshape(3, 1)
    sigma = np.asarray(sigma, dtype=float).reshape(3, 1)

    dt = T_expiry / num_steps

    def calc_Y(t):
        return (sigma**2 / (2.0 * kappa)) * (1.0 - np.exp(-2.0 * kappa * t))

    def calc_Psi(t):
        return (sigma**2 / (2.0 * kappa**2)) * (1.0 - np.exp(-kappa * t))**2

    exp_k_dt  = np.exp(-kappa * dt)
    Y_dt      = calc_Y(dt)
    std_X_dt  = np.sqrt(Y_dt)

    # State variables
    X = np.zeros((3, num_paths))
    
    # NEW: Matrix to store the forward spread at each time step
    spread_paths = np.zeros((num_paths, num_steps))
    
    # Trapezoidal integration tracking
    integral_r = np.zeros(num_paths)
    if discount_method == 'trapezoidal':
        r_curr = f_0_func(0.0) + 0.0 

    # Phase 1: Time-stepping to T_expiry & Path Tracking
    for k in range(num_steps):
        t_next = (k + 1) * dt
        Z = rng.standard_normal((3, num_paths))
        X = exp_k_dt * X + std_X_dt * Z
        
        # --- DYNAMIC FORWARD SWAP RECONSTRUCTION ---
        Y_t = calc_Y(t_next)
        Psi_t = calc_Psi(t_next)
        P_0_t_next = P_0_func(t_next)
        
        def reconstruct_bond_t(T_k):
            """Reconstructs bond price P(t_next, T_k) given current state X"""
            B = -(1.0 - np.exp(-kappa * (T_k - t_next))) / kappa
            exponent = np.sum(B * (X + Psi_t) - 0.5 * (B**2) * Y_t, axis=0)
            return (P_0_func(T_k) / P_0_t_next) * np.exp(exponent)

        # Numerator requires the bond maturing at the option expiry
        P_T_exp_t = reconstruct_bond_t(T_expiry)
        
        # 10Y Forward Swap at t_next
        P_10Y_t = np.array([reconstruct_bond_t(Tk) for Tk in T_10Y_cashflows])
        A_10Y_t = np.sum(tau_10Y[:, None] * P_10Y_t, axis=0)
        S_10Y_t = (P_T_exp_t - P_10Y_t[-1]) / A_10Y_t

        # 2Y Forward Swap at t_next
        P_2Y_t = np.array([reconstruct_bond_t(Tk) for Tk in T_2Y_cashflows])
        A_2Y_t = np.sum(tau_2Y[:, None] * P_2Y_t, axis=0)
        S_2Y_t = (P_T_exp_t - P_2Y_t[-1]) / A_2Y_t

        # Record the current cross-sectional forward spread
        spread_paths[:, k] = S_10Y_t - S_2Y_t
        # -------------------------------------------

        if discount_method == 'trapezoidal':
            r_next = f_0_func(t_next) + np.sum(X + Psi_t, axis=0)
            integral_r += 0.5 * (r_curr + r_next) * dt
            r_curr = r_next

    # Phase 2: Stochastic Discount Factor at T_expiry
    if discount_method == 'exact':
        Y_T   = calc_Y(T_expiry)
        Psi_T = calc_Psi(T_expiry)
        P_0_T = P_0_func(T_expiry)
        A_0T = -(1.0 - np.exp(-kappa * T_expiry)) / kappa
        exponent_discount = np.sum(A_0T * (X + Psi_T) - 0.5 * (A_0T**2) * Y_T, axis=0)
        stochastic_discount = P_0_T * np.exp(exponent_discount)
    elif discount_method == 'trapezoidal':
        stochastic_discount = np.exp(-integral_r)
    else:
        raise ValueError("discount_method must be 'exact' or 'trapezoidal'")

    # Phase 3: Payoff and aggregation
    # The final column of spread_paths (where t_next == T_expiry) 
    # perfectly equals the terminal spot spread.
    terminal_spreads   = spread_paths[:, -1]
    payoffs            = np.maximum(terminal_spreads - strike, 0.0)
    discounted_payoffs = payoffs * stochastic_discount

    mc_price   = float(np.mean(discounted_payoffs))
    mc_std_err = float(np.std(discounted_payoffs) / np.sqrt(num_paths))

    return mc_price, mc_std_err, spread_paths

def run_martingale_test(
    kappa: np.ndarray, 
    sigma: np.ndarray, 
    T_test: float, 
    P_0_func: Callable[[float], float], 
    f_0_func: Callable[[float], float],
    num_paths: int = 100_000,
    num_steps: int = 100, 
    discount_method: Literal['exact', 'trapezoidal'] = 'exact', 
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Validates the Martingale property E[B(t)^{-1} * P(t,T)] = P(0,T) to ensure the 
    absence of structural arbitrage leakage in the simulation engine.

    Parameters
    ----------
    kappa : np.ndarray
        Array of mean reversion speeds.
    sigma : np.ndarray
        Array of volatility scale parameters.
    T_test : float
        Maturity of the zero-coupon bond being tested.
    P_0_func : Callable
        Function returning the initial market discount factor for a given maturity.
    f_0_func : Callable
        Function returning the initial instantaneous forward rate for a given maturity.
    num_paths : int, default 100000
        Number of Monte Carlo simulation paths.
    num_steps : int, default 100
        Number of discrete time steps for state variable propagation.
    discount_method : {'exact', 'trapezoidal'}, default 'exact'
        Method for computing the stochastic discount factor.
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float, float]
        - time_grid: Array of simulation time steps.
        - error_bps: Array of pricing errors at each step in basis points.
        - theoretical_noise: 1-sigma standard error of the terminal simulation in bps.
        - target_P0: The analytical P(0, T_test) market benchmark.
    """
    rng = np.random.default_rng(seed)
    
    # Dynamically infer factor dimensionality
    n_factors = len(kappa)
    kappa = np.asarray(kappa, dtype=float).reshape(n_factors, 1)
    sigma = np.asarray(sigma, dtype=float).reshape(n_factors, 1)

    dt = T_test / num_steps
    time_grid = np.linspace(0, T_test, num_steps + 1)

    def calc_Y(t: float) -> np.ndarray: 
        return (sigma**2 / (2.0 * kappa)) * (1.0 - np.exp(-2.0 * kappa * t))
        
    def calc_Psi(t: float) -> np.ndarray: 
        return (sigma**2 / (2.0 * kappa**2)) * (1.0 - np.exp(-kappa * t))**2

    Y_dt = calc_Y(dt)
    std_X_dt = np.sqrt(Y_dt)
    exp_k_dt = np.exp(-kappa * dt)

    target_P0 = P_0_func(T_test)
    X = np.zeros((n_factors, num_paths))
    
    integral_r = np.zeros(num_paths)
    if discount_method == 'trapezoidal':
        r_curr = f_0_func(0.0)

    mc_expected_values = [target_P0]

    for k in range(num_steps):
        t_next = (k + 1) * dt
        Z = rng.standard_normal((n_factors, num_paths))
        X = exp_k_dt * X + std_X_dt * Z

        Y_next   = calc_Y(t_next)
        Psi_next = calc_Psi(t_next)

        if discount_method == 'exact':
            A_0_tnext = -(1.0 - np.exp(-kappa * t_next)) / kappa
            exponent_disc = np.sum(A_0_tnext * (X + Psi_next) - 0.5 * (A_0_tnext**2) * Y_next, axis=0)
            stochastic_discount = P_0_func(t_next) * np.exp(exponent_disc)
        elif discount_method == 'trapezoidal':
            r_next = f_0_func(t_next) + np.sum(X + Psi_next, axis=0)
            integral_r += 0.5 * (r_curr + r_next) * dt
            r_curr = r_next
            stochastic_discount = np.exp(-integral_r)

        B = -(1.0 - np.exp(-kappa * (T_test - t_next))) / kappa
        exponent_bond = np.sum(B * (X + Psi_next) - 0.5 * (B**2) * Y_next, axis=0)
        P_t_T = (P_0_func(T_test) / P_0_func(t_next)) * np.exp(exponent_bond)

        discounted_bond = stochastic_discount * P_t_T
        mc_expected_values.append(float(np.mean(discounted_bond)))

    error_bps = (np.array(mc_expected_values) - target_P0) * 10000.0
    theoretical_noise = np.std(discounted_bond) / np.sqrt(num_paths) * 10000.0

    return time_grid, error_bps, theoretical_noise, target_P0

def plot_martingale_test(
    time_grid: np.ndarray, 
    error_bps: np.ndarray, 
    theoretical_noise: float, 
    T_test: float, 
    discount_method: str,
    num_paths: int,
    num_steps: int,
    savefig: bool = False,
    save_pdf: bool = False,
):
    """
    Visualizes the time-series evolution and terminal distribution of the Martingale error,
    including simulation metadata in the legend.
    """
    set_style_hjm()
    fig, axes = plt.subplots(1, 2, figsize=(12,5), layout="constrained")

    fig.suptitle(
        f"Discounted-bond martingale test (bond maturity = {T_test:g}YR)\n",
        fontsize=13,
        fontweight="bold"
    )
    fig.text(
        0.5,
        0.92,
        f"Paths: {num_paths:,} | Steps per year: {num_steps:,} | DF approx.: {discount_method.title()}",
        transform=fig.transFigure,
        ha="center",
        va="top",
        fontsize=9.5,
        color="#444444",
    )

    color_primary = '#1a365d'  # Slate Blue
    color_bound = '#9b2c2c'    # Muted Crimson


    # ==========================================================
    # Left Panel: Time-series error drift
    # ==========================================================
    axes[0].plot(time_grid, error_bps, color=color_primary, lw=1.5, label='MC error')
    axes[0].axhline(0, color='black', ls='--', lw=1.2)
    axes[0].axhline(
        +theoretical_noise,
        color=color_bound,
        ls=':',
        lw=1.2,
        label=f'Terminal 1σ reference (±{theoretical_noise:.1f} bps)',
    )
    axes[0].axhline(-theoretical_noise, color=color_bound, ls=':', lw=1.2)
    
    axes[0].set_xlabel("Simulation time (years)")
    axes[0].set_ylabel("Error (bps)")
    
    leg_0 = axes[0].legend(fontsize=9, title_fontsize=9, 
                           frameon=True, facecolor='white', edgecolor='none')
    leg_0.get_title().set_fontweight('bold')
    
    # ==========================================================
    # Right Panel: Error Distribution
    # ==========================================================
    terminal_errors = error_bps[1:]
    mean_error = np.mean(terminal_errors)
    
    axes[1].hist(terminal_errors, bins=20, color=color_primary, alpha=0.75, edgecolor='white')
    axes[1].axvline(0, color='black', ls='--', lw=1.2)
    axes[1].axvline(mean_error, color=color_bound, ls='-', lw=1.5, label=f'Mean = {mean_error:.3f} bp')
    
    axes[1].set_xlabel("Error (bps)")
    axes[1].set_ylabel("Frequency across time-grid estimates")
    
    axes[1].legend(frameon=False, fontsize=8.5)
    
    # Global formatting
    for ax in axes:
        ax.grid(axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    _save_plot(
        savefig,
        "mc_diagnostic",
        f"martingale_test_{discount_method}.png",
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()

def mc_convergence(
    kappa: np.ndarray, 
    sigma: np.ndarray, 
    T_test: float, 
    P_0_func: Callable[[float], float], 
    f_0_func: Callable[[float], float],
    path_grid: List[int] = [10000, 25000, 50000, 100000, 250000, 500000],
    step_grid: List[int] = [50, 100, 200, 500, 1000, 2000],
    discount_method: Literal['exact', 'trapezoidal'] = 'trapezoidal',
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluates the discretisation bias and statistical convergence of the Monte Carlo engine.
    
    Returns two DataFrames:
    - step_results: Tracks terminal error as integration steps increase.
    - path_results: Tracks standard error as the number of paths increases.
    """
    anchor_paths = 100000
    anchor_steps = int(T_test * 200)
    
    step_results = []
    path_results = []

    print("--- Running Step Convergence (Isolating Discretisation Bias) ---")
    for steps in step_grid:
        _, error_bps, _, _ = run_martingale_test(
            kappa=kappa, sigma=sigma, T_test=T_test, 
            P_0_func=P_0_func, f_0_func=f_0_func,
            num_paths=anchor_paths, num_steps=steps, 
            discount_method=discount_method, seed=seed
        )
        step_results.append({
            "Steps": steps,
            "dt": T_test / steps,
            "Terminal Error (bps)": np.mean(error_bps[1:])
        })

    print("--- Running Path Convergence (Isolating Statistical Noise) ---")
    for paths in path_grid:
        _, _, std_error_bps, _ = run_martingale_test(
            kappa=kappa, sigma=sigma, T_test=T_test, 
            P_0_func=P_0_func, f_0_func=f_0_func,
            num_paths=paths, num_steps=anchor_steps, 
            discount_method=discount_method, seed=seed
        )
        path_results.append({
            "Paths": paths,
            "Standard Error (bps)": std_error_bps
        })

    return pd.DataFrame(step_results), pd.DataFrame(path_results)

def plot_mc_convergence(
    step_df: pd.DataFrame, 
    path_df: pd.DataFrame, 
    T_test: float, 
    export_prefix: str = "mc_convergence",
    savefig: bool = False,
    save_pdf: bool = False,
):
    """
    Generates a dual-panel publication-ready convergence plot.
    """
    set_style_hjm()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Monte Carlo bond-discount convergence (bond maturity = {T_test:g} years)", fontsize=13, fontweight='bold')

    color_primary = '#1a365d'  # Slate Blue
    color_theoretical = '#9b2c2c' # Muted Crimson

    # ==========================================================
    # LEFT PANEL: Discretisation Bias (Step Convergence)
    # ==========================================================
    axes[0].plot(step_df["Steps"], step_df["Terminal Error (bps)"], 
                 marker='o', markersize=6, color=color_primary, lw=2, label="Trapezoidal Bias")
    axes[0].axhline(0, color='black', ls='--', lw=1.2)
    
    axes[0].set_xscale('log')
    axes[0].set_xticks(step_df["Steps"])
    axes[0].set_xticklabels(step_df["Steps"])
    
    axes[0].set_xlabel("Number of Time Steps (Log Scale)")
    axes[0].set_ylabel("Terminal error (bps)")
    axes[0].set_title("Integration Grid Resolution vs. Bias", fontsize=11)

    # ==========================================================
    # RIGHT PANEL: Statistical Variance (Path Convergence)
    # ==========================================================
    paths = path_df["Paths"].values
    empirical_se = path_df["Standard Error (bps)"].values
    
    # Fit theoretical 1/sqrt(N) curve anchored to the first data point
    c_constant = empirical_se[0] * np.sqrt(paths[0])
    theoretical_se = c_constant / np.sqrt(paths)

    axes[1].plot(paths, empirical_se, marker='o', markersize=6, 
                 color=color_primary, lw=2, label="Empirical MC Standard Error")
    axes[1].plot(paths, theoretical_se, color=color_theoretical, ls='--', 
                 lw=2, label=r"Theoretical $O(1/\sqrt{N})$ Decay")
    
    axes[1].set_xlabel("Number of Simulated Paths")
    axes[1].set_ylabel("Standard Error (bps)")
    axes[1].set_title("Simulation Size vs. Statistical Noise", fontsize=11)
    
    # Format x-axis to show "100k" instead of "100000" for clean readability
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x/1000)}k' if x > 0 else '0'))
    axes[1].legend(frameon=True)

    # Global Formatting
    for ax in axes:
        ax.grid(axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    _save_plot(
        savefig,
        "mc_diagnostic",
        f"{export_prefix}.png",
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()

def mc_convergence_cms(
    kappa: np.ndarray, 
    sigma: np.ndarray, 
    T_expiry: float,
    T_10Y_cashflows: np.ndarray, 
    tau_10Y: np.ndarray,
    T_2Y_cashflows: np.ndarray, 
    tau_2Y: np.ndarray,
    P_0_func: Callable[[float], float], 
    f_0_func: Callable[[float], float], 
    strike: float,
    path_grid: List[int] = [10000, 25000, 50000, 100000, 250000],
    step_grid: List[int] = [100, 200, 500, 1000, 2000, 4000],
    discount_method: Literal['exact', 'trapezoidal'] = 'trapezoidal',
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluates the discretisation stability and statistical convergence of the 
    CMS Spread Option pricing engine.
    """
    anchor_paths = 100000
    anchor_steps = int(T_expiry * 200) 
    
    step_results = []
    path_results = []

    print("--- Running Step Convergence (Isolating Discretisation Stability) ---")
    for steps in step_grid:
        mc_price, _, _ = run_hjm_mc(
            kappa=kappa, sigma=sigma, T_expiry=T_expiry,
            T_10Y_cashflows=T_10Y_cashflows, tau_10Y=tau_10Y,
            T_2Y_cashflows=T_2Y_cashflows, tau_2Y=tau_2Y,
            P_0_func=P_0_func, f_0_func=f_0_func, strike=strike,
            num_paths=anchor_paths, num_steps=steps, 
            discount_method=discount_method, seed=seed
        )
        step_results.append({
            "Steps": steps,
            "dt": T_expiry / steps,
            "Option Premium (bps)": mc_price * 10000.0
        })

    print("--- Running Path Convergence (Isolating Statistical Noise) ---")
    for paths in path_grid:
        _, mc_std_err, _ = run_hjm_mc(
            kappa=kappa, sigma=sigma, T_expiry=T_expiry,
            T_10Y_cashflows=T_10Y_cashflows, tau_10Y=tau_10Y,
            T_2Y_cashflows=T_2Y_cashflows, tau_2Y=tau_2Y,
            P_0_func=P_0_func, f_0_func=f_0_func, strike=strike,
            num_paths=paths, num_steps=anchor_steps, 
            discount_method=discount_method, seed=seed
        )
        path_results.append({
            "Paths": paths,
            "Standard Error (bps)": mc_std_err * 10000.0
        })

    return pd.DataFrame(step_results), pd.DataFrame(path_results)

def plot_mc_convergence_cms(
    step_df: pd.DataFrame, 
    path_df: pd.DataFrame, 
    T_expiry: float, 
    strike_bps: float,
    export_prefix: str = "cms_convergence",
    savefig: bool = False,
    save_pdf: bool = False,
):
    """
    Generates a dual-panel convergence plot for the CMS Spread exotic pricing engine.
    """
    set_style_hjm()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"10Y–2Y CMS option convergence (expiry = {T_expiry:g}YR, strike = {strike_bps:g} bps)",
        fontsize=13, fontweight='bold'
    )

    color_primary = '#1a365d'  # Slate Blue
    color_theoretical = '#9b2c2c' # Muted Crimson

    # ==========================================================
    # LEFT PANEL: Discretisation Stability (Step Convergence)
    # ==========================================================
    axes[0].plot(step_df["Steps"], step_df["Option Premium (bps)"], 
                 marker='o', markersize=6, color=color_primary, lw=2, label="MC Premium")
    
    axes[0].set_xscale('log')
    axes[0].set_xticks(step_df["Steps"])
    axes[0].set_xticklabels(step_df["Steps"])
    
    axes[0].set_xlabel("Number of Time Steps (Log Scale)")
    axes[0].set_ylabel("Monte Carlo option premium (bps)")
    axes[0].set_title("Integration Grid Resolution vs. Premium Stability", fontsize=11)
    axes[0].legend(frameon=False)

    # ==========================================================
    # RIGHT PANEL: Statistical Variance (Path Convergence)
    # ==========================================================
    paths = path_df["Paths"].values
    empirical_se = path_df["Standard Error (bps)"].values
    
    # Fit theoretical 1/sqrt(N) curve anchored to the first data point
    c_constant = empirical_se[0] * np.sqrt(paths[0])
    theoretical_se = c_constant / np.sqrt(paths)

    axes[1].plot(paths, empirical_se, marker='o', markersize=6, 
                 color=color_primary, lw=2, label="Empirical MC Standard Error")
    axes[1].plot(paths, theoretical_se, color=color_theoretical, ls='--', 
                 lw=2, label=r"Theoretical $O(1/\sqrt{N})$ Decay")
    
    axes[1].set_xlabel("Number of Simulated Paths")
    axes[1].set_ylabel("Standard Error (bps)")
    axes[1].set_title("Simulation Scale vs. Statistical Noise", fontsize=11)
    
    # Format x-axis for readability
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x/1000)}k' if x > 0 else '0'))
    axes[1].legend(frameon=False)

    # Global Formatting
    for ax in axes:
        ax.grid(axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    _save_plot(
        savefig,
        "mc_diagnostic",
        f"{export_prefix}.png",
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()


def run_cms_variance_diagnostic(
    detailed_results: dict[tuple[str, str], dict[str, Any]],
    params_equal: np.ndarray,
    P_0_func,
    f_0_func,
    t_expiry: float = 10.0,
    strike_rate: float = 0.0050,
    num_paths: int = 100_000,
    steps_per_year: int = 100,
    discount_method: str = "trapezoidal",
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Runs Bachelier analytical and HJM path-dependent Monte Carlo pricing for a
    10Y-2Y CMS spread call option and extracts accumulated variance profiles.
    The simulation grid uses ceil(t_expiry * steps_per_year) steps.
    """
    bps_scale = 10_000.0
    num_steps = int(np.ceil(t_expiry * steps_per_year))
    expiry_label = f"{int(round(t_expiry))}YR"

    kappa_calib = np.asarray(params_equal[0:3], dtype=float)
    sigma_calib = np.asarray(params_equal[3:6], dtype=float)

    t_10y_cashflows = np.arange(t_expiry + 1.0, t_expiry + 11.0, 1.0)
    tau_10y = np.full_like(t_10y_cashflows, 365.0 / 360.0, dtype=float)

    t_2y_cashflows = np.arange(t_expiry + 1.0, t_expiry + 3.0, 1.0)
    tau_2y = np.full_like(t_2y_cashflows, 365.0 / 360.0, dtype=float)

    cell_10y = detailed_results[(expiry_label, "10YR")]
    cell_2y = detailed_results[(expiry_label, "2YR")]

    analytical_results = price_analytical_cms_spread(
        cell_data_10Y=cell_10y,
        cell_data_2Y=cell_2y,
        kappa=kappa_calib,
        sigma=sigma_calib,
        strike=strike_rate,
        option_type="call",
    )

    mc_price, mc_std_err, spread_paths = run_hjm_monte_carlo_paths(
        kappa=kappa_calib,
        sigma=sigma_calib,
        T_expiry=t_expiry,
        T_10Y_cashflows=t_10y_cashflows,
        tau_10Y=tau_10y,
        T_2Y_cashflows=t_2y_cashflows,
        tau_2Y=tau_2y,
        P_0_func=P_0_func,
        f_0_func=f_0_func,
        strike=strike_rate,
        num_paths=num_paths,
        num_steps=num_steps,
        discount_method=discount_method,
        seed=seed,
    )

    ana_pv_bps = float(analytical_results["PV"] * bps_scale)
    mc_pv_bps = float(mc_price * bps_scale)
    gap_bps = mc_pv_bps - ana_pv_bps

    if verbose:
        print(f"\n--- Pricing Results ({t_expiry:.1f}Y Expiry, {strike_rate * bps_scale:.1f} bps Strike) ---")
        print(f"Analytical PV  : {ana_pv_bps:.2f} bps")
        print(f"Monte Carlo PV : {mc_pv_bps:.2f} bps")
        print(f"Convexity Gap  : {gap_bps:+.2f} bps")

    return {
        "t_expiry": float(t_expiry),
        "expiry_label": expiry_label,
        "strike_rate": float(strike_rate),
        "ana_pv_bps": ana_pv_bps,
        "mc_pv_bps": mc_pv_bps,
        "mc_se_bps": float(mc_std_err * bps_scale),
        "gap_bps": gap_bps,
        "sigma_spread": float(analytical_results["sigma_spread"]),
        "spread_paths": np.asarray(spread_paths),
        "analytical_results": analytical_results,
    }

def plot_accumulated_variance(
    spread_paths: np.ndarray,
    analytical_sigma: float,
    t_expiry: float,
    output_path: str | None = None,
    savefig: bool = False,
    save_pdf: bool = False,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """
    Plots empirical cross-sectional spread variance from 2D MC paths vs. linear
    frozen-drift analytical variance (top, weight 2) and their difference (bottom, weight 1).
    """
    set_style_hjm()
    bps_scale = 10_000.0
    paths_arr = np.asarray(spread_paths, dtype=float)

    if paths_arr.ndim != 2:
        raise ValueError(
            "spread_paths must be a 2D array over time (e.g., shape (num_steps + 1, num_paths)) "
            "to compute time-varying accumulated variance across [0, T_expiry]."
        )

    # Orient so axis 0 is time steps and axis 1 is paths
    if paths_arr.shape[0] > paths_arr.shape[1]:
        paths_arr = paths_arr.T

    n_steps_pts = paths_arr.shape[0]
    time_grid = np.linspace(0.0, t_expiry, n_steps_pts)

    # True cross-sectional variance of simulated spread at each time step (in bps^2)
    mc_acc_var = np.var(paths_arr, axis=1, ddof=1) * (bps_scale ** 2)

    # Frozen-drift analytical variance scales linearly with t
    total_ana_var_bps2 = float((analytical_sigma * bps_scale) ** 2)
    ana_acc_var = total_ana_var_bps2 * (time_grid / max(t_expiry, 1e-12))

    var_diff_bps2 = mc_acc_var - ana_acc_var

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(10, 7.0),
        gridspec_kw={"height_ratios": [2, 1]},
        sharex=True,
    )
    fig.suptitle(
        f"10Y–2Y spread variance: MC vs analytical (expiry = {t_expiry:g}YR)",
        fontsize=13,
        y=0.98,
        fontweight="bold"
    )

    ax_top.plot(
        time_grid,
        mc_acc_var,
        color="#1a365d",
        lw=2.0,
        label="Monte Carlo (Markovian HJM)",
    )
    ax_top.plot(
        time_grid,
        ana_acc_var,
        color="#9b2c2c",
        lw=2.0,
        ls="--",
        label="Analytical (Frozen drift)",
    )
    ax_top.fill_between(
        time_grid,
        ana_acc_var,
        mc_acc_var,
        color="#9AA3AD",
        alpha=0.12,
    )
    ax_top.set_ylabel(r"Spread Variance ($\mathrm{bps}^2$)", fontsize=10.5)
    ax_top.set_title("Variance trajectory", fontsize=11)

    ax_bot.plot(time_grid, var_diff_bps2, color="black", lw=1, label="Difference (MC - Analytical)")
    ax_bot.fill_between(
        time_grid,
        0.0,
        var_diff_bps2,
        where=(var_diff_bps2 >= 0.0),
        color="#1a365d",
        alpha=0.18,
        interpolate=True,
    )
    ax_bot.fill_between(
        time_grid,
        0.0,
        var_diff_bps2,
        where=(var_diff_bps2 < 0.0),
        color="#9b2c2c",
        alpha=0.18,
        interpolate=True,
    )
    ax_bot.axhline(0.0, color="black", lw=1.0, ls="-")
    ax_bot.set_xlabel("Time to Expiry $t$ (Years)", fontsize=10.5)
    ax_bot.set_ylabel(r"$\Delta \mathrm{Var}$ ($\mathrm{bps}^2$)", fontsize=10.5)
    ax_bot.set_title("Difference (MC - Analytical)", fontsize=11)

    top_handles, top_labels = ax_top.get_legend_handles_labels()
    diff_handles, diff_labels = ax_bot.get_legend_handles_labels()
    fig.legend(
        top_handles + diff_handles,
        top_labels + diff_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )

    for ax in (ax_top, ax_bot):
        ax.margins(x=0)
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cccccc")
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(axis="both", labelsize=9, colors="#444444")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    _save_plot(
        savefig,
        "mc_diagnostic",
        output_path or "accumulated_variance.png",
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()

    return fig, (ax_top, ax_bot)