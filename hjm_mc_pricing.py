from typing import Any, Callable, Literal, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from hjm_bootstrapping import _save_plot, set_style_hjm


def run_hjm_mc(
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
    num_paths: int = 100_000,
    num_steps: int = 100,
    discount_method: Literal['exact', 'trapezoidal'] = 'exact', 
    seed: int = 42
) -> Tuple[float, float, np.ndarray]:
    """
    Prices a 10Y-2Y CMS Spread Option using a multi-factor Markovian HJM framework.

    Parameters
    ----------
    kappa : np.ndarray
        Array of mean reversion speeds for each factor.
    sigma : np.ndarray
        Array of volatility scale parameters for each factor.
    T_expiry : float
        Time to option expiration in years.
    T_10Y_cashflows : np.ndarray
        Payment dates for the 10-year underlying swap.
    tau_10Y : np.ndarray
        Exact ACT/360 day count fractions for the 10-year swap.
    T_2Y_cashflows : np.ndarray
        Payment dates for the 2-year underlying swap.
    tau_2Y : np.ndarray
        Exact ACT/360 day count fractions for the 2-year swap.
    P_0_func : Callable
        Function returning the initial discount factor for a given maturity T.
    f_0_func : Callable
        Function returning the initial instantaneous forward rate for a given maturity T.
    strike : float
        The absolute strike rate of the spread option.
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
    Tuple[float, float, np.ndarray]
        - Option premium (discounted expected payoff).
        - Monte Carlo standard error.
        - Array of realized terminal spreads across all paths.
    """
    rng = np.random.default_rng(seed)
    
    # Dynamically infer factor dimensionality
    n_factors = len(kappa)
    kappa = np.asarray(kappa, dtype=float).reshape(n_factors, 1)
    sigma = np.asarray(sigma, dtype=float).reshape(n_factors, 1)

    dt = T_expiry / num_steps

    # Pre-calculate deterministic state variables
    def calc_Y(t: float) -> np.ndarray:
        return (sigma**2 / (2.0 * kappa)) * (1.0 - np.exp(-2.0 * kappa * t))

    def calc_Psi(t: float) -> np.ndarray:
        return (sigma**2 / (2.0 * kappa**2)) * (1.0 - np.exp(-kappa * t))**2

    exp_k_dt = np.exp(-kappa * dt)
    Y_dt     = calc_Y(dt)
    std_X_dt = np.sqrt(Y_dt)

    # State variables initialization
    X = np.zeros((n_factors, num_paths))
    
    integral_r = np.zeros(num_paths)
    if discount_method == 'trapezoidal':
        r_curr = f_0_func(0.0) + 0.0 

    # Phase 1: Time-stepping to T_expiry via exact transition density
    for k in range(num_steps):
        t_next = (k + 1) * dt
        Z = rng.standard_normal((n_factors, num_paths))
        X = exp_k_dt * X + std_X_dt * Z
        
        if discount_method == 'trapezoidal':
            Psi_next = calc_Psi(t_next)
            r_next = f_0_func(t_next) + np.sum(X + Psi_next, axis=0)
            integral_r += 0.5 * (r_curr + r_next) * dt
            r_curr = r_next

    # Phase 2: Stochastic Discount Factor at T_expiry
    Y_T   = calc_Y(T_expiry)
    Psi_T = calc_Psi(T_expiry)
    
    if discount_method == 'exact':
        P_0_T = P_0_func(T_expiry)
        A_0T = -(1.0 - np.exp(-kappa * T_expiry)) / kappa
        exponent_discount = np.sum(A_0T * (X + Psi_T) - 0.5 * (A_0T**2) * Y_T, axis=0)
        stochastic_discount = P_0_T * np.exp(exponent_discount)
    elif discount_method == 'trapezoidal':
        stochastic_discount = np.exp(-integral_r)
    else:
        raise ValueError("discount_method must be 'exact' or 'trapezoidal'")

    # Phase 3: Affine bond price reconstruction at T_expiry
    def reconstruct_bond(T_k: float) -> np.ndarray:
        B = -(1.0 - np.exp(-kappa * (T_k - T_expiry))) / kappa
        exponent = np.sum(B * (X + Psi_T) - 0.5 * (B**2) * Y_T, axis=0)
        return (P_0_func(T_k) / P_0_func(T_expiry)) * np.exp(exponent)

    # Swap Reconstruction
    P_10Y = np.array([reconstruct_bond(Tk) for Tk in T_10Y_cashflows])
    A_10Y = np.sum(tau_10Y[:, None] * P_10Y, axis=0)
    S_10Y = (1.0 - P_10Y[-1]) / A_10Y

    P_2Y = np.array([reconstruct_bond(Tk) for Tk in T_2Y_cashflows])
    A_2Y = np.sum(tau_2Y[:, None] * P_2Y, axis=0)
    S_2Y = (1.0 - P_2Y[-1]) / A_2Y

    # Phase 4: Payoff and aggregation
    spreads = S_10Y - S_2Y
    payoffs = np.maximum(spreads - strike, 0.0)
    discounted_payoffs = payoffs * stochastic_discount

    mc_price   = float(np.mean(discounted_payoffs))
    mc_std_err = float(np.std(discounted_payoffs) / np.sqrt(num_paths))

    return mc_price, mc_std_err, spreads

def plot_mc_distribution(
    simulated_spreads: np.ndarray, 
    strike_bps: float, 
    discount_method: str,
    num_paths: int,
    num_steps: int,
    T_expiry: float,
    export_prefix: str = "cms_spread",
    savefig: bool = False,
    save_pdf: bool = False,
):
    """
    Plots the empirical Monte Carlo distribution of the terminal CMS spread 
    against a fitted Normal distribution, with simulation parameters in the legend.
    """
    set_style_hjm()

    spreads_bps = simulated_spreads * 10000.0
    mu_empirical = np.mean(spreads_bps)
    std_empirical = np.std(spreads_bps)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Academic Colors
    color_hist = '#1a365d'  # Slate Blue
    color_strike = '#343A40'
    
    # Plot empirical histogram
    ax.hist(spreads_bps, bins=150, density=True, alpha=0.75, 
            color=color_hist, edgecolor='white', linewidth=0.5, 
            label='MC Empirical Distribution')
    
    # Plot fitted Normal distribution
    x_axis = np.linspace(mu_empirical - 4*std_empirical, mu_empirical + 4*std_empirical, 1000)
    ax.plot(
        x_axis,
        norm.pdf(x_axis, mu_empirical, std_empirical),
        color='#9b2c2c',
        lw=1.8,
        linestyle='--',
        label='Normal fit (sample mean and SD)',
    )
    
    # Highlight the strike
    ax.axvline(
        strike_bps,
        color=color_strike,
        lw=1.8,
        linestyle='-',
        label=f'Call strike ({strike_bps:.0f} bps)',
    )
    
    # Formatting
    ax.set_title(
        f"10Y–2Y CMS spread at expiry ({T_expiry:g}YR)",
        pad=25,
        fontsize=12,
        fontweight="bold")   
    
    ax.text(
        0.5,
        1.02,
        f"Paths: {num_paths:,} | Steps per year: {num_steps:,} | DF approx.: {discount_method.title()}",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.0,
        color="#444444")
    
    ax.set_xlabel("Realized spread (bps)")
    ax.set_ylabel("Probability density (per bp)")
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y')
    
    # Create the metadata legend title
    legend_meta = f"Paths: {num_paths:,}\nSteps: {num_steps:,}"
    
    leg = ax.legend(
        fontsize=8.5,
        frameon=True,
    )
    
    plt.tight_layout()
    _save_plot(
        savefig,
        "mc_pricing",
        f"{export_prefix}_distribution.png",
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()

def price_analytical_cms_spread(cell_data_10Y, cell_data_2Y, kappa, sigma, strike, option_type='call'):
    """
    Prices a CMS Spread Option (10Y - 2Y) analytically using the HJM frozen-drift 
    Bachelier approximation, pulling exact market data directly from the calibration matrix.
    """
    kappa = np.asarray(kappa, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    
    # 1. Extract common option expiry parameters (T_alpha)
    T_alpha = cell_data_10Y['T_alpha']
    D_alpha = cell_data_10Y['D_alpha'] # P(0, T_alpha)
    B_alpha = -(1.0 - np.exp(-kappa * T_alpha)) / kappa
    
    # --- HELPER: Compute Loadings for a specific swap leg ---
    def get_loadings(cell_data):
        T_beta = cell_data['T_beta']
        D_beta = cell_data['D_beta']
        S_0 = cell_data['S']
        A_0 = cell_data['A']
        
        T_coupons = cell_data['T_coupons']
        tau_coupons = cell_data['tau_coupons']
        D_coupons = cell_data['D_coupons']
        
        # B(0, T_beta) and B(0, T_coupons)
        B_beta = -(1.0 - np.exp(-kappa * T_beta)) / kappa
        B_coupons = -(1.0 - np.exp(-kappa * T_coupons[:, None])) / kappa
        
        # Annuity sensitivity: dlnA / dX = (1/A_0) * sum(tau_j * D_j * B_j)
        dlnA_dX = np.sum(tau_coupons[:, None] * D_coupons[:, None] * B_coupons, axis=0) / A_0
        
        # Swap rate loading: Lambda = (D_alpha*B_alpha - D_beta*B_beta)/A_0 - S_0 * dlnA_dX
        Lambda = ((D_alpha * B_alpha - D_beta * B_beta) / A_0) - (S_0 * dlnA_dX)
        
        return S_0, dlnA_dX, Lambda
    # --------------------------------------------------------
    
    # 2. Extract specific leg loadings and sensitivities
    S_10_0, dlnA10_dX, Lambda_10 = get_loadings(cell_data_10Y)
    S_2_0, dlnA2_dX, Lambda_2 = get_loadings(cell_data_2Y)
    
    # 3. Calculate True Instantaneous Volatilities
    vol_10 = Lambda_10 * sigma
    vol_2  = Lambda_2 * sigma
    
    # 4. Calculate Convexity Adjustments (Covariance with Numeraire)
    CA_10 = T_alpha * np.sum(vol_10 * sigma * (B_alpha - dlnA10_dX))
    CA_2  = T_alpha * np.sum(vol_2  * sigma * (B_alpha - dlnA2_dX))
    
    # 5. Adjusted Forward Rates under T_alpha-forward measure
    E_S10 = S_10_0 + CA_10
    E_S2  = S_2_0 + CA_2
    mu_spread = E_S10 - E_S2
    
    # 6. Variance and Volatility of the Spread
    var_spread = T_alpha * np.sum((vol_10 - vol_2)**2)
    sigma_spread = np.sqrt(var_spread)
    
    # 7. Evaluate Bachelier Formula
    if sigma_spread > 1e-12:
        d = (mu_spread - strike) / sigma_spread
    else:
        d = np.inf if (mu_spread - strike) > 0 else -np.inf
        
    if option_type.lower() == 'call':
        intrinsic = (mu_spread - strike) * norm.cdf(d)
        time_value = sigma_spread * norm.pdf(d)
    elif option_type.lower() == 'put':
        intrinsic = (strike - mu_spread) * norm.cdf(-d)
        time_value = sigma_spread * norm.pdf(-d)
    else:
        raise ValueError("option_type must be either 'call' or 'put'")
        
    PV = D_alpha * (intrinsic + time_value)
    
    # Return a dictionary of diagnostics for clean output printing
    results = {
        'PV': PV,
        'S_10_initial': S_10_0,
        'S_2_initial': S_2_0,
        'CA_10': CA_10,
        'CA_2': CA_2,
        'mu_spread': mu_spread,
        'sigma_spread': sigma_spread,
        'D_alpha': D_alpha
    }
    
    return results

def compute_cms_term_structures(
    expiries: list[str],
    detailed_results: dict,
    kappa: np.ndarray,
    sigma: np.ndarray,
    P_0_func,
    f_0_func,
    strike_rate: float = 0.0050,
    num_paths: int = 100_000,
    steps_per_year: int = 100,
    discount_method: str = "trapezoidal",
    seed: int = 42,
) -> dict:
    """
    Computes option premiums, model convexity gaps, and expected 10Y-2Y
    forward spreads across expiries for both analytical and HJM MC models.
    """
    bps_scale = 10_000.0
    t_alphas = []
    ana_option_bps, mc_option_bps, mc_se_bps, option_gap_bps = [], [], [], []
    ana_spread_bps, mc_spread_bps = [], []

    for exp_lbl in expiries:
        cell_10y = detailed_results[(exp_lbl, "10YR")]
        cell_2y = detailed_results[(exp_lbl, "2YR")]
        t_expiry = float(cell_10y["T_alpha"])
        total_steps = int(np.ceil(t_expiry * steps_per_year))

        ana_res = price_analytical_cms_spread(
            cell_data_10Y=cell_10y,
            cell_data_2Y=cell_2y,
            kappa=kappa,
            sigma=sigma,
            strike=strike_rate,
            option_type="call",
        )
        ana_pv = float(ana_res["PV"] * bps_scale)
        ana_exp_spread = float(ana_res["mu_spread"] * bps_scale)

        mc_price, mc_std_err, raw_mc_spreads = run_hjm_mc(
            kappa=kappa,
            sigma=sigma,
            T_expiry=t_expiry,
            T_10Y_cashflows=cell_10y["T_coupons"],
            tau_10Y=cell_10y["tau_coupons"],
            T_2Y_cashflows=cell_2y["T_coupons"],
            tau_2Y=cell_2y["tau_coupons"],
            P_0_func=P_0_func,
            f_0_func=f_0_func,
            strike=strike_rate,
            num_paths=num_paths,
            num_steps=total_steps,
            discount_method=discount_method,
            seed=seed,
        )
        mc_pv = float(mc_price * bps_scale)
        mc_se = float(mc_std_err * bps_scale)
        mc_exp_spread = float(np.mean(raw_mc_spreads) * bps_scale)

        t_alphas.append(t_expiry)
        ana_option_bps.append(ana_pv)
        mc_option_bps.append(mc_pv)
        mc_se_bps.append(mc_se)
        option_gap_bps.append(mc_pv - ana_pv)
        ana_spread_bps.append(ana_exp_spread)
        mc_spread_bps.append(mc_exp_spread)

    return {
        "expiries": expiries,
        "t_alphas": np.asarray(t_alphas),
        "strike_bps": strike_rate * bps_scale,
        "ana_option_bps": np.asarray(ana_option_bps),
        "mc_option_bps": np.asarray(mc_option_bps),
        "mc_se_bps": np.asarray(mc_se_bps),
        "option_gap_bps": np.asarray(option_gap_bps),
        "ana_spread_bps": np.asarray(ana_spread_bps),
        "mc_spread_bps": np.asarray(mc_spread_bps),
    }

def plot_cms_joint_term_structures(
    data: dict,
    output_path: str = "cms_joint_term_structures.pdf",
    savefig: bool = False,
    save_pdf: bool = False,
) -> None:
    """
    Plots option premiums (2), model spread/gap (1), and expected forward
    spread (1) on a shared maturity axis.
    """
    set_style_hjm()

    t_vals = data["t_alphas"]
    strike_bps = data["strike_bps"]
    ana_opt = data["ana_option_bps"]
    mc_opt = data["mc_option_bps"]
    mc_se = data["mc_se_bps"]
    gap_opt = data["option_gap_bps"]
    ana_spr = data["ana_spread_bps"]
    mc_spr = data["mc_spread_bps"]

    fig, (ax_prem, ax_gap, ax_spr) = plt.subplots(
        3,
        1,
        figsize=(10, 10),
        gridspec_kw={"height_ratios": [2, 1, 1]},
        sharex=True,
    )
    fig.suptitle(
        f"10Y–2Y CMS spread term structures (strike = {strike_bps:.0f} bps)",
        fontsize=13,
        y=0.99,
        fontweight = 'bold'
    )

    # Top (2): Term structure of option premium
    ax_prem.plot(
        t_vals, ana_opt, marker="o", markersize=5.5, linestyle="--",
        color="#9b2c2c", linewidth=2, label="Analytical (Bachelier)",
    )
    ax_prem.errorbar(
        t_vals, mc_opt, yerr=1.96 * mc_se, marker="o", markersize=5.5,
        linestyle="-", color="#1a365d", linewidth=2, capsize=3.5,
        label="Monte Carlo (95% CI)",
    )
    ax_prem.fill_between(
        t_vals,
        ana_opt,
        mc_opt,
        color="#9AA3AD",
        alpha=0.12,
        label="Model gap",
    )
    ax_prem.set_ylabel("Premium (bps)", fontsize=10.5)
    ax_prem.set_title("Option Premium Term Structure", fontsize=11)

    # Middle (1): Spread / gap between the two models (MC - Analytical)
    ax_gap.bar(
        t_vals,
        gap_opt,
        width=0.42,
        color="#1a365d",
        alpha=0.8,
        linewidth=0,
    )
    ax_gap.axhline(0, color="black", linestyle="-", linewidth=1.1)
    ax_gap.set_ylabel("Gap (bps)", fontsize=10.5)
    ax_gap.set_title("Model gap (MC - Analytical)", fontsize=11)

    # Bottom (1): Expected forward spread
    ax_spr.plot(
        t_vals, ana_spr, marker="s", markersize=5.5, linestyle="--",
        color="#9b2c2c", linewidth=1.5, label="Analytical Expected Spread",
    )
    ax_spr.plot(
        t_vals, mc_spr, marker="s", markersize=5.5, linestyle="-",
        color="#1a365d", linewidth=1.5, label="MC Expected Spread",
    )
    ax_spr.set_xlabel(r"Option Expiry $T_{\alpha}$ (Years)", fontsize=11)
    ax_spr.set_ylabel("Spread (bps)", fontsize=10.5)
    ax_spr.set_title("Expected 10Y–2Y forward spread", fontsize=11)
    premium_handles, premium_labels = ax_prem.get_legend_handles_labels()
    spread_handles, spread_labels = ax_spr.get_legend_handles_labels()
    fig.legend(
        premium_handles + spread_handles,
        premium_labels + spread_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=5,
        fontsize=8.5,
        frameon=False,
    )

    for ax in (ax_prem, ax_gap, ax_spr):
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    _save_plot(
        savefig,
        "mc_pricing",
        output_path,
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()

def compute_strike_profile(
    exp_lbl: str,
    strikes_bps: np.ndarray,
    detailed_results: dict,
    kappa: np.ndarray,
    sigma: np.ndarray,
    P_0_func,
    f_0_func,
    num_paths: int = 100_000,
    steps_per_year: int = 100,
    discount_method: str = "trapezoidal",
    seed: int = 42,
) -> dict:
    """Computes analytical Bachelier and HJM Monte Carlo prices across strikes."""
    bps_scale = 10_000.0
    cell_10y = detailed_results[(exp_lbl, "10YR")]
    cell_2y = detailed_results[(exp_lbl, "2YR")]
    t_expiry = cell_10y["T_alpha"]
    total_steps = int(np.ceil(t_expiry * steps_per_year))

    atm_res = price_analytical_cms_spread(
        cell_data_10Y=cell_10y,
        cell_data_2Y=cell_2y,
        kappa=kappa,
        sigma=sigma,
        strike=0.0,
        option_type="call",
    )
    atm_strike_bps = float(atm_res["mu_spread"] * bps_scale)

    ana_prices, mc_prices, mc_ses, gaps = [], [], [], []

    for k_bps in strikes_bps:
        k_dec = float(k_bps) / bps_scale

        ana_pv = (
            price_analytical_cms_spread(
                cell_data_10Y=cell_10y,
                cell_data_2Y=cell_2y,
                kappa=kappa,
                sigma=sigma,
                strike=k_dec,
                option_type="call",
            )["PV"]
            * bps_scale
        )

        mc_pv_dec, mc_se_dec, _ = run_hjm_mc(
            kappa=kappa,
            sigma=sigma,
            T_expiry=t_expiry,
            T_10Y_cashflows=cell_10y["T_coupons"],
            tau_10Y=cell_10y["tau_coupons"],
            T_2Y_cashflows=cell_2y["T_coupons"],
            tau_2Y=cell_2y["tau_coupons"],
            P_0_func=P_0_func,
            f_0_func=f_0_func,
            strike=k_dec,
            num_paths=num_paths,
            num_steps=total_steps,
            discount_method=discount_method,
            seed=seed,
        )
        mc_pv = float(mc_pv_dec * bps_scale)
        mc_se = float(mc_se_dec * bps_scale)

        ana_prices.append(ana_pv)
        mc_prices.append(mc_pv)
        mc_ses.append(mc_se)
        gaps.append(mc_pv - ana_pv)

    return {
        "exp_lbl": exp_lbl,
        "strikes_bps": np.asarray(strikes_bps, dtype=float),
        "ana_prices": np.asarray(ana_prices),
        "mc_prices": np.asarray(mc_prices),
        "mc_ses": np.asarray(mc_ses),
        "gaps": np.asarray(gaps),
        "atm_strike_bps": atm_strike_bps,
    }

def plot_strike_profile(
    profile: dict,
    output_path: str = "cms_strike_profile_fattails.pdf",
    savefig: bool = False,
    save_pdf: bool = False,
) -> None:
    """Plots option premiums with 95% MC error bars and the convexity gap."""
    set_style_hjm()

    k_vals = profile["strikes_bps"]
    ana_prices = profile["ana_prices"]
    mc_prices = profile["mc_prices"]
    mc_ses = profile["mc_ses"]
    gaps = profile["gaps"]
    atm_bps = profile["atm_strike_bps"]
    exp_lbl = profile["exp_lbl"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6.5), gridspec_kw={"height_ratios": [3, 1.2]}, sharex=True
    )
    fig.suptitle(
        f"10Y–2Y CMS call premium by strike (expiry = {exp_lbl})",
        fontsize=13,
        fontweight = 'bold'
    )

    ax1.plot(
        k_vals, ana_prices, marker="s", markersize=6, linestyle="--",
        color="#9b2c2c", linewidth=2, label="Analytical (Bachelier)",
    )
    ax1.errorbar(
        k_vals, mc_prices, yerr=1.96 * mc_ses, marker="o", markersize=6,
        linestyle="-", color="#1a365d", linewidth=2, capsize=4,
        label="Monte Carlo (Trapezoidal, 95% CI)",
    )
    ax1.fill_between(
        k_vals, ana_prices, mc_prices,         color="#9AA3AD",
        alpha=0.12,
        label="Model difference (not uncertainty)",
    )
    ax1.axvline(
        atm_bps, color="#343A40", linestyle=":", linewidth=2,
        label=f"ATM Forward Spread ({atm_bps:.1f} bps)",
    )
    ax1.set_ylabel("Option Premium (bps)", fontsize=11)
    ax1.grid(axis="y")
    handles, labels = ax1.get_legend_handles_labels()

    ax2.bar(k_vals, gaps, width=6.0, color="#1a365d", alpha=0.8, linewidth=0)
    ax2.axhline(0, color="black", linestyle="-", linewidth=1)
    ax2.axvline(atm_bps, color="black", linestyle=":", linewidth=2)
    ax2.set_xlabel("Strike Price (bps)", fontsize=11)
    ax2.set_ylabel("Gap (bps)", fontsize=11)
    ax2.grid(axis="y")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2,
        fontsize=8.5,
        frameon=False,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    _save_plot(
        savefig,
        "mc_pricing",
        output_path,
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()

def compute_cms_pricing_matrix(
    expiries: list[str],
    strikes_bps: list[int | float] | np.ndarray,
    detailed_results: dict,
    kappa: np.ndarray,
    sigma: np.ndarray,
    P_0_func,
    f_0_func,
    num_paths: int = 100_000,
    steps_per_year: int = 100,
    discount_method: str = "trapezoidal",
    seed: int = 42,
    verbose: bool = True,
) -> tuple[np.ndarray, list[int]]:
    """
    Computes a (strikes x expiries) matrix of Monte Carlo premiums (in bps)
    for 10Y-2Y CMS spread call options.
    """
    bps_scale = 10_000.0
    strikes_arr = np.asarray(strikes_bps, dtype=float)
    mc_matrix = np.zeros((len(strikes_arr), len(expiries)), dtype=float)
    t_alphas: list[int] = []

    if verbose:
        print("Generating Master Pricing Matrix (Monte Carlo Premiums in bps)...\n")

    for j, exp_lbl in enumerate(expiries):
        cell_10y = detailed_results[(exp_lbl, "10YR")]
        cell_2y = detailed_results[(exp_lbl, "2YR")]

        t_expiry = float(cell_10y["T_alpha"])
        t_alphas.append(int(round(t_expiry)))
        total_steps = int(np.ceil(t_expiry * steps_per_year))

        if verbose:
            print(f"--- Computing Expiry: {exp_lbl} ---")

        for i, k_bps in enumerate(strikes_arr):
            k_decimal = float(k_bps) / bps_scale
            mc_price_dec, _, _ = run_hjm_mc(
                kappa=kappa,
                sigma=sigma,
                T_expiry=t_expiry,
                T_10Y_cashflows=cell_10y["T_coupons"],
                tau_10Y=cell_10y["tau_coupons"],
                T_2Y_cashflows=cell_2y["T_coupons"],
                tau_2Y=cell_2y["tau_coupons"],
                P_0_func=P_0_func,
                f_0_func=f_0_func,
                strike=k_decimal,
                num_paths=num_paths,
                num_steps=total_steps,
                discount_method=discount_method,
                seed=seed,
            )
            mc_pv_bps = float(mc_price_dec * bps_scale)
            mc_matrix[i, j] = mc_pv_bps

            if verbose:
                print(f"Strike: {k_bps:>5.1f} bps | PV: {mc_pv_bps:>6.2f} bps")

        if verbose:
            print("")

    return mc_matrix, t_alphas

def plot_cms_pricing_heatmap(
    mc_matrix: np.ndarray,
    strikes_bps: list[int | float] | np.ndarray,
    t_alphas: list[int],
    output_path: str = "cms_pricing_heatmap.pdf",
    savefig: bool = False,
    save_pdf: bool = False,
) -> None:
    """Renders an annotated heatmap of the CMS spread call option pricing matrix."""
    set_style_hjm()
    fig, ax = plt.subplots(figsize=(9, 5.8))

    cax = ax.imshow(mc_matrix, cmap="Blues", aspect="auto")
    cbar = fig.colorbar(cax, ax=ax)
    cbar.set_label("Option Premium (bps)", rotation=270, labelpad=15, fontsize=11)

    ax.set_xticks(np.arange(len(t_alphas)))
    ax.set_yticks(np.arange(len(strikes_bps)))
    ax.set_xticklabels([f"{t}Y" for t in t_alphas])
    ax.set_yticklabels([f"{int(k)}" if float(k).is_integer() else f"{k:g}" for k in strikes_bps])

    ax.set_xlabel(r"Option Expiry $T_{\alpha}$ (Years)", fontsize=11)
    ax.set_ylabel("Strike Price (bps)", fontsize=11)
    ax.set_title("10Y–2Y CMS spread call premium (bps)", fontsize=13, pad=10, fontweight="bold")
    ax.grid(False)

    threshold = 0.5 * float(np.max(mc_matrix))
    for i in range(mc_matrix.shape[0]):
        for j in range(mc_matrix.shape[1]):
            cell_val = mc_matrix[i, j]
            text_color = "white" if cell_val > threshold else "black"
            ax.text(j, i, f"{cell_val:.2f}", ha="center", va="center", color=text_color, fontsize=9.5)

    plt.tight_layout()
    _save_plot(
        savefig,
        "mc_pricing",
        output_path,
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()

def format_pricing_matrix_latex(
    mc_matrix: np.ndarray,
    strikes_bps: list[int | float] | np.ndarray,
    t_alphas: list[int],
) -> str:
    """Formats the pricing matrix as a booktabs LaTeX table."""
    col_format = "l " + " ".join(["r"] * len(t_alphas))
    header_cols = [r"\textbf{Strike}"] + [rf"\textbf{{{t} Year}}" for t in t_alphas]

    lines = [
        r"\begin{table}[h!]",
        r"\centering",
        r"\renewcommand{\arraystretch}{1.3}",
        rf"\begin{{tabular}}{{{col_format}}}",
        r"\toprule",
        " & ".join(header_cols) + r" \\",
        r"\midrule",
    ]

    for i, k_bps in enumerate(strikes_bps):
        strike_label = f"{int(k_bps)} bps" if float(k_bps).is_integer() else f"{k_bps:g} bps"
        row_vals = " & ".join(f"{mc_matrix[i, j]:.2f}" for j in range(mc_matrix.shape[1]))
        lines.append(f"{strike_label} & {row_vals} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Master pricing matrix detailing Monte Carlo expected premiums (in bps) for a 10Y-2Y CMS spread call option across the primary term structure and strike spectrum.}",
        r"\label{tab:master_pricing_matrix}",
        r"\end{table}",
    ])

    return "\n".join(lines)

def print_analytical_cms_diagnostic(
    detailed_results: dict[tuple[str, str], dict[str, Any]],
    params_equal: np.ndarray,
    expiry_label: str = "2YR",
    strike_rate: float = 0.0050,
    option_type: str = "call",
    bps_scale: float = 10_000.0,
) -> dict[str, Any]:
    """Runs and prints Bachelier analytical CMS spread diagnostics for one contract."""
    kappa_calib = np.asarray(params_equal[0:3], dtype=float)
    sigma_calib = np.asarray(params_equal[3:6], dtype=float)

    cell_10y = detailed_results[(expiry_label, "10YR")]
    cell_2y = detailed_results[(expiry_label, "2YR")]

    results = price_analytical_cms_spread(
        cell_data_10Y=cell_10y,
        cell_data_2Y=cell_2y,
        kappa=kappa_calib,
        sigma=sigma_calib,
        strike=strike_rate,
        option_type=option_type,
    )

    sep = "=" * 60
    dash = "-" * 60

    print(sep)
    print(f"THEORETICAL CMS SPREAD PRICING (BACHELIER {option_type.upper()})")
    print(sep)
    print(f"Option Expiry         : {expiry_label} ({cell_10y['T_alpha']:.4f} Years)")
    print(f"Strike Rate (K)       : {strike_rate * bps_scale:.1f} bps")
    print(dash)
    print(f"Initial 10Y Forward   : {results['S_10_initial'] * bps_scale:.2f} bps")
    print(f"10Y Convexity Adj     : {results['CA_10'] * bps_scale:+.2f} bps")
    print(f"Initial 2Y Forward    : {results['S_2_initial'] * bps_scale:.2f} bps")
    print(f"2Y Convexity Adj      : {results['CA_2'] * bps_scale:+.2f} bps")
    print(dash)
    print(f"Expected Spread (mu)  : {results['mu_spread'] * bps_scale:.2f} bps")
    print(f"Spread Volatility (s) : {results['sigma_spread'] * bps_scale:.2f} bps")
    print(f"Discount Factor P(0,T): {results['D_alpha']:.6f}")
    print(sep)
    print(f"ANALYTICAL PV         : {results['PV'] * bps_scale:.4f} bps")
    print(sep)

    return results
