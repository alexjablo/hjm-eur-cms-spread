import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import least_squares
from scipy.stats import qmc

from hjm_bootstrapping import _save_plot, set_style_hjm


HJM_DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "hjm_crimson_navy",
    ["#9b2c2c", "#f7f7f7", "#1a365d"],
)


def compute_model_implied_volatility(kappa, sigma, 
                                     T_alpha, T_beta, T_coupons, tau_coupons, 
                                     D_alpha, D_beta, D_coupons, S, A):
    """
    Computes the model-implied Bachelier normal volatility for a single swaption
    under a 3-factor Markovian HJM model.
    
    Parameters:
    -----------
    kappa       : np.array of shape (3,) - Mean reversion parameters
    sigma       : np.array of shape (3,) - Volatility parameters
    T_alpha     : float - Option expiry in exact model time
    T_beta      : float - Underlying swap maturity in exact model time
    T_coupons   : np.array of shape (N,) - Continuous model times of the underlying cashflows
    tau_coupons : np.array of shape (N,) - Exact ACT/360 day count fractions for each cashflow
    D_alpha     : float - Discount factor at expiry D(0, T_alpha)
    D_beta      : float - Discount factor at maturity D(0, T_beta)
    D_coupons   : np.array of shape (N,) - Discount factors at each coupon date
    S           : float - Forward swap rate S(0; T_alpha, T_beta)
    A           : float - Forward annuity A(0; T_alpha, T_beta)
    
    Returns:
    --------
    Sigma_model : float - Model-implied normal volatility
    """
    
    # Ensure inputs are numpy arrays for vectorization
    kappa = np.asarray(kappa)
    sigma = np.asarray(sigma)
    T_coupons = np.asarray(T_coupons)
    tau_coupons = np.asarray(tau_coupons)
    
    # 1. Compute Bond Loadings B_i(0, T) evaluated at t=0
    # Shape of B_alpha and B_beta will be (3,)
    B_alpha = -(1.0 - np.exp(-kappa * T_alpha)) / kappa
    B_beta  = -(1.0 - np.exp(-kappa * T_beta)) / kappa
    
    # Shape of B_coupons will be (N coupons, 3 factors)
    B_coupons = -(1.0 - np.exp(-kappa * T_coupons[:, None])) / kappa 
    
    # 2. Compute the summation term: sum_j [tau_j * B_i(0, T_j) * D(0, T_j)]
    # We broadcast tau_coupons and D_coupons to (N, 1) so they multiply correctly across the 3 factors
    sum_term = np.sum(tau_coupons[:, None] * D_coupons[:, None] * B_coupons, axis=0)
    
    # 3. Compute the drift-frozen factor loading Lambda_tilde_i 
    # Shape will be (3,) -> one loading per factor
    numerator = (B_alpha * D_alpha) - (B_beta * D_beta) - (S * sum_term)
    Lambda_tilde = sigma * (numerator / A)
    
    # 4. Compute Model Implied Volatility 
    # Sigma_model = sqrt( sum( Lambda_tilde_i^2 ) )
    Sigma_model = np.sqrt(np.sum(Lambda_tilde**2))
    
    return Sigma_model

def extract_vega_weights(detailed_results, market_vols):
    """
    Extracts the normalized Bachelier Vega weights for every cell in the calibration grid.
    Returns a DataFrame perfectly formatted for a seaborn heatmap.
    """
    vega_df = pd.DataFrame(index=market_vols.index, columns=market_vols.columns, dtype=float)
    
    for exp_lbl in market_vols.index:
        for ten_lbl in market_vols.columns:
            cell_data = detailed_results[(exp_lbl, ten_lbl)]
            # Bachelier ATM Vega = A * sqrt(T_alpha) / sqrt(2*pi)
            raw_vega = (cell_data['A'] * np.sqrt(cell_data['T_alpha'])) / np.sqrt(2 * np.pi)
            vega_df.loc[exp_lbl, ten_lbl] = raw_vega
            
    # Least_squares minimizes SUM OF SQUARED residuals, so we square Vegas before normalizing
    vega_squared = vega_df ** 2
    
    total_squared_vega = vega_squared.values.sum()
    normalized_vega_weights = vega_squared / total_squared_vega
    
    return normalized_vega_weights

def hjm_objective_function(params, detailed_results, market_vols, use_vega=False):
    """
    Calculates the 1D vector of residuals for the optimizer.
    Dynamically handles n factors based on the length of params.
    """
    n_factors = len(params) // 2
    kappa = params[:n_factors]
    sigma = params[n_factors:]
    
    residuals = []
    
    for exp_lbl in market_vols.index:
        for ten_lbl in market_vols.columns:
            cell_data = detailed_results[(exp_lbl, ten_lbl)]
            market_vol = market_vols.loc[exp_lbl, ten_lbl]
            
            model_vol = compute_model_implied_volatility(
                kappa=kappa, sigma=sigma,
                T_alpha=cell_data['T_alpha'], T_beta=cell_data['T_beta'],
                T_coupons=cell_data['T_coupons'], tau_coupons=cell_data['tau_coupons'],
                D_alpha=cell_data['D_alpha'], D_beta=cell_data['D_beta'],
                D_coupons=cell_data['D_coupons'], S=cell_data['S'], A=cell_data['A']
            )
            
            vol_error = model_vol - market_vol
            
            if use_vega:
                vega = (cell_data['A'] * np.sqrt(cell_data['T_alpha'])) / np.sqrt(2 * np.pi)
                residuals.append(vega * vol_error)
            else:
                residuals.append(vol_error)
            
    return np.array(residuals)

def calibration_1_lhs(bounds, detailed_results, market_target_vols, 
                         num_initial_guesses=50, use_vega=False):
    """
    Phase 1: Latin Hypercube spatial search to find the global minimum neighborhood.
    Returns the best guess, its error, and the full history for notebook analysis.
    """
    weight_type = "Vega Weights" if use_vega else "Equal Weights"
    
    lower_bounds = np.array(bounds[0])
    upper_bounds = np.array(bounds[1])
    n_params = len(lower_bounds)
    n_factors = n_params // 2
    
    print(f"--- Starting {n_factors}-Factor Calibration ({weight_type}) ---")
    print(f"Phase 1: Coarse Search ({num_initial_guesses} Latin Hypercube points)")
    
    # 1. Generate uniform sample points
    sampler = qmc.LatinHypercube(d=n_params, seed=42)
    sample_points = sampler.random(n=num_initial_guesses)
    scaled_guesses = qmc.scale(sample_points, lower_bounds, upper_bounds)
    
    best_initial_guess = None
    lowest_initial_error = np.inf
    
    # Track the entire search grid for deeper notebook analysis
    search_history = []
    
    # 2. Evaluate unoptimized error across the grid
    for guess in scaled_guesses:
        residuals = hjm_objective_function(guess, detailed_results, market_target_vols, use_vega)
        current_error = np.sum(residuals**2)
        
        search_history.append({'guess': guess, 'sse': current_error})
        
        if current_error < lowest_initial_error:
            lowest_initial_error = current_error
            best_initial_guess = guess
            
    print(f"Best initial guess found with SSE: {lowest_initial_error:.6e}")
    
    return best_initial_guess, lowest_initial_error, search_history

def calibration_2_trf(best_initial_guess, bounds, detailed_results, 
                             market_target_vols, use_vega=False):
    """
    Phase 2: Trust-Region Reflective (trf) local optimization for exact precision.
    Takes the best guess from Phase 1 and refines it via gradient descent.
    """
    n_params = len(best_initial_guess)
    n_factors = n_params // 2
    
    print("Phase 2: Gradient-Based Precision Refinement")
    
    # 3. Run least_squares using the best guess
    opt_result = least_squares(
        hjm_objective_function, 
        x0=best_initial_guess, 
        bounds=bounds,
        args=(detailed_results, market_target_vols, use_vega),
        method='trf', 
        ftol=1e-6, xtol=1e-6,
        max_nfev=1500
    )
    
    if not opt_result.success:
        raise RuntimeError(f"Calibration failed: {opt_result.message}")
        
    print(f"Refined SSE: {np.sum(opt_result.fun**2):.6e}")
    print("--- Calibration Successful! ---")
    
    # Extract final parameters dynamically
    calibrated_params = opt_result.x
    kappa = calibrated_params[:n_factors]
    sigma = calibrated_params[n_factors:]
    
    # --- PRINT FINAL VALUES ---
    print("\nFinal Calibrated Parameters:")
    for i in range(n_factors):
        print(f"  Factor {i+1} | Kappa: {kappa[i]:.4f} | Sigma: {sigma[i]*10000:.2f} bps")
    print("----------------------------------------\n")
    
    # 4. Generate the mirror object
    model_vols_decimal = pd.DataFrame(index=market_target_vols.index, columns=market_target_vols.columns)
    for exp_lbl in market_target_vols.index:
        for ten_lbl in market_target_vols.columns:
            cell_data = detailed_results[(exp_lbl, ten_lbl)]
            vol = compute_model_implied_volatility(
                kappa=kappa, sigma=sigma,
                T_alpha=cell_data['T_alpha'], T_beta=cell_data['T_beta'],
                T_coupons=cell_data['T_coupons'], tau_coupons=cell_data['tau_coupons'],
                D_alpha=cell_data['D_alpha'], D_beta=cell_data['D_beta'],
                D_coupons=cell_data['D_coupons'], S=cell_data['S'], A=cell_data['A']
            )
            model_vols_decimal.loc[exp_lbl, ten_lbl] = vol
            
    return opt_result, calibrated_params, model_vols_decimal.astype(float)

def plot_calibration_convergence(
    lhs_history,
    opt_result,
    export_prefix="calibration_convergence",
    savefig=False,
    save_pdf=False,
):
    """
    Visualizes the convergence from the Phase 1 LHS coarse search 
    to the Phase 2 TRF precision refinement.
    """
    set_style_hjm()

    # Extract data
    initial_sses = np.array([item['sse'] for item in lhs_history])
    best_initial_sse = np.min(initial_sses)
    refined_sse = np.sum(opt_result.fun**2)
    
    # Setup plot using your academic style settings
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle("Calibration convergence: LHS search and TRF refinement", fontsize=13)
    
    # Corporate academic colors from your palette
    color_lhs = '#1a365d' # Slate blue
    color_trf = '#9b2c2c' # Muted crimson
    
    # ==========================================================
    # LEFT PANEL: Phase 1 Search Landscape
    # ==========================================================
    axes[0].scatter(range(len(initial_sses)), initial_sses, color=color_lhs, alpha=0.5, edgecolor='none', label='LHS Sample Points')
    axes[0].axhline(best_initial_sse, color='black', linestyle='--', lw=1.5, label=f'Best LHS: {best_initial_sse:.2e}')
    axes[0].axhline(refined_sse, color=color_trf, linestyle='-', linewidth=2, label=f'Final TRF: {refined_sse:.2e}')
    
    # Use log scale because unoptimized parameters can yield massive SSEs
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Latin Hypercube Sample Index')
    axes[0].set_ylabel('Calibration objective (SSE; log scale)')
    axes[0].set_title('Phase 1: Global Search Landscape')
    axes[0].legend(frameon=False)
    
    # ==========================================================
    # RIGHT PANEL: Phase 2 Precision Refinement
    # ==========================================================
    labels = ['Best Phase 1\n(LHS Initial Guess)', 'Final Phase 2\n(TRF Refinement)']
    values = [best_initial_sse, refined_sse]
    
    axes[1].bar(labels, values, color=[color_lhs, color_trf], width=0.4, alpha=0.85)
    axes[1].set_ylabel('Sum of Squared Errors')
    axes[1].set_title('Phase 2: Local Gradient Refinement')
    
    # Format Y-axis to scientific notation for clean readability
    axes[1].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    
    # Annotate bars with the exact SSE values
    for i, v in enumerate(values):
        axes[1].text(i, v + (max(values)*0.02), f"{v:.2e}", ha='center', va='bottom', fontweight='bold')
    
    # Format borders and grid
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', linestyle='-', alpha=0.22)
        
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _save_plot(
        savefig,
        "calibration",
        f"{export_prefix}.png",
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()

def plot_calibration_error(market_target_vols, model_vols_equal, 
                                     model_vols_vega, expiry_prefix, savefig=False, save_pdf=False):
    """
    Computes pricing errors in basis points, prints summary statistics, 
    and generates a full suite of academic plots: MAE/RMSE comparisons, 
    side-by-side heatmaps, and dynamic term structure grids.
    """
    set_style_hjm()

    # 1. Convert all matrices to Basis Points (bps)
    market_bps = market_target_vols * 10000.0
    equal_bps  = model_vols_equal.astype(float) * 10000.0
    vega_bps   = model_vols_vega.astype(float) * 10000.0
    
    # 2. Calculate Residuals (Model - Market)
    err_equal = equal_bps - market_bps
    err_vega  = vega_bps - market_bps
    
    # 3. Compute error metrics
    mae_equal = err_equal.abs().mean()
    mae_vega  = err_vega.abs().mean()
    rmse_equal = np.sqrt((err_equal**2).mean())
    rmse_vega  = np.sqrt((err_vega**2).mean())

    total_mae_equal = mae_equal.mean()
    total_mae_vega  = mae_vega.mean()
    total_rmse_equal = rmse_equal.mean()
    total_rmse_vega  = rmse_vega.mean()
    
    error_metrics_summary = pd.DataFrame({
        'Equal MAE': mae_equal,
        'Vega MAE':  mae_vega,
        'Equal RMSE': rmse_equal,
        'Vega RMSE':  rmse_vega
    }).round(2)
    
    # --- PRINT TERMINAL SUMMARY ---
    print("="*60)
    print(f" PERFORMANCE SUMMARY: {expiry_prefix.upper()}")
    print("="*60)
    print(error_metrics_summary)
    print("-" * 60)
    print(f"Global Surface Mean | Equal MAE: {total_mae_equal:.2f} bps | Vega MAE: {total_mae_vega:.2f} bps")
    print(f"Global Surface Mean | Equal RMSE: {total_rmse_equal:.2f} bps | Vega RMSE: {total_rmse_vega:.2f} bps")
    print("="*60 + "\n")
    
    # Academic Colors
    color_eq = '#9b2c2c'  # Muted Crimson
    color_vg = '#1a365d'  # Slate Blue
    color_mkt = 'black'
    
    # ============================================================
    # PLOT 1: BAR CHARTS (Fused from plot_calibration_error)
    # ============================================================
    tenors = err_equal.columns
    x = np.arange(len(tenors))
    width = 0.35
    
    fig_bar, axes_bar = plt.subplots(1, 2, figsize=(13, 5.2))
    
    # MAE Panel
    axes_bar[0].bar(x - width/2, mae_equal, width, label='Equal $w_{ij}$', color=color_eq, alpha=0.85)
    axes_bar[0].bar(x + width/2, mae_vega, width, label='Vega $w_{ij}$', color=color_vg, alpha=0.85)
    axes_bar[0].axhline(y=total_mae_equal, color=color_eq, linestyle='--', lw=1.5, label=f'Eq Avg. ({total_mae_equal:.1f} bp)')
    axes_bar[0].axhline(y=total_mae_vega, color=color_vg, linestyle=':', lw=2.0, label=f'Vg Avg. ({total_mae_vega:.1f} bp)')
    axes_bar[0].set_ylabel('Mean Absolute Error (bps)')
    axes_bar[0].set_title('MAE by Underlying Swap Tenor', fontweight='bold')
    
    # RMSE Panel
    axes_bar[1].bar(x - width/2, rmse_equal, width, label='Equal $w_{ij}$', color=color_eq, alpha=0.85)
    axes_bar[1].bar(x + width/2, rmse_vega, width, label='Vega $w_{ij}$', color=color_vg, alpha=0.85)
    axes_bar[1].axhline(y=total_rmse_equal, color=color_eq, linestyle='--', lw=1.5, label=f'Eq Avg. ({total_rmse_equal:.1f} bp)')
    axes_bar[1].axhline(y=total_rmse_vega, color=color_vg, linestyle=':', lw=2.0, label=f'Vg Avg. ({total_rmse_vega:.1f} bp)')
    axes_bar[1].set_ylabel('Root Mean Squared Error (bps)')
    axes_bar[1].set_title('RMSE by Underlying Swap Tenor', fontweight='bold')
    
    # Shared formatting for bar charts
    for ax in axes_bar:
        ax.set_xticks(x)
        ax.set_xticklabels(tenors)
        ax.grid(axis='y', linestyle='-', alpha=0.22)
        ax.legend(frameon=False, ncol=2, fontsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(0, max(rmse_vega.max(), rmse_equal.max()) * 1.25)
        
    fig_bar.suptitle(f"Calibration errors by tenor — {expiry_prefix}", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _save_plot(
        savefig,
        "calibration",
        f"{expiry_prefix}_bar_errors.png",
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()

    # ============================================================
    # PLOT 2: SIDE-BY-SIDE RESIDUAL HEATMAPS
    # ============================================================
    vmin = min(err_equal.min().min(), err_vega.min().min())
    vmax = max(err_equal.max().max(), err_vega.max().max())
    
    fig_heat, axes_heat = plt.subplots(1, 2, figsize=(15, 6))
    fig_heat.suptitle(f"Calibration residuals (model − market) — {expiry_prefix}", fontsize=13)
    cbar_ax = fig_heat.add_axes([0.92, 0.16, 0.016, 0.68])
    
    sns.heatmap(err_equal, annot=True, fmt=".1f", cmap=HJM_DIVERGING_CMAP, center=0,
                vmin=vmin, vmax=vmax, ax=axes_heat[0], cbar=False, annot_kws={"size": 8})
    axes_heat[0].set_title("Equal-weight calibration")
    axes_heat[0].set_xlabel("Underlying Swap Tenor")
    axes_heat[0].set_ylabel("Option Expiry")
    
    sns.heatmap(err_vega, annot=True, fmt=".1f", cmap=HJM_DIVERGING_CMAP, center=0,
                vmin=vmin, vmax=vmax, ax=axes_heat[1], cbar_ax=cbar_ax,
                cbar_kws={'label': 'Pricing Error (bps)'}, annot_kws={"size": 8})
    axes_heat[1].set_title("Vega-weight calibration")
    axes_heat[1].set_xlabel("Underlying Swap Tenor")
    axes_heat[1].set_ylabel("") 
    
    plt.subplots_adjust(wspace=0.16, right=0.90, top=0.87, bottom=0.12)
    _save_plot(
        savefig,
        "calibration",
        f"{expiry_prefix}_heatmap.png",
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()
    
    # ============================================================
    # PLOT 3: DYNAMIC TERM STRUCTURE FITS
    # ============================================================
    n_tenors = len(tenors)
    n_cols = 3
    n_rows = int(np.ceil(n_tenors / n_cols))
    
    fig_ts, axes_ts = plt.subplots(n_rows, n_cols, figsize=(15, 3.2 * n_rows), sharex=True)
    axes_ts = axes_ts.flatten()
    expiries_x = market_target_vols.index
    fig_ts.suptitle(f"Calibration term structures — {expiry_prefix}", fontsize=13)
    
    for i, ten_lbl in enumerate(tenors):
        ax = axes_ts[i]
        
        ax.plot(expiries_x, market_bps[ten_lbl], 'o-', label='Market Target', color=color_mkt, lw=1.5, markersize=4)
        ax.plot(expiries_x, equal_bps[ten_lbl], 's--', label='Model (Equal)', color=color_eq, lw=1.2, markersize=3)
        ax.plot(expiries_x, vega_bps[ten_lbl], '^--', label='Model (Vega)', color=color_vg, lw=1.2, markersize=3)
        
        ax.set_title(f"Term Structure: {ten_lbl} Tenor", fontsize=11, fontweight='bold')
        ax.set_ylabel("Normal Vol (bps)", fontsize=9)
        ax.grid(True, alpha=0.22, linestyle='-')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        if i == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
            
    # Clean up empty subplots
    for j in range(i + 1, len(axes_ts)):
        axes_ts[j].set_visible(False)
        
    for ax in axes_ts[-n_cols:]:
        ax.set_xlabel("Option Expiry", fontsize=11)
        ax.tick_params(axis='x', labelrotation=45)
        
    fig_ts.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=False,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    _save_plot(
        savefig,
        "calibration",
        f"{expiry_prefix}_term_structure.png",
        save_pdf=save_pdf,
        bbox_inches="tight",
    )
    plt.show()
    
    return error_metrics_summary
