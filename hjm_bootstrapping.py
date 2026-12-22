from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from dateutil.relativedelta import relativedelta
from scipy.interpolate import PchipInterpolator


def _save_plot(savefig, section, filename, save_pdf=False, **kwargs):
    if savefig:
        directory = Path("plots") / section
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / Path(filename).stem
        kwargs.setdefault("dpi", 500)
        plt.savefig(path.with_suffix(".png"), format="png", **kwargs)
        if save_pdf:
            pdf_kwargs = {key: value for key, value in kwargs.items() if key != "dpi"}
            plt.savefig(path.with_suffix(".pdf"), format="pdf", **pdf_kwargs)


def set_style_hjm():
    """
    Configures Matplotlib global parameters to produce publication-quality,
    LaTeX-compatible figures for a finance/mathematics thesis.
    """
    # 1. Reset to clean baseline
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 2. Typography & Rendering
    # If you have a working local LaTeX installation, uncomment the line below 
    # for genuine Computer Modern fonts:
    # plt.rcParams['text.usetex'] = True
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
    
    # 3. Explicit Font Sizes (Hierarchical)
    plt.rcParams['font.size'] = 9
    plt.rcParams['axes.titlesize'] = 11
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 9
    plt.rcParams['legend.fontsize'] = 8.5
    
    # 4. Grid and Border Aesthetics
    plt.rcParams['axes.grid'] = False
    plt.rcParams['grid.alpha'] = 0.22
    plt.rcParams['grid.linestyle'] = '-'
    plt.rcParams['grid.color'] = '#AAB2BD'
    
    # Remove top and right borders (spines)
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.spines.left'] = True
    plt.rcParams['axes.spines.bottom'] = True
    
    # 5. Line and Marker Weights
    plt.rcParams['lines.linewidth'] = 1.6
    plt.rcParams['lines.markersize'] = 4
    
    # 6. Academic Color Palette (Muted, professional corporate tones)
    # Slate Blue, Muted Crimson, Sage Green, Dark Orange, Dark Grey
    academic_colors = ['#1a365d', '#9b2c2c', '#2f855a', '#c05621', '#4a5568']
    plt.rcParams['axes.prop_cycle'] = plt.cycler(color=academic_colors)
    
    # 7. Layout Optimization
    plt.rcParams['figure.autolayout'] = False
    plt.rcParams['figure.dpi'] = 120
    plt.rcParams['savefig.dpi'] = 500

def calculate_maturity(spot, tenor_str):

    tenor_str = str(tenor_str).upper().strip()
    
    # Parse Bloomberg conventions
    if 'WK' in tenor_str:
        weeks = int(tenor_str.replace('WK', ''))
        mat = spot + timedelta(weeks=weeks)
    elif 'MO' in tenor_str:
        months = int(tenor_str.replace('MO', ''))
        mat = spot + relativedelta(months=months)
    elif 'YR' in tenor_str:
        years = int(tenor_str.replace('YR', ''))
        mat = spot + relativedelta(years=years)
    else:
        return spot # Fallback if format is unrecognized
    
    # Weekend Adjustment (Move to Monday)
    if mat.weekday() == 5:    # Saturday
        mat += timedelta(days=2)
    elif mat.weekday() == 6:  # Sunday
        mat += timedelta(days=1)
        
    return mat

def bootstrap_ois_curve_act360(df_input, spot_date):
    """
    Bootstraps a discount curve using exact ACT/360 calendar logic.
    Expects df_input to contain: 'Maturity_Date', 'T', and 'Mid'.
    """
    bootstrapped_T = []
    bootstrapped_DF = []
    
    for index, row in df_input.iterrows():
        T = row['T']
        R = row['Mid'] / 100.0
        mat_date = row['Maturity_Date']
        
        # 1. Short End (<= 1 Year)
        if T <= 1.02:   # Using 1.02 to safely capture the 1Y tenor
            # Single payment at maturity
            D = 1.0 / (1.0 + R * T) 
            
        # 2. Long End (> 1 Year)
        else:
            coupon_times = []
            deltas = []
            
            prev_date = spot_date
            current_k = 1
            
            # Generate exact intermediate annual cashflow dates
            while True:
                # Step forward exactly 1 calendar year at a time
                next_coupon_date = spot_date + relativedelta(years=current_k)
                
                # Weekend Adjustment
                if next_coupon_date.weekday() == 5:    # Saturday
                    next_coupon_date += timedelta(days=2)
                elif next_coupon_date.weekday() == 6:  # Sunday
                    next_coupon_date += timedelta(days=1)
                    
                # Stop generating intermediate coupons if we hit or pass maturity
                if next_coupon_date >= mat_date:
                    break
                    
                # Calculate exact ACT/360 model times and period deltas
                T_k = (next_coupon_date - spot_date).days / 360.0
                delta_k = (next_coupon_date - prev_date).days / 360.0
                
                coupon_times.append(T_k)
                deltas.append(delta_k)
                
                prev_date = next_coupon_date
                current_k += 1
            
            # Calculate the final period delta up to the maturity date
            delta_final = (mat_date - prev_date).days / 360.0
            
            # If there are intermediate coupons, interpolate their discount factors
            if len(coupon_times) > 0:
                coupon_times = np.array(coupon_times)
                deltas = np.array(deltas)
                
                # Prepare known arrays for interpolation (pre-pending T=0, DF=1)
                known_T = np.insert(np.array(bootstrapped_T), 0, 0.0)
                known_DF = np.insert(np.array(bootstrapped_DF), 0, 1.0)
                
                # Log-linear interpolation for intermediate discount factors
                interp_logD = np.interp(coupon_times, known_T, np.log(known_DF))
                D_coupons = np.exp(interp_logD)
                
                # Present Value of known intermediate coupons
                annuity_known = np.sum(R * deltas * D_coupons)
            else:
                annuity_known = 0.0
                
            # Solve for final Discount Factor: D(0, T)
            D = (1.0 - annuity_known) / (1.0 + R * delta_final)
            
        bootstrapped_T.append(T)
        bootstrapped_DF.append(D)
        
    # Compile final results into a DataFrame
    results = pd.DataFrame({
        'T': bootstrapped_T,
        'Discount_Factor': bootstrapped_DF
    })
    
    # Calculate continuously compounded Zero Rate (ACT/365) for conventional viewing
    results['Zero_Rate'] = (-np.log(results['Discount_Factor']) / results['T'])
    
    return results

def forward_curve(df_bootstrapped, max_T=50.0, num_points=10000):
    """
    Takes the bootstrapped pillar nodes and generates a highly granular 
    curve of discount factors and instantaneous forward rates using PCHIP.
    """
    # 1. Extract nodes and prepend T=0, DF=1
    T_nodes = np.concatenate([[0.0], df_bootstrapped['T'].values])
    DF_nodes = np.concatenate([[1.0], df_bootstrapped['Discount_Factor'].values])
    
    # 2. Build the PCHIP interpolator on log(DF)
    pchip = PchipInterpolator(T_nodes, np.log(DF_nodes))
    
    # 3. Create the fine grid
    T_fine = np.linspace(0.001, max_T, num_points)
    
    # 4. Calculate continuous discount factors and forwards
    logD_fine = pchip(T_fine)
    D_fine = np.exp(logD_fine)
    
    pchip_deriv = pchip.derivative()
    f_fine = -pchip_deriv(T_fine)
    
    # 5. Return as a clean DataFrame
    return pd.DataFrame({
        'T': T_fine,
        'Discount_Factor': D_fine,
        'Forward_Rate': f_fine
    })

def plot_ois_curves(pillar_df, fine_curve_df, savefig=False, save_pdf=False):
    """
    Plots the Discount, Zero Rate, and Forward Rate curves side-by-side.
    Calculates zero rates on the fly to ensure consistency.
    """
    set_style_hjm()

    # 1. Safely calculate continuous Zero Rates (%) for both dataframes
    # We use np.maximum to avoid division by zero at T=0
    fine_curve_df['Zero_Rate_%'] = -np.log(fine_curve_df['Discount_Factor']) / np.maximum(fine_curve_df['T'], 1e-6) * 100
    fine_curve_df['Forward_Rate_%'] = fine_curve_df['Forward_Rate'] * 100
    pillar_df['Zero_Rate_%'] = -np.log(pillar_df['Discount_Factor']) / np.maximum(pillar_df['T'], 1e-6) * 100

    # 2. Setup the figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("€STR OIS Curve — 15 January 2026", fontsize=13)

    # 3. Define the configuration for each subplot
    plot_configs = [
        {
            "ax": axes[0], "y_fine": "Discount_Factor", "y_pillar": "Discount_Factor",
            "color": "#1a365d", "title": "Discount Curve", "ylabel": "Discount factor D(0,T)",
            "plot_scatter": True
        },
        {
            "ax": axes[1], "y_fine": "Zero_Rate_%", "y_pillar": "Zero_Rate_%",
            "color": "#0F6E56", "title": "Zero Rate Curve", "ylabel": "Zero rate (%)",
            "plot_scatter": True
        },
        {
            "ax": axes[2], "y_fine": "Forward_Rate_%", "y_pillar": None,
            "color": "#9b2c2c", "title": "Forward Curve f(0,T)", "ylabel": "Instantaneous forward rate f(0,T) (%)",
            "plot_scatter": False, "ylim": (1, 4)
        }
    ]

    # 4. Loop through configurations to build the plots dynamically
    for config in plot_configs:
        ax = config["ax"]
        
        # Plot the smooth interpolated curve
        ax.plot(
            fine_curve_df['T'],
            fine_curve_df[config['y_fine']],
            color=config["color"],
            lw=1.8,
            label="Interpolated curve",
        )
        
        # Plot the bootstrap pillar nodes if applicable (Forward rates usually don't have exact pillar matches)
        if config["plot_scatter"]:
            ax.scatter(
                pillar_df['T'],
                pillar_df[config['y_pillar']],
                color=config["color"],
                s=25,
                zorder=5,
                label="Market pillars",
            )
        
        # Apply standard formatting
        ax.set_title(config["title"])
        ax.set_xlabel("Maturity (years)")
        ax.set_ylabel(config["ylabel"])
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, loc="best")
        
        # Apply custom Y-limits if specified
        if "ylim" in config:
            ax.set_ylim(config["ylim"])

    # 5. Finalize and show
    plt.tight_layout()
    _save_plot(savefig, "bootstrapping", "ois_curves.png", save_pdf=save_pdf)
    plt.show()

def generate_forward_rates_annuity_grid_act360(pillar_df, spot_date, expiries, tenors):
    """
    Computes Forward Swap Rates and Annuities using ACT/360 exact day counts.
    """
    # 1. Curve Reconstruction Setup
    bootstrapped_T = pillar_df['T'].values
    bootstrapped_DF = pillar_df['Discount_Factor'].values
    
    T_nodes = np.concatenate([[0.0], bootstrapped_T])
    DF_nodes = np.concatenate([[1.0], bootstrapped_DF])
    local_pchip = PchipInterpolator(T_nodes, np.log(DF_nodes))
    
    def discount(T):
        return np.exp(local_pchip(T))

    # 2. Define standard Bloomberg string inputs
    grid_expiries = expiries
    grid_tenors = tenors

    rates_matrix = pd.DataFrame(index=grid_expiries, columns=grid_tenors)
    annuity_matrix = pd.DataFrame(index=grid_expiries, columns=grid_tenors)
    detailed_results = {}

    # 3. Main Calculation Loop
    for exp_lbl in grid_expiries:
        
        # Calculate exact option expiry date and ACT/360 fraction
        T_alpha_date = calculate_maturity(spot_date, exp_lbl)
        T_alpha = (T_alpha_date - spot_date).days / 360.0
        
        for ten_lbl in grid_tenors:
            years = int(ten_lbl.replace('YR', ''))
            
            T_coupons = []
            tau_coupons = [] # Exact delta terms for the annuity
            
            prev_date = T_alpha_date
            
            # Generate annual swap cashflows iteratively
            for k in range(1, years + 1):
                # Dynamically generate the tenor string (e.g., '1YR', '2YR') to use our robust function
                curr_date = calculate_maturity(T_alpha_date, f"{k}YR")
                
                # Model time for interpolation (from spot date)
                T_k = (curr_date - spot_date).days / 360.0
                T_coupons.append(T_k)
                
                # Day count fraction for this specific coupon (ACT/360)
                tau_k = (curr_date - prev_date).days / 360.0
                tau_coupons.append(tau_k)
                
                prev_date = curr_date
                
            T_beta = T_coupons[-1]
            
            # Vectorize lists for math operations
            T_coupons = np.array(T_coupons)
            tau_coupons = np.array(tau_coupons)
            
            # Evaluate discount factors on exact model times
            D_coupons = discount(T_coupons)
            D_alpha = discount(T_alpha)
            D_beta = discount(T_beta)
            
            # Calculate Annuity and Forward Rate
            A = np.sum(tau_coupons * D_coupons)
            S = (D_alpha - D_beta) / A
            
            # Populate matrices
            rates_matrix.loc[exp_lbl, ten_lbl] = np.round(S, 6)
            annuity_matrix.loc[exp_lbl, ten_lbl] = np.round(A, 6)
            
            # Store exact times and weights for HJM calibration
            detailed_results[(exp_lbl, ten_lbl)] = {
                'T_alpha': np.round(T_alpha, 6),
                'T_beta': np.round(T_beta, 6),
                'T_coupons': T_coupons,                  # Array of model times for cashflows
                'tau_coupons': np.round(tau_coupons, 6), # Exact ACT/360 year fractions
                'D_coupons': np.round(D_coupons, 6),
                'D_alpha': np.round(D_alpha, 6),
                'D_beta': np.round(D_beta, 6),
                'S': np.round(S, 6),
                'A': np.round(A, 6)
            }

    return rates_matrix.astype(float), annuity_matrix.astype(float), detailed_results
