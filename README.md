# Overview
Multi-factor Markovian Heath-Jarrow-Morton (HJM) framework for pricing CMS spread options under the €STR OIS regime. Features €STR curve bootstrapping, swaption surface calibration via LHS and TRF algorithms, pricing via Monte Carlo simulation vs. Bachelier benchmark.

# Repository Structure & Usage
- `data/`: Historical €STR OIS curves, pricing-date curve, and ATM swaption implied volatility targets for calibration.
- `hjm_bootstrapping.py`: Curve construction and shared plot styling.
- `hjm_calibration.py`: HJM calibration and calibration plots.
- `hjm_mc_pricing.py`: Monte Carlo and analytical pricing.
- `hjm_mc_diagnostic.py`: Monte Carlo diagnostics and convergence tests.
- `CMS_SPREAD_HJM.ipynb`: Main notebook reproducing the empirical analysis, calibration, validation, and pricing results.
- `plots/`: Exported figures generated during analysis and calibration.

To reproduce the results, open and run `CMS_SPREAD_HJM.ipynb` from the repository directory. Set `savefig = True` at the start of a section to export its plots as PNG files under `plots/bootstrapping/`, `plots/calibration/`, `plots/mc_pricing/`, or `plots/mc_diagnostic/`. The initial data-preparation plot has its own setting; the introductory historical plots use the bootstrapping setting. The existing images in `plots/` are not overwritten.

# What Are We Even Pricing?
Constant Maturity Swap (CMS) spread options are exotic interest rate derivatives whose payoff depends on the relative movement of two points on the yield curve, typically expressed as the spread between swap rates of different maturities (e.g. the 10Y–2Y or 30Y–10Y spread). Because the shape of the yield curve embeds a wide range of macro-financial information — like expectations about the path of monetary policy or the growth and inflation outlook — these instruments give investors a direct vehicle to hedge or speculate on the dynamics of the curve rather than on the level of rates alone.

# Motivation: High Rates Volatility Regime

The 2020s marked a shift from a prolonged period of low, stable rates to a regime of elevated yield curve volatility and policy uncertainty. In Figure 1, Euro Area €STR rates repriced sharply following the 2021 inflation surge and the 2022 energy shock, before encountering renewed macro and geopolitical shocks—including 2025 US trade-policy shifts and the 2026 oil price shock—that interrupted a gradual normalisation path.

**Figure 1. Volatility of the Euro Area €STR Yield Curve**

![EA IR VOL](plots/yield_curve_volatility.png)
*Source: Author based on data from Bloomberg*

Crucially, volatility rose not only in the overall level of €STR rates (blue), but also in curve shape. In Figure 1, 10Y–2Y spread volatility (red) tracked closely with the cross-tenor median, while the spread itself (Figure 2) swung across roughly -80 bps to +90 bps and changed sign four times from 2020 onward, underscoring sharp shifts in rate expectations and curve slope across the sample window.

**Figure 2. Evolution of the 10Y-2Y €STR Spread (Jan 2020 - May 2026)**

![Spread](plots/spread_10y2y.png)
*Source: Author based on data from Bloomberg*

Taken together, these developments have sharply increased both hedging and speculative appeal of instruments such as CMS spread options. Beyond macro relevance, CMS spread options present distinct structural and modelling challenges:
- **Measure & convexity mismatch**: Unlike a single-rate swaption, a CMS spread option pays on the difference between two swap rates of different tenors sharing a fixing date. Because each swap rate is a martingale under its own annuity measure rather than a single common measure, consistent pricing requires explicit convexity adjustments across legs.
- **Correlation sensitivity**: Because a spread is the comparatively small difference between two larger, positively correlated swap rates, valuation is highly sensitive to cross-tenor correlation—an unobservable parameter that becomes a key source of model risk unless governed organically by multi-factor term structure dynamics rather than ad-hoc assumptions.


# TL;DR
To be continued