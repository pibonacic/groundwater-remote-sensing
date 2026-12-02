"""Step 2b: choices behind the harmonic anomaly of the model iterations (config.ITERATIONS), for one site, on the whole
record (site level, outputs in outputs/<site>/02b_anomaly_fit/; independent of PARTITION and ITERATION).
Flow:
1. Well (all valid piezometer days) and satellite variables (SPECTRAL of DECISIONS, whole record from 2012).
2. Sigma order of the well: with the K of the site (config.ANOMALY), fit k_sigma = 2 and 3 (analyze_anomalies method of
   steps 09 / 10); BIC of the fit of |residual| and homogeneity of z (sd of z by calendar month: max |sd - 1| and CV).
   Rule (choose_k_sigma): if both homogeneity measures prefer the same k_sigma it wins (also against the BIC); if
   they disagree between themselves, the lower BIC decides. The choice is written by hand in config.ANOMALY. sdh1 is shown for information (its k_sigma is 3).
3. Fit period of the satellite inputs: each variable fitted with (K, k_sigma of config.ANOMALY) on (a) the whole record
   and (b) only the period shared with the well (first to last valid piezometer day); both compared on the days of that
   period (cycles, first harmonic, sigma, z series, Spearman of each z with the z of the well on the same day).
Run: python 02b_anomaly_fit.py (GW_SITE=sdh2 for the other site)."""
import pandas as pd

import config as cfg
from functions.anomaly_fit import choose_k_sigma, period_comparison, sigma_order_row
from functions.data import load_table, save_table
from functions.features import TARGET, feature_table
from functions.plots import anomaly_fit_cycles_plot, anomaly_fit_summary_plot

SITE = cfg.site_override("sdh1")   # GW_SITE overrides it
K_SIGMAS = (2, 3)                  # candidate orders of the seasonal sigma
VARIABLES_TO_PLOT = ["I3", "mlswi26", "str1", "ndvi", "bai_burn"]   # cycles drawn in the figure

anomaly = cfg.ANOMALY[SITE]
out_dir = cfg.OUTPUTS_DIR / SITE / "02b_anomaly_fit"
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Well and satellite variables over the whole daily record.
daily = load_table(cfg.INTERIM_DIR / f"{SITE}_daily.csv")
well = daily[TARGET]
decisions = cfg.decisions(SITE)
features = feature_table(daily, decisions, cfg.BANDS)[decisions["SPECTRAL"]]

# 2. Sigma order of the well.
sigma_table = pd.DataFrame([sigma_order_row(well, anomaly["K"], k) for k in K_SIGMAS]).set_index("k_sigma")
choice = choose_k_sigma(sigma_table.reset_index())
sigma_table["chosen_by_rule"] = sigma_table.index == choice
sigma_table["in_config"] = sigma_table.index == anomaly["k_sigma"]

# 3. Fit period of the satellite inputs.
comparison, curves = period_comparison(features, well, anomaly["K"], anomaly["k_sigma"])

# 4. Save the tables and the figures.
save_table(sigma_table, out_dir / "sigma_order.csv")
save_table(comparison, out_dir / "fit_period_comparison.csv")
anomaly_fit_cycles_plot(curves, [v for v in VARIABLES_TO_PLOT if v in curves], f"{SITE}: cycle and sigma of the inputs, fit on the whole record (a) "
                        f"vs the period shared with the well (b), K={anomaly['K']}, k_sigma={anomaly['k_sigma']}").savefig(
    out_dir / "fit_period_cycles.png", dpi=150)
anomaly_fit_summary_plot(comparison, f"{SITE}: fit on the whole record (a) vs the shared period (b)").savefig(
    out_dir / "fit_period_summary.png", dpi=150)

# 5. Summary.
pd.set_option("display.width", 200)
print(f"{SITE}: well {well.dropna().index.min().date()} to {well.dropna().index.max().date()}, {well.notna().sum()} days, K={anomaly['K']}")
print("sigma order of the well:\n", sigma_table.round(3).T.to_string())
print(f"rule chooses k_sigma = {choice}; config has {anomaly['k_sigma']}")
print(f"fit period (K={anomaly['K']}, k_sigma={anomaly['k_sigma']}), shared days: {int(comparison['n_shared_days'].iloc[0])}")
print(comparison[["rmse_cycle_sd", "amp_ratio", "peak_diff_days", "sigma_ratio", "corr_z", "rmse_z", "spearman_raw",
                  "spearman_a", "spearman_b", "spearman_diff"]].round(3).to_string())
print("mean over variables:\n", comparison[["rmse_cycle_sd", "amp_ratio", "peak_diff_days", "sigma_ratio", "corr_z", "rmse_z",
                                            "spearman_diff"]].mean().round(3).to_string())
print("max |spearman diff|:", round(comparison["spearman_diff"].abs().max(), 3), "; sign changes:",
      comparison.index[comparison["sign_changes"]].tolist() or "none",
      "; corr of Spearman a vs b across variables:", round(comparison["spearman_a"].corr(comparison["spearman_b"]), 3))
