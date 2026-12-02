"""Choices behind the harmonic anomaly of the model iterations (02b_anomaly_fit.py): sigma order of the well and
fit period of the satellite inputs."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from functions.features import harmonic_anomaly, harmonic_curve, harmonic_model
from functions.validation import design_matrix

PERIOD_DAYS = 365.25
COMMON_DAYS = pd.date_range("2013-01-01", periods=1461, freq="D")   # 4 whole periods: orthogonal harmonics, common origin


def sigma_order_row(y, k, k_sigma):
    """Fit of the well y (valid days, cm) with order k and sigma order k_sigma: BIC of the harmonic fit of |residual|
    (the sigma model) and homogeneity of z (sd of z by calendar month: max |sd - 1| and coefficient of variation)."""
    model, t0 = harmonic_model(y, k, k_sigma)
    valid = y.dropna()
    t = (valid.index - t0).days.to_numpy().astype(float)
    resid = valid.to_numpy() - design_matrix(t, k) @ model["coef"]
    rss = float(np.sum((np.abs(resid) - design_matrix(t, k_sigma) @ model["coef_sigma"]) ** 2))
    n, p = len(t), 2 * k_sigma + 1
    z = harmonic_anomaly(y, k, k_sigma)["z"].dropna()
    sd = z.groupby(z.index.month).std()
    cycle, sigma = harmonic_curve(model, t0, valid.index)
    return {"k": k, "k_sigma": k_sigma, "n": n, "n_params_sigma": p, "bic_sigma": n * np.log(rss / n) + p * np.log(n),
            "n_floor": int((sigma <= model["floor"] + 1e-12).sum()), "sd_z": float(z.std()), "sd_month_min": float(sd.min()),
            "sd_month_max": float(sd.max()), "max_abs_sd_minus_1": float((sd - 1).abs().max()), "cv_month_sd": float(sd.std() / sd.mean()),
            "n_months": int(len(sd)), "min_days_month": int(z.groupby(z.index.month).size().min())}


def choose_k_sigma(table):
    """k_sigma of the table of sigma_order_row. When both homogeneity measures (max |sd - 1| and CV of the monthly sd of z)
    prefer the same k_sigma, it wins (also against the BIC); when they disagree between themselves (or tie), the lower BIC."""
    best_max = table.loc[table["max_abs_sd_minus_1"].idxmin(), "k_sigma"]
    best_cv = table.loc[table["cv_month_sd"].idxmin(), "k_sigma"]
    best_bic = table.loc[table["bic_sigma"].idxmin(), "k_sigma"]
    return int(best_max if best_max == best_cv else best_bic)


def first_harmonic(model, t0):
    """(amplitude, day of year of the maximum) of the first harmonic of the cycle of a harmonic_model, on a common calendar."""
    cycle, _ = harmonic_curve(model, t0, COMMON_DAYS)
    t = (COMMON_DAYS - COMMON_DAYS[0]).days.to_numpy().astype(float)
    a, b = np.linalg.lstsq(design_matrix(t, 1)[:, 1:], cycle.to_numpy(), rcond=None)[0]
    peak = (np.arctan2(b, a) * PERIOD_DAYS / (2 * np.pi)) % PERIOD_DAYS
    return float(np.hypot(a, b)), float(peak)


def period_comparison(features, well, k, k_sigma):
    """Fit of each column of features (daily, whole record from 2012) with (a) the whole record and (b) only the period
    shared with the well (first to last valid day of well), compared on the days of the shared period with a value.

    Per column: rmse_cycle_sd (RMSE between both cycles over the sd of the column on those days), amp_a / amp_b and
    peak_a / peak_b (first harmonic: amplitude and day of year of the maximum; peak_diff in days, in -183..183),
    sigma_ratio (mean sigma_b / sigma_a), corr_z / rmse_z between both z series, and Spearman of each z (and of the raw
    column) with the z of the well on the same days (well z fitted on all valid well days).
    Returns (table, curves) with the daily (cycle, sigma, z) of both fits over the shared period for the figures."""
    valid_well = well.dropna()
    s0, s1 = valid_well.index.min(), valid_well.index.max()
    well_z = harmonic_anomaly(well, k, k_sigma)["z"]
    rows, curves = [], {}
    for column in features:
        s = features[column]
        fit_a = harmonic_anomaly(s, k, k_sigma)
        shared = s.loc[s0:s1]
        fit_b = harmonic_anomaly(shared, k, k_sigma)
        days = shared.dropna().index
        a, b = fit_a.loc[days], fit_b.loc[days]
        amp_a, peak_a = first_harmonic(*harmonic_model(s, k, k_sigma))
        amp_b, peak_b = first_harmonic(*harmonic_model(shared, k, k_sigma))
        both = pd.concat([well_z.rename("well"), a["z"].rename("za"), b["z"].rename("zb"), s.rename("raw")], axis=1).loc[days].dropna()
        rows.append({"variable": column, "n_shared_days": len(days), "sd_shared": float(shared.std()),
                     "rmse_cycle_sd": float(np.sqrt(np.mean((a["cycle"] - b["cycle"]) ** 2)) / shared.std()),
                     "amp_a": amp_a, "amp_b": amp_b, "amp_ratio": amp_b / amp_a, "peak_a": peak_a, "peak_b": peak_b,
                     "peak_diff_days": (peak_b - peak_a + PERIOD_DAYS / 2) % PERIOD_DAYS - PERIOD_DAYS / 2,
                     "sigma_ratio": float((b["sigma"] / a["sigma"]).mean()),
                     "corr_z": float(np.corrcoef(a["z"], b["z"])[0, 1]), "rmse_z": float(np.sqrt(np.mean((a["z"] - b["z"]) ** 2))),
                     "n_with_well": len(both), "spearman_raw": spearmanr(both["raw"], both["well"])[0],
                     "spearman_a": spearmanr(both["za"], both["well"])[0], "spearman_b": spearmanr(both["zb"], both["well"])[0]})
        curves[column] = pd.concat({"a": fit_a.loc[s0:s1], "b": fit_b}, axis=1)
    table = pd.DataFrame(rows).set_index("variable")
    table["spearman_diff"] = table["spearman_b"] - table["spearman_a"]
    table["sign_changes"] = np.sign(table["spearman_a"]) != np.sign(table["spearman_b"])
    return table, curves
