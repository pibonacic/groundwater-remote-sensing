"""Step 9: validate the modeled water table back in time (08_predictions) against independent wells of the basin
(Collahuasi), comparing seasonal cycles, anomalies and Spearman rank correlations.
Flow:
1. Wells cleaning (every well): NaN levels are dropped, the duplicate visits of a day are reduced to their median
   (depth in cm) and the visits with |robust z| > RZ_MAX, z = (x - median) / (1.4826 MAD), are flagged as outliers
   (none if MAD is 0).
2. Predictions: the whole daily record of 08, with its harmonic seasonal cycle and standardized anomaly z
   (analyze_anomalies, K_PRED harmonics and a seasonal sigma of K_SIGMA_PRED harmonics).
3. Focus well (FOCUS_WELL): OLS harmonic cycle of K_WELL harmonics without trend and median of each calendar month, both on
   its clean record. Anomalies are divided by a constant robust sigma per cycle (sqrt(pi / 2) times the mean of |r|
   winsorized at 3 MAD). Spearman of the observations and of both z series against the centered rolling median of the
   predictions (of their daily z for the anomalies) in the windows of WINDOWS, over the period shared by well and
   predictions. Two figures: the visits by calendar month with the series and anomalies (A, B, C) and the Spearman heatmap.
4. Spearman of every well (clean observations only) against the centered rolling median of the predictions in each
   window, with at least MIN_VISITS visits and a non-constant well; heatmap wells x windows.
5. Seasonal cycle of WELLS_TO_PLOT and of the predictions as z-score, depth and water table altitude: harmonic cycle
   (line) and monthly median (markers) of the wells and harmonic cycle of the predictions, over their whole records.
6. Manual measurements of the user in Collahuasi wells against the observed depth of the site piezometer.
7. Summary.
Ranks do not change with altitude (a decreasing linear function of depth), so the correlations are computed on depth."""
import numpy as np
import pandas as pd

import config as cfg
from functions.data import load_piezometer, load_table, normalize_piezometer, save_table
from functions.plots import (corr_heatmap, focus_measurements_figure, focus_spearman_figure, manual_measurements_plot,
                             seasonal_cycle_figure)
from functions.validation import (analyze_anomalies, fit_well_harmonic, flag_outliers, load_manual, load_wells,
                                  month_position, predict_harmonic, robust_sigma, site_altitude, spearman_windows,
                                  well_harmonic, well_month_curve, well_monthly_median)

SITE = "sdh1"
FOCUS_WELL = "HPS-11"                  # well of the detailed analysis (step 3)
WELLS_TO_PLOT = ["HPS-11", "HPS-16"]   # wells of the seasonal cycle figure and of the manual measurements figure
WELLS_PATH = cfg.RAW_DIR / "groundwater" / "collahuasi_wells_cleaned_long.csv"
MANUAL_PATH = cfg.RAW_DIR / "groundwater" / "SDH_punteras_collahuasi_mediciones_manuales.xlsx"   # user's field visits
WELLS_UNIT_TO_CM = 100       # WATER_LEVEL is a depth in m
RZ_MAX = 6.0                 # visits with |robust z| above this are outliers
K_WELL = 2                   # harmonics of the seasonal cycle of the wells
K_PRED, K_SIGMA_PRED = 3, 3  # harmonics of the seasonal cycle and of the seasonal sigma of the predictions
T0 = pd.Timestamp("2001-01-01")   # origin of t of the well cycles (only changes the phase of the coefficients)
WINDOWS = {"±15 d": 31, "±7 d": 15, "same day": 1}   # days of the rolling median of the predictions, centered on the visit
MIN_VISITS = 10              # minimum visits to compute a Spearman correlation
ALPHA = 0.05                 # p below this is marked in the heatmap of all wells
FOCUS_YLIM = (40, 80)        # depth range (cm) of the focus well by calendar month; visits beyond are triangles on the edge
Z_LIMIT = 3                  # the anomalies panel of the focus well shows z-scores from -Z_LIMIT to Z_LIMIT
YEAR_WELL = pd.date_range("2001-01-01", "2001-12-31", freq="D")   # non-leap years of the daily seasonal curves; both start
YEAR_PRED = pd.date_range("2013-01-01", "2013-12-31", freq="D")   # 12 years (4383 days) apart: the same phase for the wells

# Surface altitude (m a.s.l.) of the sites and of the Collahuasi wells (corrected_hgt of tabla_8_4_punteras, puntera
# with the prefix "HPS-", rounded to cm). Wells missing here have no altitude series.
SITE_ALTITUDE = {"sdh1": 3827.6, "sdh2": 3827.5}
WELL_ALTITUDE = {
    "HPS-01": 3829.75, "HPS-02": 3830.45, "HPS-03": 3824.25, "HPS-04": 3822.25, "HPS-05": 3825.09, "HPS-06": 3825.19,
    "HPS-07": 3824.12, "HPS-08": 3824.12, "HPS-11": 3828.3, "HPS-12": 3828.7, "HPS-13": 3830.26, "HPS-14": 3830.26,
    "HPS-17": 3822.14, "HPS-18": 3823.12, "HPS-19": 3822.85, "HPS-20": 3822.4, "HPS-21": 3823.31, "HPS-21A": 3823.11,
    "HPS-22": 3823.31, "HPS-23": 3823.01, "HPS-24": 3822.71, "HPS-25": 3822.61, "HPS-26": 3822.71, "HPS-27": 3822.8,
    "HPS-28": 3822.51, "HPS-29": 3822.7, "HPS-30": 3822.8, "HPS-31": 3822.6, "HPS-32": 3822.59, "HPS-33": 3822.55,
    "HPS-34": 3822.17, "HPS-35": 3822.39, "HPS-36": 3822.44, "HPS-37": 3822.97, "HPS-38": 3824.41, "HPS-39": 3826.29,
    "HPS-40": 3825.88,
}

out_dir = cfg.out_dir(SITE, "09_validation_wells")
tables_dir, figures_dir = out_dir / "tables", out_dir / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)
site_alt = lambda depth_cm: site_altitude(depth_cm, SITE_ALTITUDE[SITE])
focus = FOCUS_WELL.lower()   # prefix of the focus well files

# 1. Wells cleaning (every well): daily depth in cm and outlier flag, saved for every visit.
wells = flag_outliers(load_wells(WELLS_PATH, WELLS_UNIT_TO_CM), RZ_MAX)
save_table(wells.set_index("date").loc[:, ["well", "depth_cm", "outlier"]], tables_dir / "wells_daily.csv")
clean_wells = {well: g.loc[~g["outlier"]].set_index("date")["depth_cm"] for well, g in wells.groupby("well")}

# 2. Predictions of 08 (point prediction, whole daily record) and their seasonal cycle and anomaly.
pred = load_table(cfg.out_dir(SITE, "08_predictions") / "predictions.csv")["pred"].dropna()
res = analyze_anomalies(pred, k=K_PRED, k_sigma=K_SIGMA_PRED)

# 3. Focus well. Visits s (every visit, flagged by out) and clean record; period shared with the predictions s0..s1.
s = wells.loc[wells["well"] == FOCUS_WELL].set_index("date")["depth_cm"]
out = wells.loc[wells["well"] == FOCUS_WELL].set_index("date")["outlier"]
clean = s[~out]
s0, s1 = max(s.index.min(), pred.index.min()), min(s.index.max(), pred.index.max())

# 3a. Seasonal cycles of the well on the clean record: OLS harmonic and median of each calendar month. Anomaly of each
#     clean visit with respect to each cycle, divided by a constant robust sigma.
coef = fit_well_harmonic(clean, T0, K_WELL)
monthly = well_monthly_median(clean)
anomaly_h = clean - well_harmonic(clean.index, coef, T0, K_WELL)
anomaly_m = clean - well_month_curve(clean.index, monthly)
sigma_h, sigma_m = robust_sigma(anomaly_h), robust_sigma(anomaly_m)
z_h, z_m = anomaly_h / sigma_h, anomaly_m / sigma_m
anomalies = pd.DataFrame({
    "depth_cm": s, "outlier": out,
    "harmonic_cm": well_harmonic(s.index, coef, T0, K_WELL), "monthly_median_cm": well_month_curve(s.index, monthly),
}).assign(z_harmonic=lambda d: (d["depth_cm"] - d["harmonic_cm"]) / sigma_h,
          z_monthly_median=lambda d: (d["depth_cm"] - d["monthly_median_cm"]) / sigma_m,
          sigma_harmonic_cm=sigma_h, sigma_monthly_median_cm=sigma_m).rename_axis("date")
save_table(anomalies, tables_dir / f"{focus}_anomalies.csv")   # outliers also get a z (same cycle and sigma, not used in the fits)

# 3b. Spearman in the shared period: observations against the rolling median of the predictions, anomalies against that
#     of the daily z of the predictions.
series = {"Observations (cm)": (clean, pred),
          "Anomalies z\n(vs harmonic cycle)": (z_h, res["z"]),
          "Anomalies z\n(vs monthly median)": (z_m, res["z"])}
focus_tables = {name: spearman_windows(w.loc[s0:s1], p, WINDOWS, MIN_VISITS).set_index("window")
                for name, (w, p) in series.items()}
R, P, N = (pd.DataFrame({name: t[col] for name, t in focus_tables.items()}).T for col in ("rho", "p", "n"))
focus_spearman = pd.concat(focus_tables, names=["series"]).reset_index()
focus_spearman["series"] = focus_spearman["series"].str.replace("\n", " ")
save_table(focus_spearman[["series", "window", "rho", "p", "n"]].set_index("series"), tables_dir / f"{focus}_spearman.csv")

focus_measurements_figure(FOCUS_WELL, s, out, clean, coef, monthly, pred, res, s0, s1, sigma_h, sigma_m, z_h, z_m, T0,
                          K_WELL, K_PRED, K_SIGMA_PRED, RZ_MAX, FOCUS_YLIM, Z_LIMIT).savefig(
    figures_dir / f"{focus}_measurements_by_month.png", dpi=150)
focus_spearman_figure(FOCUS_WELL, R, P, N, s0, s1, K_WELL).savefig(figures_dir / f"{focus}_spearman_heatmap.png", dpi=150)

# 4. Spearman of every well (clean observations) against the centered rolling median of the predictions: each well on
#    its days that fall in the record of the predictions. rho and p need MIN_VISITS visits and a non-constant well.
spearman_wells = pd.concat({well: spearman_windows(depth, pred, WINDOWS, MIN_VISITS).set_index("window")
                            for well, depth in clean_wells.items()}, names=["well"]).reset_index()
save_table(spearman_wells.set_index("well"), tables_dir / "spearman_wells.csv")
rho = spearman_wells.pivot(index="well", columns="window", values="rho")[list(WINDOWS)].dropna(how="all")
significant = spearman_wells.pivot(index="well", columns="window", values="p")[list(WINDOWS)].reindex(rho.index) < ALPHA
corr_heatmap({"window of the predictions": (rho, significant)},
             f"{SITE} ({cfg.PARTITION})\nSpearman, wells vs modeled\n(centered rolling median, {pred.index.min():%Y-%m} "
             f"to {pred.index.max():%Y-%m})", dot_label=f"p < {ALPHA}").savefig(figures_dir / "spearman_heatmap.png", dpi=150)

# 5. Seasonal cycle by calendar month of WELLS_TO_PLOT and of the predictions (z-score, depth, altitude). Wells: OLS
#    harmonic cycle (daily over a non-leap year, line) and monthly median per calendar month (markers), both on the clean
#    whole record. Predictions: the harmonic cycle of analyze_anomalies over the whole record. Each curve in the z
#    panel uses its own mean and standard deviation. Altitude: surface of the well (or of the site) minus the depth.
harmonic = pd.DataFrame({"predictions": predict_harmonic(res["model"], (YEAR_PRED - pred.index[0]).days.to_numpy(float))[0]},
                        index=pd.Index(month_position(YEAR_WELL), name="month_position"))   # same positions for both years
monthly_median = pd.DataFrame(index=pd.RangeIndex(1, 13, name="month"))
for well in WELLS_TO_PLOT:
    depth = clean_wells[well]
    harmonic[well] = well_harmonic(YEAR_WELL, fit_well_harmonic(depth, T0, K_WELL), T0, K_WELL).to_numpy()
    monthly_median[well] = well_monthly_median(depth).reindex(monthly_median.index)
zscore = lambda table: (table - table.mean()) / table.std()
surface = {well: WELL_ALTITUDE.get(well, np.nan) for well in WELLS_TO_PLOT} | {"predictions": SITE_ALTITUDE[SITE]}
altitude = lambda table: table.apply(lambda col: site_altitude(col, surface[col.name]))   # wells without altitude: NaN
save_table(harmonic.reset_index().set_axis(pd.RangeIndex(1, len(harmonic) + 1, name="day_of_year")),
           tables_dir / "seasonal_cycle_harmonic.csv")
save_table(monthly_median, tables_dir / "seasonal_cycle_monthly_median.csv")
seasonal_cycle_figure(harmonic.index.to_numpy(),
                      (zscore(harmonic), harmonic, altitude(harmonic)),
                      (zscore(monthly_median), monthly_median, altitude(monthly_median)),
                      f"{SITE} ({cfg.PARTITION}): seasonal cycle, predictions "
                      f"{pred.index.min():%Y-%m} to {pred.index.max():%Y-%m} (harmonic k = {K_PRED}) vs Collahuasi wells "
                      f"(whole record, without outliers)", "predictions").savefig(figures_dir / "seasonal_cycle.png", dpi=150)

# 6. Recent manual measurements of the user in Collahuasi wells (depth from the ground, suelo_a_agua_cm; negative:
#     water above the ground) against the observed depth of the site piezometer, from one month before the first
#     visit to one month after the last. Top: daily; middle: monthly medians placed on day 15; bottom: the daily
#     values as altitude (surface altitude of the site / well minus depth; wells without surface altitude are left
#     out of that panel). A measurement is labeled by its Collahuasi id, or by the field id when the well has none
#     or is a second tube ("(2)"); only the wells of WELLS_TO_PLOT with a measurement are drawn.
manual_all = load_manual(MANUAL_PATH)
manual = manual_all[manual_all["well"].isin(WELLS_TO_PLOT)]   # only the listed wells; those never measured are not drawn
site_cfg = cfg.SITES[SITE]
observed = normalize_piezometer(load_piezometer(site_cfg["piezo_path"], site_cfg["piezo_column"]),
                                site_cfg["piezo_unit"], site_cfg["piezo_zero_cm"], site_cfg["piezo_sign"])
observed_record = observed.round(6)   # whole record (difference table); round: float noise of m -> cm
window = (manual["date"].min() - pd.DateOffset(months=1), manual["date"].max() + pd.DateOffset(months=1))
observed = observed_record.loc[window[0]:window[1]].asfreq("D")
observed_alt = site_alt(observed)
manual_alt = manual.assign(altitude_m=manual["well"].map(WELL_ALTITUDE) - manual["depth_cm"] / 100).dropna(subset=["altitude_m"])
# Daily difference of every manual measurement (all wells, not only WELLS_TO_PLOT) with the site piezometer on the same day: depth (cm, well - site; positive: the well is deeper) and altitude (cm, well - site; positive: the well's water table is higher). Altitude needs the surface altitude of the well (empty otherwise).
site_day = observed_record.reindex(pd.DatetimeIndex(manual_all["date"]).normalize()).to_numpy()   # site depth on the day of each visit
manual_diff = manual_all.assign(
    site_depth_cm=site_day,
    diff_depth_cm=lambda d: (d["depth_cm"] - d["site_depth_cm"]).round(4),
    well_altitude_m=lambda d: (d["well"].map(WELL_ALTITUDE) - d["depth_cm"] / 100).round(6),
    site_altitude_m=lambda d: site_alt(d["site_depth_cm"]),
    diff_altitude_cm=lambda d: ((d["well_altitude_m"] - d["site_altitude_m"]) * 100).round(4),
).rename(columns={"depth_cm": "well_depth_cm"})
manual_diff = manual_diff[["date", "well", "well_depth_cm", "site_depth_cm", "diff_depth_cm",
                           "well_altitude_m", "site_altitude_m", "diff_altitude_cm"]]
save_table(manual_diff.reset_index(drop=True), tables_dir / f"manual_vs_{SITE}_daily.csv")
day15 = lambda index: index.to_period("M").to_timestamp() + pd.Timedelta(days=14)
window_months = pd.date_range(day15(pd.DatetimeIndex([window[0]]))[0], window[1], freq="MS") + pd.Timedelta(days=14)
observed_monthly = observed.groupby(day15(observed.index)).median().reindex(window_months)
manual_monthly = (manual.assign(month=day15(pd.DatetimeIndex(manual["date"])))
                  .pivot_table(index="month", columns="well", values="depth_cm", aggfunc="median", sort=False)
                  .reindex(window_months))
manual_measurements_plot(observed, manual, observed_monthly, manual_monthly, window,
                         f"{SITE}: observed depth of the site piezometer and manual measurements in Collahuasi wells, "
                         f"{manual['date'].min():%Y-%m-%d} to {manual['date'].max():%Y-%m-%d}",
                         observed_label=f"{SITE.upper()} piezometer", observed_alt=observed_alt,
                         manual_alt=manual_alt).savefig(
    figures_dir / "manual_measurements.png", dpi=150)

# 7. Summary.
print(f"{SITE} ({cfg.PARTITION}): predictions {pred.index.min().date()} to {pred.index.max().date()}; "
      f"{wells['well'].nunique()} wells, {int(wells['outlier'].sum())} outlier visits of {len(wells)}")
print(f"{FOCUS_WELL}: {len(s)} visits, {out.sum()} outliers:", {f"{d:%Y-%m-%d}": round(v, 1) for d, v in s[out].items()})
print(f"shared period {s0:%Y-%m-%d} to {s1:%Y-%m-%d}; sigma: harmonic {sigma_h:.2f} cm, monthly median {sigma_m:.2f} cm")
print(focus_spearman.set_index(["series", "window"]).round({"rho": 3, "p": 3})[["rho", "p", "n"]].to_string())
done = spearman_wells.dropna(subset=["rho"])
print(f"all wells: {done['well'].nunique()} of {len(clean_wells)} wells with rho (n >= {MIN_VISITS} visits, non-constant)")
print(spearman_wells.pivot(index="well", columns="window", values="rho")[list(WINDOWS)].dropna(how="all").round(3)
      .to_string())
